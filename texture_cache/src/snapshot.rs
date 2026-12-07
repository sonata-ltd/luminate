//! Lean immutable snapshot pixel ownership and lazy standard mipmap generation.
//!
//! Snapshots store immutable level-zero storage windows (whole or multipart
//! tiled with identical gutters) and build mip levels lazily on demand using
//! standard [`crate::reduce`] / [`crate::reduce_gpu`] halving — zero per-pixel
//! CPU polygon clipping, zero curved-footprint GPU readbacks, and zero
//! software floating-point replay shaders.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use iced_core::{Rectangle, Size};

use crate::node::SourceHeld;
use crate::{SnapshotRenderer, TextureCache};

/// Maximum RGBA8 bytes for a single temporary level-zero scratch texture
/// during windowed mip reduction (4 MiB = 1,024×1,024 texels).
const MIP_SCRATCH_MAX_BYTES: u64 = 4 << 20;
/// Maximum side length in level-zero texels for a single temporary scratch
/// chunk during windowed mip reduction.
const MIP_SCRATCH_MAX_SIDE: u32 = 1024;
/// Maximum entries retained in [`Pixels::mip_windows`].
const MIP_WINDOW_CACHE_MAX_ENTRIES: usize = 16;
/// Maximum total RGBA8 bytes retained in [`Pixels::mip_windows`] (8 MiB).
const MIP_WINDOW_CACHE_MAX_BYTES: u64 = 8 << 20;
/// Default mip-texel halo around the visible sample bounds (covers bilinear
/// and Catmull-Rom's ±2 texel footprint plus sub-pixel rounding margin).
pub(crate) const MIP_WINDOW_HALO: u32 = 3;

#[cfg(any(test, feature = "internal-testing"))]
fn note_mip_alloc(size: Size<u32>) {
    let bytes = crate::node::rgba_bytes(size);
    crate::diagnostics::local(|local| {
        local
            .snapshot_mip_alloc_bytes
            .set(local.snapshot_mip_alloc_bytes.get().saturating_add(bytes));
        local
            .snapshot_mip_peak_bytes
            .set(local.snapshot_mip_peak_bytes.get().max(bytes));
    });
}

#[cfg(not(any(test, feature = "internal-testing")))]
fn note_mip_alloc(_size: Size<u32>) {}

/// Diagnostic tuple describing one level-zero snapshot window.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) type Level0WindowInfo = (TextureCache, (i32, i32), Size<u32>, [u32; 4]);

/// Version-owned sampling state carried by every storage window of one
/// logical snapshot or reader draw. Equality is owner identity: two
/// independently published versions with equal bytes do not share lazy mip
/// caches.
#[derive(Debug, Clone)]
pub(crate) struct Sampling {
    pub(crate) pixels: Arc<Pixels>,
    pub(crate) source_clip: Option<[f32; 4]>,
    /// Whether this lattice comes from a filtered/reader output rather than an
    /// initial snapshot publication.
    pub(crate) filtered: bool,
}

static NEXT_FILTERED_VERSION: AtomicU64 = AtomicU64::new(1 << 63);

impl PartialEq for Sampling {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.pixels, &other.pixels)
            && self.source_clip == other.source_clip
            && self.filtered == other.filtered
    }
}

impl Sampling {
    /// Merges frozen physical windows into one logical lattice.
    pub(crate) fn combine(logical: Size<u32>, parts: Vec<(Self, (i32, i32))>) -> Option<Self> {
        let mut windows = Vec::new();
        for (sampling, offset) in parts {
            for part in &sampling.pixels.level0_windows {
                windows.push((
                    part.cache.clone(),
                    (
                        offset.0.checked_add(part.origin.0)?,
                        offset.1.checked_add(part.origin.1)?,
                    ),
                    part.size,
                ));
            }
        }
        Self::filtered(logical, windows)
    }

    /// One immutable logical lattice assembled from bounded physical windows.
    pub(crate) fn filtered(
        logical: Size<u32>,
        windows: Vec<(TextureCache, (i32, i32), Size<u32>)>,
    ) -> Option<Self> {
        if logical.width == 0 || logical.height == 0 || windows.is_empty() {
            return None;
        }
        for (_, origin, size) in &windows {
            let x1 = i64::from(origin.0).checked_add(i64::from(size.width))?;
            let y1 = i64::from(origin.1).checked_add(i64::from(size.height))?;
            if origin.0 < 0
                || origin.1 < 0
                || size.width == 0
                || size.height == 0
                || x1 > i64::from(logical.width)
                || y1 > i64::from(logical.height)
            {
                return None;
            }
        }
        let content_version = NEXT_FILTERED_VERSION.fetch_add(1, Ordering::Relaxed);
        Some(Self {
            pixels: Arc::new(Pixels::filtered(content_version, logical, windows)),
            source_clip: None,
            filtered: true,
        })
    }
}

/// Logical grid of one immutable snapshot content version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Grid {
    extent: [u32; 4],
    layout_origin: [u32; 2],
    scale: u32,
    size: (u32, u32),
}

impl Grid {
    fn new(held: &SourceHeld) -> Self {
        let rect = held.extent;
        Self {
            extent: [
                rect.x.to_bits(),
                rect.y.to_bits(),
                rect.width.to_bits(),
                rect.height.to_bits(),
            ],
            layout_origin: [
                held.layout_origin.x.to_bits(),
                held.layout_origin.y.to_bits(),
            ],
            scale: held.scale.to_bits(),
            size: (
                (rect.width * held.scale).ceil().max(1.0) as u32,
                (rect.height * held.scale).ceil().max(1.0) as u32,
            ),
        }
    }

    fn filtered(size: Size<u32>) -> Self {
        Self {
            extent: [
                0.0_f32.to_bits(),
                0.0_f32.to_bits(),
                (size.width as f32).to_bits(),
                (size.height as f32).to_bits(),
            ],
            layout_origin: [0.0_f32.to_bits(), 0.0_f32.to_bits()],
            scale: 1.0_f32.to_bits(),
            size: (size.width, size.height),
        }
    }

    pub(crate) fn level_size(&self, level: u32) -> Size<u32> {
        let divisor = 1_u32.checked_shl(level).unwrap_or(u32::MAX);
        Size::new(
            self.size.0.div_ceil(divisor).max(1),
            self.size.1.div_ceil(divisor).max(1),
        )
    }

    pub(crate) fn scale(&self) -> f32 {
        f32::from_bits(self.scale)
    }
}

/// One level-zero storage window in the logical snapshot grid.
#[derive(Debug, Clone)]
pub(crate) struct Level0Window {
    pub(crate) cache: TextureCache,
    pub(crate) origin: (i32, i32),
    pub(crate) size: Size<u32>,
    pub(crate) owned: [u32; 4],
}

/// One readable texture window returned by [`Pixels::read_window`] or
/// [`Pixels::read_mip_window`].
#[derive(Debug, Clone)]
pub(crate) struct Window {
    pub(crate) cache: TextureCache,
    /// Origin of `cache`'s texel `(0, 0)` in the logical mip level grid.
    pub(crate) origin: (u32, u32),
    /// Physical texel dimensions of `cache`.
    pub(crate) size: Size<u32>,
    /// Full logical dimensions of the mip level grid.
    pub(crate) level_size: Size<u32>,
}

/// Cached bounded mip-level window retained for a sparse/tiled snapshot.
#[derive(Debug, Clone)]
struct CachedMipWindow {
    level: u32,
    rect: [u32; 4],
    cache: TextureCache,
    size: Size<u32>,
}

/// Level zero and lazily built standard mip levels of one immutable snapshot
/// version.
#[derive(Debug)]
pub(crate) struct Pixels {
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    pub(crate) content_version: u64,
    pub(crate) level0: Vec<TextureCache>,
    level0_windows: Vec<Level0Window>,
    pub(crate) grid: Grid,
    /// Lazily materialised whole mip levels (`level >= 1`) for single-texture
    /// whole snapshots. Built on demand via standard
    /// [`SnapshotRenderer::snapshot_reduce`] (`reduce` / `reduce_gpu`).
    mips: Mutex<BTreeMap<u32, (TextureCache, Size<u32>)>>,
    /// Bounded cache of lazily materialised mip windows for sparse/tiled
    /// snapshots so repeated draws never stitch or allocate full-source
    /// level-zero or mip textures.
    mip_windows: Mutex<Vec<CachedMipWindow>>,
}

impl Pixels {
    pub(crate) fn new(content_version: u64, level0: Vec<TextureCache>, held: &SourceHeld) -> Self {
        assert_eq!(
            level0.len(),
            held.parts.len(),
            "each immutable level-zero cache has one storage window"
        );
        let grid = Grid::new(held);
        let gutter = i32::try_from(crate::node::SNAPSHOT_GUTTER)
            .expect("the fixed two-texel snapshot gutter fits i32");
        let level0_windows = level0
            .iter()
            .cloned()
            .zip(&held.parts)
            .map(|(cache, part)| {
                let owned = part
                    .own
                    .map_or([0, 0, part.size.width, part.size.height], |_| {
                        let x0 = (part.grid.0 + gutter).max(0) as u32;
                        let y0 = (part.grid.1 + gutter).max(0) as u32;
                        let w = part
                            .size
                            .width
                            .saturating_sub(2 * crate::node::SNAPSHOT_GUTTER);
                        let h = part
                            .size
                            .height
                            .saturating_sub(2 * crate::node::SNAPSHOT_GUTTER);
                        [x0, y0, x0 + w, y0 + h]
                    });
                Level0Window {
                    cache,
                    origin: part.grid,
                    size: part.size,
                    owned,
                }
            })
            .collect();
        Self {
            content_version,
            level0,
            level0_windows,
            grid,
            mips: Mutex::new(BTreeMap::new()),
            mip_windows: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn successor(
        content_version: u64,
        level0: Vec<TextureCache>,
        held: &SourceHeld,
        previous: Option<&Arc<Self>>,
    ) -> Self {
        let next = Self::new(content_version, level0, held);
        if let Some(previous) = previous
            && previous.grid == next.grid
            && previous.level0.len() == next.level0.len()
            && previous
                .level0
                .iter()
                .zip(&next.level0)
                .all(|(a, b)| a.id() == b.id())
        {
            let kept = previous
                .mips
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            *next.mips.lock().unwrap_or_else(PoisonError::into_inner) = kept;
            let kept_windows = previous
                .mip_windows
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            *next
                .mip_windows
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = kept_windows;
        }
        next
    }

    pub(crate) fn filtered(
        content_version: u64,
        logical: Size<u32>,
        windows: Vec<(TextureCache, (i32, i32), Size<u32>)>,
    ) -> Self {
        let level0 = windows.iter().map(|(c, _, _)| c.clone()).collect();
        let level0_windows = windows
            .into_iter()
            .map(|(cache, origin, size)| {
                let x0 = origin.0.max(0) as u32;
                let y0 = origin.1.max(0) as u32;
                Level0Window {
                    cache,
                    origin,
                    size,
                    owned: [x0, y0, x0 + size.width, y0 + size.height],
                }
            })
            .collect();
        Self {
            content_version,
            level0,
            level0_windows,
            grid: Grid::filtered(logical),
            mips: Mutex::new(BTreeMap::new()),
            mip_windows: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn level_size(&self, level: u32) -> Size<u32> {
        self.grid.level_size(level)
    }

    fn is_whole_level0(&self) -> bool {
        let full = self.level_size(0);
        self.level0_windows.len() == 1
            && self.level0_windows[0].origin == (0, 0)
            && self.level0_windows[0].size == full
    }

    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn level0_windows_for_testing(&self) -> Vec<Level0WindowInfo> {
        self.level0_windows
            .iter()
            .map(|w| (w.cache.clone(), w.origin, w.size, w.owned))
            .collect()
    }

    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn built_mip_tiles(&self) -> usize {
        self.mips
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
            + self
                .mip_windows
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len()
    }

    /// Reads a bounded mip-`level` window `[mx0, my0, mx1, my1]` (half-open in
    /// mip-`level` texel coordinates) without ever stitching or allocating the
    /// full level-zero image for sparse/tiled snapshots.
    ///
    /// For single-texture whole snapshots whose mip level fits the backend and
    /// snapshot budget, reduces directly from the single already-allocated
    /// level-zero texture and caches the level in `self.mips`.
    ///
    /// For sparse or multipart snapshots, maps `[mx0, my0, mx1, my1]` to exact
    /// `2^level`-aligned level-zero chunks, stitches only intersecting
    /// `level0_windows` clipped to their `owned` bounds, and halves each chunk
    /// `level` times into the bounded target window.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn read_mip_window<R: SnapshotRenderer>(
        &self,
        renderer: &mut R,
        level: u32,
        mip_rect: [u32; 4],
    ) -> Option<Window> {
        let level_size = self.level_size(level);
        let mx0 = mip_rect[0].min(level_size.width);
        let my0 = mip_rect[1].min(level_size.height);
        let mx1 = mip_rect[2].min(level_size.width);
        let my1 = mip_rect[3].min(level_size.height);
        if mx0 >= mx1 || my0 >= my1 {
            return None;
        }
        let out_size = Size::new(mx1 - mx0, my1 - my0);
        if level == 0 {
            return self.read_window(renderer, 0, (mx0, my0), out_size);
        }

        let scale = self.grid.scale();
        let budget = crate::node::snapshot_budget_bytes();

        // Fast path: single whole level-0 texture can reduce directly without
        // stitching when the whole target mip level fits the backend and budget.
        if self.is_whole_level0()
            && renderer.fits(level_size)
            && crate::node::rgba_bytes(level_size) <= budget
        {
            if let Some((cache, size)) = self
                .mips
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&level)
                .cloned()
            {
                return Some(Window {
                    cache,
                    origin: (0, 0),
                    size,
                    level_size,
                });
            }
            let target = TextureCache::new();
            note_mip_alloc(level_size);
            if !renderer.snapshot_reduce(
                &self.level0_windows[0].cache,
                &target,
                level,
                (0, 0),
                level_size,
                scale,
            ) {
                return None;
            }
            self.mips
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(level, (target.clone(), level_size));
            return Some(Window {
                cache: target,
                origin: (0, 0),
                size: level_size,
                level_size,
            });
        }

        // Sparse / tiled path: check cached mip windows for a containing entry.
        {
            let cached = self
                .mip_windows
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(entry) = cached.iter().find(|entry| {
                entry.level == level
                    && entry.rect[0] <= mx0
                    && entry.rect[1] <= my0
                    && entry.rect[2] >= mx1
                    && entry.rect[3] >= my1
            }) {
                return Some(Window {
                    cache: entry.cache.clone(),
                    origin: (entry.rect[0], entry.rect[1]),
                    size: entry.size,
                    level_size,
                });
            }
        }

        if !renderer.fits(out_size) || crate::node::rgba_bytes(out_size) > budget {
            return None;
        }
        let target = TextureCache::new();
        let mut wrote_any = false;
        let contributed = self
            .reduce_mip_window_into(
                renderer,
                level,
                [mx0, my0, mx1, my1],
                &target,
                (0, 0),
                out_size,
                budget,
                &mut wrote_any,
            )
            .ok()?;
        if !contributed || !wrote_any {
            return None;
        }

        let target_bytes = crate::node::rgba_bytes(out_size);
        if target_bytes <= MIP_WINDOW_CACHE_MAX_BYTES {
            let mut cached = self
                .mip_windows
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            cached.push(CachedMipWindow {
                level,
                rect: [mx0, my0, mx1, my1],
                cache: target.clone(),
                size: out_size,
            });
            let mut total: u64 = cached
                .iter()
                .map(|entry| crate::node::rgba_bytes(entry.size))
                .sum();
            while cached.len() > MIP_WINDOW_CACHE_MAX_ENTRIES || total > MIP_WINDOW_CACHE_MAX_BYTES
            {
                let evicted = cached.remove(0);
                total = total.saturating_sub(crate::node::rgba_bytes(evicted.size));
            }
        }

        Some(Window {
            cache: target,
            origin: (mx0, my0),
            size: out_size,
            level_size,
        })
    }

    /// Reduces `mip_rect = [mx0, my0, mx1, my1]` at `level` into `target` at
    /// `dst_origin` (inside a texture of `target_size`), using bounded
    /// single-stage chunks whenever a `1×1` level-zero footprint fits within
    /// [`MIP_SCRATCH_MAX_SIDE`] and [`MIP_SCRATCH_MAX_BYTES`] (`<= 4 MiB`), and
    /// hierarchical multi-stage reduction otherwise so scratch allocations
    /// never exceed `4 MiB` even at extreme minification ratios (`level > 10`).
    ///
    /// Preserves exact full-image odd-edge transparent padding bit-for-bit at
    /// every stage because every chunk starts on a `2^k`-aligned coordinate and
    /// clamps its upper bound to the full grid size of that level.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn reduce_mip_window_into<R: SnapshotRenderer>(
        &self,
        renderer: &mut R,
        level: u32,
        mip_rect: [u32; 4],
        target: &TextureCache,
        dst_origin: (u32, u32),
        target_size: Size<u32>,
        budget: u64,
        wrote_target: &mut bool,
    ) -> Result<bool, ()> {
        let level_size = self.level_size(level);
        let mx0 = mip_rect[0].min(level_size.width);
        let my0 = mip_rect[1].min(level_size.height);
        let mx1 = mip_rect[2].min(level_size.width);
        let my1 = mip_rect[3].min(level_size.height);
        if mx0 >= mx1 || my0 >= my1 {
            return Ok(false);
        }
        let step = 1_u64.checked_shl(level).ok_or(())?;
        let full = self.level_size(0);
        let total_sx0 = (u64::from(mx0).saturating_mul(step)).min(u64::from(full.width)) as u32;
        let total_sy0 = (u64::from(my0).saturating_mul(step)).min(u64::from(full.height)) as u32;
        let total_sx1 = (u64::from(mx1).saturating_mul(step)).min(u64::from(full.width)) as u32;
        let total_sy1 = (u64::from(my1).saturating_mul(step)).min(u64::from(full.height)) as u32;
        if total_sx1 <= total_sx0 || total_sy1 <= total_sy0 {
            return Ok(false);
        }
        let any_overlap = self.level0_windows.iter().any(|part| {
            part.owned[0] < total_sx1
                && part.owned[2] > total_sx0
                && part.owned[1] < total_sy1
                && part.owned[3] > total_sy0
        });
        if !any_overlap {
            return Ok(false);
        }

        let scale = self.grid.scale();
        let out_size = Size::new(mx1 - mx0, my1 - my0);
        let scratch_limit = MIP_SCRATCH_MAX_BYTES.min(budget);

        let direct_fits = |cw: u32, ch: u32| -> bool {
            let sw = (u64::from(cw).saturating_mul(step)).min(u64::from(full.width));
            let sh = (u64::from(ch).saturating_mul(step)).min(u64::from(full.height));
            let (Ok(sw), Ok(sh)) = (u32::try_from(sw), u32::try_from(sh)) else {
                return false;
            };
            let s = Size::new(sw.max(1), sh.max(1));
            s.width <= MIP_SCRATCH_MAX_SIDE
                && s.height <= MIP_SCRATCH_MAX_SIDE
                && renderer.fits(s)
                && crate::node::rgba_bytes(s) <= scratch_limit
        };

        if !direct_fits(1, 1) {
            if level <= 1 {
                return Err(());
            }
            // Choose a hierarchical stage size `<= 512×512` (1 MiB, aligned
            // with `SNAPSHOT_TILE`) that fits the backend and `scratch_limit`.
            let mut stage_levels = 9_u32.min(MIP_SCRATCH_MAX_SIDE.ilog2());
            while stage_levels > 1 {
                let side = 1_u32 << stage_levels;
                let s = Size::new(side, side);
                if renderer.fits(s) && crate::node::rgba_bytes(s) <= scratch_limit {
                    break;
                }
                stage_levels -= 1;
            }
            let stage_side = 1_u32 << stage_levels;
            let stage_size = Size::new(stage_side, stage_side);
            if !renderer.fits(stage_size) || crate::node::rgba_bytes(stage_size) > scratch_limit {
                return Err(());
            }

            let reduce_levels = level.saturating_sub(stage_levels).clamp(1, stage_levels);
            let child_level = level - reduce_levels;
            let child_size = self.level_size(child_level);
            let rem_step = 1_u64.checked_shl(reduce_levels).ok_or(())?;

            let mut chunk_w = (u64::from(MIP_SCRATCH_MAX_SIDE) / rem_step)
                .max(1)
                .min(u64::from(out_size.width)) as u32;
            let mut chunk_h = (u64::from(MIP_SCRATCH_MAX_SIDE) / rem_step)
                .max(1)
                .min(u64::from(out_size.height)) as u32;
            let inter_fits = |cw: u32, ch: u32| -> bool {
                let iw = (u64::from(cw).saturating_mul(rem_step)).min(u64::from(child_size.width));
                let ih = (u64::from(ch).saturating_mul(rem_step)).min(u64::from(child_size.height));
                let (Ok(iw), Ok(ih)) = (u32::try_from(iw), u32::try_from(ih)) else {
                    return false;
                };
                let s = Size::new(iw.max(1), ih.max(1));
                s.width <= MIP_SCRATCH_MAX_SIDE
                    && s.height <= MIP_SCRATCH_MAX_SIDE
                    && renderer.fits(s)
                    && crate::node::rgba_bytes(s) <= scratch_limit
            };
            while !inter_fits(chunk_w, chunk_h) {
                if chunk_w == 1 && chunk_h == 1 {
                    return Err(());
                }
                if chunk_w >= chunk_h && chunk_w > 1 {
                    chunk_w = (chunk_w / 2).max(1);
                } else {
                    chunk_h = (chunk_h / 2).max(1);
                }
            }

            let mut wrote_any = false;
            let mut cy = my0;
            while cy < my1 {
                let cmy1 = cy.saturating_add(chunk_h).min(my1);
                let ky0 = (u64::from(cy).saturating_mul(rem_step)).min(u64::from(child_size.height))
                    as u32;
                let ky1 = (u64::from(cmy1).saturating_mul(rem_step))
                    .min(u64::from(child_size.height)) as u32;
                let mut cx = mx0;
                while cx < mx1 {
                    let cmx1 = cx.saturating_add(chunk_w).min(mx1);
                    let kx0 = (u64::from(cx).saturating_mul(rem_step))
                        .min(u64::from(child_size.width)) as u32;
                    let kx1 = (u64::from(cmx1).saturating_mul(rem_step))
                        .min(u64::from(child_size.width)) as u32;
                    if kx1 > kx0 && ky1 > ky0 {
                        let inter_size = Size::new(kx1 - kx0, ky1 - ky0);
                        let inter = TextureCache::new();
                        let mut inter_wrote = false;
                        let contributed = self.reduce_mip_window_into(
                            renderer,
                            child_level,
                            [kx0, ky0, kx1, ky1],
                            &inter,
                            (0, 0),
                            inter_size,
                            budget,
                            &mut inter_wrote,
                        )?;
                        if contributed && inter_wrote {
                            if !*wrote_target {
                                note_mip_alloc(target_size);
                                *wrote_target = true;
                            }
                            let dst_offset = (
                                i32::try_from(dst_origin.0 + (cx - mx0)).map_err(|_| ())?,
                                i32::try_from(dst_origin.1 + (cy - my0)).map_err(|_| ())?,
                            );
                            if !renderer.snapshot_reduce(
                                &inter,
                                target,
                                reduce_levels,
                                dst_offset,
                                target_size,
                                scale,
                            ) {
                                return Err(());
                            }
                            wrote_any = true;
                        }
                    }
                    cx = cmx1;
                }
                cy = cmy1;
            }
            return Ok(wrote_any);
        }

        // Direct single-stage chunked reduction from level 0, strictly capped
        // to `MIP_SCRATCH_MAX_SIDE` and `MIP_SCRATCH_MAX_BYTES`.
        let mut chunk_w = (u64::from(MIP_SCRATCH_MAX_SIDE) / step)
            .max(1)
            .min(u64::from(out_size.width)) as u32;
        let mut chunk_h = (u64::from(MIP_SCRATCH_MAX_SIDE) / step)
            .max(1)
            .min(u64::from(out_size.height)) as u32;
        while !direct_fits(chunk_w, chunk_h) {
            if chunk_w == 1 && chunk_h == 1 {
                return Err(());
            }
            if chunk_w >= chunk_h && chunk_w > 1 {
                chunk_w = (chunk_w / 2).max(1);
            } else {
                chunk_h = (chunk_h / 2).max(1);
            }
        }

        let mut wrote_any = false;
        let mut cy = my0;
        while cy < my1 {
            let cmy1 = cy.saturating_add(chunk_h).min(my1);
            let sy0 = (u64::from(cy).saturating_mul(step)).min(u64::from(full.height)) as u32;
            let sy1 = (u64::from(cmy1).saturating_mul(step)).min(u64::from(full.height)) as u32;
            let mut cx = mx0;
            while cx < mx1 {
                let cmx1 = cx.saturating_add(chunk_w).min(mx1);
                let sx0 = (u64::from(cx).saturating_mul(step)).min(u64::from(full.width)) as u32;
                let sx1 = (u64::from(cmx1).saturating_mul(step)).min(u64::from(full.width)) as u32;
                if sx1 > sx0 && sy1 > sy0 {
                    let has_overlap = self.level0_windows.iter().any(|part| {
                        part.owned[0] < sx1
                            && part.owned[2] > sx0
                            && part.owned[1] < sy1
                            && part.owned[3] > sy0
                    });
                    if has_overlap {
                        let scratch_size = Size::new(sx1 - sx0, sy1 - sy0);
                        let stitched = TextureCache::new();
                        note_mip_alloc(scratch_size);
                        for part in &self.level0_windows {
                            let ix0 = part.owned[0].max(sx0);
                            let iy0 = part.owned[1].max(sy0);
                            let ix1 = part.owned[2].min(sx1);
                            let iy1 = part.owned[3].min(sy1);
                            if ix0 >= ix1 || iy0 >= iy1 {
                                continue;
                            }
                            let ox = i32::try_from(i64::from(part.origin.0) - i64::from(sx0))
                                .map_err(|_| ())?;
                            let oy = i32::try_from(i64::from(part.origin.1) - i64::from(sy0))
                                .map_err(|_| ())?;
                            let clip = [ix0 - sx0, iy0 - sy0, ix1 - ix0, iy1 - iy0];
                            if !renderer.snapshot_reduce_clipped(
                                &part.cache,
                                &stitched,
                                0,
                                (ox, oy),
                                scratch_size,
                                scale,
                                Some(clip),
                            ) {
                                return Err(());
                            }
                        }
                        if !*wrote_target {
                            note_mip_alloc(target_size);
                            *wrote_target = true;
                        }
                        let dst_offset = (
                            i32::try_from(dst_origin.0 + (cx - mx0)).map_err(|_| ())?,
                            i32::try_from(dst_origin.1 + (cy - my0)).map_err(|_| ())?,
                        );
                        if !renderer.snapshot_reduce(
                            &stitched,
                            target,
                            level,
                            dst_offset,
                            target_size,
                            scale,
                        ) {
                            return Err(());
                        }
                        wrote_any = true;
                    }
                }
                cx = cmx1;
            }
            cy = cmy1;
        }
        Ok(wrote_any)
    }

    /// Reads the requested logical window of `level`, building `level` lazily
    /// if `level > 0`.
    pub(crate) fn read_window<R: SnapshotRenderer>(
        &self,
        renderer: &mut R,
        level: u32,
        origin: (u32, u32),
        size: Size<u32>,
    ) -> Option<Window> {
        let full = self.level_size(level);
        if size.width == 0 || size.height == 0 || !renderer.fits(size) {
            return None;
        }
        if level > 0 {
            let req = [
                origin.0,
                origin.1,
                origin.0.saturating_add(size.width),
                origin.1.saturating_add(size.height),
            ];
            let built = self.read_mip_window(renderer, level, req)?;
            if built.origin == origin && built.size == size {
                return Some(built);
            }
            let cropped = TextureCache::new();
            let ox = i32::try_from(i64::from(built.origin.0) - i64::from(origin.0)).ok()?;
            let oy = i32::try_from(i64::from(built.origin.1) - i64::from(origin.1)).ok()?;
            if !renderer.snapshot_reduce(
                &built.cache,
                &cropped,
                0,
                (ox, oy),
                size,
                self.grid.scale(),
            ) {
                return None;
            }
            return Some(Window {
                cache: cropped,
                origin,
                size,
                level_size: full,
            });
        }
        // Level 0: return directly if a single window matches exactly, else
        // stitch intersecting level-zero windows clipped to their owned bounds.
        if origin == (0, 0) && size == full && self.is_whole_level0() {
            return Some(Window {
                cache: self.level0_windows[0].cache.clone(),
                origin: (0, 0),
                size: full,
                level_size: full,
            });
        }
        let target = TextureCache::new();
        let scale = self.grid.scale();
        let sx0 = origin.0;
        let sy0 = origin.1;
        let sx1 = sx0.saturating_add(size.width);
        let sy1 = sy0.saturating_add(size.height);
        for part in &self.level0_windows {
            let ix0 = part.owned[0].max(sx0);
            let iy0 = part.owned[1].max(sy0);
            let ix1 = part.owned[2].min(sx1);
            let iy1 = part.owned[3].min(sy1);
            if ix0 >= ix1 || iy0 >= iy1 {
                continue;
            }
            let ox = i32::try_from(i64::from(part.origin.0) - i64::from(sx0)).ok()?;
            let oy = i32::try_from(i64::from(part.origin.1) - i64::from(sy0)).ok()?;
            let clip = [ix0 - sx0, iy0 - sy0, ix1 - ix0, iy1 - iy0];
            if !renderer.snapshot_reduce_clipped(
                &part.cache,
                &target,
                0,
                (ox, oy),
                size,
                scale,
                Some(clip),
            ) {
                return None;
            }
        }
        Some(Window {
            cache: target,
            origin,
            size,
            level_size: full,
        })
    }
}

/// Maps device rectangle `device_rect` through `read` (whose coordinates sit in
/// `domain..domain + grid`) into a clamped half-open mip-level rectangle
/// `[mx0, my0, mx1, my1]` expanded by `halo` mip texels on each side.
pub(crate) fn mip_window_for_read(
    read: &crate::read::ReadMap,
    device_rect: Rectangle,
    domain: (i64, i64),
    grid: (f32, f32),
    level_size: Size<u32>,
    halo: u32,
) -> Option<[u32; 4]> {
    if !(grid.0.is_finite()
        && grid.1.is_finite()
        && grid.0 > 0.0
        && grid.1 > 0.0
        && device_rect.width.is_finite()
        && device_rect.height.is_finite()
        && device_rect.width > 0.0
        && device_rect.height > 0.0)
    {
        return None;
    }
    let px0 = device_rect.x.floor() as i64;
    let py0 = device_rect.y.floor() as i64;
    let px1 = (device_rect.x + device_rect.width).ceil() as i64;
    let py1 = (device_rect.y + device_rect.height).ceil() as i64;
    let corners = [
        (px0, py0),
        (px1.max(px0), py0),
        (px0, py1.max(py0)),
        (px1.max(px0), py1.max(py0)),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for corner in corners {
        let (x, y) = read.eval(corner)?;
        let (x, y) = (f64::from(x), f64::from(y));
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let sx = f64::from(level_size.width) / f64::from(grid.0);
    let sy = f64::from(level_size.height) / f64::from(grid.1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mx0 = (((min_x - domain.0 as f64) * sx).floor() - f64::from(halo))
        .clamp(0.0, f64::from(level_size.width)) as u32;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let my0 = (((min_y - domain.1 as f64) * sy).floor() - f64::from(halo))
        .clamp(0.0, f64::from(level_size.height)) as u32;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mx1 = (((max_x - domain.0 as f64) * sx).ceil() + f64::from(halo))
        .clamp(0.0, f64::from(level_size.width)) as u32;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let my1 = (((max_y - domain.1 as f64) * sy).ceil() + f64::from(halo))
        .clamp(0.0, f64::from(level_size.height)) as u32;
    (mx1 > mx0 && my1 > my0).then_some([mx0, my0, mx1, my1])
}

/// Computes the mip level for a [`crate::read::ReadMap`] based on its local
/// Jacobian scale at device point `at`. Returns `0` when not minified
/// (`footprint <= 1.5` source texels per device pixel).
pub(crate) fn mip_level_for_read(
    read: &crate::read::ReadMap,
    at: (f32, f32),
    grid: Size<u32>,
) -> u32 {
    if read.copies() {
        return 0;
    }
    let px = at.0.floor() as i64;
    let py = at.1.floor() as i64;
    let Some(c) = read.eval((px, py)) else {
        return 0;
    };
    let dx = read
        .eval((px + 1, py))
        .map(|p| (p.0 - c.0, p.1 - c.1))
        .or_else(|| read.eval((px - 1, py)).map(|p| (c.0 - p.0, c.1 - p.1)));
    let dy = read
        .eval((px, py + 1))
        .map(|p| (p.0 - c.0, p.1 - c.1))
        .or_else(|| read.eval((px, py - 1)).map(|p| (c.0 - p.0, c.1 - p.1)));
    let Some(((ux, vx), (uy, vy))) = dx.zip(dy) else {
        return 0;
    };
    let scale = ux.hypot(uy).max(vx.hypot(vy));
    if !scale.is_finite() || scale <= 1.5 {
        return 0;
    }
    let max_dim = grid.width.max(grid.height).max(1);
    let max_level = max_dim.ilog2();
    (scale.log2().floor().max(1.0) as u32).min(max_level)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::{Map64, ReadMap};
    use iced_animate::transform::Affine;
    use iced_core::{Point, Rectangle, Vector};

    #[test]
    fn mip_level_for_read_tracks_minification() {
        let layer = Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0));
        let grid = Size::new(64, 64);

        // Identity / unit scale: level 0.
        let id = ReadMap::new(Map64::from_affine(Affine::IDENTITY), layer, (64.0, 64.0)).unwrap();
        assert_eq!(mip_level_for_read(&id, (16.0, 16.0), grid), 0);

        // 2x magnification (device -> local scale 0.5): level 0.
        let mag = ReadMap::new(
            Map64::from_affine(Affine::with_scale(2.0, 2.0)),
            layer,
            (64.0, 64.0),
        )
        .unwrap();
        assert_eq!(mip_level_for_read(&mag, (16.0, 16.0), grid), 0);

        // 2x minification (device -> local scale 2.0): level 1.
        let half = ReadMap::new(
            Map64::from_affine(
                Affine::with_translation(Vector::new(2.0, 2.0)) * Affine::with_scale(0.5, 0.5),
            ),
            layer,
            (64.0, 64.0),
        )
        .unwrap();
        assert_eq!(mip_level_for_read(&half, (16.0, 16.0), grid), 1);

        // 4x minification: level 2.
        let quarter = ReadMap::new(
            Map64::from_affine(
                Affine::with_translation(Vector::new(2.0, 2.0)) * Affine::with_scale(0.25, 0.25),
            ),
            layer,
            (64.0, 64.0),
        )
        .unwrap();
        assert_eq!(mip_level_for_read(&quarter, (8.0, 8.0), grid), 2);

        // Extreme minification clamps to max grid mip level (log2(64) = 6).
        let tiny = ReadMap::new(
            Map64::from_affine(Affine::with_scale(1.0 / 512.0, 1.0 / 512.0)),
            layer,
            (64.0, 64.0),
        )
        .unwrap();
        assert_eq!(mip_level_for_read(&tiny, (0.0, 0.0), grid), 6);
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn windowed_mip_reduction_matches_full_image_across_seams_and_odd_edges() {
        assert_windowed_mip_reduction_matches_full(crate::renderer::headless_tiny_skia());
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_windowed_mip_reduction_matches_full_image_across_seams_and_odd_edges() {
        let renderer = crate::testing::gpu_permit::weighted(&[], 128, || {
            iced_test::futures::futures::executor::block_on(
                <crate::Renderer as iced_core::renderer::Headless>::new(
                    iced_core::Font::DEFAULT,
                    iced_core::Pixels(16.0),
                    Some("wgpu"),
                ),
            )
        })
        .expect("a GPU adapter is available");
        assert_windowed_mip_reduction_matches_full(renderer);
    }

    #[cfg(any(feature = "tiny-skia", feature = "wgpu"))]
    #[allow(clippy::too_many_lines)]
    fn assert_windowed_mip_reduction_matches_full(mut renderer: crate::Renderer) {
        use crate::node::{Part, SNAPSHOT_GUTTER, SourceHeld};
        use crate::record::{InternalRenderer as _, TextureRenderer as _};
        use iced_animate::transform::Homography;
        use iced_core::{Color, Renderer as _};

        // Logical source size with odd dimensions (not divisible by 4) spanning
        // two tiled parts horizontally: [0..512] and [512..1027].
        let full_w = 1027_u32;
        let full_h = 515_u32;
        let gutter = SNAPSHOT_GUTTER;
        let extent = Rectangle::new(Point::ORIGIN, Size::new(full_w as f32, full_h as f32));

        let draw_pattern = |r: &mut crate::Renderer| {
            // Left half red, right half blue, bottom strip green.
            r.fill_quad(
                iced_core::renderer::Quad {
                    bounds: Rectangle::new(Point::ORIGIN, Size::new(512.0, full_h as f32)),
                    ..iced_core::renderer::Quad::default()
                },
                Color::from_rgb8(220, 40, 40),
            );
            r.fill_quad(
                iced_core::renderer::Quad {
                    bounds: Rectangle::new(
                        Point::new(512.0, 0.0),
                        Size::new((full_w - 512) as f32, full_h as f32),
                    ),
                    ..iced_core::renderer::Quad::default()
                },
                Color::from_rgb8(40, 80, 220),
            );
            r.fill_quad(
                iced_core::renderer::Quad {
                    bounds: Rectangle::new(
                        Point::new(0.0, 500.0),
                        Size::new(full_w as f32, (full_h - 500) as f32),
                    ),
                    ..iced_core::renderer::Quad::default()
                },
                Color::from_rgb8(40, 200, 60),
            );
        };

        // Record full reference image and halve level=2 with the backend's own
        // `snapshot_reduce` so the test checks exact backend bit-for-bit parity.
        let full_cache = TextureCache::new();
        let _ = renderer.record(&full_cache, Size::new(full_w, full_h), 1.0, draw_pattern);
        let ref_size = Size::new(full_w.div_ceil(4), full_h.div_ceil(4));
        let ref_cache = TextureCache::new();
        assert!(renderer.snapshot_reduce(&full_cache, &ref_cache, 2, (0, 0), ref_size, 1.0));
        let (actual_ref_size, ref_mip) =
            crate::renderer::texture_bytes(&renderer, ref_cache.id()).unwrap();
        assert_eq!(actual_ref_size, ref_size);

        let g_signed = gutter.cast_signed();
        // Record two guttered tiles: [0..512] and [512..1027].
        let part0 = Part {
            rect: Rectangle::new(
                Point::new(-(gutter as f32), -(gutter as f32)),
                Size::new((512 + 2 * gutter) as f32, (full_h + 2 * gutter) as f32),
            ),
            size: Size::new(512 + 2 * gutter, full_h + 2 * gutter),
            own: Some([0.0, 0.0, 512.0, full_h as f32]),
            grid: (-g_signed, -g_signed),
        };
        let part1 = Part {
            rect: Rectangle::new(
                Point::new(512.0 - gutter as f32, -(gutter as f32)),
                Size::new(
                    (full_w - 512 + 2 * gutter) as f32,
                    (full_h + 2 * gutter) as f32,
                ),
            ),
            size: Size::new(full_w - 512 + 2 * gutter, full_h + 2 * gutter),
            own: Some([512.0, 0.0, full_w as f32, full_h as f32]),
            grid: (512 - g_signed, -g_signed),
        };
        let t0 = TextureCache::new();
        let t1 = TextureCache::new();
        let _ = renderer.record_in_grid(&t0, part0.size, 1.0, part0.grid, draw_pattern);
        let _ = renderer.record_in_grid(&t1, part1.size, 1.0, part1.grid, draw_pattern);

        let held = SourceHeld {
            extent,
            layout_origin: Point::ORIGIN,
            scale: 1.0,
            window_scale: 1.0,
            parts: vec![part0, part1],
            to_root: Homography::IDENTITY,
            placed: false,
            source_frame: 0,
        };
        let pixels = Pixels::new(1, vec![t0, t1], &held);

        // Request a mip window straddling the tile seam (mx=128) AND touching
        // the odd right/bottom edges (mx=257, my=129).
        let _ = crate::testing::take_snapshot_mip_alloc_bytes();
        let win = pixels
            .read_mip_window(
                &mut renderer,
                2,
                [120, 120, ref_size.width, ref_size.height],
            )
            .expect("windowed mip reduction");
        let (alloc_bytes, peak_bytes) = crate::testing::take_snapshot_mip_alloc_bytes();
        assert_eq!(win.origin, (120, 120));
        assert_eq!(win.level_size, ref_size);
        assert_eq!(
            win.size,
            Size::new(ref_size.width - 120, ref_size.height - 120)
        );
        // Must allocate far less than full level-0 (1027*515*4 = 2,115,620 bytes).
        assert!(
            peak_bytes < 512 * 1024 && alloc_bytes < 512 * 1024,
            "expected bounded mip window allocation, got alloc={alloc_bytes} peak={peak_bytes}"
        );

        let (actual_size, actual_bytes) =
            crate::renderer::texture_bytes(&renderer, win.cache.id()).unwrap();
        assert_eq!(actual_size, win.size);
        for y in 0..win.size.height {
            for x in 0..win.size.width {
                let ref_at = (((120 + y) * ref_size.width + (120 + x)) * 4) as usize;
                let act_at = ((y * win.size.width + x) * 4) as usize;
                assert_eq!(
                    &actual_bytes[act_at..act_at + 4],
                    &ref_mip[ref_at..ref_at + 4],
                    "mip mismatch at ({}, {})",
                    120 + x,
                    120 + y
                );
            }
        }
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn hierarchical_mip_reduction_matches_full_reference_with_bounded_scratch() {
        assert_hierarchical_mip_reduction(crate::renderer::headless_tiny_skia());
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_hierarchical_mip_reduction_matches_full_reference_with_bounded_scratch() {
        let renderer = crate::testing::gpu_permit::weighted(&[], 192, || {
            iced_test::futures::futures::executor::block_on(
                <crate::Renderer as iced_core::renderer::Headless>::new(
                    iced_core::Font::DEFAULT,
                    iced_core::Pixels(16.0),
                    Some("wgpu"),
                ),
            )
        })
        .expect("a GPU adapter is available");
        assert_hierarchical_mip_reduction(renderer);
    }

    #[cfg(any(feature = "tiny-skia", feature = "wgpu"))]
    #[allow(clippy::too_many_lines)]
    fn assert_hierarchical_mip_reduction(mut renderer: crate::Renderer) {
        use crate::node::{Part, SNAPSHOT_GUTTER, SourceHeld};
        use crate::record::{InternalRenderer as _, TextureRenderer as _};
        use iced_animate::transform::Homography;
        use iced_core::{Color, Renderer as _};

        // Test both the exact Issue #8 aspect (3000x1504 at level 11) and odd/prime
        // dimensions (4099x2051 at levels 11 and 12) across 512-texel tiled parts.
        for &(full_w, full_h, level) in &[
            (3000_u32, 1504_u32, 11_u32),
            (4099, 2051, 11),
            (4099, 2051, 12),
        ] {
            let gutter = SNAPSHOT_GUTTER;
            let g_signed = gutter.cast_signed();
            let extent = Rectangle::new(Point::ORIGIN, Size::new(full_w as f32, full_h as f32));

            let draw_pattern = |r: &mut crate::Renderer| {
                r.fill_quad(
                    iced_core::renderer::Quad {
                        bounds: Rectangle::new(
                            Point::ORIGIN,
                            Size::new(full_w as f32, full_h as f32),
                        ),
                        ..iced_core::renderer::Quad::default()
                    },
                    Color::from_rgb8(30, 50, 120),
                );
                r.fill_quad(
                    iced_core::renderer::Quad {
                        bounds: Rectangle::new(Point::ORIGIN, Size::new(1536.0, 1024.0)),
                        ..iced_core::renderer::Quad::default()
                    },
                    Color::from_rgb8(210, 45, 45),
                );
                r.fill_quad(
                    iced_core::renderer::Quad {
                        bounds: Rectangle::new(
                            Point::new(2048.0, 512.0),
                            Size::new((full_w - 2048) as f32, (full_h - 512) as f32),
                        ),
                        ..iced_core::renderer::Quad::default()
                    },
                    Color::from_rgb8(40, 190, 80),
                );
                r.fill_quad(
                    iced_core::renderer::Quad {
                        bounds: Rectangle::new(
                            Point::new(full_w as f32 - 7.0, 0.0),
                            Size::new(7.0, full_h as f32),
                        ),
                        ..iced_core::renderer::Quad::default()
                    },
                    Color::from_rgb8(240, 210, 30),
                );
            };

            // Full-image reference reduction.
            let full_cache = TextureCache::new();
            let _ = renderer.record(&full_cache, Size::new(full_w, full_h), 1.0, draw_pattern);
            let divisor = 1_u32 << level;
            let ref_size = Size::new(full_w.div_ceil(divisor), full_h.div_ceil(divisor));
            let ref_cache = TextureCache::new();
            assert!(renderer.snapshot_reduce(
                &full_cache,
                &ref_cache,
                level,
                (0, 0),
                ref_size,
                1.0
            ));
            let (actual_ref_size, ref_mip) =
                crate::renderer::texture_bytes(&renderer, ref_cache.id()).unwrap();
            assert_eq!(actual_ref_size, ref_size);

            // Build 512-texel guttered tiles covering the full source.
            let side = 512_u32;
            let cols = full_w.div_ceil(side);
            let rows = full_h.div_ceil(side);
            let mut parts = Vec::with_capacity((cols * rows) as usize);
            let mut textures = Vec::with_capacity((cols * rows) as usize);
            for row in 0..rows {
                for col in 0..cols {
                    let x = col * side;
                    let y = row * side;
                    let w = side.min(full_w - x);
                    let h = side.min(full_h - y);
                    let part = Part {
                        rect: Rectangle::new(
                            Point::new(x as f32 - gutter as f32, y as f32 - gutter as f32),
                            Size::new((w + 2 * gutter) as f32, (h + 2 * gutter) as f32),
                        ),
                        size: Size::new(w + 2 * gutter, h + 2 * gutter),
                        own: Some([x as f32, y as f32, (x + w) as f32, (y + h) as f32]),
                        grid: (x.cast_signed() - g_signed, y.cast_signed() - g_signed),
                    };
                    let cache = TextureCache::new();
                    let _ =
                        renderer.record_in_grid(&cache, part.size, 1.0, part.grid, draw_pattern);
                    parts.push(part);
                    textures.push(cache);
                }
            }

            let held = SourceHeld {
                extent,
                layout_origin: Point::ORIGIN,
                scale: 1.0,
                window_scale: 1.0,
                parts,
                to_root: Homography::IDENTITY,
                placed: false,
                source_frame: 0,
            };
            let pixels = Pixels::new(1, textures, &held);

            let _ = crate::testing::take_snapshot_mip_alloc_bytes();
            let win = pixels
                .read_mip_window(
                    &mut renderer,
                    level,
                    [0, 0, ref_size.width, ref_size.height],
                )
                .expect("hierarchical mip reduction");
            let (_alloc_bytes, peak_bytes) = crate::testing::take_snapshot_mip_alloc_bytes();
            assert!(
                peak_bytes <= MIP_SCRATCH_MAX_BYTES,
                "hierarchical level {level} for {full_w}x{full_h} must keep peak scratch <= 4 MiB, got {peak_bytes} bytes"
            );
            assert_eq!(win.origin, (0, 0));
            assert_eq!(win.size, ref_size);
            assert_eq!(win.level_size, ref_size);

            let (actual_size, actual_bytes) =
                crate::renderer::texture_bytes(&renderer, win.cache.id()).unwrap();
            assert_eq!(actual_size, ref_size);
            assert_eq!(
                actual_bytes, ref_mip,
                "hierarchical level {level} mip mismatch for {full_w}x{full_h}"
            );
        }
    }
}
