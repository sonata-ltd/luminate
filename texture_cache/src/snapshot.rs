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

use iced_core::Size;

use crate::node::SourceHeld;
use crate::{SnapshotRenderer, TextureCache};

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
    #[cfg_attr(not(any(test, feature = "internal-testing")), allow(dead_code))]
    pub(crate) owned: [u32; 4],
}

/// One readable texture window returned by [`Pixels::read_window`].
#[derive(Debug, Clone)]
pub(crate) struct Window {
    pub(crate) cache: TextureCache,
    pub(crate) size: Size<u32>,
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
    /// Lazily materialised mip levels (`level >= 1`). Built on demand via
    /// standard [`SnapshotRenderer::snapshot_reduce`] (`reduce` / `reduce_gpu`).
    mips: Mutex<BTreeMap<u32, (TextureCache, Size<u32>)>>,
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
        }
    }

    pub(crate) fn level_size(&self, level: u32) -> Size<u32> {
        self.grid.level_size(level)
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
    }

    /// Lazily ensures mip `level` (`level >= 1`) exists using standard
    /// [`SnapshotRenderer::snapshot_reduce`] (`reduce` / batched `reduce_gpu`).
    pub(crate) fn ensure_level<R: SnapshotRenderer>(
        &self,
        renderer: &mut R,
        level: u32,
    ) -> Option<Window> {
        if level == 0 {
            let full = self.level_size(0);
            return self.read_window(renderer, 0, (0, 0), full);
        }
        if let Some((cache, size)) = self
            .mips
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&level)
            .cloned()
        {
            return Some(Window { cache, size });
        }
        let target_size = self.level_size(level);
        if !renderer.fits(target_size) {
            return None;
        }
        let scale = self.grid.scale();
        // Fast path: single whole level-0 texture can reduce directly in one
        // batched multi-level command encoder without stitching.
        let source = if self.level0_windows.len() == 1
            && self.level0_windows[0].origin == (0, 0)
            && self.level0_windows[0].size == self.level_size(0)
        {
            self.level0_windows[0].cache.clone()
        } else {
            let full = self.level_size(0);
            if !renderer.fits(full) {
                return None;
            }
            let stitched = TextureCache::new();
            for part in &self.level0_windows {
                if !renderer.snapshot_reduce(&part.cache, &stitched, 0, part.origin, full, scale) {
                    return None;
                }
            }
            stitched
        };
        let target = TextureCache::new();
        if !renderer.snapshot_reduce(&source, &target, level, (0, 0), target_size, scale) {
            return None;
        }
        self.mips
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(level, (target.clone(), target_size));
        Some(Window {
            cache: target,
            size: target_size,
        })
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
            let built = self.ensure_level(renderer, level)?;
            if origin == (0, 0) && size == built.size {
                return Some(built);
            }
            let cropped = TextureCache::new();
            if !renderer.snapshot_reduce(
                &built.cache,
                &cropped,
                0,
                (-origin.0.cast_signed(), -origin.1.cast_signed()),
                size,
                self.grid.scale(),
            ) {
                return None;
            }
            return Some(Window {
                cache: cropped,
                size,
            });
        }
        // Level 0: return directly if a single window matches exactly, else
        // stitch intersecting level-zero windows via levels=0 copy.
        if origin == (0, 0)
            && size == full
            && self.level0_windows.len() == 1
            && self.level0_windows[0].origin == (0, 0)
            && self.level0_windows[0].size == full
        {
            return Some(Window {
                cache: self.level0_windows[0].cache.clone(),
                size: full,
            });
        }
        let target = TextureCache::new();
        let scale = self.grid.scale();
        for part in &self.level0_windows {
            let offset = (
                part.origin.0 - origin.0.cast_signed(),
                part.origin.1 - origin.1.cast_signed(),
            );
            if !renderer.snapshot_reduce(&part.cache, &target, 0, offset, size, scale) {
                return None;
            }
        }
        Some(Window {
            cache: target,
            size,
        })
    }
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
}
