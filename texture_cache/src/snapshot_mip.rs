//! D44 R2-F snapshot mip bytes.
//!
//! These levels approximate an encoded-storage-space box integral and are
//! intentionally distinct from [`crate::reduce`], which builds ordinary
//! layer LOD in linear light. A snapshot level averages exactly the bytes
//! its backend stores. Conversion to a filter working encoding happens only
//! when a filter consumes the snapshot, never while the pyramid is built.

use iced_core::Size;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{SnapshotRenderer, TextureCache, node::SourceHeld};

/// Version-owned sampling state carried by every storage window of one
/// logical snapshot draw. Equality is owner identity: two independently
/// published versions with equal bytes must not share mutable lazy state.
#[derive(Debug, Clone)]
pub struct Sampling {
    pub(crate) pixels: std::sync::Arc<Pixels>,
    pub(crate) source_clip: Option<[f32; 4]>,
    /// R4's direct reader/output lattice, rather than an initial R2 source.
    pub(crate) filtered: bool,
}

/// Identity for an immutable filtered F lattice. Snapshot versions supply
/// their publication version; graph F values are already immutable and get
/// one identity when their multipart logical store is created.
static NEXT_FILTERED_VERSION: AtomicU64 = AtomicU64::new(1 << 63);

impl PartialEq for Sampling {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.pixels, &other.pixels)
            && self.source_clip == other.source_clip
            && self.filtered == other.filtered
    }
}

impl Sampling {
    /// Merge frozen physical windows into one producer-defined native grid.
    /// Offsets are storage offsets only; all consumers share this owner.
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

    /// One immutable native-storage logical lattice assembled from bounded
    /// physical windows. `origin` is local to `logical`, never a placement
    /// coordinate. Overlapping gutters must contain the same bytes; mip
    /// construction reads the canonical grid across their seams.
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
            pixels: std::sync::Arc::new(Pixels::filtered(content_version, logical, windows)),
            source_clip: None,
            filtered: true,
        })
    }
}

/// Exact logical grid whose level-zero bytes define one immutable content
/// version. Float values are retained as bits: a changed extent origin or
/// scale changes mip-block alignment and forbids clean-tile reuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Grid {
    extent: [u32; 4],
    layout_origin: [u32; 2],
    scale: u32,
    size: (u32, u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PartGrid {
    rect: [u32; 4],
    size: (u32, u32),
    own: Option<[u32; 4]>,
    grid: (i32, i32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReuseKey {
    grid: Grid,
    parts: Vec<PartGrid>,
}

impl Grid {
    fn new(held: &SourceHeld) -> Self {
        let rectangle = |rect: iced_core::Rectangle| {
            [
                rect.x.to_bits(),
                rect.y.to_bits(),
                rect.width.to_bits(),
                rect.height.to_bits(),
            ]
        };
        Self {
            extent: rectangle(held.extent),
            layout_origin: [
                held.layout_origin.x.to_bits(),
                held.layout_origin.y.to_bits(),
            ],
            scale: held.scale.to_bits(),
            size: (
                (held.extent.width * held.scale).ceil().max(1.0) as u32,
                (held.extent.height * held.scale).ceil().max(1.0) as u32,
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
}

impl ReuseKey {
    fn new(held: &SourceHeld) -> Self {
        let rectangle = |rect: iced_core::Rectangle| {
            [
                rect.x.to_bits(),
                rect.y.to_bits(),
                rect.width.to_bits(),
                rect.height.to_bits(),
            ]
        };
        Self {
            grid: Grid::new(held),
            parts: held
                .parts
                .iter()
                .map(|part| PartGrid {
                    rect: rectangle(part.rect),
                    size: (part.size.width, part.size.height),
                    own: part.own.map(|own| own.map(f32::to_bits)),
                    grid: part.grid,
                })
                .collect(),
        }
    }
}

/// Lazily populated native-storage mip tiles for one [`Pixels`] version.
/// The grid is present before levels are built so a successor can reject
/// reuse on an alignment change without consulting damage.
#[derive(Debug)]
pub(crate) struct Chain {
    grid: Grid,
    /// Chosen from this renderer's actual capacity before the first build.
    /// Zero means no tile has been demanded yet.
    tile_side: u32,
    /// Demand-built immutable tiles, keyed by `(level, tile_x, tile_y)`.
    /// Absence means unbuilt, not transparent.
    tiles: std::collections::BTreeMap<(u32, u32, u32), Tile>,
}

#[derive(Debug, Clone)]
pub(crate) struct Tile {
    pub(crate) origin: (u32, u32),
    pub(crate) size: Size<u32>,
    pub(crate) cache: TextureCache,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TileRegion {
    pub(crate) origin: (u32, u32),
    pub(crate) size: Size<u32>,
}

/// One exact-copy read window assembled from logical mip tiles. `origin`
/// remains signed: transparent logical exterior is represented in the
/// texture instead of being silently clamped away.
#[derive(Debug, Clone)]
pub(crate) struct ReadWindow {
    pub(crate) cache: TextureCache,
    pub(crate) origin: (i64, i64),
    pub(crate) size: Size<u32>,
    #[cfg(feature = "wgpu")]
    pub(crate) level: u32,
}

/// CPU-visible native snapshot windows prepared for one bounded composite.
/// The bytes are transport RGBA, but retain tiny-skia's encoded-premultiplied
/// storage arithmetic; [`Self::sample_read`] restores its native BGRA order.
#[cfg(any(feature = "tiny-skia", test))]
#[derive(Debug)]
pub(crate) struct Prepared {
    #[cfg(feature = "tiny-skia")]
    version: u64,
    source_clip: Option<[f32; 4]>,
    logical: Size<u32>,
    windows: Vec<CpuWindow>,
    plans: std::collections::BTreeMap<(i64, i64), crate::snapshot_stencil::Plan>,
}

/// Native snapshot windows prepared for one GPU destination raster. The
/// caches remain in encoded storage space; a backend resolves each cache to
/// its explicit native read capability only when the area pass is encoded.
/// Window order is canonical `(level, y, x)`, independent of the snapshot's
/// physical level-zero partition.
#[cfg(feature = "wgpu")]
#[derive(Debug)]
pub(crate) struct GpuPrepared {
    pub(crate) size: Size<u32>,
    pub(crate) windows: Vec<ReadWindow>,
    pub(crate) plans: Vec<crate::snapshot_stencil::Plan>,
}

/// Diagnostic identity and geometry of one immutable level-zero window.
pub(crate) type Level0WindowInfo = (TextureCache, (i32, i32), Size<u32>, [u32; 4]);

/// A valid prepared read either delegates to D43 or supplies the complete
/// AREA result. Invalid arithmetic remains the outer `None` from `sample_read`.
#[cfg(any(feature = "tiny-skia", test))]
#[derive(Debug, Clone, Copy)]
pub(crate) enum ReadSample {
    Point,
    Area([f32; 4]),
}

#[cfg(feature = "wgpu")]
fn mapped_plan(
    mapped: &crate::snapshot_footprint_gpu::Footprints,
    (x, y): (u32, u32),
    size: Size<u32>,
    logical: Size<u32>,
    source_clip: Option<[f32; 4]>,
    work: &mut crate::snapshot_stencil::Work,
) -> Option<crate::snapshot_stencil::Plan> {
    use crate::snapshot_stencil::Class;

    let footprint = mapped.at(x, y)?;
    let (domain, visible, points) = match mapped.boundary_at(x, y) {
        Some((boundary, points)) => (boundary.domain, boundary.visible_fraction, points),
        None => (
            mapped.polygons[(y * size.width + x) as usize].domain,
            footprint.visible_fraction,
            footprint.points.as_slice(),
        ),
    };
    let class = match domain {
        1 => Class::NoFront,
        2 => Class::Unbounded,
        0 => {
            let base = &mapped.polygons[(y * size.width + x) as usize];
            crate::snapshot_stencil::mapped_class(
                &base.points[..base.count as usize],
                &base.lattice[..base.count as usize],
                base.visible_fraction,
                base.sum,
                base.det2,
            )?
        }
        _ => return None,
    };
    crate::snapshot_stencil::boundary_plan(
        points,
        class,
        visible,
        [logical.width, logical.height],
        source_clip,
        work,
    )
}

#[cfg(any(feature = "tiny-skia", test))]
impl Prepared {
    pub(crate) fn sample_read(
        &self,
        read: crate::read::ReadMap,
        pixel: (i64, i64),
    ) -> Option<ReadSample> {
        use crate::snapshot_stencil::Class;

        let temporary;
        let plan = if let Some(plan) = self.plans.get(&pixel) {
            plan
        } else {
            temporary = crate::snapshot_stencil::mip_plan(
                &read.area_input(pixel, self.logical)?,
                self.source_clip,
                &mut crate::snapshot_stencil::Work::default(),
            )?;
            &temporary
        };
        let Class::Area(_) = plan.class else {
            return Some(match plan.class {
                Class::Point => ReadSample::Point,
                Class::NoFront | Class::Unbounded => ReadSample::Area([0.; 4]),
                Class::Area(_) => unreachable!(),
            });
        };
        crate::snapshot_stencil::sample_plan(plan, |level, x, y| {
            let window = self.windows.iter().find(|window| {
                window.level == level
                    && x >= window.origin.0
                    && y >= window.origin.1
                    && x < window.origin.0 + i64::from(window.size.width)
                    && y < window.origin.1 + i64::from(window.size.height)
            })?;
            let at = ((y - window.origin.1) as usize * window.size.width as usize
                + (x - window.origin.0) as usize)
                * 4;
            Some([
                window.bytes[at + 2],
                window.bytes[at + 1],
                window.bytes[at],
                window.bytes[at + 3],
            ])
        })
        .map(ReadSample::Area)
    }
    #[cfg(feature = "tiny-skia")]
    pub(crate) fn diagnostic_windows(&self) -> String {
        format!(
            "version={} logical={:?} clip={:?} windows={} first={:?}",
            self.version,
            self.logical,
            self.source_clip,
            self.windows.len(),
            self.windows
                .iter()
                .take(8)
                .map(|window| (window.level, window.origin, window.size))
                .collect::<Vec<_>>()
        )
    }
    #[cfg(feature = "tiny-skia")]
    pub(crate) fn key(&self) -> (u64, Option<[u32; 4]>) {
        (
            self.version,
            self.source_clip.map(|clip| clip.map(f32::to_bits)),
        )
    }

    /// `Some(None)` keeps the existing level-zero reconstruction;
    /// `Some(Some(_))` is an R2-F native-storage area sample. `None` is an
    /// invalid footprint or a missing demanded byte and must not silently
    /// fall back to the old point sampler.
    #[cfg(test)]
    #[expect(
        clippy::option_option,
        reason = "the reference distinguishes invalid/missing data, owned level-zero fallback, and an owned area sample"
    )]
    pub(crate) fn sample(
        &self,
        footprint: &crate::read::AreaFootprint,
    ) -> Option<Option<[f32; 4]>> {
        match footprint.domain {
            crate::read::AreaDomain::NoFront | crate::read::AreaDomain::Unbounded => {
                return Some(Some([0.0; 4]));
            }
            crate::read::AreaDomain::Finite => {}
        }
        let levels = choose_metrics(footprint.sum, footprint.det2);
        let FootprintLevels::Minified(choice) = levels else {
            return match levels {
                FootprintLevels::LevelZero => Some(None),
                FootprintLevels::Invalid => None,
                FootprintLevels::Minified(_) => unreachable!(),
            };
        };
        sample_polygon(
            &footprint.points,
            choice,
            self.logical,
            self.source_clip,
            |level, x, y| {
                let window = self.windows.iter().find(|window| {
                    window.level == level
                        && x >= window.origin.0
                        && y >= window.origin.1
                        && x < window.origin.0 + i64::from(window.size.width)
                        && y < window.origin.1 + i64::from(window.size.height)
                })?;
                let local_x = usize::try_from(x - window.origin.0).ok()?;
                let local_y = usize::try_from(y - window.origin.1).ok()?;
                let at = (local_y * window.size.width as usize + local_x) * 4;
                // Transport is RGBA; tiny-skia's native storage is BGRA.
                Some([
                    window.bytes[at + 2],
                    window.bytes[at + 1],
                    window.bytes[at],
                    window.bytes[at + 3],
                ])
            },
        )
        .map(|value| value.map(|channel| channel * footprint.visible_fraction))
        .map(Some)
    }

    #[cfg(test)]
    pub(crate) fn test_window(logical: Size<u32>, level: u32, bytes: Vec<u8>) -> Self {
        let size = Size::new(
            logical.width.div_ceil(2_u32.saturating_pow(level)),
            logical.height.div_ceil(2_u32.saturating_pow(level)),
        );
        assert_eq!(bytes.len(), size.width as usize * size.height as usize * 4);
        Self {
            #[cfg(feature = "tiny-skia")]
            version: 1,
            source_clip: None,
            logical,
            windows: vec![CpuWindow {
                level,
                origin: (0, 0),
                size,
                bytes: bytes.into(),
            }],
            plans: std::collections::BTreeMap::default(),
        }
    }
}

#[cfg(any(feature = "tiny-skia", test))]
#[derive(Debug)]
struct CpuWindow {
    level: u32,
    origin: (i64, i64),
    size: Size<u32>,
    bytes: std::sync::Arc<[u8]>,
}

#[cfg(feature = "wgpu")]
pub(crate) fn uniformly_minified(
    read: crate::read::ReadMap,
    origin: (i32, i32),
    size: Size<u32>,
) -> Option<bool> {
    let first = read.area_input((i64::from(origin.0), i64::from(origin.1)), Size::new(1, 1))?;
    if first.h[6] == 0. && first.h[7] == 0. {
        return crate::snapshot_stencil::classify(&first).map(|(class, _)| {
            matches!(
                class,
                crate::snapshot_stencil::Class::Area(_) | crate::snapshot_stencil::Class::Unbounded
            )
        });
    }
    let mut kind = None;
    for row in 0..size.height {
        for column in 0..size.width {
            let pixel = (
                i64::from(origin.0).checked_add(i64::from(column))?,
                i64::from(origin.1).checked_add(i64::from(row))?,
            );
            let (class, _) =
                crate::snapshot_stencil::classify(&read.area_input(pixel, Size::new(1, 1))?)?;
            let minified = match class {
                crate::snapshot_stencil::Class::NoFront => continue,
                crate::snapshot_stencil::Class::Unbounded
                | crate::snapshot_stencil::Class::Area(_) => true,
                crate::snapshot_stencil::Class::Point => false,
            };
            if kind.is_some_and(|kind| kind != minified) {
                return None;
            }
            kind = Some(minified);
        }
    }
    Some(kind.unwrap_or(false))
}

impl Grid {
    pub(crate) fn level_size(&self, level: u32) -> Size<u32> {
        let divisor = 1_u32.checked_shl(level).unwrap_or(u32::MAX);
        Size::new(
            self.size.0.div_ceil(divisor).max(1),
            self.size.1.div_ceil(divisor).max(1),
        )
    }

    #[cfg(all(test, feature = "tiny-skia"))]
    pub(crate) fn tile_region(&self, level: u32, tile_x: u32, tile_y: u32) -> Option<TileRegion> {
        self.tile_region_with(level, tile_x, tile_y, 512)
    }

    fn tile_region_with(
        &self,
        level: u32,
        tile_x: u32,
        tile_y: u32,
        side: u32,
    ) -> Option<TileRegion> {
        if side == 0 {
            return None;
        }
        let size = self.level_size(level);
        let x = tile_x.checked_mul(side)?;
        let y = tile_y.checked_mul(side)?;
        (x < size.width && y < size.height).then(|| TileRegion {
            origin: (x, y),
            size: Size::new((size.width - x).min(side), (size.height - y).min(side)),
        })
    }

    /// Only the tiles meeting one requested half-open level window. The
    /// source may span the full logical limit without enumerating its level.
    #[cfg(test)]
    pub(crate) fn tile_regions_for(&self, level: u32, window: [u32; 4]) -> Vec<TileRegion> {
        self.tile_regions_for_with(level, window, 512)
    }

    fn tile_regions_for_with(&self, level: u32, window: [u32; 4], side: u32) -> Vec<TileRegion> {
        if side == 0 {
            return Vec::new();
        }
        let size = self.level_size(level);
        let x0 = window[0].min(size.width);
        let y0 = window[1].min(size.height);
        let x1 = window[2].min(size.width);
        let y1 = window[3].min(size.height);
        if x0 >= x1 || y0 >= y1 {
            return Vec::new();
        }
        let mut regions = Vec::new();
        for tile_y in y0 / side..=(y1 - 1) / side {
            for tile_x in x0 / side..=(x1 - 1) / side {
                regions.push(
                    self.tile_region_with(level, tile_x, tile_y, side)
                        .expect("a clipped requested tile lies in the level"),
                );
            }
        }
        regions
    }
}

impl Chain {
    pub(crate) fn tile(&self, level: u32, origin: (u32, u32)) -> Option<&Tile> {
        if self.tile_side == 0
            || !origin.0.is_multiple_of(self.tile_side)
            || !origin.1.is_multiple_of(self.tile_side)
        {
            return None;
        }
        self.tiles
            .get(&(level, origin.0 / self.tile_side, origin.1 / self.tile_side))
    }

    pub(crate) fn insert_tile(&mut self, level: u32, tile: Tile) {
        assert!(level > 0, "level zero is owned by Pixels::level0");
        assert!(self.tile_side > 0, "mip tile capacity is selected first");
        let key = (
            level,
            tile.origin.0 / self.tile_side,
            tile.origin.1 / self.tile_side,
        );
        assert_eq!(
            self.grid
                .tile_region_with(level, key.1, key.2, self.tile_side),
            Some(TileRegion {
                origin: tile.origin,
                size: tile.size,
            })
        );
        let old = self.tiles.insert(key, tile);
        assert!(old.is_none(), "an immutable mip tile is inserted once");
    }
}

/// Level zero and every lazily built level of one exact content version.
/// Placement is deliberately absent: Vp-only changes retain this Arc.
#[derive(Debug)]
pub(crate) struct Pixels {
    pub(crate) content_version: u64,
    pub(crate) level0: Vec<TextureCache>,
    level0_windows: Vec<Level0Window>,
    pub(crate) grid: Grid,
    pub(crate) reuse_key: ReuseKey,
    pub(crate) mips: std::sync::Mutex<Chain>,
    #[cfg(all(feature = "wgpu", test))]
    mapped: std::sync::Mutex<
        std::collections::VecDeque<std::sync::Arc<crate::snapshot_footprint_gpu::Footprints>>,
    >,
    #[cfg(feature = "wgpu")]
    rasters:
        std::sync::Mutex<std::collections::VecDeque<(RasterKey, crate::stored_view::StoredView)>>,
}

#[cfg(feature = "wgpu")]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RasterKey {
    pub(crate) store: u64,
    pub(crate) geometry: crate::snapshot_footprint_gpu::Key,
    pub(crate) source_clip: Option<[f32; 4]>,
    pub(crate) quality: crate::FilterQuality,
    pub(crate) family: u64,
}

/// One native level-zero storage window in the canonical snapshot grid.
/// Windows may overlap in gutters; those overlap bytes are identical.
#[derive(Debug, Clone)]
struct Level0Window {
    cache: TextureCache,
    origin: (i32, i32),
    size: Size<u32>,
    owned: [u32; 4],
}

/// Exact integer union coverage, allowing identical overlapping gutters.
fn covers_window(wanted: [i64; 4], windows: impl Iterator<Item = [i64; 4]>) -> bool {
    if wanted[0] >= wanted[2] || wanted[1] >= wanted[3] {
        return true;
    }
    let mut missing = vec![wanted];
    for window in windows {
        let mut next = Vec::new();
        for rect in missing {
            let overlap = [
                rect[0].max(window[0]),
                rect[1].max(window[1]),
                rect[2].min(window[2]),
                rect[3].min(window[3]),
            ];
            if overlap[0] >= overlap[2] || overlap[1] >= overlap[3] {
                next.push(rect);
                continue;
            }
            for piece in [
                [rect[0], rect[1], rect[2], overlap[1]],
                [rect[0], overlap[3], rect[2], rect[3]],
                [rect[0], overlap[1], overlap[0], overlap[3]],
                [overlap[2], overlap[1], rect[2], overlap[3]],
            ] {
                if piece[0] < piece[2] && piece[1] < piece[3] {
                    next.push(piece);
                }
            }
        }
        missing = next;
        if missing.is_empty() {
            return true;
        }
    }
    missing.is_empty()
}

impl Pixels {
    #[cfg(feature = "wgpu")]
    pub(crate) fn retained_raster(
        &self,
        key: &RasterKey,
    ) -> Option<crate::stored_view::StoredView> {
        let mut cache = self.rasters.lock().unwrap();
        let index = cache.iter().position(|(previous, _)| previous == key)?;
        let entry = cache.remove(index)?;
        let result = entry.1.clone();
        cache.push_back(entry);
        crate::diagnostics::add(|l| &l.snapshot_area_reused, 1);
        Some(result)
    }
    #[cfg(feature = "wgpu")]
    pub(crate) fn retain_raster(&self, key: RasterKey, result: crate::stored_view::StoredView) {
        let mut cache = self.rasters.lock().unwrap();
        cache.retain(|(previous, _)| previous != &key);
        if cache.len() == 4 {
            cache.pop_front();
        }
        cache.push_back((key, result));
    }
    #[cfg(all(feature = "wgpu", test))]
    pub(crate) fn mapped_footprints(
        &self,
        key: crate::snapshot_footprint_gpu::Key,
        build: impl FnOnce(
            crate::snapshot_footprint_gpu::Key,
        ) -> crate::snapshot_footprint_gpu::Footprints,
    ) -> std::sync::Arc<crate::snapshot_footprint_gpu::Footprints> {
        let mut mapped = self.mapped.lock().unwrap();
        if let Some(index) = mapped.iter().position(|previous| previous.key == key) {
            let previous = mapped.remove(index).expect("located retained footprint");
            mapped.push_back(std::sync::Arc::clone(&previous));
            return previous;
        }
        let result = std::sync::Arc::new(build(key));
        // Bound retained read lattices per immutable owner. Eviction changes
        // work only: logical demand and precision are never capped.
        if mapped.len() == 4 {
            mapped.pop_front();
        }
        mapped.push_back(std::sync::Arc::clone(&result));
        result
    }

    pub(crate) fn level_size(&self, level: u32) -> Size<u32> {
        self.grid.level_size(level)
    }

    /// The immutable level-zero windows and their signed grid origins. This
    /// is used by diagnostics that must inspect a logical level whose native
    /// extent is larger than the renderer's maximum texture size.
    pub(crate) fn level0_windows_for_testing(&self) -> Vec<Level0WindowInfo> {
        self.level0_windows
            .iter()
            .map(|window| {
                (
                    window.cache.clone(),
                    window.origin,
                    window.size,
                    window.owned,
                )
            })
            .collect()
    }

    pub(crate) fn built_mip_tiles(&self) -> usize {
        self.mips.lock().unwrap().tiles.len()
    }

    pub(crate) fn new(content_version: u64, level0: Vec<TextureCache>, held: &SourceHeld) -> Self {
        assert_eq!(
            level0.len(),
            held.parts.len(),
            "each immutable level-zero cache has one storage window"
        );
        let reuse_key = ReuseKey::new(held);
        let grid = Grid::new(held);
        let level0_windows = level0
            .iter()
            .cloned()
            .zip(&held.parts)
            .map(|(cache, part)| Level0Window {
                cache,
                origin: part.grid,
                size: part.size,
                owned: part
                    .own
                    .map_or([0, 0, part.size.width, part.size.height], |_| {
                        let gutter = i32::try_from(crate::node::SNAPSHOT_GUTTER)
                            .expect("the fixed two-texel snapshot gutter fits i32");
                        let x0 = (part.grid.0 + gutter).max(0) as u32;
                        let y0 = (part.grid.1 + gutter).max(0) as u32;
                        [
                            x0,
                            y0,
                            x0 + part
                                .size
                                .width
                                .saturating_sub(2 * crate::node::SNAPSHOT_GUTTER),
                            y0 + part
                                .size
                                .height
                                .saturating_sub(2 * crate::node::SNAPSHOT_GUTTER),
                        ]
                    }),
            })
            .collect();
        Self {
            content_version,
            level0,
            level0_windows,
            #[cfg(all(feature = "wgpu", test))]
            mapped: std::sync::Mutex::new(std::collections::VecDeque::new()),
            #[cfg(feature = "wgpu")]
            rasters: std::sync::Mutex::new(std::collections::VecDeque::new()),
            mips: std::sync::Mutex::new(Chain {
                grid: grid.clone(),
                tile_side: 0,
                tiles: std::collections::BTreeMap::new(),
            }),
            grid,
            reuse_key,
        }
    }

    fn filtered(
        content_version: u64,
        logical: Size<u32>,
        windows: Vec<(TextureCache, (i32, i32), Size<u32>)>,
    ) -> Self {
        let grid = Grid::filtered(logical);
        let level0 = windows.iter().map(|(cache, _, _)| cache.clone()).collect();
        let level0_windows = windows
            .iter()
            .map(|(cache, origin, size)| Level0Window {
                cache: cache.clone(),
                origin: *origin,
                size: *size,
                owned: [
                    origin.0.max(0) as u32,
                    origin.1.max(0) as u32,
                    (i64::from(origin.0) + i64::from(size.width))
                        .min(i64::from(grid.level_size(0).width))
                        .max(0) as u32,
                    (i64::from(origin.1) + i64::from(size.height))
                        .min(i64::from(grid.level_size(0).height))
                        .max(0) as u32,
                ],
            })
            .collect();
        let parts = windows
            .into_iter()
            .map(|(_, origin, size)| PartGrid {
                rect: [origin.0 as u32, origin.1 as u32, size.width, size.height],
                size: (size.width, size.height),
                own: None,
                grid: origin,
            })
            .collect();
        Self {
            content_version,
            level0,
            level0_windows,
            reuse_key: ReuseKey {
                grid: grid.clone(),
                parts,
            },
            #[cfg(all(feature = "wgpu", test))]
            mapped: std::sync::Mutex::new(std::collections::VecDeque::new()),
            #[cfg(feature = "wgpu")]
            rasters: std::sync::Mutex::new(std::collections::VecDeque::new()),
            mips: std::sync::Mutex::new(Chain {
                grid: grid.clone(),
                tile_side: 0,
                tiles: std::collections::BTreeMap::new(),
            }),
            grid,
        }
    }

    /// A new immutable content version, retaining only mip tiles whose
    /// entire level-zero support still comes from the exact same COW
    /// storage handles. A layout/grid change rejects all reuse through the
    /// exact [`ReuseKey`], even when damage rectangles happen to be empty.
    pub(crate) fn successor(
        content_version: u64,
        level0: Vec<TextureCache>,
        held: &SourceHeld,
        prior: Option<&std::sync::Arc<Self>>,
    ) -> Self {
        let next = Self::new(content_version, level0, held);
        let Some(prior) = prior.filter(|prior| prior.reuse_key == next.reuse_key) else {
            return next;
        };
        let prior_chain = prior.mips.lock().unwrap();
        if prior_chain.tile_side == 0 {
            return next;
        }
        let mut next_chain = next.mips.lock().unwrap();
        next_chain.tile_side = prior_chain.tile_side;
        for (&key @ (level, _, _), tile) in &prior_chain.tiles {
            let step = 1_u64.checked_shl(level).unwrap_or(u64::MAX);
            // One exact integer domain holds both negative window origins
            // and the entire nonnegative, saturating support range.
            let support = [
                u64::from(tile.origin.0).saturating_mul(step),
                u64::from(tile.origin.1).saturating_mul(step),
                u64::from(tile.origin.0 + tile.size.width).saturating_mul(step),
                u64::from(tile.origin.1 + tile.size.height).saturating_mul(step),
            ]
            .map(i128::from);
            let clean =
                prior
                    .level0_windows
                    .iter()
                    .zip(&next.level0_windows)
                    .all(|(before, after)| {
                        let part = [
                            i128::from(after.origin.0),
                            i128::from(after.origin.1),
                            i128::from(after.origin.0) + i128::from(after.size.width),
                            i128::from(after.origin.1) + i128::from(after.size.height),
                        ];
                        let intersects = part[0] < support[2]
                            && part[1] < support[3]
                            && part[2] > support[0]
                            && part[3] > support[1];
                        !intersects || before.cache.id() == after.cache.id()
                    });
            if clean {
                let old = next_chain.tiles.insert(key, tile.clone());
                debug_assert!(old.is_none());
            }
        }
        drop(next_chain);
        next
    }

    fn level_scale(&self, level: u32) -> f32 {
        let divisor = (2.0_f64).powi(i32::try_from(level).unwrap_or(i32::MAX));
        (f64::from(f32::from_bits(self.grid.scale)) / divisor) as f32
    }

    /// Builds only the mip windows touched by this destination raster. A
    /// tiny reader over a maximum-size source consequently constructs a
    /// bounded number of tiles rather than enumerating the source pyramid.
    #[cfg(feature = "tiny-skia")]
    pub(crate) fn prepare_cpu<R: SnapshotRenderer>(
        self: &std::sync::Arc<Self>,
        renderer: &mut R,
        sampling: &Sampling,
        resample: &crate::resample::Resample,
        origin: (i32, i32),
        size: Size<u32>,
    ) -> Option<Prepared> {
        debug_assert!(std::sync::Arc::ptr_eq(self, &sampling.pixels));
        let [_, _, layer_w, layer_h] =
            resample
                .window
                .unwrap_or([0.0, 0.0, self.grid.size.0 as f32, self.grid.size.1 as f32]);
        let read =
            crate::read::ReadMap::new(resample.to_device, resample.edges, (layer_w, layer_h))?;
        self.prepare_cpu_read(renderer, sampling, read, origin, size)
    }

    /// The run-boundary CPU preparation form. `read` is the one
    /// canonical source-family map shared by every retained storage piece;
    /// coverage/order remain properties of those pieces, never of the mip
    /// windows returned here.
    #[cfg(feature = "tiny-skia")]
    pub(crate) fn prepare_cpu_read<R: SnapshotRenderer>(
        self: &std::sync::Arc<Self>,
        renderer: &mut R,
        sampling: &Sampling,
        read: crate::read::ReadMap,
        origin: (i32, i32),
        size: Size<u32>,
    ) -> Option<Prepared> {
        debug_assert!(std::sync::Arc::ptr_eq(self, &sampling.pixels));
        let logical = Size::new(self.grid.size.0, self.grid.size.1);
        let mut plans = std::collections::BTreeMap::new();
        let mut demands = std::collections::BTreeMap::<u32, [i64; 4]>::new();
        let mut work = crate::snapshot_stencil::Work::default();
        let mut template = None::<crate::snapshot_stencil::MipTemplate>;
        for row in 0..size.height {
            for column in 0..size.width {
                let pixel = (
                    i64::from(origin.0) + i64::from(column),
                    i64::from(origin.1) + i64::from(row),
                );
                let input = read.area_input(pixel, logical)?;
                let plan = template
                    .as_ref()
                    .and_then(|template| template.at(&input, sampling.source_clip, &mut work))
                    .or_else(|| {
                        crate::snapshot_stencil::mip_plan(&input, sampling.source_clip, &mut work)
                    })?;
                if template.is_none() {
                    template = crate::snapshot_stencil::MipTemplate::new(
                        &input,
                        sampling.source_clip,
                        &plan,
                    );
                }
                for term in plan.first.iter().chain(&plan.second) {
                    demands
                        .entry(term.level)
                        .and_modify(|bounds| {
                            bounds[0] = bounds[0].min(term.x);
                            bounds[1] = bounds[1].min(term.y);
                            bounds[2] = bounds[2].max(term.x + 1);
                            bounds[3] = bounds[3].max(term.y + 1);
                        })
                        .or_insert([term.x, term.y, term.x + 1, term.y + 1]);
                }
                plans.insert(pixel, plan);
            }
        }

        work.record();
        let mut windows = Vec::new();
        for (level, bounds) in demands {
            let width = u32::try_from(bounds[2].checked_sub(bounds[0])?).ok()?;
            let height = u32::try_from(bounds[3].checked_sub(bounds[1])?).ok()?;
            for window in self.read_windows(
                renderer,
                level,
                (bounds[0], bounds[1]),
                Size::new(width, height),
            )? {
                let image = renderer.export_transfer_image(&window.cache)?;
                if image.size != window.size
                    || image.encoding != crate::TransferEncoding::EncodedSrgbPremultipliedRgba8
                    || image.bytes.len()
                        != window.size.width as usize * window.size.height as usize * 4
                {
                    return None;
                }
                windows.push(CpuWindow {
                    level,
                    origin: window.origin,
                    size: window.size,
                    bytes: image.bytes,
                });
            }
        }
        Some(Prepared {
            version: self.content_version,
            source_clip: sampling.source_clip,
            logical: Size::new(self.grid.size.0, self.grid.size.1),
            windows,
            plans,
        })
    }

    /// Native-storage preparation for the GPU area integrator. Construction
    /// is identical to `prepare_cpu_read` through the sparse mip windows;
    /// no bytes cross to the host and no storage-format inference is made.
    #[cfg(feature = "wgpu")]
    pub(crate) fn prepare_gpu<R: SnapshotRenderer>(
        self: &std::sync::Arc<Self>,
        renderer: &mut R,
        sampling: &Sampling,
        read: crate::read::ReadMap,
        origin: (i32, i32),
        size: Size<u32>,
    ) -> Option<GpuPrepared> {
        (uniformly_minified(read, origin, size) == Some(true)).then_some(())?;
        self.prepare_gpu_area(renderer, sampling, read, origin, size)
    }

    /// Prepares the R2-F-only secondary raster for a point/area mixed read.
    /// The caller must retain the original source for D43 pixels.
    #[cfg(feature = "wgpu")]
    pub(crate) fn prepare_gpu_area<R: SnapshotRenderer>(
        self: &std::sync::Arc<Self>,
        renderer: &mut R,
        sampling: &Sampling,
        read: crate::read::ReadMap,
        origin: (i32, i32),
        size: Size<u32>,
    ) -> Option<GpuPrepared> {
        self.prepare_gpu_geometry(renderer, sampling, read, origin, size, None)
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn prepare_gpu_geometry<R: SnapshotRenderer>(
        self: &std::sync::Arc<Self>,
        renderer: &mut R,
        sampling: &Sampling,
        read: crate::read::ReadMap,
        origin: (i32, i32),
        size: Size<u32>,
        mapped: Option<&crate::snapshot_footprint_gpu::Footprints>,
    ) -> Option<GpuPrepared> {
        let _span = crate::timing::cpu_span("snapshot native mip demand and preparation");
        debug_assert!(std::sync::Arc::ptr_eq(self, &sampling.pixels));
        // Point pixels keep the established D43 source. This secondary
        // raster contains only R2-F pixels and is selected per fragment by
        // the final sampler, so mixed rasters are prepared coherently.
        let logical = Size::new(self.grid.size.0, self.grid.size.1);
        let mut plans = Vec::new();
        let mut demands = std::collections::BTreeMap::<u32, [i64; 4]>::new();
        let mut template = None::<crate::snapshot_stencil::MipTemplate>;
        let mut work = crate::snapshot_stencil::Work::default();
        let planning = crate::timing::cpu_span("AREA canonical GPU plan construction");
        if crate::timing::cpu_enabled() {
            eprintln!(
                "AREA planning begin origin={origin:?} size={size:?} mapped={}",
                mapped.is_some()
            );
        }
        for y in 0..size.height {
            for x in 0..size.width {
                let pixel = (
                    i64::from(origin.0) + i64::from(x),
                    i64::from(origin.1) + i64::from(y),
                );
                let plan = if let Some(mapped) = mapped {
                    mapped_plan(
                        mapped,
                        (x, y),
                        size,
                        logical,
                        sampling.source_clip,
                        &mut work,
                    )?
                } else {
                    let input = read.area_input(pixel, logical)?;
                    let plan = template
                        .as_ref()
                        .and_then(|template| template.at(&input, sampling.source_clip, &mut work))
                        .or_else(|| {
                            crate::snapshot_stencil::mip_plan(
                                &input,
                                sampling.source_clip,
                                &mut work,
                            )
                        })?;
                    if template.is_none() {
                        template = crate::snapshot_stencil::MipTemplate::new(
                            &input,
                            sampling.source_clip,
                            &plan,
                        );
                    }
                    plan
                };
                for term in plan.first.iter().chain(&plan.second) {
                    demands
                        .entry(term.level)
                        .and_modify(|bounds| {
                            bounds[0] = bounds[0].min(term.x);
                            bounds[1] = bounds[1].min(term.y);
                            bounds[2] = bounds[2].max(term.x + 1);
                            bounds[3] = bounds[3].max(term.y + 1);
                        })
                        .or_insert([term.x, term.y, term.x + 1, term.y + 1]);
                }
                plans.push(plan);
            }
        }
        drop(planning);
        if crate::timing::cpu_enabled() {
            eprintln!(
                "AREA planning complete origin={origin:?} size={size:?} work={work:?} terms={}",
                plans
                    .iter()
                    .map(|p| p.first.len() + p.second.len())
                    .sum::<usize>()
            );
        }
        work.record();
        let mut windows = Vec::new();
        for (level, bounds) in demands {
            let width = u32::try_from(bounds[2].checked_sub(bounds[0])?).ok()?;
            let height = u32::try_from(bounds[3].checked_sub(bounds[1])?).ok()?;
            windows.extend(self.read_windows(
                renderer,
                level,
                (bounds[0], bounds[1]),
                Size::new(width, height),
            )?);
        }
        Some(GpuPrepared {
            size,
            windows,
            plans,
        })
    }

    fn tile_side<R: SnapshotRenderer>(&self, renderer: &R) -> Option<u32> {
        if let side @ 1.. = self.mips.lock().unwrap().tile_side {
            return Some(side);
        }
        let mut side = 512_u32;
        while !renderer.fits(Size::new(side.checked_mul(2)?, side.checked_mul(2)?)) {
            if side == 1 {
                return None;
            }
            side = side.div_ceil(2);
        }
        let mut chain = self.mips.lock().unwrap();
        if chain.tile_side == 0 {
            chain.tile_side = side;
        }
        Some(chain.tile_side)
    }

    /// Materialises exactly one demanded mip tile. Construction first
    /// assembles the complete canonical source window across storage parts
    /// (or prior-level tiles), then performs one native 2x2 reduction. It
    /// never treats a storage-window edge as transparent.
    pub(crate) fn ensure_tile<R: SnapshotRenderer>(
        &self,
        renderer: &mut R,
        level: u32,
        region: TileRegion,
    ) -> Option<TextureCache> {
        if level == 0 {
            return None;
        }
        let side = self.tile_side(renderer)?;
        if self
            .grid
            .tile_region_with(level, region.origin.0 / side, region.origin.1 / side, side)
            != Some(region)
        {
            return None;
        }
        if let Some(cache) = self
            .mips
            .lock()
            .unwrap()
            .tile(level, region.origin)
            .map(|tile| tile.cache.clone())
        {
            return Some(cache);
        }

        let source_origin = (
            i64::from(region.origin.0.checked_mul(2)?),
            i64::from(region.origin.1.checked_mul(2)?),
        );
        let source_size = Size::new(
            region.size.width.checked_mul(2)?,
            region.size.height.checked_mul(2)?,
        );
        let source = self.assemble(renderer, level - 1, source_origin, source_size)?;
        let cache = TextureCache::new();
        if !renderer.snapshot_reduce(
            &source,
            &cache,
            1,
            (0, 0),
            region.size,
            self.level_scale(level),
        ) {
            return None;
        }

        let mut chain = self.mips.lock().unwrap();
        if let Some(existing) = chain.tile(level, region.origin) {
            return Some(existing.cache.clone());
        }
        chain.insert_tile(
            level,
            Tile {
                origin: region.origin,
                size: region.size,
                cache: cache.clone(),
            },
        );
        Some(cache)
    }

    /// Assembles a signed requested window from one logical mip level.
    /// The returned texture has exactly `size`; portions before zero or
    /// past the level extent remain transparent and count in footprint
    /// averages.
    pub(crate) fn read_window<R: SnapshotRenderer>(
        &self,
        renderer: &mut R,
        level: u32,
        origin: (i64, i64),
        size: Size<u32>,
    ) -> Option<ReadWindow> {
        if size.width == 0 || size.height == 0 || !renderer.fits(size) {
            return None;
        }
        self.assemble(renderer, level, origin, size)
            .map(|cache| ReadWindow {
                cache,
                origin,
                size,
                #[cfg(feature = "wgpu")]
                level,
            })
    }

    /// The same logical request as [`Self::read_window`], split into native
    /// textures that this renderer can actually hold. A large footprint is
    /// therefore never mistaken for a missing snapshot merely because its
    /// bounding box exceeds one device texture. The returned half-open
    /// windows partition the request without overlap.
    pub(crate) fn read_windows<R: SnapshotRenderer>(
        &self,
        renderer: &mut R,
        level: u32,
        origin: (i64, i64),
        size: Size<u32>,
    ) -> Option<Vec<ReadWindow>> {
        if size.width == 0 || size.height == 0 {
            return Some(Vec::new());
        }
        if renderer.fits(size) {
            return self
                .read_window(renderer, level, origin, size)
                .map(|window| vec![window]);
        }
        // A mip tile is deliberately chosen so its 2x2 source window fits;
        // it is consequently a conservative bounded read-window side too.
        let side = self.tile_side(renderer)?;
        let mut windows = Vec::new();
        let mut y = 0_u32;
        while y < size.height {
            let height = (size.height - y).min(side);
            let mut x = 0_u32;
            while x < size.width {
                let width = (size.width - x).min(side);
                let at = (
                    origin.0.checked_add(i64::from(x))?,
                    origin.1.checked_add(i64::from(y))?,
                );
                windows.push(self.read_window(renderer, level, at, Size::new(width, height))?);
                x = x.checked_add(width)?;
            }
            y = y.checked_add(height)?;
        }
        Some(windows)
    }

    /// Exact-copy one half-open logical window into a single native scratch
    /// texture. The requested size may include transparent logical exterior
    /// at an odd edge; only the in-grid contributors are copied.
    fn assemble<R: SnapshotRenderer>(
        &self,
        renderer: &mut R,
        level: u32,
        origin: (i64, i64),
        size: Size<u32>,
    ) -> Option<TextureCache> {
        let target = TextureCache::new();
        let x0 = origin.0;
        let y0 = origin.1;
        let x1 = x0.checked_add(i64::from(size.width))?;
        let y1 = y0.checked_add(i64::from(size.height))?;
        if level == 0 {
            let logical = self.grid.level_size(0);
            let wanted = [
                x0.max(0),
                y0.max(0),
                x1.min(i64::from(logical.width)),
                y1.min(i64::from(logical.height)),
            ];
            let windows = self.level0_windows.iter().map(|window| {
                [
                    i64::from(window.origin.0),
                    i64::from(window.origin.1),
                    i64::from(window.origin.0) + i64::from(window.size.width),
                    i64::from(window.origin.1) + i64::from(window.size.height),
                ]
            });
            if !covers_window(wanted, windows) {
                return None;
            }
        }
        let mut copied = false;
        let copy = |renderer: &mut R,
                    cache: &TextureCache,
                    at: (i64, i64),
                    source_size: Size<u32>|
         -> Option<bool> {
            let sx0 = at.0;
            let sy0 = at.1;
            let sx1 = sx0.checked_add(i64::from(source_size.width))?;
            let sy1 = sy0.checked_add(i64::from(source_size.height))?;
            if sx0 >= x1 || sy0 >= y1 || sx1 <= x0 || sy1 <= y0 {
                return Some(false);
            }
            let dx = sx0
                .checked_sub(x0)
                .and_then(|value| i32::try_from(value).ok())?;
            let dy = sy0
                .checked_sub(y0)
                .and_then(|value| i32::try_from(value).ok())?;
            let ok = renderer.snapshot_reduce(
                cache,
                &target,
                0,
                (dx, dy),
                size,
                self.level_scale(level),
            );
            ok.then_some(true)
        };

        if level == 0 {
            for window in &self.level0_windows {
                copied |= copy(
                    renderer,
                    &window.cache,
                    (i64::from(window.origin.0), i64::from(window.origin.1)),
                    window.size,
                )?;
            }
        } else {
            let logical = self.grid.level_size(level);
            let clipped = [
                x0.clamp(0, i64::from(logical.width)) as u32,
                y0.clamp(0, i64::from(logical.height)) as u32,
                x1.clamp(0, i64::from(logical.width)) as u32,
                y1.clamp(0, i64::from(logical.height)) as u32,
            ];
            let side = self.tile_side(renderer)?;
            for region in self.grid.tile_regions_for_with(level, clipped, side) {
                let cache = self.ensure_tile(renderer, level, region)?;
                copied |= copy(
                    renderer,
                    &cache,
                    (i64::from(region.origin.0), i64::from(region.origin.1)),
                    region.size,
                )?;
            }
        }
        if !copied {
            // No contributor means a valid all-transparent logical window,
            // not an absent snapshot. Initialise the new target explicitly
            // with an existing native source placed wholly outside it. Both
            // backends clear a newly sized snapshot-reduce target before the
            // clipped copy, preserving the storage encoding without a
            // synthetic format guess.
            let source = self.level0.first()?;
            let outside = i32::try_from(size.width).ok()?;
            if !renderer.snapshot_reduce(
                source,
                &target,
                0,
                (outside, 0),
                size,
                self.level_scale(level),
            ) {
                return None;
            }
        }
        Some(target)
    }
}

/// The native byte contract of a snapshot store.
#[cfg(any(feature = "tiny-skia", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum StorageEncoding {
    /// WGPU's sRGB cache: `encode(linear_rgb * alpha)`, RGBA.
    LinearPremultipliedEncodedSrgb,
    /// Tiny-skia's cache: `encode(linear_rgb) * alpha`, BGRA.
    EncodedSrgbPremultiplied,
}

/// The two mip levels R2-F blends for one exact projective footprint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LevelChoice {
    pub(crate) level: u32,
    pub(crate) blend: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum FootprintLevels {
    LevelZero,
    Minified(LevelChoice),
    /// Nonfinite or degenerate arithmetic. Callers must reject or route to
    /// an exact fallback, never silently sample level zero.
    Invalid,
}

/// D44 R2-F's K=2 level choice from the four projected pixel corners,
/// ordered top-left, top-right, bottom-right, bottom-left. This performs no
/// square root or logarithm. `LevelZero` means the footprint is not minified
/// and the existing reader quality applies; `Invalid` is deliberately
/// distinct and must not silently take that path.
#[must_use]
#[cfg(test)]
pub(crate) fn choose_levels(corners: [[f32; 2]; 4]) -> FootprintLevels {
    let half = |a: f32, b: f32, c: f32, d: f32| ((a + b) - (c + d)) * 0.5;
    let e1 = [
        half(corners[1][0], corners[2][0], corners[0][0], corners[3][0]),
        half(corners[1][1], corners[2][1], corners[0][1], corners[3][1]),
    ];
    let e2 = [
        half(corners[3][0], corners[2][0], corners[0][0], corners[1][0]),
        half(corners[3][1], corners[2][1], corners[0][1], corners[1][1]),
    ];
    let sum = ((e1[0] * e1[0] + e1[1] * e1[1]) + e2[0] * e2[0]) + e2[1] * e2[1];
    let det = e1[0] * e2[1] - e1[1] * e2[0];
    choose_metrics(sum, det * det)
}

pub(crate) fn choose_metrics(sum: f32, det2: f32) -> FootprintLevels {
    const K: u32 = 2;

    if !(sum.is_finite() && det2.is_finite() && sum > 0.0) {
        return FootprintLevels::Invalid;
    }
    // For the two eigenvalues of J^T J, lambda_max > 1 iff their sum is
    // above two, or the characteristic polynomial at one is negative.
    let minified = sum > 2.0 || 1.0 - sum + det2 < 0.0;
    if !minified {
        return FootprintLevels::LevelZero;
    }
    let rho2 = (sum / 512.0).max((2.0 * det2) / sum).max(1.0);
    if !rho2.is_finite() {
        return FootprintLevels::Invalid;
    }
    // The IEEE-754 exponent field contains exactly eight bits.
    let exponent = i32::from(((rho2.to_bits() >> 23) & 0xff) as u8) - 127;
    let power = exponent.div_euclid(2).max(0) as u32;
    if power < K {
        return FootprintLevels::Minified(LevelChoice {
            level: 0,
            blend: 0.0,
        });
    }
    let base = f32::from_bits((2 * power + 127) << 23);
    FootprintLevels::Minified(LevelChoice {
        level: power - K,
        blend: (rho2 / base - 1.0) / 3.0,
    })
}

#[cfg(test)]
fn polygon_area(polygon: &[[f32; 2]]) -> f32 {
    if polygon.len() < 3 {
        return 0.0;
    }
    // Rebase before the shoelace products. Global source indices may be
    // millions while a footprint is subpixel-sized; multiplying absolute
    // coordinates and then subtracting loses the complete area in f32.
    let origin = polygon[0];
    let mut twice = 0.0;
    for index in 0..polygon.len() {
        let a = [polygon[index][0] - origin[0], polygon[index][1] - origin[1]];
        let b = [
            polygon[(index + 1) % polygon.len()][0] - origin[0],
            polygon[(index + 1) % polygon.len()][1] - origin[1],
        ];
        twice += a[0] * b[1] - a[1] * b[0];
    }
    twice.abs() * 0.5
}

#[cfg(test)]
fn clip_half_plane(polygon: Vec<[f32; 2]>, axis: usize, edge: f32, greater: bool) -> Vec<[f32; 2]> {
    let inside = |point: [f32; 2]| {
        if greater {
            point[axis] >= edge
        } else {
            point[axis] <= edge
        }
    };
    let mut out = Vec::with_capacity(polygon.len() + 1);
    let Some(mut previous) = polygon.last().copied() else {
        return out;
    };
    let mut previous_inside = inside(previous);
    for current in polygon {
        let current_inside = inside(current);
        if current_inside != previous_inside {
            let denominator = current[axis] - previous[axis];
            if denominator != 0.0 {
                let t = (edge - previous[axis]) / denominator;
                let mut crossing = [
                    previous[0] + t * (current[0] - previous[0]),
                    previous[1] + t * (current[1] - previous[1]),
                ];
                crossing[axis] = edge;
                out.push(crossing);
            }
        }
        if current_inside {
            out.push(current);
        }
        previous = current;
        previous_inside = current_inside;
    }
    out
}

#[cfg(test)]
fn clip_rectangle(mut polygon: Vec<[f32; 2]>, rect: [f32; 4]) -> Vec<[f32; 2]> {
    polygon = clip_half_plane(polygon, 0, rect[0], true);
    polygon = clip_half_plane(polygon, 1, rect[1], true);
    polygon = clip_half_plane(polygon, 0, rect[2], false);
    clip_half_plane(polygon, 1, rect[3], false)
}

/// One canonical contribution to a footprint sum. Ordering by
/// `(level, y, x)` is independent of physical storage windows and is shared
/// with `snapshot_area.wgsl`'s streamed row passes.
#[derive(Debug, Clone, Copy)]
#[cfg(test)]
struct Contribution {
    level: u32,
    x: i64,
    y: i64,
    area: f32,
}

#[cfg(test)]
fn collect_cell(
    polygon: &[[f32; 2]],
    level: u32,
    x: i64,
    y: i64,
    logical: Size<u32>,
    source_clip: Option<[f32; 4]>,
    out: &mut Vec<Contribution>,
) -> Option<()> {
    if polygon.len() < 3 {
        return Some(());
    }
    let step = 2_u32.checked_pow(level).unwrap_or(u32::MAX);
    let cell = [
        x as f32 * step as f32,
        y as f32 * step as f32,
        (x + 1) as f32 * step as f32,
        (y + 1) as f32 * step as f32,
    ];
    // Every emitted leaf starts from the original footprint and applies
    // cell x0/y0/x1/y1, then source-clip x0/y0/x1/y1. Recursively clipping an
    // already-clipped parent changes f32 intersections compared with the GPU.
    let cell_polygon = clip_rectangle(polygon.to_vec(), cell);
    let visible = match source_clip {
        Some(clip) => clip_rectangle(cell_polygon, clip),
        None => cell_polygon,
    };
    let area = polygon_area(&visible);
    if area <= 0.0 {
        return Some(());
    }
    let wholly_clipped_in = source_clip.is_none_or(|clip| {
        cell[0] >= clip[0] && cell[1] >= clip[1] && cell[2] <= clip[2] && cell[3] <= clip[3]
    });
    if level > 0 && !wholly_clipped_in {
        for child_y in 0..2 {
            for child_x in 0..2 {
                let child = (2 * x + child_x, 2 * y + child_y);
                collect_cell(
                    polygon,
                    level - 1,
                    child.0,
                    child.1,
                    logical,
                    source_clip,
                    out,
                )?;
            }
        }
        return Some(());
    }

    let level_size = Size::new(logical.width.div_ceil(step), logical.height.div_ceil(step));
    if x < 0 || y < 0 || x >= i64::from(level_size.width) || y >= i64::from(level_size.height) {
        return Some(());
    }
    out.push(Contribution { level, x, y, area });
    Some(())
}

#[cfg(test)]
fn sample_level(
    polygon: &[[f32; 2]],
    level: u32,
    logical: Size<u32>,
    source_clip: Option<[f32; 4]>,
    fetch: &mut impl FnMut(u32, i64, i64) -> Option<[u8; 4]>,
) -> Option<[f32; 4]> {
    let polygon = polygon.to_vec();
    let total = polygon_area(&polygon);
    if !(total.is_finite() && total > 0.0) {
        return None;
    }
    let step_u32 = 2_u32.checked_pow(level).unwrap_or(u32::MAX);
    let step = step_u32 as f32;
    let minimum = |axis: usize| {
        polygon
            .iter()
            .map(|point| point[axis])
            .fold(f32::INFINITY, f32::min)
    };
    let maximum = |axis: usize| {
        polygon
            .iter()
            .map(|point| point[axis])
            .fold(f32::NEG_INFINITY, f32::max)
    };
    let level_size = Size::new(
        logical.width.div_ceil(step_u32),
        logical.height.div_ceil(step_u32),
    );
    let x0 = (minimum(0) / step).floor().max(0.0) as i64;
    let y0 = (minimum(1) / step).floor().max(0.0) as i64;
    let x1 = (maximum(0) / step).ceil().min(level_size.width as f32) as i64;
    let y1 = (maximum(1) / step).ceil().min(level_size.height as f32) as i64;
    let mut contributions = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            collect_cell(
                &polygon,
                level,
                x,
                y,
                logical,
                source_clip,
                &mut contributions,
            )?;
        }
    }
    contributions.sort_by_key(|term| (term.level, term.y, term.x));
    let mut sum = [0.0; 4];
    for term in contributions {
        let texel = fetch(term.level, term.x, term.y)?;
        for channel in 0..4 {
            sum[channel] += term.area * f32::from(texel[channel]);
        }
    }
    Some(sum.map(|value| value / total))
}

/// Exact-area R2-F value in native storage-byte units. The shared mip chain
/// stays unclipped; a coarse cell straddling `source_clip` recursively
/// descends until level zero, so outside colour can never enter the mean.
#[cfg(test)]
pub(crate) fn sample_footprint(
    corners: [[f32; 2]; 4],
    choice: LevelChoice,
    logical: Size<u32>,
    source_clip: Option<[f32; 4]>,
    fetch: impl FnMut(u32, i64, i64) -> Option<[u8; 4]>,
) -> Option<[f32; 4]> {
    sample_polygon(&corners, choice, logical, source_clip, fetch)
}

#[cfg(test)]
pub(crate) fn sample_polygon(
    polygon: &[[f32; 2]],
    choice: LevelChoice,
    logical: Size<u32>,
    source_clip: Option<[f32; 4]>,
    mut fetch: impl FnMut(u32, i64, i64) -> Option<[u8; 4]>,
) -> Option<[f32; 4]> {
    let source_clip = Some(effective_source_clip(logical, source_clip));
    let first = sample_level(polygon, choice.level, logical, source_clip, &mut fetch)?;
    if choice.blend == 0.0 {
        return Some(first);
    }
    let second = sample_level(
        polygon,
        choice.level.checked_add(1)?,
        logical,
        source_clip,
        &mut fetch,
    )?;
    Some(std::array::from_fn(|channel| {
        first[channel] + choice.blend * (second[channel] - first[channel])
    }))
}

/// Logical native exterior is transparent at every sampling level. A padded
/// edge mip byte cannot replace the missing part of its original block.
#[cfg(test)]
pub(crate) fn effective_source_clip(logical: Size<u32>, clip: Option<[f32; 4]>) -> [f32; 4] {
    let extent = [0.0, 0.0, logical.width as f32, logical.height as f32];
    clip.map_or(extent, |clip| {
        [
            clip[0].max(0.0),
            clip[1].max(0.0),
            clip[2].min(extent[2]),
            clip[3].min(extent[3]),
        ]
    })
}

/// A 2x2 encoded-storage-space average. Colour channels may be RGB or BGR;
/// alpha is last. Every channel is the half-up integer mean. WGPU colours
/// are then held to D85's largest byte valid at the averaged alpha.
#[cfg(any(feature = "tiny-skia", test))]
#[must_use]
pub(crate) fn average(texels: [[u8; 4]; 4], encoding: StorageEncoding) -> [u8; 4] {
    let mean = |channel: usize| -> u8 {
        let sum: u16 = texels.iter().map(|texel| u16::from(texel[channel])).sum();
        ((sum + 2) / 4) as u8
    };
    let alpha = mean(3);
    let mut out = [mean(0), mean(1), mean(2), alpha];
    if encoding == StorageEncoding::LinearPremultipliedEncodedSrgb {
        let cap = iced_animate::premultiplied::srgb_cap()[usize::from(alpha)];
        for colour in &mut out[..3] {
            *colour = (*colour).min(cap);
        }
    }
    out
}

/// Repeated 2x2 storage-space averages. Each odd logical edge reads
/// transparent texels; storage-window edges never do. Callers assembling a
/// partitioned level must therefore pass the whole logical source window,
/// not reduce each part independently.
#[cfg(any(feature = "tiny-skia", test))]
#[must_use]
pub(crate) fn halve(
    texels: &[u8],
    size: Size<u32>,
    levels: u32,
    encoding: StorageEncoding,
) -> (Vec<u8>, Size<u32>) {
    assert_eq!(
        texels.len(),
        size.width as usize * size.height as usize * 4,
        "snapshot mip input must exactly cover its logical byte extent"
    );
    let mut buffer = texels.to_vec();
    let mut size = size;
    for _ in 0..levels {
        let next = Size::new(
            size.width.div_ceil(2).max(1),
            size.height.div_ceil(2).max(1),
        );
        let mut out = vec![0_u8; next.width as usize * next.height as usize * 4];
        let at = |x: u32, y: u32| -> [u8; 4] {
            if x >= size.width || y >= size.height {
                return [0; 4];
            }
            let i = (y as usize * size.width as usize + x as usize) * 4;
            [buffer[i], buffer[i + 1], buffer[i + 2], buffer[i + 3]]
        };
        for y in 0..next.height {
            for x in 0..next.width {
                let texel = average(
                    [
                        at(2 * x, 2 * y),
                        at(2 * x + 1, 2 * y),
                        at(2 * x, 2 * y + 1),
                        at(2 * x + 1, 2 * y + 1),
                    ],
                    encoding,
                );
                let i = (y as usize * next.width as usize + x as usize) * 4;
                out[i..i + 4].copy_from_slice(&texel);
            }
        }
        buffer = out;
        size = next;
    }
    (buffer, size)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "tiny-skia")]
    use crate::TextureRenderer as _;
    use iced_core::{Point, Rectangle};

    fn held(extent: Rectangle, layout_origin: Point, scale: f32) -> SourceHeld {
        SourceHeld {
            extent,
            layout_origin,
            scale,
            window_scale: 1.0,
            parts: vec![crate::node::Part {
                rect: extent,
                size: Size::new(
                    (extent.width * scale).ceil() as u32,
                    (extent.height * scale).ceil() as u32,
                ),
                own: None,
                grid: (0, 0),
            }],
            to_root: iced_animate::transform::Homography::IDENTITY,
            placed: true,
            source_frame: 1,
        }
    }

    fn reference_cap(alpha: u8) -> u8 {
        let a = f64::from(alpha) / 255.0;
        (0..=255_u8)
            .rev()
            .find(|byte| {
                let encoded = f64::from(*byte) / 255.0;
                let decoded = if encoded <= 0.040_45 {
                    encoded / 12.92
                } else {
                    ((encoded + 0.055) / 1.055).powf(2.4)
                };
                decoded <= a
            })
            .unwrap_or(0)
    }

    fn scaled(sx: f32, sy: f32) -> [[f32; 2]; 4] {
        [[0.0, 0.0], [sx, 0.0], [sx, sy], [0.0, sy]]
    }

    #[test]
    fn level_choice_uses_the_exact_unit_threshold_and_k2_exponent() {
        assert_eq!(choose_levels(scaled(1.0, 1.0)), FootprintLevels::LevelZero);
        assert_eq!(
            choose_levels(scaled(1.0 + f32::EPSILON, 1.0)),
            FootprintLevels::Minified(LevelChoice {
                level: 0,
                blend: 0.0
            })
        );
        assert_eq!(
            choose_levels(scaled(4.0, 4.0)),
            FootprintLevels::Minified(LevelChoice {
                level: 0,
                blend: 0.0
            })
        );
        assert_eq!(
            choose_levels(scaled(8.0, 8.0)),
            FootprintLevels::Minified(LevelChoice {
                level: 1,
                blend: 0.0
            })
        );
        let FootprintLevels::Minified(between) = choose_levels(scaled(4.0 * 2.0_f32.sqrt(), 4.0))
        else {
            panic!("the footprint is minified")
        };
        assert_eq!(between.level, 0);
        assert!(between.blend > 0.0 && between.blend < 1.0, "{between:?}");
    }

    #[test]
    fn anisotropy_cap_keeps_a_long_needle_on_a_finer_level() {
        let FootprintLevels::Minified(isotropic) = choose_levels(scaled(64.0, 64.0)) else {
            panic!("the footprint is minified")
        };
        let FootprintLevels::Minified(needle) = choose_levels(scaled(64.0, 1.0)) else {
            panic!("the footprint is minified")
        };
        assert!(needle.level < isotropic.level, "{needle:?} {isotropic:?}");
    }

    #[test]
    fn extreme_finite_accepted_footprint_is_not_misclassified_as_level_zero() {
        assert!(matches!(
            choose_levels(scaled(1.0e9, 1.0e9)),
            FootprintLevels::Minified(_)
        ));
        assert_eq!(
            choose_levels(scaled(1.0e20, 1.0e20)),
            FootprintLevels::Invalid
        );
    }

    #[test]
    fn storage_average_is_not_the_ordinary_linear_light_reducer() {
        let black = [0, 0, 0, 255];
        let white = [255, 255, 255, 255];
        let input = [black, white, white, black];
        for encoding in [
            StorageEncoding::LinearPremultipliedEncodedSrgb,
            StorageEncoding::EncodedSrgbPremultiplied,
        ] {
            assert_eq!(average(input, encoding), [128, 128, 128, 255]);
        }
        assert_eq!(crate::reduce::average(input), [188, 188, 188, 255]);
    }

    #[test]
    fn wgpu_mean_obeys_the_independent_d85_cap_at_every_alpha() {
        let mut capped = 0;
        for alpha in 0..=255_u8 {
            let cap = reference_cap(alpha);
            assert_eq!(
                cap,
                iced_animate::premultiplied::srgb_cap()[usize::from(alpha)]
            );
            // Distribute the exact alpha sum unevenly: averaging independently
            // valid input colours can pass the cap at the averaged alpha
            // because the transfer function is nonlinear.
            let mut remaining = u16::from(alpha) * 4;
            let mut input = [[0_u8; 4]; 4];
            for texel in &mut input {
                let a = remaining.min(255) as u8;
                remaining -= u16::from(a);
                let c = reference_cap(a);
                *texel = [c, c, c, a];
            }
            assert_eq!(remaining, 0);
            let raw = ((input.iter().map(|t| u16::from(t[0])).sum::<u16>() + 2) / 4) as u8;
            let got = average(input, StorageEncoding::LinearPremultipliedEncodedSrgb);
            assert_eq!(got, [raw.min(cap), raw.min(cap), raw.min(cap), alpha]);
            capped += usize::from(raw > cap);
        }
        assert!(capped > 0, "the fixture must exercise the D85 clamp");
    }

    #[test]
    fn every_valid_uniform_texel_is_identity_in_both_native_encodings() {
        let cap = iced_animate::premultiplied::srgb_cap();
        for alpha in 0..=255_u8 {
            for colour in 0..=cap[usize::from(alpha)] {
                let texel = [colour, colour / 2, 0, alpha];
                assert_eq!(
                    average([texel; 4], StorageEncoding::LinearPremultipliedEncodedSrgb),
                    texel
                );
            }
            // Tiny's encoded-premultiplied invariant is byte <= alpha.
            for colour in 0..=alpha {
                let texel = [colour, colour / 2, 0, alpha];
                assert_eq!(
                    average([texel; 4], StorageEncoding::EncodedSrgbPremultiplied),
                    texel
                );
            }
        }
    }

    #[test]
    fn odd_logical_edges_are_transparent_not_repeated() {
        let white = [255_u8; 4];
        let texels: Vec<u8> = (0..3).flat_map(|_| white).collect();
        for encoding in [
            StorageEncoding::LinearPremultipliedEncodedSrgb,
            StorageEncoding::EncodedSrgbPremultiplied,
        ] {
            let (out, size) = halve(&texels, Size::new(3, 1), 1, encoding);
            assert_eq!(size, Size::new(2, 1));
            assert_eq!(&out[..4], &[128, 128, 128, 128]);
            assert_eq!(&out[4..8], &[64, 64, 64, 64]);
        }
    }

    #[test]
    fn logical_assembly_crosses_a_storage_seam_before_halving() {
        let pixels = [
            [1, 2, 3, 4],
            [9, 10, 11, 12],
            [101, 102, 103, 104],
            [201, 202, 203, 204],
        ];
        let assembled: Vec<_> = pixels.into_iter().flatten().collect();
        let (whole, size) = halve(
            &assembled,
            Size::new(4, 1),
            1,
            StorageEncoding::EncodedSrgbPremultiplied,
        );
        assert_eq!(size, Size::new(2, 1));
        assert_eq!(&whole[..4], &[3, 3, 4, 4]);
        assert_eq!(&whole[4..8], &[76, 76, 77, 77]);
        // Reducing the left and right storage windows separately would read
        // transparency at both internal edges and is observably different.
        let (left, _) = halve(
            &assembled[..4],
            Size::new(1, 1),
            1,
            StorageEncoding::EncodedSrgbPremultiplied,
        );
        let (right, _) = halve(
            &assembled[4..],
            Size::new(3, 1),
            1,
            StorageEncoding::EncodedSrgbPremultiplied,
        );
        assert_ne!(&right[..4], &whole[..4], "the right part re-anchors pairs");
        assert_ne!([left, right].concat(), whole);
    }

    #[test]
    fn source_grid_origin_scale_and_authored_origin_are_exact_reuse_keys() {
        let base = held(
            Rectangle::new(Point::new(-2.0, 3.0), Size::new(8.0, 4.0)),
            Point::new(1.0, 2.0),
            1.25,
        );
        let key = Grid::new(&base);
        assert_eq!(key, Grid::new(&base));

        let mut repartitioned = base.clone();
        repartitioned.parts[0].size.width /= 2;
        repartitioned.parts.push(crate::node::Part {
            rect: Rectangle::new(Point::new(2.0, 3.0), Size::new(4.0, 4.0)),
            size: Size::new(5, 5),
            own: Some([5.0, 0.0, 10.0, 5.0]),
            grid: (5, 0),
        });
        assert_eq!(
            key,
            Grid::new(&repartitioned),
            "canonical mip values do not depend on storage layout"
        );
        assert_ne!(
            ReuseKey::new(&base),
            ReuseKey::new(&repartitioned),
            "layout transitions conservatively invalidate cache reuse"
        );

        let mut changed = base.clone();
        changed.extent.x = f32::from_bits(changed.extent.x.to_bits() + 1);
        assert_ne!(key, Grid::new(&changed), "sub-ulp origin changes alignment");

        let mut changed = base.clone();
        changed.layout_origin.y = f32::from_bits(changed.layout_origin.y.to_bits() + 1);
        assert_ne!(key, Grid::new(&changed), "authored source origin is exact");

        let mut changed = base;
        changed.scale = f32::from_bits(changed.scale.to_bits() + 1);
        assert_ne!(key, Grid::new(&changed), "scale changes every mip block");
    }

    #[test]
    fn level_sizes_are_logical_and_an_immutable_level_is_inserted_once() {
        let small = held(
            Rectangle::new(Point::new(20.0, -7.0), Size::new(513.0, 257.0)),
            Point::new(4.0, 5.0),
            1.0,
        );
        let pixels = Pixels::new(3, vec![TextureCache::new()], &small);
        assert_eq!(
            pixels.grid.tile_regions_for(0, [0, 0, 513, 257]),
            vec![
                TileRegion {
                    origin: (0, 0),
                    size: Size::new(512, 257),
                },
                TileRegion {
                    origin: (512, 0),
                    size: Size::new(1, 257),
                },
            ]
        );
        assert_eq!(pixels.grid.level_size(1), Size::new(257, 129));
        assert_eq!(pixels.grid.level_size(2), Size::new(129, 65));
        let mut chain = pixels.mips.lock().unwrap();
        chain.tile_side = 512;
        chain.insert_tile(
            1,
            Tile {
                origin: (0, 0),
                size: Size::new(257, 129),
                cache: TextureCache::new(),
            },
        );
        assert_eq!(chain.tile(1, (0, 0)).unwrap().origin, (0, 0));

        // A tiny request near the far edge enumerates one tile, never the
        // entire enormous logical level.
        assert_eq!(
            pixels.grid.tile_regions_for(0, [512, 7, 513, 8]),
            vec![TileRegion {
                origin: (512, 0),
                size: Size::new(1, 257),
            }]
        );

        let huge = held(
            Rectangle::new(Point::ORIGIN, Size::new(16_777_216.0, 16_777_216.0)),
            Point::ORIGIN,
            1.0,
        );
        let huge = Grid::new(&huge);
        assert_eq!(
            huge.tile_regions_for(0, [16_777_000, 9, 16_777_001, 10])
                .len(),
            1,
            "request cost is independent of the full logical level"
        );
    }

    #[test]
    fn successor_reuses_only_mips_whose_complete_level_zero_support_is_clean() {
        let extent = Rectangle::new(Point::ORIGIN, Size::new(1024.0, 512.0));
        let mut source = held(extent, Point::ORIGIN, 1.0);
        source.parts = vec![
            crate::node::Part {
                rect: Rectangle::new(Point::ORIGIN, Size::new(512.0, 512.0)),
                size: Size::new(512, 512),
                own: Some([0.0, 0.0, 512.0, 512.0]),
                grid: (0, 0),
            },
            crate::node::Part {
                rect: Rectangle::new(Point::new(512.0, 0.0), Size::new(512.0, 512.0)),
                size: Size::new(512, 512),
                own: Some([512.0, 0.0, 1024.0, 512.0]),
                grid: (512, 0),
            },
        ];
        let left = TextureCache::new();
        let right = TextureCache::new();
        let prior = std::sync::Arc::new(Pixels::new(1, vec![left.clone(), right], &source));
        let (left_mip, right_mip) = (TextureCache::new(), TextureCache::new());
        {
            let mut chain = prior.mips.lock().unwrap();
            chain.tile_side = 256;
            chain.insert_tile(
                1,
                Tile {
                    origin: (0, 0),
                    size: Size::new(256, 256),
                    cache: left_mip.clone(),
                },
            );
            chain.insert_tile(
                1,
                Tile {
                    origin: (256, 0),
                    size: Size::new(256, 256),
                    cache: right_mip,
                },
            );
        }

        let successor =
            Pixels::successor(2, vec![left, TextureCache::new()], &source, Some(&prior));
        let chain = successor.mips.lock().unwrap();
        assert_eq!(
            chain.tile(1, (0, 0)).map(|tile| tile.cache.id()),
            Some(left_mip.id()),
            "the clean half retains its immutable mip tile"
        );
        assert!(
            chain.tile(1, (256, 0)).is_none(),
            "a successor never mutates or reuses a tile whose support changed"
        );
        drop(chain);

        let mut moved_grid = source;
        moved_grid.extent.x = f32::from_bits(moved_grid.extent.x.to_bits() + 1);
        let next_level0 = successor.level0.clone();
        let successor = std::sync::Arc::new(successor);
        let realigned = Pixels::successor(3, next_level0, &moved_grid, Some(&successor));
        assert!(
            realigned.mips.lock().unwrap().tiles.is_empty(),
            "a grid-origin change invalidates clean-looking mip tiles"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn demanded_tile_assembles_across_level_zero_windows_before_reduction() {
        use iced_core::{Font, Pixels as TextPixels};

        let mut renderer =
            crate::renderer::TinySkiaRenderer::headless(Font::DEFAULT, TextPixels(16.0));
        let import = |renderer: &crate::renderer::TinySkiaRenderer, width: u32, values: &[u8]| {
            renderer
                .import_transfer_image(&crate::TransferImage {
                    size: Size::new(width, 1),
                    scale: 1.0,
                    encoding: crate::TransferEncoding::EncodedSrgbPremultipliedRgba8,
                    bytes: values
                        .iter()
                        .flat_map(|value| [*value; 4])
                        .collect::<Vec<_>>()
                        .into(),
                })
                .expect("valid tiny-skia native input")
        };
        let left = import(&renderer, 1, &[4]);
        let right = import(&renderer, 3, &[12, 100, 200]);
        let extent = Rectangle::new(Point::ORIGIN, Size::new(4.0, 1.0));
        let mut source = held(extent, Point::ORIGIN, 1.0);
        source.parts = vec![
            crate::node::Part {
                rect: Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0)),
                size: Size::new(1, 1),
                own: Some([0.0, 0.0, 1.0, 1.0]),
                grid: (0, 0),
            },
            crate::node::Part {
                rect: Rectangle::new(Point::new(1.0, 0.0), Size::new(3.0, 1.0)),
                size: Size::new(3, 1),
                own: Some([1.0, 0.0, 4.0, 1.0]),
                grid: (1, 0),
            },
        ];
        let pixels = Pixels::new(7, vec![left, right], &source);
        let region = pixels.grid.tile_region(1, 0, 0).unwrap();
        let tile = pixels
            .ensure_tile(&mut renderer, 1, region)
            .expect("the demanded native tile builds");
        let image = renderer.export_transfer_image(&tile).unwrap();
        assert_eq!(image.size, Size::new(2, 1));
        assert_eq!(
            image.bytes.as_ref(),
            &[4, 4, 4, 4, 75, 75, 75, 75],
            "the first reduced texel crosses the storage seam and both odd rows are transparent"
        );
        assert_eq!(
            pixels.ensure_tile(&mut renderer, 1, region).unwrap().id(),
            tile.id(),
            "one immutable content version inserts the demanded tile once"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn held_mip_version_survives_successor_and_later_source_rerecord() {
        use iced_core::{Color, Font, Pixels as TextPixels, Renderer as _, renderer::Quad};

        let mut renderer =
            crate::renderer::TinySkiaRenderer::headless(Font::DEFAULT, TextPixels(16.0));
        let bounds = Rectangle::with_size(Size::new(2.0, 2.0));
        let record = |renderer: &mut crate::renderer::TinySkiaRenderer,
                      cache: &TextureCache,
                      colour: Color| {
            cache.invalidate();
            let _ = renderer.record(cache, Size::new(2, 2), 1.0, |renderer| {
                renderer.fill_quad(
                    Quad {
                        bounds,
                        ..Quad::default()
                    },
                    colour,
                );
            });
        };
        let left = TextureCache::new();
        let right = TextureCache::new();
        record(&mut renderer, &left, Color::from_rgb8(16, 32, 48));
        record(&mut renderer, &right, Color::from_rgb8(160, 96, 32));

        let extent = Rectangle::new(Point::ORIGIN, Size::new(4.0, 2.0));
        let mut source = held(extent, Point::ORIGIN, 1.0);
        source.parts = vec![
            crate::node::Part {
                rect: Rectangle::new(Point::ORIGIN, Size::new(2.0, 2.0)),
                size: Size::new(2, 2),
                own: Some([0.0, 0.0, 2.0, 2.0]),
                grid: (0, 0),
            },
            crate::node::Part {
                rect: Rectangle::new(Point::new(2.0, 0.0), Size::new(2.0, 2.0)),
                size: Size::new(2, 2),
                own: Some([2.0, 0.0, 4.0, 2.0]),
                grid: (2, 0),
            },
        ];
        let prior =
            std::sync::Arc::new(Pixels::new(71, vec![left.clone(), right.clone()], &source));
        prior.mips.lock().unwrap().tile_side = 1;
        let left_region = prior.grid.tile_region_with(1, 0, 0, 1).unwrap();
        let right_region = prior.grid.tile_region_with(1, 1, 0, 1).unwrap();
        let left_mip = prior
            .ensure_tile(&mut renderer, 1, left_region)
            .expect("the held version builds its clean left mip tile");
        let right_mip = prior
            .ensure_tile(&mut renderer, 1, right_region)
            .expect("the held version builds its dirty-side mip tile");
        let before = [
            renderer.export_transfer_image(&left_mip).unwrap(),
            renderer.export_transfer_image(&right_mip).unwrap(),
        ];

        let replacement = TextureCache::new();
        record(&mut renderer, &replacement, Color::from_rgb8(7, 201, 91));
        let successor =
            Pixels::successor(72, vec![left.clone(), replacement], &source, Some(&prior));
        {
            let chain = successor.mips.lock().unwrap();
            assert_eq!(
                chain.tile(1, (0, 0)).map(|tile| tile.cache.id()),
                Some(left_mip.id()),
                "the successor shares only the clean immutable mip tile"
            );
            assert!(
                chain.tile(1, (1, 0)).is_none(),
                "the damaged support gets no stale mip tile"
            );
        }

        // Cross another real renderer boundary and re-record the old
        // level-zero cache. Both the held version and the successor retain
        // immutable mip-cache values; neither aliases the mutable source
        // recording even after it becomes reusable in a later frame.
        renderer.reset(Rectangle::with_size(Size::new(4.0, 2.0)));
        record(&mut renderer, &right, Color::from_rgb8(250, 1, 200));
        renderer.reset(Rectangle::with_size(Size::new(4.0, 2.0)));
        for (tile, expected) in [(left_mip, &before[0]), (right_mip, &before[1])] {
            let actual = renderer.export_transfer_image(&tile).unwrap();
            assert_eq!(actual.size, expected.size);
            assert_eq!(
                actual.bytes, expected.bytes,
                "a held mip tile changes after successor publication and a later source re-record"
            );
        }
        assert_eq!(
            prior
                .ensure_tile(&mut renderer, 1, left_region)
                .unwrap()
                .id(),
            successor
                .mips
                .lock()
                .unwrap()
                .tile(1, (0, 0))
                .unwrap()
                .cache
                .id(),
            "the clean mip cache stays shared without being mutated"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn transparent_exterior_is_valid_and_large_reads_partition_to_capacity() {
        use iced_core::{Font, Pixels as TextPixels};

        struct RestoreLimit;
        impl Drop for RestoreLimit {
            fn drop(&mut self) {
                crate::testing::simulate_max_texture_size(None);
            }
        }

        let mut renderer =
            crate::renderer::TinySkiaRenderer::headless(Font::DEFAULT, TextPixels(16.0));
        let source = renderer
            .import_transfer_image(&crate::TransferImage {
                size: Size::new(1, 1),
                scale: 1.0,
                encoding: crate::TransferEncoding::EncodedSrgbPremultipliedRgba8,
                bytes: vec![90, 60, 30, 255].into(),
            })
            .expect("valid native input");
        let held = held(
            Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0)),
            Point::ORIGIN,
            1.0,
        );
        let pixels = Pixels::new(8, vec![source], &held);

        crate::testing::simulate_max_texture_size(Some(8));
        let _restore = RestoreLimit;
        let windows = pixels
            .read_windows(&mut renderer, 0, (10, 20), Size::new(9, 5))
            .expect("transparent logical exterior is a valid read");
        assert_eq!(windows.len(), 6, "9x5 partitions into bounded 4x4 windows");
        assert!(windows.iter().all(|window| {
            window.size.width <= 4
                && window.size.height <= 4
                && renderer.fits(window.size)
                && renderer
                    .export_transfer_image(&window.cache)
                    .is_some_and(|image| image.bytes.iter().all(|byte| *byte == 0))
        }));
        assert!(
            pixels
                .read_window(&mut renderer, 0, (10, 20), Size::new(9, 5))
                .is_none(),
            "the singular API explicitly refuses an oversized scratch"
        );
    }

    #[test]
    fn logical_edge_mips_recurse_without_ghosts_or_double_padding() {
        let choice = LevelChoice {
            level: 1,
            blend: 0.0,
        };
        let fetch = |level, x, y| match (level, x, y) {
            (0, 0..=2, 0..=1) | (1, 0, 0) => Some([200; 4]),
            (1, 1, 0) => Some([100; 4]),
            _ => None,
        };
        for (x0, x1, expected) in [(3., 4., 0.), (2., 3., 200.), (2., 4., 100.), (0., 4., 150.)] {
            let polygon = [[x0, 0.], [x1, 0.], [x1, 2.], [x0, 2.]];
            assert_eq!(
                sample_footprint(polygon, choice, Size::new(3, 2), None, fetch),
                Some([expected; 4])
            );
        }
    }

    #[test]
    fn clipped_level_two_keeps_rounded_interior_children_in_level_order() {
        let mut visited = Vec::new();
        let value = sample_footprint(
            [[0., 0.], [16., 0.], [16., 16.], [0., 16.]],
            LevelChoice {
                level: 2,
                blend: 0.0,
            },
            Size::new(3, 16),
            None,
            |level, x, y| {
                visited.push((level, y, x));
                let red = match (level, x) {
                    (0, 2) => 8,
                    (0, 0) => 127,
                    (0, 1) => {
                        if y % 2 == 0 {
                            127
                        } else {
                            129
                        }
                    }
                    (1, 0) => 128,
                    (1, 1) => 4,
                    (2, 0) => 66,
                    _ => return None,
                };
                Some([red, 0, 0, 255])
            },
        )
        .unwrap();
        // Eight interior 2x2 cells round 510/4 to128, contributing4096;
        // sixteen boundary leaves contribute128. Denominator is256.
        assert_eq!(value[0], 16.5);
        assert_eq!((value[0] + 0.5).floor(), 17.);
        // Replacing every selected boundary block with level0 instead loses
        // those native child-store roundings: (8*510+16*8)/256=16.4375 ->16.
        assert_eq!(((8.0_f32 * 510. + 16. * 8.) / 256. + 0.5).floor(), 16.);
        assert!(
            visited.windows(2).all(|pair| pair[0] < pair[1]),
            "one canonical level/y/x traversal: {visited:?}"
        );
        assert!(visited.iter().any(|v| v.0 == 0) && visited.iter().any(|v| v.0 == 1));
        assert!(visited.iter().all(|v| v.0 < 2));
    }

    #[test]
    fn fractional_source_clip_descends_past_a_polluted_coarse_texel() {
        let corners = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];
        let fetch = |level, x, y| match (level, x, y) {
            // Only the texel outside x < 0.5 is bright. The shared level-1
            // texel necessarily contains it, and therefore must not be used
            // directly at the fractional clip edge.
            (0, 1, 0) => Some([255; 4]),
            (1, 0, 0) => Some([64; 4]),
            _ => Some([0; 4]),
        };
        let choice = LevelChoice {
            level: 1,
            blend: 0.0,
        };
        assert_eq!(
            sample_footprint(corners, choice, Size::new(2, 2), None, fetch).unwrap(),
            [64.0; 4],
            "the unclipped footprint uses the shared native mip texel"
        );
        assert_eq!(
            sample_footprint(
                corners,
                choice,
                Size::new(2, 2),
                Some([0.0, 0.0, 0.5, 1.0]),
                fetch,
            )
            .unwrap(),
            [0.0; 4],
            "colour outside a fractional source clip never bleeds through a coarse mip"
        );
    }

    #[test]
    fn exact_area_average_counts_transparent_logical_exterior() {
        let corners = [[-1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [-1.0, 1.0]];
        let got = sample_footprint(
            corners,
            LevelChoice {
                level: 0,
                blend: 0.0,
            },
            Size::new(1, 1),
            None,
            |level, x, y| (level == 0 && x == 0 && y == 0).then_some([200; 4]),
        )
        .unwrap();
        assert_eq!(got, [100.0; 4]);
    }

    #[test]
    fn footprint_area_is_translation_invariant_at_far_source_indices() {
        let local = [[0.0, 0.0], [0.75, 0.0], [0.75, 0.5], [0.0, 0.5]];
        let far = local.map(|[x, y]| [x + 4_000_000.0, y + 3_000_000.0]);
        assert_eq!(polygon_area(&local), 0.375);
        assert_eq!(polygon_area(&far), polygon_area(&local));
    }

    #[test]
    fn partially_visible_footprint_multiplies_coverage_once() {
        let footprint = crate::read::AreaFootprint {
            points: vec![[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [0.0, 1.0]],
            sum: 17.0,
            det2: 16.0,
            visible_fraction: 0.25,
            domain: crate::read::AreaDomain::Finite,
        };
        let prepared = Prepared::test_window(Size::new(4, 1), 0, vec![200; 16]);
        assert_eq!(prepared.sample(&footprint), Some(Some([50.0; 4])));
    }

    #[test]
    fn finite_partial_cut_preserves_d43_when_stretch_is_not_minifying() {
        let footprint = crate::read::AreaFootprint {
            points: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]],
            sum: 1.25,
            det2: 0.25,
            visible_fraction: 0.5,
            domain: crate::read::AreaDomain::Finite,
        };
        assert_eq!(
            choose_metrics(footprint.sum, footprint.det2),
            FootprintLevels::LevelZero,
            "the coverage test must not be activated by minification"
        );
        let prepared = Prepared::test_window(Size::new(1, 1), 0, vec![200; 4]);
        assert_eq!(
            prepared.sample(&footprint),
            Some(None),
            "finite coverage must not switch a D43 pixel to an area mean"
        );
    }

    #[test]
    fn native_windows_must_cover_every_requested_interior_texel() {
        assert!(!covers_window(
            [0, 0, 8, 4],
            [[0, 0, 3, 4], [4, 0, 8, 4]].into_iter()
        ));
        assert!(covers_window(
            [0, 0, 8, 4],
            [[0, 0, 5, 4], [3, 0, 8, 4]].into_iter()
        ));
        assert!(covers_window(
            [2, 1, 7, 3],
            [[0, 0, 5, 4], [3, 0, 8, 4]].into_iter()
        ));
        assert!(covers_window([0, 0, 0, 4], std::iter::empty()));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn mapped_geometry_reuses_multiple_lattices_but_not_a_successor_version() {
        use crate::snapshot_footprint_gpu::{Footprints, Key, Mapping};
        use bytemuck::Zeroable as _;
        let held = held(
            Rectangle::with_size(Size::new(1.0, 1.0)),
            Point::ORIGIN,
            1.0,
        );
        let pixels = Pixels::new(1, vec![TextureCache::new()], &held);
        let read = crate::read::ReadMap::new(crate::read::Map64::IDENTITY, held.extent, (1.0, 1.0))
            .unwrap();
        let a = Key {
            read,
            mapping: Mapping::zeroed(),
            origin: (0, 0),
            size: Size::new(1, 1),
        };
        let mut b = a.clone();
        b.origin.0 = 1;
        let builds = std::cell::Cell::new(0);
        let build = |key| {
            builds.set(builds.get() + 1);
            Footprints {
                key,
                polygons: Vec::new(),
                curved: Vec::new(),
                boundary_vertices: Vec::new(),
            }
        };
        let first = pixels.mapped_footprints(a.clone(), build);
        pixels.mapped_footprints(b, build);
        assert!(std::sync::Arc::ptr_eq(
            &first,
            &pixels.mapped_footprints(a.clone(), build)
        ));
        assert_eq!(
            builds.get(),
            2,
            "A/B/A uses the immutable owner and exact read lattice"
        );
        let successor = Pixels::new(2, vec![TextureCache::new()], &held);
        assert!(!std::sync::Arc::ptr_eq(
            &first,
            &successor.mapped_footprints(a, build)
        ));
        assert_eq!(
            builds.get(),
            3,
            "a new content version owns a distinct geometry lifetime"
        );
    }
}
