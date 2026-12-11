//! Cross-fades of gradients (CSS Images 4 §7.1, as animated gradients use
//! them) and the snapshots that bound them: what a paint's terms are,
//! and how a snapshot is rasterised once and sampled.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use iced_animate::gradient::{Encoding, Gradient, Resolved, Snapshot};
use iced_core::Size;

/// One term of a paint's cross-fade.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PaintTerm {
    /// A resolved gradient, evaluated per pixel.
    Gradient(Arc<Resolved>),
    /// A frozen cross-fade, sampled from its raster.
    Snapshot(Arc<SnapshotRaster>),
}

/// A snapshot raster's tiles: this many texels a side, rasterised when
/// first sampled.
pub(crate) const SNAPSHOT_TILE: u32 = 256;

/// The most texels a snapshot grid has a side: 2³¹ (a box past it, at its
/// scale, is rasterised at the resolution that fits).
const MAX_GRID: f32 = 2_147_483_648.0;

/// How a snapshot raster obtains its full list of resolved terms.
///
/// Direct snapshots ([`SnapshotRaster::new`]) resolve their terms up front so
/// construction returns `None` when nothing resolves. Incremental snapshots
/// ([`SnapshotRaster::from_parent`]) defer resolving all terms until a tile
/// misses the parent's cached tiles or the grid is rebuilt at another scale or
/// encoding.
#[derive(Debug)]
struct TermsSource {
    snapshot: Option<Snapshot>,
    size: Size,
    resolved: OnceLock<Arc<Vec<(f32, Resolved)>>>,
}

impl TermsSource {
    fn resolved(size: Size, terms: Vec<(f32, Resolved)>) -> Arc<Self> {
        Arc::new(Self {
            snapshot: None,
            size,
            resolved: OnceLock::from(Arc::new(terms)),
        })
    }

    fn lazy(snapshot: Snapshot, size: Size) -> Arc<Self> {
        Arc::new(Self {
            snapshot: Some(snapshot),
            size,
            resolved: OnceLock::new(),
        })
    }

    fn get(&self) -> &Arc<Vec<(f32, Resolved)>> {
        self.resolved.get_or_init(|| {
            let terms = self
                .snapshot
                .as_ref()
                .map(|snapshot| {
                    snapshot
                        .terms()
                        .iter()
                        .filter_map(|(weight, gradient)| {
                            gradient
                                .resolve(self.size)
                                .ok()
                                .map(|resolved| (*weight, resolved))
                        })
                        .collect()
                })
                .unwrap_or_default();
            Arc::new(terms)
        })
    }

    #[cfg(test)]
    fn is_resolved(&self) -> bool {
        self.resolved.get().is_some()
    }
}

/// Cached tile texels captured from an immediately preceding snapshot raster.
type ParentTiles = HashMap<(u32, u32), Arc<[[f32; 4]]>>;

/// Parent tiles and newly frozen gradients carried from an immediately
/// preceding snapshot raster for incremental compositing at the same
/// `(scale, encoding)`.
#[derive(Debug)]
struct Incremental {
    scale: f32,
    encoding: Encoding,
    parent_weight: f32,
    added: Arc<[(f32, Arc<Resolved>)]>,
    parent_tiles: Mutex<ParentTiles>,
}

/// Incremental compositing state attached to one [`Grid`]. Each parent tile
/// is removed as its tile is rasterised, and any remainder is cleared at
/// [`Grid::boundary`].
#[derive(Debug)]
struct GridIncremental {
    parent_weight: f32,
    added: Arc<[(f32, Arc<Resolved>)]>,
    parent_tiles: Mutex<ParentTiles>,
}

/// A snapshot's gradients, resolved for the gradient box they were frozen
/// in, and the raster made of them: one texel per device pixel over that
/// box (at the scale of the first draw), premultiplied in full `f32`
/// precision inside tiles and rounded to half floats (the GPU's
/// `Rgba16Float`) when sampled or uploaded, however large the box — in
/// tiles, each rasterised the first time something samples it, so only
/// what is shown costs memory and time. Later draws sample it bilinearly,
/// stretched over the box as it is then: a resize rescales it, never
/// recomputes it. Only a change of the display's scale factor rasterises
/// it again, at the new scale.
#[derive(Debug)]
pub(crate) struct SnapshotRaster {
    pub(crate) id: u64,
    /// The gradient box it was frozen in, logical pixels.
    size: Size,
    terms: Arc<TermsSource>,
    /// Optional incremental compositing data from the immediate predecessor
    /// snapshot raster.
    incremental: Option<Incremental>,
    /// The raster, and the scale and encoding it was made for.
    grid: Mutex<Option<(f32, Encoding, Arc<Grid>)>>,
}

impl PartialEq for SnapshotRaster {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

/// A snapshot's texels, in lazily rasterised tiles.
#[derive(Debug)]
pub(crate) struct Grid {
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// The gradient box's extent in texels (one texel per device pixel of
    /// the first draw), which the grid covers.
    pub(crate) extent: [f32; 2],
    /// Logical pixels per texel, in `f64`: a tile's reference, far into a
    /// large box, is placed by it.
    step: [f64; 2],
    terms: Arc<TermsSource>,
    incremental: Option<GridIncremental>,
    encoding: Encoding,
    /// Premultiplied texels stored in full `f32` precision, by tile,
    /// each with the frame it was last sampled in.
    tiles: std::sync::RwLock<Tiles>,
    /// The frame (counted in frame boundaries) sampling happens in now.
    frame: AtomicU64,
    #[cfg(test)]
    initializations: AtomicU64,
    #[cfg(test)]
    incremental_tiles: AtomicU64,
    #[cfg(test)]
    fallback_tiles: AtomicU64,
}

/// A grid's rasterised tiles, by tile column and row, with their stamps.
type Tiles = std::collections::HashMap<(u32, u32), Arc<Tile>>;

#[derive(Debug, Default)]
struct Tile {
    texels: OnceLock<Arc<[[f32; 4]]>>,
    stamp: AtomicU64,
}

/// Scoped to one grid. A frame change forces a fresh tile lookup and stamp.
#[derive(Default)]
pub(crate) struct TileCursor {
    current: Option<CachedTile>,
}

struct CachedTile {
    key: (u32, u32),
    frame: u64,
    texels: Arc<[[f32; 4]]>,
}

/// The snapshot rasters a store's renderers drew, for its frame
/// boundaries: one per store. A raster drawn by two stores is in both, and
/// ages with the frames of both.
#[derive(Debug, Default)]
pub(crate) struct Grids(Mutex<std::collections::HashMap<usize, std::sync::Weak<SnapshotRaster>>>);

impl Grids {
    /// Notes the snapshots `terms` sample, as they are drawn.
    pub(crate) fn note(&self, terms: &[(f32, PaintTerm)]) {
        let mut rasters = None;
        for (_, term) in terms {
            if let PaintTerm::Snapshot(raster) = term {
                let _ = rasters
                    .get_or_insert_with(|| self.0.lock().unwrap_or_else(PoisonError::into_inner))
                    .insert(Arc::as_ptr(raster) as usize, Arc::downgrade(raster));
            }
        }
    }

    /// A frame boundary of the store (a `present` or a screenshot, as for
    /// textures; see `TextureCache`'s Memory section): every live grid of
    /// the rasters it drew frees the tiles nothing sampled throughout the
    /// frame that just ended. They are rasterised again, the same bytes,
    /// when sampled again.
    pub(crate) fn frame_boundary(&self) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, raster| match raster.upgrade() {
                Some(raster) => {
                    if let Some((_, _, grid)) =
                        &*raster.grid.lock().unwrap_or_else(PoisonError::into_inner)
                    {
                        grid.boundary();
                    }
                    true
                }
                None => false,
            });
    }

    /// Snapshot tiles held by the grids of the rasters this store drew:
    /// diagnostics.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn live_tiles(&self) -> usize {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .map(|raster| {
                raster
                    .grid
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_ref()
                    .map_or(0, |(_, _, grid)| {
                        grid.tiles
                            .read()
                            .unwrap_or_else(PoisonError::into_inner)
                            .len()
                    })
            })
            .sum()
    }
}

impl SnapshotRaster {
    /// The gradient box size this raster was frozen in, logical pixels.
    pub(crate) fn size(&self) -> Size {
        self.size
    }

    /// The snapshot's gradients resolved for a gradient box of `size`;
    /// `None` when none resolves.
    pub(crate) fn new(snapshot: &Snapshot, size: Size) -> Option<Self> {
        let terms: Vec<(f32, Resolved)> = snapshot
            .terms()
            .iter()
            .filter_map(|(weight, gradient)| {
                gradient
                    .resolve(size)
                    .ok()
                    .map(|resolved| (*weight, resolved))
            })
            .collect();
        (!terms.is_empty()).then_some(Self {
            id: snapshot.id(),
            size,
            terms: TermsSource::resolved(size, terms),
            incremental: None,
            grid: Mutex::new(None),
        })
    }

    /// Builds a snapshot raster incrementally from its immediate predecessor
    /// `parent` by capturing only `parent`'s already-rasterised tiles and
    /// resolving only `added` (reusing cached resolutions from
    /// `resolved_cache` when present).
    ///
    /// Returns `None` if `parent` was frozen at a different box size, holds no
    /// rasterised tiles yet, or any gradient in `added` fails to resolve;
    /// callers then fall back to [`Self::new`].
    pub(crate) fn from_parent(
        snapshot: &Snapshot,
        size: Size,
        parent: &Self,
        parent_weight: f32,
        added: &[(f32, Gradient)],
        resolved_cache: &[(Gradient, Size, Arc<Resolved>)],
    ) -> Option<Self> {
        if parent.size != size || !parent_weight.is_finite() || parent_weight <= 0.0 {
            return None;
        }
        let (scale, encoding, parent_tiles) = {
            let slot = parent.grid.lock().unwrap_or_else(PoisonError::into_inner);
            let (scale, encoding, grid) = slot.as_ref()?;
            let tiles_guard = grid.tiles.read().unwrap_or_else(PoisonError::into_inner);
            let parent_tiles: ParentTiles = tiles_guard
                .iter()
                .filter_map(|(&key, tile)| {
                    tile.texels.get().map(|texels| (key, Arc::clone(texels)))
                })
                .collect();
            if parent_tiles.is_empty() {
                return None;
            }
            (*scale, *encoding, parent_tiles)
        };
        let mut resolved_added = Vec::with_capacity(added.len());
        for (weight, gradient) in added {
            if !weight.is_finite() || *weight <= 0.0 {
                continue;
            }
            let resolved = resolved_cache
                .iter()
                .find(|(g, s, _)| *s == size && g == gradient)
                .map(|(_, _, r)| Arc::clone(r))
                .or_else(|| gradient.resolve(size).ok().map(Arc::new))?;
            resolved_added.push((*weight, resolved));
        }
        Some(Self {
            id: snapshot.id(),
            size,
            terms: TermsSource::lazy(snapshot.clone(), size),
            incremental: Some(Incremental {
                scale,
                encoding,
                parent_weight,
                added: resolved_added.into(),
                parent_tiles: Mutex::new(parent_tiles),
            }),
            grid: Mutex::new(None),
        })
    }

    /// Whether the full fallback term list has been resolved: for tests.
    #[cfg(test)]
    pub(crate) fn terms_resolved(&self) -> bool {
        self.terms.is_resolved()
    }

    /// The raster over its gradient box at `scale` device pixels per
    /// logical pixel (the first draw's), in `encoding`, unless it exists
    /// already.
    pub(crate) fn grid(&self, scale: f32, encoding: Encoding) -> Arc<Grid> {
        let mut slot = self.grid.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((made_at, made_for, grid)) = &*slot
            && *made_at == scale
            && *made_for == encoding
        {
            return Arc::clone(grid);
        }
        let grid = Arc::new(self.make_grid(scale, encoding));
        *slot = Some((scale, encoding, Arc::clone(&grid)));
        grid
    }

    fn make_grid(&self, scale: f32, encoding: Encoding) -> Grid {
        // At most `MAX_GRID` texels a side: a box larger than that (at
        // its scale) is rasterised at the resolution that fits, so every
        // texel index, and every tile corner past it, fits a `u32`.
        let fit = |v: f32| (v * scale).clamp(1.0, MAX_GRID);
        let extent = [fit(self.size.width), fit(self.size.height)];
        let incremental = self.incremental.as_ref().and_then(|inc| {
            let mut tiles = inc
                .parent_tiles
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if inc.scale == scale && inc.encoding == encoding {
                let taken = std::mem::take(&mut *tiles);
                (!taken.is_empty()).then(|| GridIncremental {
                    parent_weight: inc.parent_weight,
                    added: Arc::clone(&inc.added),
                    parent_tiles: Mutex::new(taken),
                })
            } else {
                tiles.clear();
                None
            }
        });
        Grid {
            width: extent[0].ceil() as u32,
            height: extent[1].ceil() as u32,
            extent,
            step: [
                f64::from(self.size.width) / f64::from(extent[0]),
                f64::from(self.size.height) / f64::from(extent[1]),
            ],
            terms: Arc::clone(&self.terms),
            incremental,
            encoding,
            tiles: std::sync::RwLock::new(HashMap::new()),
            frame: AtomicU64::new(0),
            #[cfg(test)]
            initializations: AtomicU64::new(0),
            #[cfg(test)]
            incremental_tiles: AtomicU64::new(0),
            #[cfg(test)]
            fallback_tiles: AtomicU64::new(0),
        }
    }

    /// A grid no frame boundary reaches but its own `boundary`: for tests.
    #[cfg(test)]
    pub(crate) fn detached_grid(&self, scale: f32) -> Grid {
        self.make_grid(scale, Encoding::Srgb)
    }
}

/// Runs `rasterize_row` over every row of a tile, forking onto rayon workers
/// only when not already inside a rayon worker (to avoid re-entrant `OnceLock`
/// deadlock during `shade_rect`).
fn run_tile_rows(
    texels: &mut [[f32; 4]],
    width: usize,
    rasterize_row: impl Fn((usize, &mut [[f32; 4]])) + Sync + Send,
) {
    use rayon::prelude::*;
    let stride = width.max(1);
    if rayon::current_thread_index().is_some() {
        texels
            .chunks_mut(stride)
            .enumerate()
            .for_each(rasterize_row);
    } else {
        texels
            .par_chunks_mut(stride)
            .enumerate()
            .for_each(rasterize_row);
    }
}

impl Grid {
    /// The frame boundary for this grid: frees the tiles not sampled since
    /// the boundary before (throughout the frame that just ended), and drops
    /// any unconsumed parent tiles.
    pub(crate) fn boundary(&self) {
        let mut tiles = self.tiles.write().unwrap_or_else(PoisonError::into_inner);
        let ended = self.frame.fetch_add(1, Ordering::Relaxed);
        tiles.retain(|_, tile| {
            Arc::strong_count(tile) > 1 || tile.stamp.load(Ordering::Relaxed) >= ended
        });
        if let Some(inc) = &self.incremental {
            inc.parent_tiles
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clear();
        }
    }

    /// Tile `(tx, ty)` if it is rasterised: diagnostics and tests.
    #[cfg(test)]
    pub(crate) fn cached_tile(&self, tx: u32, ty: u32) -> Option<Arc<[[f32; 4]]>> {
        self.tiles
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&(tx, ty))
            .and_then(|tile| tile.texels.get().cloned())
    }

    /// Number of tiles rasterised incrementally from a parent tile: tests.
    #[cfg(test)]
    pub(crate) fn incremental_tiles(&self) -> u64 {
        self.incremental_tiles.load(Ordering::Relaxed)
    }

    /// Number of tiles rasterised from the full term list: tests.
    #[cfg(test)]
    pub(crate) fn fallback_tiles(&self) -> u64 {
        self.fallback_tiles.load(Ordering::Relaxed)
    }

    /// Number of unconsumed parent tiles currently held: tests.
    #[cfg(test)]
    pub(crate) fn pending_parent_tiles(&self) -> usize {
        self.incremental.as_ref().map_or(0, |inc| {
            inc.parent_tiles
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len()
        })
    }

    /// Pre-warms every tile intersecting the device pixels `pixels`
    /// (`[left, top, right, bottom)`), outside any parallel row loop so
    /// each tile's rasterisation can fork across rayon workers.
    pub(crate) fn prepare_rect(
        &self,
        pixels: [i32; 4],
        origin: [f64; 2],
        scale: f32,
        box_size: Size,
    ) {
        if pixels[2] <= pixels[0] || pixels[3] <= pixels[1] {
            return;
        }
        let k = [
            f64::from(self.extent[0]) / f64::from(box_size.width) / f64::from(scale),
            f64::from(self.extent[1]) / f64::from(box_size.height) / f64::from(scale),
        ];
        // When a single device pixel spans more than an entire tile, sampling
        // touches only a sparse subset of tiles; skip dense pre-warming.
        if !k[0].is_finite()
            || !k[1].is_finite()
            || k[0] > f64::from(SNAPSHOT_TILE)
            || k[1] > f64::from(SNAPSHOT_TILE)
        {
            return;
        }
        let [x0, y0, x1, y1] = self.texels_for(pixels, origin, scale, box_size);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let (tx0, tx1) = (x0 / SNAPSHOT_TILE, (x1 - 1) / SNAPSHOT_TILE);
        let (ty0, ty1) = (y0 / SNAPSHOT_TILE, (y1 - 1) / SNAPSHOT_TILE);
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let _ = self.tile(tx, ty);
            }
        }
    }

    /// Tile `(tx, ty)`, rasterised now if it was not (or was freed), and
    /// stamped with the frame now.
    fn tile(&self, tx: u32, ty: u32) -> Arc<[[f32; 4]]> {
        let stamp = |tile: &Arc<Tile>| {
            tile.stamp
                .store(self.frame.load(Ordering::Relaxed), Ordering::Relaxed);
            Arc::clone(tile)
        };
        let cached = self
            .tiles
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&(tx, ty))
            .map(stamp);
        let tile = cached.unwrap_or_else(|| {
            let mut tiles = self.tiles.write().unwrap_or_else(PoisonError::into_inner);
            stamp(tiles.entry((tx, ty)).or_default())
        });
        Arc::clone(tile.texels.get_or_init(|| self.rasterize(tx, ty)))
    }

    /// Tile `(tx, ty)`'s texels: each the terms' colour box-filtered over
    /// the texel, with the evaluator the draws use, measured from the
    /// tile's centre, stored in full `f32` precision. (Texels are taken as
    /// square, `step[0]` logical pixels a side; they are, but for a box
    /// clamped to one texel or to `MAX_GRID`.)
    fn rasterize(&self, tx: u32, ty: u32) -> Arc<[[f32; 4]]> {
        #[cfg(test)]
        self.initializations.fetch_add(1, Ordering::Relaxed);
        let (x0, y0) = (
            tx.saturating_mul(SNAPSHOT_TILE).min(self.width),
            ty.saturating_mul(SNAPSHOT_TILE).min(self.height),
        );
        let (x1, y1) = (
            x0.saturating_add(SNAPSHOT_TILE).min(self.width),
            y0.saturating_add(SNAPSHOT_TILE).min(self.height),
        );
        let [sx, sy] = self.step;
        let reference = [
            f64::midpoint(f64::from(x0), f64::from(x1)).floor(),
            f64::midpoint(f64::from(y0), f64::from(y1)).floor(),
        ];
        let window = super::ramp::Window {
            reference: [reference[0] * sx, reference[1] * sy],
        };
        let inv_scale = sx as f32;
        let width = (x1 - x0) as usize;
        let expected_len = width * (y1 - y0) as usize;
        let mut texels = vec![[0.0_f32; 4]; expected_len];

        let parent_tile = self.incremental.as_ref().and_then(|inc| {
            let prev = inc
                .parent_tiles
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&(tx, ty))?;
            (prev.len() == expected_len).then_some((inc, prev))
        });

        if let Some((inc, prev_tile)) = parent_tile {
            #[cfg(test)]
            self.incremental_tiles.fetch_add(1, Ordering::Relaxed);
            let parent_weight = inc.parent_weight;
            if inc.added.is_empty() {
                run_tile_rows(&mut texels, width, |(row, out)| {
                    let base = row * width;
                    for (column, texel) in out.iter_mut().enumerate() {
                        *texel = prev_tile[base + column].map(|c| c * parent_weight);
                    }
                });
            } else {
                let mut store = super::ramp::Store::with_terms(inc.added.len());
                for (weight, resolved) in inc.added.iter() {
                    let ramp = resolved.baked_ramp(self.encoding);
                    store.push_ramp(ramp, *weight, &window, usize::MAX, 0);
                }
                run_tile_rows(&mut texels, width, |(row, out)| {
                    let j = f64::from(y0) + row as f64;
                    let base = row * width;
                    for (column, texel) in out.iter_mut().enumerate() {
                        let i = f64::from(x0) + column as f64;
                        let p_rel = [
                            (i + 0.5 - reference[0]) as f32,
                            (j + 0.5 - reference[1]) as f32,
                        ];
                        let (added_color, _) = store.color(p_rel, inv_scale, &mut |_| [0.0; 4]);
                        let prev = prev_tile[base + column];
                        *texel =
                            std::array::from_fn(|c| prev[c].mul_add(parent_weight, added_color[c]));
                    }
                });
            }
            return texels.into();
        }

        #[cfg(test)]
        self.fallback_tiles.fetch_add(1, Ordering::Relaxed);
        let terms = self.terms.get();
        let mut store = super::ramp::Store::with_terms(terms.len());
        for (weight, resolved) in terms.iter() {
            let ramp = resolved.baked_ramp(self.encoding);
            store.push_ramp(ramp, *weight, &window, usize::MAX, 0);
        }
        run_tile_rows(&mut texels, width, |(row, out)| {
            let j = f64::from(y0) + row as f64;
            for (column, texel) in out.iter_mut().enumerate() {
                let i = f64::from(x0) + column as f64;
                let p_rel = [
                    (i + 0.5 - reference[0]) as f32,
                    (j + 0.5 - reference[1]) as f32,
                ];
                let (color, _) = store.color(p_rel, inv_scale, &mut |_| [0.0; 4]);
                *texel = color;
            }
        });
        texels.into()
    }

    /// Unrounded `f32` texel `(x, y)` of the grid (within it).
    fn raw_texel(&self, cursor: &mut TileCursor, x: u32, y: u32) -> [f32; 4] {
        let (tx, ty) = (x / SNAPSHOT_TILE, y / SNAPSHOT_TILE);
        let frame = self.frame.load(Ordering::Relaxed);
        if cursor
            .current
            .as_ref()
            .is_none_or(|tile| tile.key != (tx, ty) || tile.frame != frame)
        {
            cursor.current = Some(CachedTile {
                key: (tx, ty),
                frame,
                texels: self.tile(tx, ty),
            });
        }
        let tile = &cursor.current.as_ref().expect("installed above").texels;
        let x0 = tx * SNAPSHOT_TILE;
        let width = x0.saturating_add(SNAPSHOT_TILE).min(self.width) - x0;
        tile[((y - ty * SNAPSHOT_TILE) * width + (x - x0)) as usize]
    }

    /// Texel `(x, y)` of the grid (within it), rounded to half floats to
    /// match the GPU's `Rgba16Float` texture sampling.
    fn texel(&self, cursor: &mut TileCursor, x: u32, y: u32) -> [f32; 4] {
        self.raw_texel(cursor, x, y).map(half)
    }

    /// The bilinear sample at `p` in a gradient box of `box_size` (logical
    /// pixels), clamped to the edge texels.
    #[cfg(test)]
    pub(crate) fn sample(&self, p: [f32; 2], box_size: Size) -> [f32; 4] {
        self.sample_texel(
            &mut TileCursor::default(),
            [
                f64::from(p[0]) / f64::from(box_size.width) * f64::from(self.extent[0]) - 0.5,
                f64::from(p[1]) / f64::from(box_size.height) * f64::from(self.extent[1]) - 0.5,
            ],
        )
    }

    /// The bilinear sample at device point `c` of a gradient box whose
    /// top-left corner is at device `origin` (`f64`, see
    /// [`Device::box_origin`](super::Device::box_origin)), `scale` device
    /// pixels per logical one, `box_size` logical. In `f64`: a texel index
    /// past 2^24, far into a large box, keeps its fraction. The shader samples the same, relative to the first texel it
    /// was given.
    pub(crate) fn sample_device(
        &self,
        cursor: &mut TileCursor,
        c: [f64; 2],
        origin: [f64; 2],
        scale: f32,
        box_size: Size,
    ) -> [f32; 4] {
        let k = [
            f64::from(self.extent[0]) / f64::from(box_size.width) / f64::from(scale),
            f64::from(self.extent[1]) / f64::from(box_size.height) / f64::from(scale),
        ];
        self.sample_texel(
            cursor,
            [
                (c[0] - origin[0]) * k[0] - 0.5,
                (c[1] - origin[1]) * k[1] - 0.5,
            ],
        )
    }

    /// Where a draw at `scale` of a gradient box of `box_size` (logical)
    /// whose corner is at device `box_origin`, measured from the device
    /// point `reference`, samples the grid: texel coordinates
    /// `p · k + offset` of a device offset `p` from the reference (texel
    /// `(i, j)`'s centre at `(i, j)`; the raster stretched over the box).
    pub(crate) fn placement(
        &self,
        box_size: Size,
        scale: f64,
        box_origin: [f64; 2],
        reference: [f64; 2],
    ) -> ([f32; 2], [f32; 2]) {
        let k = [
            f64::from(self.extent[0]) / f64::from(box_size.width) / scale,
            f64::from(self.extent[1]) / f64::from(box_size.height) / scale,
        ];
        (
            k.map(|v| v as f32),
            [0, 1].map(|i| ((reference[i] - box_origin[i]) * k[i] - 0.5) as f32),
        )
    }

    /// The bilinear sample at texel coordinates `[u, v]` (texel `(i, j)`'s
    /// centre at `(i, j)`), clamped to the edge texels.
    #[allow(clippy::many_single_char_names)] // the four texels, their weights
    pub(crate) fn sample_texel(&self, cursor: &mut TileCursor, [u, v]: [f64; 2]) -> [f32; 4] {
        let (x0, y0) = (u.floor(), v.floor());
        let (fx, fy) = ((u - x0) as f32, (v - y0) as f32);
        let mut at = |x: f64, y: f64| {
            let x = (x as i64).clamp(0, i64::from(self.width) - 1) as u32;
            let y = (y as i64).clamp(0, i64::from(self.height) - 1) as u32;
            self.texel(cursor, x, y)
        };
        let (a, b, c, d) = (
            at(x0, y0),
            at(x0 + 1.0, y0),
            at(x0, y0 + 1.0),
            at(x0 + 1.0, y0 + 1.0),
        );
        std::array::from_fn(|k| {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bottom = c[k] + (d[k] - c[k]) * fx;
            top + (bottom - top) * fy
        })
    }

    /// The texels a draw over the device pixels `pixels` of a gradient box
    /// at `origin` (device pixels, `f64`) and `scale`, `box_size` logical,
    /// samples — bilinear neighbours included —, as `[x0, y0, x1, y1)` of
    /// the grid. In `f64`, as [`sample_device`](Self::sample_device): the
    /// indices far into a large box are exact.
    pub(crate) fn texels_for(
        &self,
        pixels: [i32; 4],
        origin: [f64; 2],
        scale: f32,
        box_size: Size,
    ) -> [u32; 4] {
        let to_texel = |d: i32, o: f64, extent: f32, side: f32| {
            (f64::from(d) - o) / f64::from(scale) / f64::from(side) * f64::from(extent) - 0.5
        };
        let clamp = |v: f64, top: u32| (v.max(0.0) as u32).min(top.saturating_sub(1));
        let x0 = to_texel(pixels[0], origin[0], self.extent[0], box_size.width).floor();
        let x1 = to_texel(pixels[2], origin[0], self.extent[0], box_size.width).floor() + 1.0;
        let y0 = to_texel(pixels[1], origin[1], self.extent[1], box_size.height).floor();
        let y1 = to_texel(pixels[3], origin[1], self.extent[1], box_size.height).floor() + 1.0;
        [
            clamp(x0, self.width),
            clamp(y0, self.height),
            clamp(x1, self.width) + 1,
            clamp(y1, self.height) + 1,
        ]
    }

    /// The texels of `rect` (`[x0, y0, x1, y1)` of the grid) as half-float
    /// bits, row by row, for an `Rgba16Float` texture.
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    pub(crate) fn half_bits(&self, rect: [u32; 4]) -> Vec<u16> {
        let [x0, y0, x1, y1] = rect;
        if x1 <= x0 || y1 <= y0 {
            return Vec::new();
        }
        let rect_w = (x1 - x0) as usize;
        let rect_h = (y1 - y0) as usize;
        let mut out = vec![0_u16; rect_w * rect_h * 4];
        let (tx0, tx1) = (x0 / SNAPSHOT_TILE, (x1 - 1) / SNAPSHOT_TILE);
        let (ty0, ty1) = (y0 / SNAPSHOT_TILE, (y1 - 1) / SNAPSHOT_TILE);
        for ty in ty0..=ty1 {
            let tile_y0 = ty * SNAPSHOT_TILE;
            let ry0 = y0.max(tile_y0);
            let ry1 = y1.min(tile_y0.saturating_add(SNAPSHOT_TILE).min(self.height));
            for tx in tx0..=tx1 {
                let tile = self.tile(tx, ty);
                let tile_x0 = tx * SNAPSHOT_TILE;
                let tile_x1 = tile_x0.saturating_add(SNAPSHOT_TILE).min(self.width);
                let tile_w = (tile_x1 - tile_x0) as usize;
                let rx0 = x0.max(tile_x0);
                let rx1 = x1.min(tile_x1);
                let span = (rx1 - rx0) as usize;
                let src_col = (rx0 - tile_x0) as usize;
                let dst_col = (rx0 - x0) as usize;
                for y in ry0..ry1 {
                    let src_start = (y - tile_y0) as usize * tile_w + src_col;
                    let dst_start = ((y - y0) as usize * rect_w + dst_col) * 4;
                    let src = &tile[src_start..src_start + span];
                    let dst = &mut out[dst_start..dst_start + span * 4];
                    for (texel, chunk) in src.iter().zip(dst.as_chunks_mut::<4>().0) {
                        *chunk = texel.map(half_bits);
                    }
                }
            }
        }
        out
    }

    /// Samples `shown` (`[x0, y0, x1, y1)` device pixels) into a
    /// `tex_w × tex_h` half-float buffer via [`Self::sample_device`], used
    /// when a shrunk snapshot's grid rect exceeds the GPU's texture limit.
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    pub(crate) fn half_bits_sampled(
        &self,
        shown: [i32; 4],
        origin: [f64; 2],
        scale: f32,
        box_size: Size,
        tex_w: u32,
        tex_h: u32,
    ) -> Vec<u16> {
        let shown_w = f64::from((shown[2] - shown[0]).max(1));
        let shown_h = f64::from((shown[3] - shown[1]).max(1));
        let sx = shown_w / f64::from(tex_w);
        let sy = shown_h / f64::from(tex_h);
        let mut out = Vec::with_capacity((tex_w * tex_h * 4) as usize);
        let mut cursor = TileCursor::default();
        for y in 0..tex_h {
            let py = f64::from(shown[1]) + (f64::from(y) + 0.5) * sy;
            for x in 0..tex_w {
                let px = f64::from(shown[0]) + (f64::from(x) + 0.5) * sx;
                let c = self.sample_device(&mut cursor, [px, py], origin, scale, box_size);
                out.extend(c.map(half_bits));
            }
        }
        out
    }
}

/// `v` rounded to the nearest half float (ties to even), as an `f32`.
pub(crate) fn half(v: f32) -> f32 {
    half_value(half_bits(v))
}

/// The half-float bits nearest `v` (ties to even; overflow to infinity).
pub(crate) fn half_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = i32::try_from((bits >> 23) & 0xff).unwrap_or(0);
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        // Infinity or NaN.
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let e = exponent - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal (or zero): shift the full significand into place.
        if e < -10 {
            return sign;
        }
        let m = mantissa | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rest = m & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let round = rest > halfway || (rest == halfway && half & 1 == 1);
        return sign | (half + u32::from(round)) as u16;
    }
    let half = ((e as u32) << 10) | (mantissa >> 13);
    let rest = mantissa & 0x1fff;
    let round = rest > 0x1000 || (rest == 0x1000 && half & 1 == 1);
    // A carry out of the mantissa rounds the exponent up, as it should.
    sign | (half + u32::from(round)) as u16
}

/// The value of half-float `bits`.
pub(crate) fn half_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        0x1f => {
            if mantissa == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A resize stretches the raster made at the first draw: the same
    /// texels, sampled at the same share of the box.
    #[test]
    fn a_resized_box_samples_the_same_raster_stretched() {
        use iced_animate::gradient::{Gradient, GradientMix, MixTerm};
        use iced_core::{Color, Degrees};
        let g = Gradient::linear(Degrees(30.0))
            .stop(Color::from_rgb(1.0, 0.0, 0.0))
            .stop(Color::from_rgb(0.0, 0.0, 1.0));
        let mix = GradientMix::frozen([(1.0, g)]);
        let MixTerm::Snapshot(snapshot) = &mix.terms()[0].1 else {
            panic!("a snapshot")
        };
        let small = Size::new(40.0, 20.0);
        let raster = SnapshotRaster::new(snapshot, small).unwrap();
        let grid = raster.grid(1.0, Encoding::Srgb);
        assert_eq!((grid.width, grid.height), (40, 20));
        let large = Size::new(100.0, 50.0);
        for p in [[3.0, 4.0], [20.5, 10.5], [39.0, 19.0]] {
            let q = [p[0] * 2.5, p[1] * 2.5];
            assert_eq!(grid.sample(p, small), grid.sample(q, large));
        }
        // The same scale again: the same raster, not a new one.
        assert!(Arc::ptr_eq(&grid, &raster.grid(1.0, Encoding::Srgb)));
    }

    /// A frozen gradient of one-pixel stripes over `size`.
    fn striped(size: Size) -> SnapshotRaster {
        use iced_animate::gradient::{Gradient, GradientMix, LineOffset, MixTerm, Side};
        use iced_core::Color;
        let g = Gradient::linear(Side::Right)
            .stop_at(Color::BLACK, LineOffset::px(0.0))
            .stop_at(Color::BLACK, LineOffset::px(1.0))
            .stop_at(Color::WHITE, LineOffset::px(1.0))
            .stop_at(Color::WHITE, LineOffset::px(2.0))
            .with_repeating(true);
        let mix = GradientMix::frozen([(1.0, g)]);
        let MixTerm::Snapshot(snapshot) = &mix.terms()[0].1 else {
            panic!("a snapshot")
        };
        SnapshotRaster::new(snapshot, size).unwrap()
    }

    #[test]
    fn parallel_chunks_rasterize_each_resident_tile_once() {
        use crate::gradient::GradientPaint;
        use iced_core::{Point, Rectangle};
        let size = Size::new(270.0, 129.0);
        let raster = Arc::new(striped(size));
        let grid = raster.grid(1.0, Encoding::Srgb);
        let paint = GradientPaint::mixed(
            Arc::from([(1.0, PaintTerm::Snapshot(raster))]),
            Rectangle::new(Point::ORIGIN, size),
        )
        .with_corners(7.0);
        let device = paint.device(1.0, [0.25, 0.25]).unwrap();
        let render = |workers| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| device.shade_rect(paint.terms(), device.pixels, Encoding::Srgb))
        };

        let expected = render(1);
        assert_eq!(grid.initializations.load(Ordering::Relaxed), 2);
        grid.boundary();
        grid.boundary();
        assert!(grid.cached_tile(0, 0).is_none());

        assert_eq!(render(8), expected);
        assert_eq!(grid.initializations.load(Ordering::Relaxed), 4);
        grid.boundary();
        assert_eq!(render(8), expected);
        assert_eq!(grid.initializations.load(Ordering::Relaxed), 4);
    }

    /// Tiles left unused for a whole frame are freed at the frame boundary
    /// after it (the `TextureCache` rule); one used in the frame that ends
    /// stays; sampled again, a freed tile is rasterised again, the same
    /// bytes.
    #[test]
    fn unused_tiles_are_freed_and_come_back_identical() {
        let size = Size::new(600.0, 4.0);
        let raster = striped(size);
        // Not registered: no other test's frame boundary reaches it.
        let grid = raster.detached_grid(1.0);
        let (near, far) = ([3.5, 2.0], [450.5, 2.0]);
        let before = (grid.sample(near, size), grid.sample(far, size));
        let tile = grid.cached_tile(0, 0).expect("rasterised when sampled");
        let bytes_before = grid.half_bits([0, 0, 600, 4]);
        // The frame they were used in ends: kept.
        grid.boundary();
        assert!(Arc::ptr_eq(&grid.cached_tile(0, 0).expect("kept"), &tile));
        // Used again in this frame (only the far one): it stays, the near
        // one goes at the next boundary.
        let _ = grid.sample(far, size);
        grid.boundary();
        assert!(
            grid.cached_tile(0, 0).is_none(),
            "unused for a frame: freed"
        );
        assert!(grid.cached_tile(1, 0).is_some(), "used: kept");
        grid.boundary();
        assert!(grid.cached_tile(1, 0).is_none(), "then unused: freed");
        // Sampled again: rasterised again, identical.
        let after = (grid.sample(near, size), grid.sample(far, size));
        assert_eq!(after, before);
        let again = grid.cached_tile(0, 0).expect("rasterised again");
        assert!(!Arc::ptr_eq(&again, &tile), "a new tile");
        assert_eq!(&*again, &*tile, "the same texels");
        assert_eq!(grid.half_bits([0, 0, 600, 4]), bytes_before);
    }

    #[test]
    fn half_floats_round_to_nearest_even() {
        for v in [
            0.0,
            1.0,
            0.5,
            0.333_333,
            1e-5,
            6.1e-5,
            65504.0,
            1e-8,
            0.999_9,
            2.0 / 3.0,
        ] {
            let h = half(v);
            // Within half an ulp of a half float.
            let ulp = if v.abs() < 6.103_515_6e-5 {
                2f32.powi(-24)
            } else {
                2f32.powi(v.abs().log2().floor() as i32 - 10)
            };
            assert!((h - v).abs() <= 0.5 * ulp + 1e-12, "{v} → {h}");
            assert_eq!(half(h), h, "idempotent");
        }
        assert_eq!(half_bits(1.0), 0x3c00);
        assert_eq!(half_bits(-2.0), 0xc000);
        assert_eq!(half_bits(1e9), 0x7c00);
    }

    /// Distinct, mutually non-corresponding gradients cycling linear, radial,
    /// and conic shapes with coprime stop counts (`lcm(3, 7) = 21 > 8`), so
    /// every retarget adds a new cross-fade term.
    fn distinct_retarget_gradient(frame: u32) -> Gradient {
        use iced_animate::gradient::{CircleSize, Extent, LineOffset, Position, RadialShape};
        use iced_animate::values::LengthPercentage;
        use iced_core::{Color, Degrees};

        let n = 2 + (frame % 7) as usize;
        let base = match frame % 3 {
            0 => Gradient::linear(Degrees(((frame * 37) % 360) as f32)),
            1 => Gradient::radial(
                RadialShape::circle(CircleSize::Extent(Extent::FarthestCorner)).with_center(
                    Position::new(
                        LengthPercentage::fraction(0.2 + 0.6 * ((frame * 13) % 100) as f32 / 100.0),
                        LengthPercentage::fraction(0.2 + 0.6 * ((frame * 29) % 100) as f32 / 100.0),
                    ),
                ),
            ),
            _ => Gradient::conic(
                Degrees(((frame * 53) % 360) as f32),
                Position::new(
                    LengthPercentage::fraction(0.25 + 0.5 * ((frame * 19) % 100) as f32 / 100.0),
                    LengthPercentage::fraction(0.25 + 0.5 * ((frame * 31) % 100) as f32 / 100.0),
                ),
            ),
        };
        (0..n).fold(base, |g, j| {
            let color = Color::from_rgba(
                ((frame * 47 + j as u32 * 31) % 251) as f32 / 250.0,
                ((frame * 71 + j as u32 * 17) % 251) as f32 / 250.0,
                j as f32 / (n - 1) as f32,
                0.35 + 0.65 * ((frame + j as u32) % 7) as f32 / 6.0,
            );
            let offset = if j == 1 && n > 2 {
                LineOffset::from(LengthPercentage::px(29.0))
            } else {
                LineOffset::fraction(j as f32 / (n - 1) as f32)
            };
            g.stop_at(color, offset)
        })
    }

    const PROBE_STRIDE: usize = 8;
    const PROBE_DIM: usize = 256 / PROBE_STRIDE;

    /// Advances the `f64` running probe oracle by one incremental fold and
    /// returns the maximum channel deviation against `tile`.
    fn advance_probe_oracle(
        oracle: &mut [[f64; 4]],
        tile: &[[f32; 4]],
        size: Size,
        encoding: Encoding,
        parent_weight: f32,
        added: &[(f32, Gradient)],
    ) -> f64 {
        let window = super::super::ramp::Window {
            reference: [128.0, 128.0],
        };
        let mut store = super::super::ramp::Store::with_terms(added.len());
        for (w, g) in added {
            let resolved = g.resolve(size).expect("added gradient resolves");
            store.push_ramp(resolved.baked_ramp(encoding), *w, &window, usize::MAX, 0);
        }
        let mut max_err = 0.0_f64;
        for py in 0..PROBE_DIM {
            let y = py * PROBE_STRIDE + 3;
            for px in 0..PROBE_DIM {
                let x = px * PROBE_STRIDE + 3;
                let p_rel = [x as f32 + 0.5 - 128.0, y as f32 + 0.5 - 128.0];
                let (added_color, _) = store.color(p_rel, 1.0, &mut |_| [0.0; 4]);
                let pixel = &mut oracle[py * PROBE_DIM + px];
                for c in 0..4 {
                    pixel[c] = pixel[c] * f64::from(parent_weight) + f64::from(added_color[c]);
                    max_err = max_err.max((f64::from(tile[y * 256 + x][c]) - pixel[c]).abs());
                }
            }
        }
        max_err
    }

    /// Checks final tile accuracy against both the exact `f64` running oracle
    /// and a fresh full-terms `SnapshotRaster::new` reference, plus exact
    /// bit-for-bit `half_bits` packing.
    fn assert_final_tile_accuracy(
        snapshot: &Snapshot,
        grid: &Grid,
        oracle: &[[f64; 4]],
        size: Size,
        encoding: Encoding,
    ) {
        let final_tile = grid.cached_tile(0, 0).expect("final tile resident");
        let mut max_oracle_error = 0.0_f64;
        for py in 0..PROBE_DIM {
            let y = py * PROBE_STRIDE + 3;
            for px in 0..PROBE_DIM {
                let got = final_tile[y * 256 + px * PROBE_STRIDE + 3];
                let want = oracle[py * PROBE_DIM + px];
                for c in 0..4 {
                    max_oracle_error = max_oracle_error.max((f64::from(got[c]) - want[c]).abs());
                }
            }
        }
        assert!(max_oracle_error < 1e-4, "max_error={max_oracle_error}");

        let reference_raster = SnapshotRaster::new(snapshot, size).expect("reference");
        let reference_grid = reference_raster.grid(1.0, encoding);
        let _ = reference_grid.half_bits([0, 0, 256, 256]);
        let reference_tile = reference_grid
            .cached_tile(0, 0)
            .expect("reference tile resident");
        let (mut max_ref_error, mut sq_ref_error, mut channels) = (0.0_f64, 0.0_f64, 0_u64);
        for (got, want) in final_tile.iter().zip(reference_tile.iter()) {
            for c in 0..4 {
                let diff = (f64::from(got[c]) - f64::from(want[c])).abs();
                max_ref_error = max_ref_error.max(diff);
                sq_ref_error += diff * diff;
                channels += 1;
            }
        }
        let rms_ref_error = (sq_ref_error / channels as f64).sqrt();
        assert!(max_ref_error < 4.0 / 255.0, "max_ref_error={max_ref_error}");
        assert!(rms_ref_error < 1.0 / 255.0, "rms_ref_error={rms_ref_error}");

        let packed = grid.half_bits([17, 29, 241, 213]);
        let mut cursor = TileCursor::default();
        let mut expected = Vec::with_capacity(packed.len());
        for y in 29..213 {
            for x in 17..241 {
                expected.extend(grid.raw_texel(&mut cursor, x, y).map(half_bits));
            }
        }
        assert_eq!(packed, expected);
    }

    /// Continuous 300-frame retargeting across incompatible linear/radial/conic
    /// gradients uses incremental parent-tile compositing on every steady-state
    /// frame without ever resolving the 256-term fallback list, keeps full
    /// `f32` precision with zero `f16` drift against the exact running pixel
    /// oracle, agrees with a fresh full-terms rasterisation, and clears parent
    /// tiles on `boundary()`.
    #[test]
    fn continuous_retargeting_composites_incrementally_without_drift() {
        use std::time::Duration;

        use iced_animate::gradient::MixTerm;
        use iced_animate::{Curve, Motion, MotionKey, SpringParams};
        use iced_core::time::Instant;

        let size = Size::new(256.0, 256.0);
        let encoding = Encoding::Linear;
        let motion = Motion::new();
        let key = MotionKey::unique();
        let curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(500)));
        let state = super::super::State::default();
        let start = Instant::now();

        let mut oracle: Option<Vec<[f64; 4]>> = None;
        let mut incremental_frames = 0_u32;
        let mut last_snapshot: Option<Snapshot> = None;
        let mut last_grid: Option<Arc<Grid>> = None;

        for frame in 0_u32..300 {
            let handle = motion.to(key, &curve, distinct_retarget_gradient(frame));
            let _ = motion.tick(start + Duration::from_millis(16 * u64::from(frame)));
            let mix = handle.get();
            let resolved_terms = state.resolve(&mix, size).expect("resolvable mix");

            let snapshot_pair = mix.terms().iter().zip(resolved_terms.iter()).find_map(
                |((_, mix_term), (_, paint_term))| match (mix_term, paint_term) {
                    (MixTerm::Snapshot(snapshot), PaintTerm::Snapshot(raster)) => {
                        Some((snapshot, raster))
                    }
                    _ => None,
                },
            );

            if let Some((snapshot, raster)) = snapshot_pair {
                let grid = raster.grid(1.0, encoding);
                let bits = grid.half_bits([0, 0, 256, 256]);
                assert_eq!(bits.len(), 256 * 256 * 4);

                let tile = grid.cached_tile(0, 0).expect("tile (0, 0) resident");
                if last_snapshot.as_ref().map(Snapshot::id) != Some(snapshot.id()) {
                    if let Some((parent_id, parent_weight, added)) = snapshot.parent() {
                        incremental_frames += 1;
                        assert_eq!(last_snapshot.as_ref().map(Snapshot::id), Some(parent_id));
                        assert_eq!(grid.incremental_tiles(), 1);
                        assert_eq!(grid.fallback_tiles(), 0);
                        assert!(!raster.terms_resolved());
                        let oracle_pixels = oracle
                            .as_mut()
                            .expect("oracle initialised on first snapshot");
                        let err = advance_probe_oracle(
                            oracle_pixels,
                            &tile,
                            size,
                            encoding,
                            parent_weight,
                            added,
                        );
                        assert!(err < 1e-4, "frame {frame}: oracle drift {err}");
                    } else {
                        let slice: &[[f32; 4]] = &tile;
                        oracle = Some(
                            (0..PROBE_DIM)
                                .flat_map(|py| {
                                    let y = py * PROBE_STRIDE + 3;
                                    (0..PROBE_DIM).map(move |px| {
                                        slice[y * 256 + px * PROBE_STRIDE + 3].map(f64::from)
                                    })
                                })
                                .collect(),
                        );
                    }
                }

                grid.boundary();
                assert_eq!(grid.pending_parent_tiles(), 0);
                last_snapshot = Some(snapshot.clone());
                last_grid = Some(grid);
            }

            motion.end_build();
            motion.collect();
        }

        assert!(incremental_frames >= 200);
        assert_final_tile_accuracy(
            &last_snapshot.expect("final snapshot"),
            &last_grid.expect("final grid"),
            &oracle.expect("oracle populated"),
            size,
            encoding,
        );
    }

    /// Verifies fallback paths when an incremental snapshot encounters an
    /// uncached tile, a scale change, unconsumed parent tiles across a frame
    /// boundary, or a box resize.
    #[test]
    fn incremental_snapshot_fallbacks_handle_uncached_tiles_scale_and_resize() {
        use std::time::Duration;

        use iced_animate::gradient::MixTerm;
        use iced_animate::{Curve, Motion, MotionKey, SpringParams};
        use iced_core::time::Instant;

        let size = Size::new(512.0, 64.0);
        let encoding = Encoding::Linear;
        let motion = Motion::new();
        let key = MotionKey::unique();
        let curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(500)));
        let state = super::super::State::default();
        let start = Instant::now();

        let step = |frame: u32, box_size: Size| {
            let handle = motion.to(key, &curve, distinct_retarget_gradient(frame));
            let _ = motion.tick(start + Duration::from_millis(16 * u64::from(frame)));
            let mix = handle.get();
            let terms = state.resolve(&mix, box_size).expect("resolvable");
            let snapshot_pair = mix.terms().iter().zip(terms.iter()).find_map(
                |((_, mix_term), (_, paint_term))| match (mix_term, paint_term) {
                    (MixTerm::Snapshot(snapshot), PaintTerm::Snapshot(raster)) => {
                        Some((snapshot.clone(), Arc::clone(raster)))
                    }
                    _ => None,
                },
            );
            motion.end_build();
            motion.collect();
            snapshot_pair
        };

        // Run until snapshots are active, sampling ONLY tile (0, 0).
        for frame in 0_u32..11 {
            if let Some((_, raster)) = step(frame, size) {
                let grid = raster.grid(1.0, encoding);
                let _ = grid.half_bits([0, 0, 256, 64]);
                grid.boundary();
            }
        }

        // Frame 11: tile (0, 0) composites incrementally; uncached tile (1, 0)
        // falls back cleanly to lazy full-terms rasterisation and matches a
        // fresh `SnapshotRaster::new`.
        let (snap11, raster11) = step(11, size).expect("snapshot on frame 11");
        let grid11 = raster11.grid(1.0, encoding);
        let _ = grid11.half_bits([0, 0, 256, 64]);
        assert_eq!(grid11.incremental_tiles(), 1);
        assert_eq!(grid11.fallback_tiles(), 0);
        assert!(!raster11.terms_resolved());

        let tile1_bits = grid11.half_bits([256, 0, 512, 64]);
        assert_eq!(grid11.fallback_tiles(), 1);
        assert!(raster11.terms_resolved());
        let ref11 = SnapshotRaster::new(&snap11, size).expect("ref11");
        assert_eq!(
            tile1_bits,
            ref11.grid(1.0, encoding).half_bits([256, 0, 512, 64])
        );
        grid11.boundary();

        // Frame 12: parent now holds both (0, 0) and (1, 0). Sampling only
        // (0, 0) leaves (1, 0) pending until `boundary()` clears it.
        let (snap12, raster12) = step(12, size).expect("snapshot on frame 12");
        let grid12 = raster12.grid(1.0, encoding);
        assert_eq!(grid12.pending_parent_tiles(), 2);
        let _ = grid12.half_bits([0, 0, 256, 64]);
        assert_eq!(grid12.incremental_tiles(), 1);
        assert_eq!(grid12.pending_parent_tiles(), 1);
        grid12.boundary();
        assert_eq!(grid12.pending_parent_tiles(), 0);

        // Scale change on frame 12: rebuilds grid at scale 2.0 via full terms.
        let grid12_2x = raster12.grid(2.0, encoding);
        let scaled_bits = grid12_2x.half_bits([0, 0, 256, 128]);
        assert_eq!(grid12_2x.incremental_tiles(), 0);
        assert_eq!(grid12_2x.fallback_tiles(), 1);
        let ref12 = SnapshotRaster::new(&snap12, size).expect("ref12");
        assert_eq!(
            scaled_bits,
            ref12.grid(2.0, encoding).half_bits([0, 0, 256, 128])
        );

        // Frame 13: box resize misses parent size and falls back cleanly.
        let resized = Size::new(300.0, 64.0);
        let (_, raster13) = step(13, resized).expect("snapshot on frame 13");
        assert_eq!(raster13.size(), resized);
        assert!(raster13.terms_resolved());
    }
}
