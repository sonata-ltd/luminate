//! Cross-fades of gradents (CSS Images 4 §7.1, as animated gradients use
//! them) and the snapshots that bound them (N3): what a paint's terms are,
//! and how a snapshot is rasterised once and sampled.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use iced_animate::gradient::{Encoding, Resolved, Snapshot};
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

/// A snapshot's gradients, resolved for the gradient box they were frozen
/// in, and the raster made of them: one texel per device pixel over that
/// box (at the scale of the first draw), premultiplied, rounded to half
/// floats (the GPU's `Rgba16Float`), however large the box — in tiles,
/// each rasterised the first time something samples it, so only what is
/// shown costs memory and time. Later draws sample it bilinearly, stretched
/// over the box as it is then: a resize rescales it, never recomputes it.
/// Only a change of the display's scale factor rasterises it again, at the
/// new scale.
#[derive(Debug)]
pub(crate) struct SnapshotRaster {
    pub(crate) id: u64,
    /// The gradient box it was frozen in, logical pixels.
    size: Size,
    terms: Arc<Vec<(f32, Resolved)>>,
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
    terms: Arc<Vec<(f32, Resolved)>>,
    encoding: Encoding,
    /// Premultiplied texels, each channel exactly a half float, by tile,
    /// each with the frame it was last sampled in.
    tiles: std::sync::RwLock<Tiles>,
    /// The frame (counted in frame boundaries) sampling happens in now.
    frame: AtomicU64,
    #[cfg(test)]
    initializations: AtomicU64,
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
            terms: Arc::new(terms),
            grid: Mutex::new(None),
        })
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
        Grid {
            width: extent[0].ceil() as u32,
            height: extent[1].ceil() as u32,
            extent,
            step: [
                f64::from(self.size.width) / f64::from(extent[0]),
                f64::from(self.size.height) / f64::from(extent[1]),
            ],
            terms: Arc::clone(&self.terms),
            encoding,
            tiles: std::sync::RwLock::new(std::collections::HashMap::new()),
            frame: AtomicU64::new(0),
            #[cfg(test)]
            initializations: AtomicU64::new(0),
        }
    }

    /// A grid no frame boundary reaches but its own `boundary`: for tests.
    #[cfg(test)]
    pub(crate) fn detached_grid(&self, scale: f32) -> Grid {
        self.make_grid(scale, Encoding::Srgb)
    }
}

impl Grid {
    /// The frame boundary for this grid: frees the tiles not sampled since
    /// the boundary before (throughout the frame that just ended).
    pub(crate) fn boundary(&self) {
        let mut tiles = self.tiles.write().unwrap_or_else(PoisonError::into_inner);
        let ended = self.frame.fetch_add(1, Ordering::Relaxed);
        tiles.retain(|_, tile| {
            Arc::strong_count(tile) > 1 || tile.stamp.load(Ordering::Relaxed) >= ended
        });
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
    /// tile's centre. (Texels are taken as square, `step[0]` logical
    /// pixels a side; they are, but for a box clamped to one texel or to
    /// `MAX_GRID`.)
    fn rasterize(&self, tx: u32, ty: u32) -> Arc<[[f32; 4]]> {
        use rayon::prelude::*;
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
        let mut store = super::ramp::Store::with_terms(self.terms.len());
        for (weight, resolved) in self.terms.iter() {
            let ramp = resolved.baked_ramp(self.encoding);
            store.push_ramp(ramp, *weight, &window, usize::MAX, 0);
        }
        let inv_scale = sx as f32;
        let width = (x1 - x0) as usize;
        let mut texels = vec![[0.0_f32; 4]; width * (y1 - y0) as usize];
        let rasterize_row = |(row, out): (usize, &mut [[f32; 4]])| {
            let j = f64::from(y0) + row as f64;
            for (column, texel) in out.iter_mut().enumerate() {
                let i = f64::from(x0) + column as f64;
                let p_rel = [
                    (i + 0.5 - reference[0]) as f32,
                    (j + 0.5 - reference[1]) as f32,
                ];
                let (color, _) = store.color(p_rel, inv_scale, &mut |_| [0.0; 4]);
                *texel = color.map(half);
            }
        };
        // This runs inside the tile's `OnceLock` initialisation. On a rayon
        // worker (the rows of a parallel `shade_rect`), forking here would
        // let the worker steal another row while it waits, and that row can
        // ask for this same tile: a re-entrant initialisation, which
        // deadlocks. So the rows fork only when the caller is not a worker.
        if rayon::current_thread_index().is_some() {
            texels
                .chunks_mut(width.max(1))
                .enumerate()
                .for_each(rasterize_row);
        } else {
            texels
                .par_chunks_mut(width.max(1))
                .enumerate()
                .for_each(rasterize_row);
        }
        texels.into()
    }

    /// Texel `(x, y)` of the grid (within it).
    fn texel(&self, cursor: &mut TileCursor, x: u32, y: u32) -> [f32; 4] {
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

    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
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
        let mut out = Vec::with_capacity(((rect[2] - rect[0]) * (rect[3] - rect[1]) * 4) as usize);
        let mut cursor = TileCursor::default();
        for y in rect[1]..rect[3] {
            for x in rect[0]..rect[2] {
                out.extend(self.texel(&mut cursor, x, y).map(half_bits));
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
}
