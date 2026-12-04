//! The software backend's composite: a cached texture resampled under a full
//! affine or projective map into a raster aligned with the device-pixel
//! grid.
//!
//! `iced_tiny_skia` cannot draw this itself. Its image path drops every
//! cross term of a transformation, has no bicubic kernel and draws pixmaps
//! without anti-aliasing, so a rotated, skewed or mirrored composite, or a
//! Catmull-Rom one, is resampled here and handed to it as an image that
//! lands one texel per device pixel. The arithmetic is the composite
//! shader's (`shader/composite.wgsl`) in Rust — the same kernels, the same
//! clamping, the same edge and corner ramps — so the two backends agree;
//! keep them in step.
//!
//! Nothing here touches a renderer: the kernels and the raster loop are
//! plain functions over byte slices, tested below.

use iced_animate::transform::{Affine, Homography};
use iced_core::{Point, Rectangle, Size};

use crate::filter::FilterQuality;

thread_local! {
    /// D71/D77 phase 2: whether the software composite's coverage is the
    /// EXACT pixel area (`coverage`'s certified core, one quantisation of
    /// the exact value) instead of the centre ramps. Enabled by default;
    /// `testing::exact_coverage` retains explicit legacy comparisons.
    static EXACT_COVERAGE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Turns the exact software coverage on or off on this thread.
pub(crate) fn set_exact_coverage(on: bool) {
    EXACT_COVERAGE.with(|e| e.set(on));
}

fn exact_coverage() -> bool {
    EXACT_COVERAGE.with(std::cell::Cell::get)
}

pub(crate) fn exact_coverage_enabled() -> bool {
    exact_coverage()
}

/// The reconstruction kernel a resample runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kernel {
    /// The texel the point falls in, transparent outside the grid: a
    /// nearest read (D45; `Composite::nearest`), never picked by
    /// [`Kernel::for_filter`].
    Nearest,
    /// One bilinear tap, as a GPU sampler's.
    Bilinear,
    /// Catmull-Rom (B = 0, C = ½), as `reconstruct` in the shader.
    CatmullRom,
}

impl Kernel {
    /// The kernel `filter` composites with: the GPU's, whatever the map.
    ///
    /// [`FilterQuality::Snap`] reads the nearest texel under any map, as
    /// the GPU's `Snap` does (D45, D54): an automatic `Snap` is resolved to
    /// `Bilinear` before a composite is built
    /// (`TextureRenderer::read_quality`), so only an explicit one gets here.
    pub(crate) fn for_filter(filter: FilterQuality) -> Self {
        match filter {
            FilterQuality::CatmullRom => Self::CatmullRom,
            FilterQuality::Bilinear => Self::Bilinear,
            FilterQuality::Snap => Self::Nearest,
        }
    }
}

/// A texture to read: premultiplied, four bytes per texel, rows packed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Texels<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) size: Size<u32>,
}

impl Texels<'_> {
    /// [`sample`](Self::sample) of a texture that is a window of a larger
    /// grid — a tile of a layer: `(x, y)` in texels of the grid, which is
    /// `grid` texels in size, and the texture's first texel at `offset` in
    /// it. The weights come from the grid's coordinate and the clamps from
    /// its edges, so every tile, and the layer in one texture, compute the
    /// same weights for the same point; only which texture holds a texel
    /// differs.
    pub(crate) fn sample_window(
        &self,
        kernel: Kernel,
        x: f32,
        y: f32,
        offset: (i64, i64),
        grid: (f32, f32),
    ) -> [f32; 4] {
        self.sample_in(kernel, x, y, offset, Some(grid))
    }

    /// [`sample_window`](Self::sample_window), its bilinear tap clamped to
    /// the grid's edges only with `grid` (`None`: the texture is read past
    /// them as it was recorded there, its gutter, as a composite with a
    /// [`Cut`](crate::geometry::Cut) reads it).
    pub(crate) fn sample_in(
        &self,
        kernel: Kernel,
        x: f32,
        y: f32,
        offset: (i64, i64),
        grid: Option<(f32, f32)>,
    ) -> [f32; 4] {
        self.sample_in_domain(kernel, x, y, offset, grid, (0, 0))
    }

    #[cfg(feature = "tiny-skia")]
    pub(crate) fn sample_domain(
        &self,
        kernel: Kernel,
        x: f32,
        y: f32,
        offset: (i64, i64),
        grid: (f32, f32),
        origin: (i64, i64),
    ) -> [f32; 4] {
        self.sample_in_domain(kernel, x, y, offset, Some(grid), origin)
    }

    fn sample_in_domain(
        &self,
        kernel: Kernel,
        x: f32,
        y: f32,
        offset: (i64, i64),
        grid: Option<(f32, f32)>,
        origin: (i64, i64),
    ) -> [f32; 4] {
        if self.size.width == 0 || self.size.height == 0 {
            return [0.0; 4];
        }
        let shifted = |columns: &[(i64, f32)], rows: &[(i64, f32)]| {
            let columns: Vec<(i64, f32)> = columns
                .iter()
                .map(|&(x, w)| {
                    (
                        x.checked_sub(offset.0)
                            .expect("source column address overflow"),
                        w,
                    )
                })
                .collect();
            let rows: Vec<(i64, f32)> = rows
                .iter()
                .map(|&(y, w)| {
                    (
                        y.checked_sub(offset.1)
                            .expect("source row address overflow"),
                        w,
                    )
                })
                .collect();
            self.blend(&columns, &rows)
        };
        match kernel {
            Kernel::Nearest => self.nearest_in_domain(x, y, offset, grid, origin),
            Kernel::Bilinear => {
                // A grid narrower than a texel (a layer far thinner than
                // its coarse texels) is clamped to its one texel's centre.
                let (x, y) = match grid {
                    Some(grid) => (
                        x.clamp(
                            origin.0 as f32 + 0.5,
                            origin.0 as f32 + (grid.0 - 0.5).max(0.5),
                        ) - 0.5,
                        y.clamp(
                            origin.1 as f32 + 0.5,
                            origin.1 as f32 + (grid.1 - 0.5).max(0.5),
                        ) - 0.5,
                    ),
                    None => (x - 0.5, y - 0.5),
                };
                let (x0, y0) = (x.floor(), y.floor());
                let (fx, fy) = (x - x0, y - y0);
                let (x0, y0) = (x0 as i64, y0 as i64);
                shifted(
                    &[(x0, 1.0 - fx), (x0 + 1, fx)],
                    &[(y0, 1.0 - fy), (y0 + 1, fy)],
                )
            }
            Kernel::CatmullRom => {
                // Every texel clamped to the grid's (its last a partial one
                // at a coarse level), as the shader's `reconstruct_at`
                // clamps them: a tile's texture reaches past the grid (its
                // gutter), which the layer in one texture does not, so a
                // texel read there would depend on how the layer is tiled
                // — and the backends differed at a minified group's edges
                // (`tests/overflow_cut.rs`: 96 to 161 pixels, the first by
                // 6 to 12 levels).
                // With no grid (a composite with a cut) the taps are read
                // as recorded, past the grid's edge (its gutter), clamped
                // only to the texture itself by `texel`, as the shader's
                // `reconstruct_at` reads them when `clamped_to_grid` is
                // false.
                let last = |length: f32| (length.ceil() as i64 - 1).max(0);
                let (first_x, first_y, last_x, last_y) = match grid {
                    Some(grid) => (
                        origin.0,
                        origin.1,
                        origin
                            .0
                            .checked_add(last(grid.0))
                            .expect("source grid overflow"),
                        origin
                            .1
                            .checked_add(last(grid.1))
                            .expect("source grid overflow"),
                    ),
                    None => (i64::MIN, i64::MIN, i64::MAX, i64::MAX),
                };
                let clamped = |taps: [(i64, f32); 4], first: i64, last: i64| {
                    taps.map(|(index, weight)| (index.clamp(first, last), weight))
                };
                let (cx, near_x) = phase(x);
                let (cy, near_y) = phase(y);
                if near_x && near_y {
                    return self.texel(
                        (cx.round() as i64)
                            .clamp(first_x, last_x)
                            .saturating_sub(offset.0),
                        (cy.round() as i64)
                            .clamp(first_y, last_y)
                            .saturating_sub(offset.1),
                    );
                }
                shifted(
                    &clamped(weights(cx, near_x), first_x, last_x),
                    &clamped(weights(cy, near_y), first_y, last_y),
                )
            }
        }
    }

    /// A point on a texel boundary belongs to the next texel, including at
    /// negative coordinates. Outside the grid or recorded texture (D45),
    /// the shader's nearest branch in `reconstruct_at` reads transparent.
    fn nearest_in_domain(
        &self,
        x: f32,
        y: f32,
        offset: (i64, i64),
        grid: Option<(f32, f32)>,
        origin: (i64, i64),
    ) -> [f32; 4] {
        let (tx, ty) = (x.floor() as i64, y.floor() as i64);
        let (first, end) = match grid {
            Some(grid) => (
                origin,
                (
                    origin
                        .0
                        .checked_add(grid.0.ceil() as i64)
                        .expect("source grid overflow"),
                    origin
                        .1
                        .checked_add(grid.1.ceil() as i64)
                        .expect("source grid overflow"),
                ),
            ),
            None => (
                offset,
                (
                    offset.0 + i64::from(self.size.width),
                    offset.1 + i64::from(self.size.height),
                ),
            ),
        };
        if tx < first.0 || ty < first.1 || tx >= end.0 || ty >= end.1 {
            return [0.0; 4];
        }
        self.texel(
            tx.checked_sub(offset.0)
                .expect("source column address overflow"),
            ty.checked_sub(offset.1)
                .expect("source row address overflow"),
        )
    }

    fn texel(&self, x: i64, y: i64) -> [f32; 4] {
        let x = x.clamp(0, i64::from(self.size.width) - 1) as usize;
        let y = y.clamp(0, i64::from(self.size.height) - 1) as usize;
        let at = (y * self.size.width as usize + x) * 4;
        let px = &self.bytes[at..at + 4];
        [
            f32::from(px[0]),
            f32::from(px[1]),
            f32::from(px[2]),
            f32::from(px[3]),
        ]
    }

    /// The texture reconstructed at `(x, y)`, in texels from its top-left
    /// corner: [`sample_window`](Self::sample_window) of a texture that is
    /// its whole grid.
    #[cfg(test)]
    pub(crate) fn sample(&self, kernel: Kernel, x: f32, y: f32) -> [f32; 4] {
        let grid = (self.size.width as f32, self.size.height as f32);
        self.sample_window(kernel, x, y, (0, 0), grid)
    }

    fn blend(&self, columns: &[(i64, f32)], rows: &[(i64, f32)]) -> [f32; 4] {
        let mut out = [0.0; 4];
        for &(y, wy) in rows {
            if wy == 0.0 {
                continue;
            }
            for &(x, wx) in columns {
                let weight = wx * wy;
                if weight == 0.0 {
                    continue;
                }
                let texel = self.texel(x, y);
                for (channel, value) in out.iter_mut().zip(texel) {
                    *channel += value * weight;
                }
            }
        }
        out
    }
}

/// The continuous texel coordinate of `position` (centres at integers) and
/// whether it is within the shader's integer-phase tolerance.
fn phase(position: f32) -> (f32, bool) {
    let coord = position - 0.5;
    let fraction = coord - coord.floor();
    (coord, !(0.01..=0.99).contains(&fraction))
}

/// The Catmull-Rom weights of the four texels around `coord`, as
/// `reconstruct` computes them.
///
/// Near integer phase the shader keeps only its folded central pair — one
/// bilinear tap between the two middle texels — so this keeps the same two,
/// renormalised, and drops the outer ones it drops.
pub(crate) fn weights(coord: f32, near: bool) -> [(i64, f32); 4] {
    let base = coord.floor();
    let f = coord - base;
    let base = base as i64;

    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);

    if near {
        let w12 = w1 + w2;
        return [
            (base - 1, 0.0),
            (base, w1 / w12),
            (base + 1, w2 / w12),
            (base + 2, 0.0),
        ];
    }

    [(base - 1, w0), (base, w1), (base + 1, w2), (base + 2, w3)]
}

/// The rounded rectangle a composite is cut to, in the content's local
/// units: its edge ramps across one device pixel in every direction, as the
/// shader's `coverage` does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Corners {
    pub(crate) shape: Rectangle,
    pub(crate) radii: [f32; 4],
}

/// A pane a raster is also cut to, laid out in a space of its own: the pane
/// of frosted glass a backdrop is drawn through, which need not share its
/// source's orientation. Its straight edges are cut as well as its corners,
/// both ramping across one device pixel, as the shader's `coverage` does
/// for glass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pane {
    /// Device pixel to the pane's own units; projective for a pane drawn
    /// under perspective.
    pub(crate) to_shape: Homography,
    /// The pane in those units.
    pub(crate) shape: Rectangle,
    /// Its corners, in those units, iced's order.
    pub(crate) radii: [f32; 4],
    /// For a pane drawn under perspective, the largest `w` of `to_shape` at
    /// a device pixel the pane covers: `1 / near_cut` of the pane's map
    /// (see `Homography::near_cut`), so the pane ends where its hit test
    /// does, at the cut in front of the eye. `0` when there is none.
    pub(crate) w_limit: f32,
}

impl Pane {
    /// How much of the device pixel centred on `device` the pane covers.
    fn coverage(&self, device: Point) -> f32 {
        let (local, jacobian) = if let Some(affine) = self.to_shape.to_affine() {
            (affine.map_point(device), affine)
        } else {
            if !within_cut(self.to_shape, device, self.w_limit) {
                return 0.0;
            }
            let Some(local) = self.to_shape.map_point(device) else {
                return 0.0;
            };
            (local, crate::geometry::jacobian(self.to_shape, device))
        };
        let shape = self.shape;
        crate::geometry::rounded_coverage(
            Point::new(local.x - shape.x, local.y - shape.y),
            shape.size(),
            self.radii,
            jacobian,
        )
    }
}

/// What one resample of a texture into a device raster needs to know.
#[derive(Debug, Clone)]
pub(crate) struct Resample {
    /// Device pixel to the content's local units: the inverse of everything
    /// the composite is drawn under, device scale included. Projective under
    /// perspective, where a device pixel whose point lies behind the eye
    /// shows nothing.
    pub(crate) to_local: Homography,
    /// The other way, local units to device pixels, composed in `f64` from
    /// the same `f32` maps: what the read object a pixel finds its texel
    /// through is built from (`read::ReadMap`, D44 R2), as on the GPU.
    pub(crate) to_device: crate::read::Map64,
    /// The kernel.
    pub(crate) kernel: Kernel,
    /// Device pixels per local unit across the texture's vertical edges and
    /// across its horizontal ones; the quad's edge ramps across one device
    /// pixel by these. Under perspective they change from pixel to pixel
    /// and are measured there instead; this is then unused.
    pub(crate) edge: (f32, f32),
    /// The rounded mask, if the composite has corners.
    pub(crate) corners: Option<Corners>,
    /// The pane the raster is drawn through, for a backdrop.
    pub(crate) pane: Option<Pane>,
    /// Under perspective, the largest `w` of `to_local` at a device pixel
    /// the composite covers: `1 / near_cut` of the map it is drawn under, so
    /// it is drawn exactly where it is hit, never past the cut in front of
    /// the eye. `0` when there is none (an affine map).
    pub(crate) w_limit: f32,
    /// Luminate's own clip, as device half-planes (`clip.rs`); empty for
    /// none.
    pub(crate) clip: crate::clip::Planes,
    /// For a tile, the part of the layer it owns, by its edges `[left, top,
    /// right, bottom]` in local units, half-open: a pixel whose centre maps
    /// elsewhere is another tile's. `None` owns everything.
    pub(crate) owned: Option<[f32; 4]>,
    /// Where the quad's edges ramp, in local units: the texture's rectangle,
    /// or for a tile the whole layer's; also the rectangle its texels are
    /// addressed from.
    pub(crate) edges: Rectangle,
    /// For a tile, where its texture lies in the layer's texel grid: the
    /// texel offset of its first texel, then the layer's size in texels
    /// (`edges` is the layer's rectangle). `None` for a texture that is the
    /// whole of `edges`. The shader's `window`.
    pub(crate) window: Option<[f32; 4]>,
    /// The shape it is cut to, in local units, in place of the quad's
    /// edges; its texture then read past the layer's grid as recorded. See
    /// [`Cut`](crate::geometry::Cut).
    pub(crate) cut: Option<crate::geometry::Cut>,
}

impl Resample {
    /// The texture resampled into the device rectangle `origin` (its
    /// top-left pixel) by `size`, as straight-alpha RGBA ready for an
    /// `image::Handle`.
    #[allow(clippy::too_many_lines)] // the raster loop, read top to bottom
    pub(crate) fn run(&self, texels: Texels<'_>, origin: (i32, i32), size: Size<u32>) -> Vec<u8> {
        self.run_with(texels, origin, size, None)
    }

    /// [`Self::run`] with D44 R2-F native-storage footprint samples for a
    /// version-owned snapshot. Level-zero pixels retain the existing
    /// reconstruction kernel; every minifying pixel uses the prepared
    /// sparse mip windows.
    pub(crate) fn run_snapshot(
        &self,
        texels: Texels<'_>,
        origin: (i32, i32),
        size: Size<u32>,
        prepared: &crate::snapshot_mip::Prepared,
    ) -> Vec<u8> {
        self.run_with(texels, origin, size, Some(prepared))
    }

    #[allow(clippy::too_many_lines)] // the raster loop, read top to bottom
    fn run_with(
        &self,
        texels: Texels<'_>,
        origin: (i32, i32),
        size: Size<u32>,
        snapshot: Option<&crate::snapshot_mip::Prepared>,
    ) -> Vec<u8> {
        let mut out = vec![0u8; size.width as usize * size.height as usize * 4];
        // Every texel is addressed in the layer's grid, then moved by the
        // texture's whole-texel offset in it: a tile and the layer in one
        // texture read the same texels with the same weights.
        let [offset_x, offset_y, layer_w, layer_h] = self.window.unwrap_or([
            0.0,
            0.0,
            texels.size.width as f32,
            texels.size.height as f32,
        ]);
        let layer = self.edges;
        // Texels per unit: a layer's scale, the same number for every texture
        // of a layer, and for the layer drawn at another size.
        let per_unit = (layer_w / layer.width, layer_h / layer.height);
        if !(per_unit.0.is_finite() && per_unit.1.is_finite()) {
            return out;
        }

        // Where each pixel reads: the read object, the same one, built the
        // same way and evaluated by the same sequence as the GPU's
        // `read_point` (D44 R2). Without one (a singular or non-finite map)
        // the projection's own arithmetic below, as the GPU then reads.
        let read = crate::read::ReadMap::new(self.to_device, layer, (layer_w, layer_h));
        let sample = |pixel: (i64, i64), at: (f32, f32), grid: Option<(f32, f32)>| {
            let mut visible_fraction = 1.0;
            if let Some(snapshot) = snapshot {
                let read = read.as_ref()?;
                if let crate::snapshot_mip::ReadSample::Area(colour) =
                    snapshot.sample_read(*read, pixel)?
                {
                    return Some(colour);
                }
                let footprint = read.area_footprint(pixel)?;
                visible_fraction = footprint.visible_fraction;
            }
            Some(
                texels
                    .sample_in(
                        self.kernel,
                        at.0,
                        at.1,
                        (offset_x as i64, offset_y as i64),
                        grid,
                    )
                    .map(|channel| channel * visible_fraction),
            )
        };

        // D71: the exact footprint, when the switch is on and the composite
        // is a plain (optionally rounded, clipped) quad.
        let exact = self.exact_footprint();
        // An affine map takes the arithmetic it always has; only a map
        // under perspective divides and measures its ramps per pixel.
        let affine = self.to_local.to_affine();
        for row in 0..size.height {
            for column in 0..size.width {
                let device = Point::new(
                    origin.0 as f32 + column as f32 + 0.5,
                    origin.1 as f32 + row as f32 + 0.5,
                );
                if let Some(fp) = &exact {
                    let (px, py) = (
                        origin
                            .0
                            .saturating_add(i32::try_from(column).unwrap_or(i32::MAX)),
                        origin
                            .1
                            .saturating_add(i32::try_from(row).unwrap_or(i32::MAX)),
                    );
                    let class = fp.classify(px, py);
                    if class == crate::coverage::geometry::Class::Outside {
                        continue;
                    }
                    let Some(at) = read
                        .as_ref()
                        .and_then(|read| read.eval((i64::from(px), i64::from(py))))
                    else {
                        continue;
                    };
                    let Some(colour) =
                        sample((i64::from(px), i64::from(py)), at, Some((layer_w, layer_h)))
                    else {
                        continue;
                    };
                    // One rounding for every pixel, interior or edge (D78).
                    let at = (row as usize * size.width as usize + column as usize) * 4;
                    if let Some(bytes) = exact_texel(fp, colour, px, py) {
                        write_premultiplied_rgba(&mut out[at..at + 4], bytes);
                    }
                    continue;
                }
                let (local, edge, jacobian) = if let Some(affine) = affine {
                    (affine.map_point(device), self.edge, affine)
                } else {
                    if !within_cut(self.to_local, device, self.w_limit) {
                        continue;
                    }
                    let Some(local) = self.to_local.map_point(device) else {
                        continue;
                    };
                    let jacobian = crate::geometry::jacobian(self.to_local, device);
                    (local, crate::geometry::edge_scale(jacobian), jacobian)
                };

                if let Some([left, top, right, bottom]) = self.owned
                    && !(local.x >= left && local.x < right && local.y >= top && local.y < bottom)
                {
                    continue;
                }
                let shape = match &self.cut {
                    Some(cut) => cut.coverage(local, edge),
                    None => self.edge_coverage(local, edge),
                };
                let coverage = shape
                    * self.corner_coverage(local, jacobian)
                    * self.pane.map_or(1.0, |pane| pane.coverage(device))
                    * crate::clip::ClipPolygon::coverage(self.clip.as_slice(), device);
                if coverage <= 0.0 {
                    continue;
                }

                let at = match &read {
                    Some(read) => {
                        let pixel = (
                            i64::from(origin.0) + i64::from(column),
                            i64::from(origin.1) + i64::from(row),
                        );
                        let Some(at) = read.eval(pixel) else {
                            continue;
                        };
                        at
                    }
                    None => (
                        (local.x - layer.x) * per_unit.0,
                        (local.y - layer.y) * per_unit.1,
                    ),
                };
                let pixel = (
                    i64::from(origin.0) + i64::from(column),
                    i64::from(origin.1) + i64::from(row),
                );
                let Some(colour) =
                    sample(pixel, at, self.cut.is_none().then_some((layer_w, layer_h)))
                else {
                    continue;
                };
                let at = (row as usize * size.width as usize + column as usize) * 4;
                write_straight(&mut out[at..at + 4], colour, coverage);
            }
        }

        out
    }

    /// The exact footprint of a plain quad (its edges, its own corners when
    /// they cut the same rectangle, its clip), with the switch on; `None`
    /// otherwise (tiles, cuts, panes keep the ramps this round).
    fn exact_footprint(&self) -> Option<crate::coverage::geometry::Footprint> {
        if !exact_coverage()
            || self.owned.is_some()
            || self.cut.is_some()
            || self.pane.is_some()
            || self.window.is_some()
        {
            return None;
        }
        let e = self.edges;
        let radii = match self.corners {
            None => [[0.0; 2]; 4],
            Some(c) if c.shape == e => c.radii.map(|r| [r, r]),
            Some(_) => return None,
        };
        crate::coverage::geometry::footprint_mapped(
            self.to_device.0,
            [e.x, e.y, e.width, e.height],
            radii,
            self.clip.as_slice(),
        )
        .ok()
        .flatten()
    }

    /// The quad's own coverage: one inside, a ramp one device pixel wide
    /// across each edge, zero past it.
    fn edge_coverage(&self, local: Point, edge: (f32, f32)) -> f32 {
        let b = self.edges;
        let inside_x = (local.x - b.x).min(b.x + b.width - local.x) * edge.0;
        let inside_y = (local.y - b.y).min(b.y + b.height - local.y) * edge.1;
        (0.5 + inside_x).clamp(0.0, 1.0) * (0.5 + inside_y).clamp(0.0, 1.0)
    }

    /// The rounded mask at `local`, ramped through `jacobian`, the map from
    /// device pixels to local units there.
    fn corner_coverage(&self, local: Point, jacobian: Affine) -> f32 {
        let Some(corners) = self.corners else {
            return 1.0;
        };
        let shape = corners.shape;
        crate::geometry::rounded_coverage(
            Point::new(local.x - shape.x, local.y - shape.y),
            shape.size(),
            corners.radii,
            jacobian,
        )
    }
}

/// Whether the device pixel centred on `device` shows a point in front of
/// the cut: `to_local`'s `w` there is positive and at most `limit` (none when
/// `limit` is `0`). The shader's `within_cut`; keep the two in step.
fn within_cut(to_local: Homography, device: Point, limit: f32) -> bool {
    let w = to_local.w_at(device);
    w > 0.0 && (limit <= 0.0 || w <= limit)
}

/// D71: a pixel's stored premultiplied RGBA bytes, decided exactly: the
/// sample (premultiplied BGRA, `0..=255` units, held to a premultiplied
/// colour) times the pixel's exact covered area, over transparent, rounded
/// ONCE in encoded space (D99's `⌊255·V + ½⌋`, colour at most alpha). The
/// certified `f64` tier decides almost every pixel; the exact evaluator
/// the rest.
fn exact_texel(
    fp: &crate::coverage::geometry::Footprint,
    premultiplied_bgra: [f32; 4],
    px: i32,
    py: i32,
) -> Option<[u8; 4]> {
    use crate::coverage::Q;
    use crate::coverage::fast::F;
    use crate::coverage::run::{ElementOp, RunElement, Space, evaluate_pixel, evaluate_pixel_fast};
    let [b, g, r, a] = premultiplied_bgra;
    let held = a.clamp(0.0, 255.0);
    let element = [RunElement {
        footprint: fp,
        block: 0,
        op: ElementOp::Over,
    }];
    if held.is_finite() && [r, g, b].iter().all(|c| c.is_finite()) {
        let unit = |v: f32| F::ratio(f64::from(v.clamp(0.0, held)), 255.0);
        let sample = [unit(r), unit(g), unit(b), F::ratio(f64::from(held), 255.0)];
        // A whole pixel over transparent stores the sample itself.
        if fp.classify(px, py) == crate::coverage::geometry::Class::Inside
            && let Some(bytes) = crate::coverage::fast::decide(Space::Encoded, &sample)
        {
            return Some(bytes);
        }
        if let Some(bytes) =
            evaluate_pixel_fast(&element, &[sample], &[F::ZERO; 4], Space::Encoded, px, py)
        {
            return Some(bytes);
        }
    }
    let unit =
        |v: f32| Some(crate::coverage::q32(v.clamp(0.0, held))? / Q::from_integer(255.into()));
    let sample = [
        unit(r)?,
        unit(g)?,
        unit(b)?,
        crate::coverage::q32(held)? / Q::from_integer(255.into()),
    ];
    let zero: [Q; 4] = std::array::from_fn(|_| Q::from_integer(0.into()));
    // F-R11 (finish pass RUNSON): an undecided pixel is recorded (logged,
    // counted: `testing::undecided_pixels`) and stops this infallible
    // renderer boundary explicitly. No midpoint, enclosure endpoint or
    // transparent substitute is an exact result.
    Some(
        match evaluate_pixel(
            &element,
            std::slice::from_ref(&sample),
            &zero,
            Space::Encoded,
            px,
            py,
        ) {
            Ok(decided) => decided.byte,
            Err(error) => crate::coverage::undecided(error),
        },
    )
}

/// Writes premultiplied RGBA bytes as the straight-alpha RGBA an
/// `image::Handle` takes (exact round trip for `c ≤ a`).
fn write_premultiplied_rgba(out: &mut [u8], [r, g, b, a]: [u8; 4]) {
    if a == 0 {
        return;
    }
    let straight = |c: u8| ((f32::from(c) * 255.0 / f32::from(a)).round()).min(255.0) as u8;
    out.copy_from_slice(&[straight(r), straight(g), straight(b), a]);
}

/// Writes a premultiplied BGRA sample, scaled by `coverage`, as the
/// straight-alpha RGBA an `image::Handle` takes (see `pixmap_to_rgba`).
pub(crate) fn write_straight(out: &mut [u8], premultiplied_bgra: [f32; 4], coverage: f32) {
    // A Catmull-Rom lobe can ring below zero or above full, and past its
    // own alpha at an edge into transparency: the sample is held to a
    // premultiplied colour (alpha within `0..=255`, each channel within
    // `0..=alpha`) before its coverage scales it, as the shader's
    // `fs_main` holds it.
    let [b, g, r, a] = premultiplied_bgra;
    let held = a.clamp(0.0, 255.0);
    let [b, g, r] = [b, g, r].map(|channel| channel.clamp(0.0, held) * coverage);
    let alpha = held * coverage;
    if alpha <= 0.0 {
        return;
    }
    let straight = |channel: f32| (channel * 255.0 / alpha).round().min(255.0) as u8;
    out.copy_from_slice(&[straight(r), straight(g), straight(b), alpha.round() as u8]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::edge_scale;
    use iced_core::{Degrees, Vector};

    /// D57's precision contract, point 2, on the software backend: the
    /// straight-alpha RGBA a resample hands `iced_tiny_skia` (which
    /// premultiplies it back, `ColorU8::premultiply`) is an exact round trip
    /// at full coverage — every premultiplied colour `c <= a`, every alpha —
    /// so an identity composite stores its source's bytes unchanged.
    #[test]
    #[cfg(feature = "tiny-skia")]
    fn the_straight_alpha_round_trip_is_exact() {
        let mut out = [0_u8; 4];
        for a in 1..=255_u8 {
            for c in 0..=a {
                write_straight(
                    &mut out,
                    [f32::from(c), f32::from(c), f32::from(c), f32::from(a)],
                    1.0,
                );
                let back =
                    tiny_skia::ColorU8::from_rgba(out[0], out[1], out[2], out[3]).premultiply();
                assert_eq!(
                    (back.red(), back.green(), back.blue(), back.alpha()),
                    (c, c, c, a),
                    "premultiplied {c} at alpha {a}: straight {out:?}"
                );
            }
        }
    }

    /// A 4×1 strip of grey ramps, opaque, as premultiplied BGRA bytes.
    fn strip() -> Vec<u8> {
        [0u8, 85, 170, 255]
            .iter()
            .flat_map(|&v| [v, v, v, 255])
            .collect()
    }

    /// The `f64` map to device pixels of a test's `to_local`.
    fn device_of(to_local: Homography) -> crate::read::Map64 {
        crate::read::Map64::from_homography(to_local)
            .inverse()
            .expect("invertible")
    }

    fn texels(bytes: &[u8], width: u32, height: u32) -> Texels<'_> {
        Texels {
            bytes,
            size: Size::new(width, height),
        }
    }

    /// Catmull-Rom reads a tile's texture as the layer in one texture: its
    /// taps clamped to the layer's grid, never into the tile's gutter past
    /// it (the shader's `reconstruct_at`).
    #[test]
    fn catmull_rom_taps_stay_in_the_grid() {
        // The layer: 4 texels of grey ramps. Its tile: the same 4 with a
        // gutter of 2 bright texels on each side, the layer at offset -2.
        let layer = strip();
        let mut tiled: Vec<u8> = [255u8; 8].to_vec();
        tiled.extend(&layer);
        tiled.extend([255u8; 8]);
        let (one, tile) = (texels(&layer, 4, 1), texels(&tiled, 8, 1));
        for x in [0.1_f32, 0.3, 0.7, 1.2, 2.8, 3.3, 3.7, 3.95] {
            let alone = one.sample_window(Kernel::CatmullRom, x, 0.5, (0, 0), (4.0, 1.0));
            let in_tile = tile.sample_window(Kernel::CatmullRom, x, 0.5, (-2, 0), (4.0, 1.0));
            assert_eq!(alone, in_tile, "at {x}");
        }
    }

    #[test]
    fn catmull_rom_weights_sum_to_one_and_interpolate() {
        for step in 0..=20 {
            let f = step as f32 / 20.0;
            let sum: f32 = weights(10.0 + f, false).iter().map(|(_, w)| w).sum();
            assert!((sum - 1.0).abs() < 1e-5, "partition of unity at {f}");
        }
        // At integer phase the kernel passes through the texel.
        let at_zero = weights(3.0, false);
        assert_eq!(at_zero[1], (3, 1.0));
        assert!(at_zero[0].1.abs() < 1e-6 && at_zero[2].1.abs() < 1e-6);
        // The outer lobes are negative mid-way: the sharpening.
        let half = weights(3.5, false);
        assert!(half[0].1 < 0.0 && half[3].1 < 0.0);
        assert!((half[1].1 - 0.5625).abs() < 1e-6);
    }

    #[test]
    fn the_shaders_fast_paths_are_reproduced() {
        let bytes = strip();
        let strip = texels(&bytes, 4, 1);
        // Exactly on a texel centre: that texel, unblended.
        assert_eq!(
            strip.sample(Kernel::CatmullRom, 1.5, 0.5),
            [85.0, 85.0, 85.0, 255.0]
        );
        // Within the tolerance of a centre: still one texel on both axes.
        assert_eq!(
            strip.sample(Kernel::CatmullRom, 1.505, 0.5),
            [85.0, 85.0, 85.0, 255.0]
        );
    }

    #[test]
    fn catmull_rom_is_sharper_than_bilinear_on_a_step() {
        // A hard step from black to white, sampled a quarter texel past the
        // last black texel: Catmull-Rom undershoots, bilinear does not.
        let bytes: Vec<u8> = [0u8, 0, 0, 255, 255, 255]
            .iter()
            .flat_map(|&v| [v, v, v, 255])
            .collect();
        let step = texels(&bytes, 6, 1);
        let bilinear = step.sample(Kernel::Bilinear, 2.75, 0.5)[0];
        let cubic = step.sample(Kernel::CatmullRom, 2.75, 0.5)[0];
        assert!((bilinear - 63.75).abs() < 1e-3);
        assert!(cubic < bilinear, "{cubic} vs {bilinear}");
    }

    #[test]
    fn bilinear_clamps_to_the_edge_texels() {
        let bytes = strip();
        let strip = texels(&bytes, 4, 1);
        assert_eq!(strip.sample(Kernel::Bilinear, -3.0, 0.5)[0], 0.0);
        assert_eq!(strip.sample(Kernel::Bilinear, 9.0, 0.5)[0], 255.0);
        assert!((strip.sample(Kernel::Bilinear, 1.0, 0.5)[0] - 42.5).abs() < 1e-3);
    }

    #[test]
    fn snap_reads_the_nearest_texel_as_the_gpu_does() {
        assert_eq!(Kernel::for_filter(FilterQuality::Snap), Kernel::Nearest);
        assert_eq!(
            Kernel::for_filter(FilterQuality::Bilinear),
            Kernel::Bilinear
        );
        assert_eq!(
            Kernel::for_filter(FilterQuality::CatmullRom),
            Kernel::CatmullRom
        );
    }

    #[test]
    fn the_edge_scale_of_a_rotation_is_its_scale() {
        let map = (Affine::with_rotation(Degrees(30.0)) * Affine::with_scale(2.0, 2.0))
            .inverse()
            .expect("invertible");
        let (x, y) = edge_scale(map);
        assert!((x - 2.0).abs() < 1e-4 && (y - 2.0).abs() < 1e-4);
    }

    fn opaque(width: u32, height: u32) -> Vec<u8> {
        vec![255; (width * height * 4) as usize]
    }

    fn alpha(raster: &[u8], width: u32, x: u32, y: u32) -> u8 {
        raster[((y * width + x) * 4 + 3) as usize]
    }

    /// Under perspective each pixel divides: a device pixel whose point lies
    /// behind the eye shows nothing, and the texture is read at the
    /// perspective-correct point, not interpolated linearly across the quad.
    #[test]
    fn a_projective_resample_divides_per_pixel() {
        use iced_animate::transform::Homography;
        // Device to local: u = x / (1 − x/40), v = y / (1 − x/40). Past
        // x = 40 the point is behind the eye.
        let to_local = Homography::new([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0 / 40.0, 0.0, 1.0]);
        let bytes = strip();
        let resample = Resample {
            w_limit: 0.0,
            to_local,
            to_device: device_of(to_local),
            kernel: Kernel::Nearest,
            edge: (0.0, 0.0),
            corners: None,
            pane: None,
            clip: crate::clip::Planes::default(),
            owned: None,
            edges: Rectangle::new(Point::ORIGIN, Size::new(400.0, 400.0)),
            window: None,
            cut: None,
        };
        let out = resample.run(texels(&bytes, 4, 1), (0, 0), Size::new(60, 2));
        // x = 20.5: u = 20.5 / 0.4875 ≈ 42.05 of 400, texel 0 of 4.
        assert_eq!(alpha(&out, 60, 20, 1), 255);
        // x = 45.5 is behind the eye.
        assert_eq!(alpha(&out, 60, 45, 1), 0);
        // x = 35.5: u ≈ 315.6, the last texel; linearly it would be
        // 35.5 / 60 of the way, texel 2.
        assert_eq!(out[(60 + 35) * 4], 255);
    }

    #[test]
    fn an_identity_resample_copies_the_texture() {
        let bytes = strip();
        let resample = Resample {
            w_limit: 0.0,
            to_local: Affine::IDENTITY.into(),
            to_device: crate::read::Map64::IDENTITY,
            kernel: Kernel::CatmullRom,
            edge: (1.0, 1.0),
            corners: None,
            pane: None,
            clip: crate::clip::Planes::default(),
            owned: None,
            edges: Rectangle::new(Point::ORIGIN, Size::new(4.0, 1.0)),
            window: None,
            cut: None,
        };
        let out = resample.run(texels(&bytes, 4, 1), (0, 0), Size::new(4, 1));
        let reds: Vec<u8> = out.chunks(4).map(|px| px[0]).collect();
        assert_eq!(reds, [0, 85, 170, 255]);
        assert!(out.chunks(4).all(|px| px[3] == 255));
    }

    #[test]
    fn a_minified_snapshot_uses_the_exact_box_not_the_d43_point_kernel() {
        // One red texel followed by three black ones. A 4:1 destination
        // footprint averages to red 64; the reader's ordinary nearest
        // centre lands on the third (black) texel.
        let native_bgra = [
            0, 0, 255, 255, // red
            0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255,
        ];
        let transport_rgba = [
            255, 0, 0, 255, // red
            0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255,
        ];
        let resample = Resample {
            w_limit: 0.0,
            to_local: Affine::with_scale(4.0, 1.0).into(),
            to_device: crate::read::Map64::scale(0.25, 1.0),
            kernel: Kernel::Nearest,
            edge: (0.25, 1.0),
            corners: None,
            pane: None,
            clip: crate::clip::Planes::default(),
            owned: None,
            edges: Rectangle::new(Point::ORIGIN, Size::new(4.0, 1.0)),
            window: None,
            cut: None,
        };
        let texels = texels(&native_bgra, 4, 1);
        let point = resample.run(texels, (0, 0), Size::new(1, 1));
        let prepared =
            crate::snapshot_mip::Prepared::test_window(Size::new(4, 1), 0, transport_rgba.to_vec());
        let footprint = resample.run_snapshot(texels, (0, 0), Size::new(1, 1), &prepared);
        assert_eq!(point, [0, 0, 0, 255]);
        assert_eq!(footprint, [64, 0, 0, 255]);
    }

    #[test]
    fn a_rotated_edge_is_a_ramp_not_a_step() {
        // An opaque 20×20 texture turned by 30 degrees about its centre, at
        // 1:1: its edge pixels are partly covered.
        let bytes = opaque(20, 20);
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(20.0, 20.0));
        let map = Affine::with_rotation(Degrees(30.0)).around(Point::new(10.0, 10.0));
        let to_local = map.inverse().expect("invertible");
        let resample = Resample {
            w_limit: 0.0,
            to_local: to_local.into(),
            to_device: device_of(to_local.into()),
            kernel: Kernel::Bilinear,
            edge: edge_scale(to_local),
            corners: None,
            pane: None,
            clip: crate::clip::Planes::default(),
            owned: None,
            edges: bounds,
            window: None,
            cut: None,
        };
        let raster = resample.run(texels(&bytes, 20, 20), (-5, -5), Size::new(30, 30));
        let partial = raster
            .chunks(4)
            .filter(|px| px[3] > 0 && px[3] < 255)
            .count();
        assert!(partial > 40, "{partial} partly covered pixels");
        // The centre is fully covered and a far corner of the raster empty.
        assert_eq!(alpha(&raster, 30, 15, 15), 255);
        assert_eq!(alpha(&raster, 30, 0, 0), 0);
    }

    /// D71 phase 2: with the exact switch on, every pixel of a turned opaque
    /// quad stores the independent reference's byte (exact area, one
    /// rounding), and the ramps' bytes differ somewhere (fail-first: the
    /// same test with the switch off fails the equality).
    #[test]
    #[cfg(workspace_reference_tests)]
    fn exact_coverage_stores_the_reference_bytes() {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                set_exact_coverage(self.0);
            }
        }
        let _restore = Restore(exact_coverage_enabled());
        let bytes = opaque(20, 20);
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(20.0, 20.0));
        // A turned, scaled map whose entries are exact in f32.
        let map = Affine::new(0.75, 0.5, -0.5, 0.75, 8.25, 1.5);
        let to_local = map.inverse().expect("invertible");
        let to_device = crate::read::Map64::from_affine(map);
        let resample = Resample {
            w_limit: 0.0,
            to_local: to_local.into(),
            to_device,
            kernel: Kernel::Bilinear,
            edge: edge_scale(to_local),
            corners: None,
            pane: None,
            clip: crate::clip::Planes::default(),
            owned: None,
            edges: bounds,
            window: None,
            cut: None,
        };
        // Exact coverage is now the production default. Select the legacy
        // ramps explicitly so this remains an independent negative control.
        set_exact_coverage(false);
        let ramps = resample.run(texels(&bytes, 20, 20), (-5, -5), Size::new(30, 30));
        set_exact_coverage(true);
        let raster = resample.run(texels(&bytes, 20, 20), (-5, -5), Size::new(30, 30));
        // The reference, from the same declared map (column-major, z = 0).
        let mat = [
            0.75, 0.5, 0.0, 0.0, -0.5, 0.75, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 8.25, 1.5, 0.0, 1.0,
        ];
        let mut differ = 0;
        let mut compared = 0;
        for py in -5..25 {
            for px in -5..25 {
                let at = ((py + 5) * 30 + (px + 5)) as usize * 4;
                if raster[at + 3] != ramps[at + 3] {
                    differ += 1;
                }
                {
                    let plane = coverage_reference::Plane::new(mat, [0.0, 0.0, 20.0, 20.0]);
                    let run = coverage_reference::Run {
                        scale: 1.0,
                        elements: vec![coverage_reference::Element {
                            plane,
                            sample: [1.0, 1.0, 1.0, 1.0],
                            op: coverage_reference::Op::Over,
                        }],
                        destination: [0.0; 4],
                    };
                    if let coverage_reference::Decision::Byte(want) = coverage_reference::pixel(
                        &run,
                        coverage_reference::Space::Encoded,
                        px,
                        py,
                        0,
                    )
                    .unwrap()
                    {
                        assert_eq!(raster[at + 3], want[3], "({px}, {py})");
                        compared += 1;
                    }
                }
            }
        }
        assert_eq!(compared, 900);
        assert!(differ > 0, "the exact area changes some edge bytes");
    }

    /// F-R11 (finish pass RUNSON): a pixel the exact evaluator refuses is
    /// recorded (`testing::undecided_pixels`) and explicitly fails this
    /// infallible renderer boundary. It returns no midpoint approximation,
    /// enclosure endpoint or transparent substitute.
    #[test]
    fn an_undecided_pixel_is_recorded_and_returns_no_approximation() {
        use crate::coverage::geometry::{PlaneInput, footprint};
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::coverage::run::FORCE_UNDECIDED.with(|forced| forced.set(false));
            }
        }
        let identity = iced_animate::transform::Matrix3d::IDENTITY.to_array();
        let fp = footprint(&PlaneInput::plain(identity, [0.5, 0.0, 10.0, 10.0]), 1.0)
            .unwrap()
            .unwrap();
        let before = crate::testing::undecided_pixels();
        crate::coverage::run::FORCE_UNDECIDED.with(|f| f.set(true));
        let _reset = Reset;
        let result = std::panic::catch_unwind(|| exact_texel(&fp, [0.0, 0.0, 255.0, 255.0], 0, 0));
        assert!(
            result.is_err(),
            "an undecided pixel returned approximate bytes"
        );
        assert_eq!(crate::testing::undecided_pixels(), before + 1);
    }

    /// Review round FLAT: under exact coverage an INTERIOR pixel stores the
    /// same one rounding as an edge pixel (D78's uniform final rounding):
    /// `⌊255·V + ½⌋`, colour at most alpha. A bilinear sample of
    /// `(c, a) = (0.5, 1.25)` (premultiplied, byte units) stores alpha 1 and
    /// colour 1; the straight-alpha conversion stored colour 0 (straight
    /// `round(0.5·255/1.25) = 102`, premultiplied back at alpha 1: 0).
    #[test]
    fn exact_coverage_rounds_interior_pixels_once_as_edges() {
        // Columns: texel 0 (0, 0, 0, 1), texel 1 (2, 2, 2, 2), premultiplied
        // BGRA, two equal rows; drawn at 2x, pixel (1, 1) (touching no
        // edge: an interior pixel) reads texel x 0.75: weights ¾, ¼.
        let bytes = [0u8, 0, 0, 1, 2, 2, 2, 2, 0, 0, 0, 1, 2, 2, 2, 2];
        let to_local = Affine::with_scale(0.5, 0.5);
        let resample = Resample {
            w_limit: 0.0,
            to_local: to_local.into(),
            to_device: device_of(to_local.into()),
            kernel: Kernel::Bilinear,
            edge: edge_scale(to_local),
            corners: None,
            pane: None,
            clip: crate::clip::Planes::default(),
            owned: None,
            edges: Rectangle::new(Point::ORIGIN, Size::new(2.0, 2.0)),
            window: None,
            cut: None,
        };
        set_exact_coverage(true);
        let raster = resample.run(texels(&bytes, 2, 2), (0, 0), Size::new(4, 4));
        set_exact_coverage(false);
        // Straight RGBA of premultiplied (1, 1, 1, 1).
        assert_eq!(&raster[20..24], &[255, 255, 255, 1]);
    }

    /// Timing (review round FLAT, `--ignored --nocapture`, release): one
    /// turned, rounded 600×400 composite resampled with the ramps and with
    /// the exact coverage (certified f64 tier, exact fallback).
    #[test]
    #[ignore = "timing"]
    fn time_exact_coverage_against_the_ramps() {
        let (w, h) = (600_u32, 400_u32);
        let bytes: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let v = (i % 251) as u8;
                [v / 2, v / 3, v, 255]
            })
            .collect();
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(w as f32, h as f32));
        let map = Affine::new(0.992_5, 0.121_8, -0.121_8, 0.992_5, 60.25, 10.5);
        let to_local = map.inverse().expect("invertible");
        let resample = Resample {
            w_limit: 0.0,
            to_local: to_local.into(),
            to_device: crate::read::Map64::from_affine(map),
            kernel: Kernel::CatmullRom,
            edge: edge_scale(to_local),
            corners: Some(Corners {
                shape: bounds,
                radii: [24.0; 4],
            }),
            pane: None,
            clip: crate::clip::Planes::default(),
            owned: None,
            edges: bounds,
            window: None,
            cut: None,
        };
        let size = Size::new(720, 560);
        for exact in [false, true, false, true] {
            set_exact_coverage(exact);
            let start = std::time::Instant::now();
            let out = resample.run(texels(&bytes, w, h), (0, 0), size);
            let ms = start.elapsed().as_secs_f64() * 1e3;
            set_exact_coverage(false);
            let drawn = out.chunks(4).filter(|p| p[3] > 0).count();
            println!("exact {exact}: {ms:.1} ms, {drawn} pixels drawn");
        }
    }

    #[test]
    fn corners_are_cut_in_device_pixels() {
        let bytes = opaque(40, 40);
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(20.0, 20.0));
        // Drawn at 2x: one local unit is two device pixels.
        let to_local = Affine::with_scale(0.5, 0.5);
        let resample = Resample {
            w_limit: 0.0,
            to_local: to_local.into(),
            to_device: device_of(to_local.into()),
            kernel: Kernel::Bilinear,
            edge: edge_scale(to_local),
            corners: Some(Corners {
                shape: bounds,
                radii: [5.0; 4],
            }),
            pane: None,
            clip: crate::clip::Planes::default(),
            owned: None,
            edges: bounds,
            window: None,
            cut: None,
        };
        let raster = resample.run(texels(&bytes, 40, 40), (0, 0), Size::new(40, 40));
        assert_eq!(alpha(&raster, 40, 0, 0), 0, "outside the arc");
        assert_eq!(alpha(&raster, 40, 20, 20), 255, "the middle");
        assert_eq!(alpha(&raster, 40, 20, 0), 255, "the middle of an edge");
    }

    /// A pane is cut in its own frame: turned an eighth of a turn about the
    /// raster's centre, a square pane leaves the raster's corners clear and
    /// reaches the middle of each of its edges, whatever the source does.
    #[test]
    fn a_pane_is_cut_in_its_own_frame() {
        let bytes = opaque(20, 20);
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(20.0, 20.0));
        let eighth = Affine::with_rotation(Degrees(45.0)).around(Point::new(10.0, 10.0));
        // A pane whose diagonal is the raster's side.
        let side = 20.0 / std::f32::consts::SQRT_2;
        let offset = (20.0 - side) / 2.0;
        let resample = Resample {
            w_limit: 0.0,
            to_local: Affine::IDENTITY.into(),
            to_device: crate::read::Map64::IDENTITY,
            kernel: Kernel::Bilinear,
            edge: (1.0, 1.0),
            corners: None,
            pane: Some(Pane {
                w_limit: 0.0,
                to_shape: eighth.inverse().expect("invertible").into(),
                shape: Rectangle::new(Point::new(offset, offset), Size::new(side, side)),
                radii: [0.0; 4],
            }),
            clip: crate::clip::Planes::default(),
            owned: None,
            edges: bounds,
            window: None,
            cut: None,
        };
        let raster = resample.run(texels(&bytes, 20, 20), (0, 0), Size::new(20, 20));
        for (x, y) in [(0, 0), (19, 0), (19, 19), (0, 19), (3, 3)] {
            assert_eq!(alpha(&raster, 20, x, y), 0, "({x}, {y}) is outside");
        }
        for (x, y) in [(10, 10), (10, 1), (1, 10), (10, 18), (18, 10)] {
            assert_eq!(alpha(&raster, 20, x, y), 255, "({x}, {y}) is inside");
        }
        // The slanted edges ramp rather than step.
        let partial = (0..20)
            .flat_map(|y| (0..20).map(move |x| (x, y)))
            .filter(|&(x, y)| (1..255).contains(&alpha(&raster, 20, x, y)))
            .count();
        assert!(partial >= 40, "{partial} partly covered pixels");
    }

    #[test]
    fn a_translation_by_a_texel_moves_the_picture_by_a_pixel() {
        let bytes = strip();
        let map = Affine::with_translation(Vector::new(1.0, 0.0));
        let to_local = map.inverse().expect("invertible");
        let resample = Resample {
            w_limit: 0.0,
            to_local: to_local.into(),
            to_device: device_of(to_local.into()),
            kernel: Kernel::Nearest,
            edge: edge_scale(to_local),
            corners: None,
            pane: None,
            clip: crate::clip::Planes::default(),
            owned: None,
            edges: Rectangle::new(Point::ORIGIN, Size::new(4.0, 1.0)),
            window: None,
            cut: None,
        };
        let out = resample.run(texels(&bytes, 4, 1), (0, 0), Size::new(5, 1));
        let reds: Vec<u8> = out.chunks(4).map(|px| px[0]).collect();
        assert_eq!(reds, [0, 0, 85, 170, 255]);
        assert_eq!(out[3], 0, "nothing left of the moved strip");
    }
}
