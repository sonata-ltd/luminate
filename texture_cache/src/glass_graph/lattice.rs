//! A CPU glass evaluator over one lattice (design v4 §7, phase 4): planes
//! with linear depth over the lattice, a coverage per texel, a uniform
//! premultiplied picture; glass with an opacity and a separable binomial
//! filter (`[1, 2, 1] / 4`, `passes` times, reach `passes`). Point-sampled
//! per texel: what the exact run operator does in a region of one covering
//! set, with the coverage as given (the D71 partition supplies areas).
//! Every value is dyadic in the tests, so the evaluation is exact in `f64`
//! whatever the order of evaluation (traversal-order independence is then
//! a byte comparison).

use super::{CachedPictureBytes, GlassScene, GlassSet, Tile};

/// Premultiplied RGBA, in the backend's space.
pub(crate) type Rgba = [f64; 4];

/// A rounded rectangle's coverage of each texel: the fraction of a 4 × 4
/// grid of sample points inside it (dyadic, sixteenths).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Shape {
    /// `[x0, y0, x1, y1]`, lattice units.
    pub(crate) rect: [f64; 4],
    pub(crate) radius: f64,
}

impl Shape {
    pub(crate) fn coverage(&self, x: i32, y: i32) -> f64 {
        let [x0, y0, x1, y1] = self.rect;
        let r = self
            .radius
            .max(0.0)
            .min((x1 - x0) / 2.0)
            .min((y1 - y0) / 2.0);
        let mut inside = 0_u32;
        for j in 0..4 {
            for i in 0..4 {
                let px = f64::from(x) + (f64::from(i) + 0.5) / 4.0;
                let py = f64::from(y) + (f64::from(j) + 0.5) / 4.0;
                if px < x0 || px >= x1 || py < y0 || py >= y1 {
                    continue;
                }
                let cx = px.clamp(x0 + r, x1 - r);
                let cy = py.clamp(y0 + r, y1 - r);
                let (dx, dy) = (px - cx, py - cy);
                if dx * dx + dy * dy <= r * r {
                    inside += 1;
                }
            }
        }
        f64::from(inside) / 16.0
    }

    /// The texels it covers part of.
    #[allow(clippy::cast_possible_truncation)] // lattice coordinates
    pub(crate) fn bounds(&self) -> Tile {
        let [x0, y0, x1, y1] = self.rect;
        Tile::new(
            x0.floor() as i32,
            y0.floor() as i32,
            x1.ceil() as i32,
            y1.ceil() as i32,
        )
    }
}

/// A glass plane's own parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Glass {
    /// Its identity, shared by all its pieces.
    pub(crate) id: usize,
    pub(crate) opacity: f64,
    /// Binomial passes: the filter's reach in texels.
    pub(crate) passes: u32,
}

/// One element of the run, in painting order: a plane or a piece of one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Element {
    /// `z = a·x + b·y + c` at texel centres; larger is nearer (as
    /// `scene::order`'s post-projective `z/w`).
    pub(crate) depth: [f64; 3],
    pub(crate) shape: Shape,
    /// Its picture, premultiplied, opacity applied (glass: before its own
    /// opacity, which the replace rule applies).
    pub(crate) colour: Rgba,
    pub(crate) glass: Option<Glass>,
    /// Version of the element (content, place).
    pub(crate) version: u64,
}

impl Element {
    fn z(&self, x: i32, y: i32) -> f64 {
        let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
        self.depth[0] * px + self.depth[1] * py + self.depth[2]
    }
}

/// A picture over a lattice region.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Image {
    pub(crate) region: Tile,
    pub(crate) texels: Vec<Rgba>,
}

impl Image {
    pub(crate) fn transparent(region: Tile) -> Self {
        let len = usize::try_from((region.x1 - region.x0) * (region.y1 - region.y0)).unwrap_or(0);
        Self {
            region,
            texels: vec![[0.0; 4]; len],
        }
    }

    fn index(&self, x: i32, y: i32) -> Option<usize> {
        let r = self.region;
        (x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1)
            .then(|| usize::try_from((y - r.y0) * (r.x1 - r.x0) + (x - r.x0)).unwrap_or(0))
    }

    /// The texel at `(x, y)`; transparent outside the region.
    pub(crate) fn at(&self, x: i32, y: i32) -> Rgba {
        self.index(x, y).map_or([0.0; 4], |i| self.texels[i])
    }

    fn set(&mut self, x: i32, y: i32, value: Rgba) {
        if let Some(i) = self.index(x, y) {
            self.texels[i] = value;
        }
    }
}

/// A scene on one lattice: a background (the run's destination, possibly
/// translucent) and the elements in painting order, all in one backdrop
/// root.
pub(crate) struct Scene {
    pub(crate) background: Box<dyn Fn(i32, i32) -> Rgba>,
    pub(crate) elements: Vec<Element>,
    /// Glass identities `0..glass`.
    pub(crate) glass: usize,
    /// Evaluate tiles in reverse (traversal-order tests).
    pub(crate) reverse_tiles: bool,
}

/// `over(s, d)`.
pub(crate) fn over(s: Rgba, d: Rgba) -> Rgba {
    std::array::from_fn(|c| s[c] + d[c] * (1.0 - s[3]))
}

impl Scene {
    fn glass_of(&self, x: usize) -> impl Iterator<Item = (usize, &Element)> {
        self.elements
            .iter()
            .enumerate()
            .filter(move |(_, e)| e.glass.is_some_and(|g| g.id == x))
    }

    /// Glass `x`'s parameters and the painting index its depth ties go by
    /// (its first piece's).
    fn glass_params(&self, x: usize) -> Option<(usize, Element)> {
        self.glass_of(x).next().map(|(i, e)| (i, *e))
    }

    /// The region `F(x, ·)` is needed over (where `x` covers) and the one
    /// `B(x, ·)` is (that, grown by the reach).
    fn regions(&self, x: usize) -> Option<(Tile, Tile)> {
        let mut out: Option<Tile> = None;
        let mut passes = 0;
        for (_, e) in self.glass_of(x) {
            let b = e.shape.bounds();
            passes = e.glass.map_or(0, |g| g.passes);
            out = Some(out.map_or(b, |o| {
                Tile::new(
                    o.x0.min(b.x0),
                    o.y0.min(b.y0),
                    o.x1.max(b.x1),
                    o.y1.max(b.y1),
                )
            }));
        }
        let out = out?;
        let r = i32::try_from(passes).unwrap_or(i32::MAX);
        Some((
            out,
            Tile::new(out.x0 - r, out.y0 - r, out.x1 + r, out.y1 + r),
        ))
    }

    /// Whether element `e` (index `i`) lies behind glass `x` at `(px, py)`:
    /// nearer `x` by depth, a tie by painting order; never `x`'s own pieces.
    fn behind(&self, i: usize, e: &Element, x: usize, px: i32, py: i32) -> bool {
        let Some((xi, xe)) = self.glass_params(x) else {
            return false;
        };
        if e.glass.is_some_and(|g| g.id == x) {
            return false;
        }
        let (ze, zx) = (e.z(px, py), xe.z(px, py));
        #[allow(clippy::float_cmp)] // an exact tie
        let tie = ze == zx;
        ze < zx || (tie && i < xi)
    }

    /// The run operator at `(px, py)`: back to front over the background,
    /// restricted to what lies behind `x` (when given), every glass in
    /// `excluded` omitted (picture included, D113), every other glass
    /// replacing with `nested`'s filtered picture.
    #[allow(clippy::many_single_char_names)] // the design's own names
    pub(crate) fn fold(
        &self,
        px: i32,
        py: i32,
        x: Option<usize>,
        excluded: &GlassSet,
        nested: &dyn Fn(usize) -> Option<Rgba>,
    ) -> Rgba {
        let mut order: Vec<(f64, usize)> = self
            .elements
            .iter()
            .enumerate()
            .map(|(i, e)| (e.z(px, py), i))
            .collect();
        // Back to front: by depth, ties by painting order.
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut s = (self.background)(px, py);
        for (_, i) in order {
            let e = &self.elements[i];
            if x.is_some_and(|x| !self.behind(i, e, x, px, py)) {
                continue;
            }
            let chi = e.shape.coverage(px, py);
            if chi == 0.0 {
                continue;
            }
            match e.glass {
                // D113: omitted whole, its picture included.
                Some(g) if excluded.contains(g.id) => {}
                Some(g) => {
                    let f = nested(g.id).unwrap_or([0.0; 4]);
                    let c = over(e.colour, f);
                    let k = chi * g.opacity;
                    s = std::array::from_fn(|ch| k * c[ch] + (1.0 - k) * s[ch]);
                }
                None => {
                    s = std::array::from_fn(|ch| {
                        chi * e.colour[ch] + (1.0 - chi * e.colour[3]) * s[ch]
                    });
                }
            }
        }
        s
    }

    /// The final picture over `region`: every element, each glass with
    /// `top(x)`, its top-level filtered backdrop.
    pub(crate) fn compose<'t>(
        &self,
        region: Tile,
        top: &'t dyn Fn(usize) -> Option<&'t Image>,
    ) -> Image {
        let mut image = Image::transparent(region);
        for y in region.y0..region.y1 {
            for x in region.x0..region.x1 {
                let value = self.fold(x, y, None, &GlassSet::default(), &|g| {
                    top(g).map(|image| image.at(x, y))
                });
                image.set(x, y, value);
            }
        }
        image
    }
}

/// The binomial filter, `passes` times, separable, transparent outside
/// `image`'s region, cut to `out`.
pub(crate) fn binomial(image: &Image, passes: u32, out: Tile) -> Image {
    let mut current = image.clone();
    let r = current.region;
    for _ in 0..passes {
        let mut next = Image::transparent(r);
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                let (a, b, c) = (current.at(x - 1, y), current.at(x, y), current.at(x + 1, y));
                next.set(
                    x,
                    y,
                    std::array::from_fn(|ch| (a[ch] + 2.0 * b[ch] + c[ch]) / 4.0),
                );
            }
        }
        let mut vertical = Image::transparent(r);
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                let (a, b, c) = (next.at(x, y - 1), next.at(x, y), next.at(x, y + 1));
                vertical.set(
                    x,
                    y,
                    std::array::from_fn(|ch| (a[ch] + 2.0 * b[ch] + c[ch]) / 4.0),
                );
            }
        }
        current = vertical;
    }
    let mut cut = Image::transparent(out);
    for y in out.y0..out.y1 {
        for x in out.x0..out.x1 {
            cut.set(x, y, current.at(x, y));
        }
    }
    cut
}

impl Scene {
    fn behind_in(&self, x: usize, tile: Tile) -> Vec<usize> {
        let mut found = GlassSet::default();
        for (i, e) in self.elements.iter().enumerate() {
            let Some(g) = e.glass else {
                continue;
            };
            if g.id == x || found.contains(g.id) {
                continue;
            }
            // Exact on texel centres: depth is linear and coverage given.
            'tile: for py in tile.y0..tile.y1 {
                for px in tile.x0..tile.x1 {
                    if e.shape.coverage(px, py) > 0.0 && self.behind(i, e, x, px, py) {
                        found.insert(g.id);
                        break 'tile;
                    }
                }
            }
        }
        found.iter().collect()
    }
}

impl GlassScene for Scene {
    fn glass_count(&self) -> usize {
        self.glass
    }

    fn for_each_tile(&self, x: usize, mut visit: impl FnMut(Tile, &[usize])) {
        let Some((_, input)) = self.regions(x) else {
            return;
        };
        let mut tiles: Vec<_> = Tile::grid(input).collect();
        if self.reverse_tiles {
            tiles.reverse();
        }
        for tile in tiles {
            visit(tile, &self.behind_in(x, tile));
        }
    }
}

impl Scene {
    pub(crate) fn glass_version(&self, x: usize) -> u64 {
        use std::hash::{Hash, Hasher};
        // The plane and everything in its root scope (one root here).
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        x.hash(&mut hasher);
        for e in &self.elements {
            e.version.hash(&mut hasher);
        }
        hasher.finish()
    }
}

impl CachedPictureBytes for Image {
    fn resident_bytes(&self) -> u64 {
        (self.texels.len() * std::mem::size_of::<Rgba>()) as u64
    }
}

/// The evaluator over a [`Scene`] (the scene is read only).
pub(crate) struct Evaluate<'a>(pub(crate) &'a Scene);

impl Evaluate<'_> {
    pub(crate) fn backdrop<'n>(
        &mut self,
        x: usize,
        excluded: &GlassSet,
        tiles: &[(Tile, Vec<usize>)],
        nested: &'n dyn Fn(usize) -> Option<&'n Image>,
    ) -> (Image, u64) {
        let scene = self.0;
        let Some((_, input)) = scene.regions(x) else {
            return (Image::transparent(Tile::new(0, 0, 0, 0)), 0);
        };
        let mut image = Image::transparent(input);
        let mut texels = 0_u64;
        for (tile, behind) in tiles {
            for py in tile.y0..tile.y1 {
                for px in tile.x0..tile.x1 {
                    let value = scene.fold(px, py, Some(x), excluded, &|g| {
                        // Only the glass the plan found behind `x` here.
                        if !behind.contains(&g) {
                            return None;
                        }
                        nested(g).map(|image| image.at(px, py))
                    });
                    image.set(px, py, value);
                    texels += 1;
                }
            }
        }
        (image, texels)
    }

    pub(crate) fn filter(&mut self, x: usize, backdrop: &Image) -> Image {
        let Some((out, _)) = self.0.regions(x) else {
            return backdrop.clone();
        };
        let passes = self
            .0
            .glass_params(x)
            .and_then(|(_, e)| e.glass)
            .map_or(0, |g| g.passes);
        binomial(backdrop, passes, out)
    }
}
