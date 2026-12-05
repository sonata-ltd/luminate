//! Drawing a 3D rendering context (D71 phase 3): its planes as one
//! depth-ordered block, each device pixel partitioned by visibility and
//! valued once, on both backends.
//!
//! Each plane covers its footprint in device space (its
//! box, rounded shape, clip and the near cut; see `context/visibility.rs`),
//! and where two planes overlap, the one nearer the eye at each point is in
//! front (D78): post-projective depth from the plane's exact supporting
//! plane (D110), planes of one supporting plane tied by painting order. A
//! pixel is the area-weighted `over` of its visibility regions, quantised
//! once at the store (D77, D93). Dense curved overlaps use the same bounded
//! subpixel sampling rule on both backends. Each plane is shaded once per pixel, at the
//! pixel's centre through its own original map, clamped to its own picture
//! when the centre falls outside it (D83, D96).
//!
//! The MSAA ping-pong, the per-sample shading and the resolve of the
//! earlier context are gone: the GPU evaluates the same partition per pixel
//! (`context_gpu.rs`, `shader/context.wgsl`), from a stage that stores each
//! plane's sample and a stage that composites every pixel once (D80).

pub(crate) mod certified;
pub(crate) mod gpu_plan;
#[cfg(test)]
mod gpu_tests;
pub(crate) mod visibility;

#[cfg(test)]
mod tests;

use iced_animate::transform::scene::{self, BackfaceVisibility};
use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Point, Rectangle, Size, border};

use crate::texture_cache::TextureCache;

/// Exact identity of the authored/storage source selected for a plane before
/// a backend freezes it into a fresh allocation. Tile/chunk selection updates
/// this evidence; deferred alias replacement deliberately does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ContextSourceEvidence {
    pub(crate) id: crate::TextureCacheId,
    pub(crate) generation: u64,
}

impl From<&TextureCache> for ContextSourceEvidence {
    fn from(cache: &TextureCache) -> Self {
        Self {
            id: cache.id(),
            generation: cache.generation(),
        }
    }
}

/// One device-lattice raster containing only R2-F footprint results. The
/// original plane remains bound for D43 point pixels; the sample shader
/// selects this cache only where the canonical `ReadMap` is minifying.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SnapshotArea {
    pub(crate) cache: TextureCache,
    pub(crate) origin: (i32, i32),
    pub(crate) size: iced_core::Size<u32>,
}

/// One plane of a 3D rendering context, as a
/// [`TextureRenderer::draw_context`](crate::TextureRenderer::draw_context)
/// draws it: a recorded texture placed in the context by a 4×4 matrix.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ContextPlane {
    /// The texture the plane shows.
    pub cache: TextureCache,
    /// The semantic storage source accepted before deferred backend freezing.
    pub(crate) source_evidence: ContextSourceEvidence,
    /// Where the texture lies in the plane's own layout space, padding
    /// included.
    pub bounds: Rectangle,
    /// The plane's box in the same space: what is drawn, ordered and hit.
    pub content: Rectangle,
    /// From the plane's layout space to the space the context is drawn into.
    pub transform: Matrix3d,
    /// Whether the plane is drawn while its back faces the viewer.
    pub backface: BackfaceVisibility,
    /// Its opacity, `0.0..=1.0`.
    pub opacity: f32,
    /// The box's corners, rounded in the plane's own space.
    pub corners: border::Radius,
    /// How the texture is reconstructed, as a composite of it would be.
    pub filter: crate::FilterQuality,
    /// The clips of the layers around the plane, in the space the context
    /// is drawn into: its footprint is cut to it.
    pub(crate) clip: Option<crate::clip::ClipPolygon>,
    /// The box whose corners are rounded, when it is more than `content`:
    /// for one tile of a layer, the whole layer's.
    pub(crate) shape: Option<Rectangle>,
    /// For a tile of a layer, or a surface of part of one: the layer's
    /// rectangle and texels per unit. Its texture is read as a window of the
    /// layer's texel grid, with the arithmetic the whole layer is read with.
    pub(crate) window: Option<(Rectangle, f32)>,
    /// D83: storage pieces share one centre-selected source, independently
    /// of their clipped footprints and their paint order.
    pub(crate) sample_family: u64,
    pub(crate) sample_grid: Option<crate::sampling::SourceGrid>,
    pub(crate) sample_owned: Option<[f32; 4]>,
    /// D44: immutable native snapshot bytes sampled by this deferred plane.
    /// Run boundaries prepare the sparse mip windows before any accepted
    /// source handle can be rerecorded. Software evaluates them directly;
    /// wgpu replaces them with one exact device-raster read while retaining
    /// this plane's independent coverage and ordering geometry.
    pub(crate) snapshot: Option<crate::snapshot_mip::Sampling>,
    /// Software's immutable sparse mip windows for [`Self::snapshot`].
    /// Filled exactly once at the deferred run boundary.
    #[cfg(feature = "tiny-skia")]
    pub(crate) snapshot_prepared: Option<std::sync::Arc<crate::snapshot_mip::Prepared>>,
    /// Wgpu's R2-F-only device raster. Point pixels continue through the
    /// original cache and reconstruction kernel bit for bit.
    pub(crate) snapshot_area: Option<SnapshotArea>,
    /// A sampling map independent of this plane's coverage transform. Wgpu
    /// uses it after integrating a snapshot footprint into a device raster.
    pub(crate) sample_read: Option<crate::read::ReadMap>,
    /// Source data retained for D83 although its authored cut has no
    /// surviving geometry. Never ordered, covered, hit or clipped as a draw.
    pub(crate) sample_only: bool,
    /// The GPU's approved inverse warp and corner mask, evaluated as one
    /// canonical sample before the run's exact fold. CPU's affine fallback
    /// is carried in `transform` and leaves this field empty.
    pub(crate) warp: Option<crate::warp::SampleWarp>,
    /// One piece of the plane, already ordered: its outline in the space
    /// the context is drawn into (see [`piece`](Self::piece)).
    pub(crate) piece: Option<Vec<Point>>,
    /// The box a pointer hits, when narrower than `content`: a filtered
    /// plane shows its filter's extent (a shadow, say), hit as its box.
    pub(crate) hit: Option<Rectangle>,
    /// Source-space radii when filtering has baked the corners into the texture.
    pub(crate) hit_radii: [f32; 4],
    /// D110: the complete effective matrix of the plane's plane-defining
    /// ancestor, whose `z = 0` image is the plane it is ordered by; `None`
    /// when that is the plane itself (`transform`).
    pub(crate) support: Option<Matrix3d>,
    /// Nested contexts below flat boundaries, outermost first. Two planes
    /// use the deepest context they share for depth; other planes see only
    /// their flattened ancestor's support. This changes ordering, never stores.
    pub(crate) nested_order: Vec<(u64, Matrix3d)>,
    /// D93 / A4: its painting-order block in a composition run (a flat
    /// composite one of its own, a 3D context one for all its planes). A
    /// later block is in front of an earlier one wherever both cover; depth
    /// orders planes only within a block. `0` outside runs.
    pub(crate) block: u32,
    /// How this plane combines in a composition run. Outside a run it is
    /// ordinary source-over.
    pub(crate) op: crate::runs::RunOp,
    /// D94/D108/D109 glass carried into composition runs. The exclusion
    /// graph resolves it before the ordinary context evaluator sees it.
    pub(crate) glass: Option<crate::runs::GlassPlane>,
}

impl ContextPlane {
    /// Selects a different authored/storage source (a tile, chunk or exact
    /// retained picture). Backend freezing must replace `cache` directly so
    /// this evidence continues to name the accepted source version.
    pub(crate) fn set_source(&mut self, cache: TextureCache) {
        self.source_evidence = ContextSourceEvidence::from(&cache);
        self.cache = cache;
    }

    /// Captures a public plane for this draw. The caller may have rerecorded
    /// or replaced its cache since construction. Deferred storage aliases
    /// keep the evidence captured here.
    pub(crate) fn for_draw(&self, root: crate::TextureCacheId) -> Self {
        let mut plane = self.clone();
        plane.source_evidence = ContextSourceEvidence::from(&self.cache);
        if let Some(glass) = plane.glass.as_mut() {
            glass.root = root;
        }
        plane
    }

    /// Carries the drawing and every level of its ordering geometry.
    pub(crate) fn carry(&mut self, map: Matrix3d) {
        self.transform = map * self.transform;
        if let Some(grid) = &mut self.sample_grid {
            grid.carry(map);
        }
        self.support = self.support.map(|support| map * support);
        for (_, support) in &mut self.nested_order {
            *support = map * *support;
        }
    }

    /// The rectangle the texture is read through: its own, or its layer's.
    pub(crate) fn layer(&self) -> Rectangle {
        self.window.map_or(self.bounds, |(layer, _)| layer)
    }

    /// Equality of the per-plane inputs to `exact_elements`. IDs, rounded
    /// source boxes and inverse warps come from the current placement on every hit.
    fn same_hit_geometry(&self, other: &Self) -> bool {
        self.transform == other.transform
            && self.content == other.content
            && self.shape() == other.shape()
            && self.backface == other.backface
            && self.corners == other.corners
            && self.clip == other.clip
            && self.piece == other.piece
            && self.support == other.support
            && self.nested_order == other.nested_order
            && self.block == other.block
            && self.sample_only == other.sample_only
    }

    /// The box whose corners are rounded.
    pub(crate) fn shape(&self) -> Rectangle {
        self.shape.unwrap_or(self.content)
    }

    fn hits_source(&self, point: Point) -> bool {
        let Some(bounds) = self.hit else {
            return true;
        };
        if !bounds.contains(point) {
            return false;
        }
        if self.hit_radii == [0.; 4] {
            return true;
        }
        let left = f64::from(point.x) - f64::from(bounds.x);
        let top = f64::from(point.y) - f64::from(bounds.y);
        let right = f64::from(bounds.width) - left;
        let bottom = f64::from(bounds.height) - top;
        [(left, top), (right, top), (right, bottom), (left, bottom)]
            .into_iter()
            .zip(self.hit_radii.map(f64::from))
            .all(|((x, y), r)| x >= r || y >= r || (r - x).hypot(r - y) <= r)
    }

    /// The texture of `cache`, recorded over `bounds`, showing `content`
    /// under `transform`; visible from behind, opaque and square.
    #[must_use]
    pub fn new(
        cache: TextureCache,
        bounds: Rectangle,
        content: Rectangle,
        transform: Matrix3d,
    ) -> Self {
        let source_evidence = ContextSourceEvidence::from(&cache);
        Self {
            cache,
            source_evidence,
            bounds,
            content,
            transform,
            backface: BackfaceVisibility::Visible,
            opacity: 1.0,
            corners: border::Radius::default(),
            filter: crate::FilterQuality::Bilinear,
            clip: None,
            shape: None,
            window: None,
            sample_family: 0,
            sample_grid: None,
            sample_owned: None,
            snapshot: None,
            #[cfg(feature = "tiny-skia")]
            snapshot_prepared: None,
            snapshot_area: None,
            sample_read: None,
            sample_only: false,
            warp: None,
            piece: None,
            hit: None,
            hit_radii: [0.; 4],
            support: None,
            nested_order: Vec::new(),
            block: 0,
            op: crate::runs::RunOp::Over,
            glass: None,
        }
    }

    /// One piece of the plane, already ordered: its convex outline in the
    /// space the context is drawn into. When every plane given to
    /// [`TextureRenderer::draw_context`](crate::TextureRenderer::draw_context)
    /// has one, the planes are its pieces **in drawing order** (back to
    /// front, a plane possibly several times): a renderer draws each cut to
    /// its piece (and its clip), in the order given, without ordering them
    /// again. A context with a backdrop filter in it is drawn so, each
    /// piece of the filtered plane with its own backdrop.
    #[must_use]
    pub fn piece(&self) -> Option<&[Point]> {
        self.piece.as_deref()
    }

    /// The plane as the scene geometry orders and hit-tests it.
    #[must_use]
    pub fn as_scene_plane(&self) -> scene::Plane {
        scene::Plane {
            transform: self.transform,
            bounds: if self.sample_only {
                Rectangle::new(self.content.position(), Size::ZERO)
            } else {
                self.content
            },
            backface: self.backface,
        }
    }
}

#[cfg(feature = "tiny-skia")]
type SampleRead = (Size<u32>, Option<crate::sampling::WindowRead>);

/// A context ready to draw on the CPU: its planes' exact footprints (the
/// certified tier's elements) over the device pixels they may touch, and
/// what each plane needs to shade them. (Finish pass RUNSON: no chord
/// polygon is built any more — a huge radius made `visibility::elements`
/// lay out astronomically many chords before a pixel was drawn.)
#[cfg(any(feature = "tiny-skia", test))]
#[derive(Debug, Clone)]
pub(crate) struct Prepared {
    /// The device pixels the context covers, whole pixels, within the clip.
    #[cfg(feature = "tiny-skia")]
    pub(crate) device: Rectangle,
    /// The planes' exact footprints and depth, ready to value pixels.
    pub(crate) context: certified::Context,
    /// From the space the context is drawn into to device pixels (the
    /// cached plan's key, `rasterise`).
    #[cfg(feature = "tiny-skia")]
    pub(crate) to_device: Affine,
    #[cfg(feature = "tiny-skia")]
    reads: std::cell::RefCell<Vec<Option<SampleRead>>>,
}

/// Whether `planes` are pieces already in drawing order.
fn forced(planes: &[ContextPlane]) -> bool {
    planes.iter().any(|plane| !plane.sample_only)
        && planes
            .iter()
            .filter(|plane| !plane.sample_only)
            .all(|plane| plane.piece.is_some())
}

/// Lays out `planes`, drawn into a space that `to_device` maps to device
/// pixels, over the device pixels they cover within `clip` (device pixels).
/// `None` when nothing is visible. (`_scale`, the device pixels per unit,
/// is kept for the callers: no plane is judged by its thickness any more;
/// a thin plane covers its area.)
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) fn prepare(
    planes: &[ContextPlane],
    to_device: Affine,
    _scale: f32,
    clip: Rectangle,
) -> Option<Prepared> {
    let elements = exact_elements(planes, to_device);
    if elements.is_empty() {
        return None;
    }
    // The exact footprints' pixel ranges (whole pixels, `[x0, x1)`).
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for e in &elements {
        let [a, b, c, d] = e.footprint.bbox;
        x0 = x0.min(a);
        y0 = y0.min(b);
        x1 = x1.max(c);
        y1 = y1.max(d);
    }
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)] // pixel ranges within ±2^29
    let covered = Rectangle::new(
        Point::new(x0 as f32, y0 as f32),
        Size::new((x1 - x0) as f32, (y1 - y0) as f32),
    );
    let device = whole_pixels(covered.intersection(&clip)?);
    let drawable = device.width >= 1.0 && device.height >= 1.0;
    if !drawable || !crate::geometry::is_finite(device) {
        return None;
    }
    Some(Prepared {
        #[cfg(feature = "tiny-skia")]
        device,
        context: certified::Context::new(elements),
        #[cfg(feature = "tiny-skia")]
        to_device,
        #[cfg(feature = "tiny-skia")]
        reads: std::cell::RefCell::new(vec![None; planes.len()]),
    })
}

/// Finish pass GPUK: a context ready for the GPU's certified evaluation
/// (`gpu_plan.rs`, `context.wgsl`).
#[derive(Debug, Clone)]
pub(crate) struct PreparedGpu {
    /// The device pixels the plan covers, whole pixels, within the clip.
    #[cfg(feature = "wgpu")]
    pub(crate) device: Rectangle,
    pub(crate) plan: std::sync::Arc<gpu_plan::GpuPlan>,
    /// Authored operations are runtime inputs, independent of geometry caching.
    #[cfg(feature = "wgpu")]
    pub(crate) ops: Vec<crate::runs::RunOp>,
    /// Index in plan.context.elements of the partition-only backdrop marker.
    #[cfg(feature = "wgpu")]
    pub(crate) marker: Option<usize>,
}

/// Lays out `planes` for the GPU over the device pixels they may touch
/// within `shown` (device pixels): only the planes `textured` (one without
/// a texture shows nothing and hides nothing). The plan depends on the
/// geometry alone and is kept at rest in the window store.
pub(crate) fn prepare_gpu(
    cache: &gpu_plan::Cache,
    planes: &[ContextPlane],
    textured: &[bool],
    to_device: Affine,
    shown: Rectangle,
) -> Option<PreparedGpu> {
    #[cfg(feature = "wgpu")]
    let _span = crate::timing::cpu_span("context prepare geometry key cached plan");
    if !crate::geometry::is_finite(shown) {
        return None;
    }
    let key = gpu_plan::key(planes, textured, to_device, shown);
    let plan = cache.cached(key, || {
        let elements: Vec<certified::Element> = exact_elements(planes, to_device)
            .into_iter()
            .filter(|e| textured.get(e.plane).copied().unwrap_or(false))
            .collect();
        let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
        for e in &elements {
            let [a, b, c, d] = e.footprint.bbox.map(i64::from);
            if c <= a || d <= b {
                continue;
            }
            x0 = x0.min(a);
            y0 = y0.min(b);
            x1 = x1.max(c);
            y1 = y1.max(d);
        }
        let floor = |v: f32| f64::from(v).floor() as i64;
        let ceil = |v: f32| f64::from(v).ceil() as i64;
        let (x0, y0) = (x0.max(floor(shown.x)), y0.max(floor(shown.y)));
        let (x1, y1) = (
            x1.min(ceil(shown.x + shown.width)),
            y1.min(ceil(shown.y + shown.height)),
        );
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let origin = [i32::try_from(x0).ok()?, i32::try_from(y0).ok()?];
        let size = [u32::try_from(x1 - x0).ok()?, u32::try_from(y1 - y0).ok()?];
        let context = certified::Context::new(elements);
        Some(gpu_plan::build(&context, origin, size))
    })?;
    #[cfg(feature = "wgpu")]
    let device = Rectangle::new(
        Point::new(plan.origin[0] as f32, plan.origin[1] as f32),
        Size::new(plan.size[0] as f32, plan.size[1] as f32),
    );
    Some(PreparedGpu {
        #[cfg(feature = "wgpu")]
        device,
        plan,
        #[cfg(feature = "wgpu")]
        ops: planes.iter().map(|p| p.op).collect(),
        #[cfg(feature = "wgpu")]
        marker: None,
    })
}

/// `rect` grown outwards to whole pixels.
#[cfg(any(feature = "tiny-skia", test))]
fn whole_pixels(rect: Rectangle) -> Rectangle {
    let (left, top) = (rect.x.floor(), rect.y.floor());
    let (right, bottom) = ((rect.x + rect.width).ceil(), (rect.y + rect.height).ceil());
    Rectangle::new(Point::new(left, top), Size::new(right - left, bottom - top))
}

/// Rasterises `prepared` on the CPU: straight RGBA8 over `prepared.device`,
/// every pixel valued once over transparent (tiny-skia then blends it, as
/// it blends any image), in the texture's encoded space (D62), quantised
/// once. The byte is decided by the certified tier (`certified.rs`: exact
/// conic corners, depth cells) or, where its enclosure straddles a
/// threshold, by the exact evaluator (`coverage::run::evaluate_pixel`,
/// D82/D111). `textures[i]` is plane `i`'s texture, `None` if it has none.
#[cfg(feature = "tiny-skia")]
#[allow(clippy::cast_possible_wrap)] // pixel counts far below i32::MAX
pub(crate) fn rasterise(
    cache: &gpu_plan::Cache,
    prepared: &Prepared,
    planes: &[ContextPlane],
    textures: &[Option<crate::resample::Texels<'_>>],
) -> Vec<u8> {
    let exact = &prepared.context;
    let device = prepared.device;
    let (width, height) = (device.width as usize, device.height as usize);
    let origin = [device.x as i32, device.y as i32];
    let mut out = vec![0_u8; width * height * 4];
    // Finish pass GPUK: the plan the GPU reads, kept at rest, says which
    // elements cover a pixel and how (whole or cut into regions); its
    // certified fold decides most pixels without the per-pixel walk below.
    let textured: Vec<bool> = textures.iter().map(Option::is_some).collect();
    let plan = prepare_gpu(cache, planes, &textured, prepared.to_device, device).map(|p| p.plan);
    for row in 0..height {
        for column in 0..width {
            let (px, py) = (origin[0] + column as i32, origin[1] + row as i32);
            let held = |index: usize| sample_at(prepared, planes, textures, index, px, py);
            if let Some(plan) = &plan {
                match planned(plan, px, py, &held) {
                    Planned::Nothing => continue,
                    Planned::Decided(bytes) => {
                        let at = (row * width + column) * 4;
                        crate::resample::write_straight(
                            &mut out[at..at + 4],
                            bytes.map(f32::from),
                            1.0,
                        );
                        continue;
                    }
                    Planned::Undecided => {}
                }
            }
            if exact
                .elements
                .iter()
                .all(|e| e.footprint.classify(px, py) == crate::coverage::geometry::Class::Outside)
            {
                continue;
            }
            let memo = std::cell::RefCell::new(vec![None; exact.elements.len()]);
            let sample = |element: usize| -> [f64; 4] {
                if let Some(v) = memo.borrow()[element] {
                    return v;
                }
                let v = held(exact.elements[element].plane);
                memo.borrow_mut()[element] = Some(v);
                v
            };
            let enclosed =
                |element: usize| sample(element).map(|v| crate::coverage::fast::F::ratio(v, 255.0));
            let decided = certified::TOLERANCES
                .iter()
                .find_map(|&tol| exact.pixel(px, py, &enclosed, tol));
            let bytes = match decided {
                Some(bytes) => bytes,
                None => match exactly(exact, px, py, &sample) {
                    Ok(bytes) => bytes,
                    Err(error) => crate::coverage::undecided(error),
                },
            };
            let at = (row * width + column) * 4;
            crate::resample::write_straight(&mut out[at..at + 4], bytes.map(f32::from), 1.0);
        }
    }
    out
}

/// What the plan decided of a pixel on the CPU.
#[cfg(feature = "tiny-skia")]
pub(crate) enum Planned {
    /// No element touches it.
    Nothing,
    Decided([u8; 4]),
    /// Left to the per-pixel tiers.
    Undecided,
}

/// Pixel `(px, py)` by `plan` on the CPU's encoded store over transparent:
/// the elements' samples (`held(plane)`, in steps) folded in `fast::F`
/// over each region (a whole pixel is one region of area 1), decided by
/// `fast::decide` (finish pass GPUK).
#[cfg(feature = "tiny-skia")]
fn planned(
    plan: &gpu_plan::GpuPlan,
    px: i32,
    py: i32,
    held: &dyn Fn(usize) -> [f64; 4],
) -> Planned {
    planned_with_destination(plan, px, py, held, None)
}

/// [`planned`] over the actual encoded destination. The plan's `f64`
/// enclosures either certify the same once-quantised byte as the exact tier
/// or return [`Planned::Undecided`]; they never introduce an intermediate
/// store or blend.
#[cfg(feature = "tiny-skia")]
pub(crate) fn planned_over(
    plan: &gpu_plan::GpuPlan,
    px: i32,
    py: i32,
    held: &dyn Fn(usize) -> [f64; 4],
    dst: [u8; 4],
) -> Planned {
    planned_with_destination(plan, px, py, held, Some(dst))
}

#[cfg(feature = "tiny-skia")]
fn planned_with_destination(
    plan: &gpu_plan::GpuPlan,
    px: i32,
    py: i32,
    held: &dyn Fn(usize) -> [f64; 4],
    dst: Option<[u8; 4]>,
) -> Planned {
    use crate::coverage::fast::{self, F};
    use gpu_plan::PlanPixel;
    let (x, y) = (px - plan.origin[0], py - plan.origin[1]);
    if x < 0
        || y < 0
        || i64::from(x) >= i64::from(plan.size[0])
        || i64::from(y) >= i64::from(plan.size[1])
    {
        return Planned::Nothing;
    }
    let pixel = plan.at(x, y);
    if dst.is_none()
        && let PlanPixel::Whole(members) = &pixel
        && let [only] = members.as_slice()
    {
        // One element over the whole pixel: its sample (in steps, exact in
        // `f64`) is the value; D85's nearest byte of each step, colour at
        // most alpha, exactly as `fast::decide` stores an exact value.
        let s = held(plan.elements[*only as usize].0);
        if s.iter().all(|v| v.is_finite() && (0.0..=255.0).contains(v)) {
            let byte = |v: f64| (v + 0.5).floor() as u8;
            let a = byte(s[3]);
            return Planned::Decided([byte(s[0]).min(a), byte(s[1]).min(a), byte(s[2]).min(a), a]);
        }
        return Planned::Undecided;
    }
    let memo = std::cell::RefCell::new(vec![None; plan.elements.len()]);
    let sample = |e: u32| -> [F; 4] {
        if let Some(v) = memo.borrow()[e as usize] {
            return v;
        }
        let v = held(plan.elements[e as usize].0).map(|v| F::ratio(v, 255.0));
        memo.borrow_mut()[e as usize] = Some(v);
        v
    };
    let destination = dst.map_or([F::ZERO; 4], |dst| {
        dst.map(|channel| F::ratio(f64::from(channel), 255.0))
    });
    let fold = |members: &[u32]| {
        let mut s = destination;
        for &e in members.iter().rev() {
            let x = sample(e);
            let keep = F::ONE.sub(x[3]);
            s = std::array::from_fn(|c| x[c].add(keep.mul(s[c])));
        }
        s
    };
    // `v` (2^-62 units, `v ≤ 2^62`) as an `f64` below or above it.
    let fixed = |v: u64, up: bool| {
        let f = v as f64;
        let back = f as u64;
        let f = if up && back < v {
            f.next_up()
        } else if !up && back > v {
            f.next_down()
        } else {
            f
        };
        f / 4_611_686_018_427_387_904.0
    };
    let total = match pixel {
        PlanPixel::Unsupported => return Planned::Undecided,
        PlanPixel::Whole(members) if members.is_empty() => return Planned::Nothing,
        PlanPixel::Whole(members) => fold(&members),
        PlanPixel::Cut(regions, slack) => {
            let mut total = [F {
                lo: 0.0,
                hi: f64::from(slack) / 2_147_483_648.0,
            }; 4];
            for ([lo, hi], members) in &regions {
                let area = F {
                    lo: fixed(*lo, false),
                    hi: fixed(*hi, true),
                };
                let s = fold(members);
                for c in 0..4 {
                    total[c] = total[c].add(area.mul(s[c]));
                }
            }
            total
        }
    };
    if !total.iter().all(|v| v.is_finite()) {
        return Planned::Undecided;
    }
    fast::decide(crate::coverage::run::Space::Encoded, &total)
        .map_or(Planned::Undecided, Planned::Decided)
}

#[cfg(feature = "tiny-skia")]
fn trace_cpu_area_pixel(px: i32, py: i32) -> bool {
    static PIXEL: std::sync::OnceLock<Option<(i32, i32)>> = std::sync::OnceLock::new();
    static RECORDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    *PIXEL.get_or_init(|| {
        let value = std::env::var("LUMINATE_TRACE_CPU_AREA_PIXEL").ok()?;
        let (x, y) = value.split_once(',')?;
        Some((x.parse().ok()?, y.parse().ok()?))
    }) == Some((px, py))
        && RECORDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64
}

/// Plane `index`'s sample at pixel `(px, py)` (D83/D96), in steps
/// (`0..=255`, exact in `f64`: an `f32` times an `f32`), premultiplied,
/// opacity applied once; transparent without a texture or behind the eye.
#[cfg(feature = "tiny-skia")]
pub(crate) fn sample_at(
    prepared: &Prepared,
    planes: &[ContextPlane],
    textures: &[Option<crate::resample::Texels<'_>>],
    index: usize,
    px: i32,
    py: i32,
) -> [f64; 4] {
    sample_at_with_point_coverage(
        prepared,
        planes,
        textures,
        index,
        px,
        py,
        PointCoverage::Sample,
    )
}

#[cfg(feature = "tiny-skia")]
#[derive(Clone, Copy)]
enum PointCoverage {
    Sample,
    /// Named-source D43 pixels are folded through their source geometry,
    /// which already owns the near cut and source-extent coverage.
    SourceGeometry,
}

#[cfg(feature = "tiny-skia")]
#[allow(
    clippy::too_many_lines,
    reason = "keep the canonical CPU sample stages together"
)]
fn sample_at_with_point_coverage(
    prepared: &Prepared,
    planes: &[ContextPlane],
    textures: &[Option<crate::resample::Texels<'_>>],
    index: usize,
    px: i32,
    py: i32,
    point_coverage: PointCoverage,
) -> [f64; 4] {
    use crate::resample::Kernel;
    let mut reads = prepared.reads.borrow_mut();
    for (i, texture) in textures.iter().enumerate() {
        if let Some(texture) = texture
            && reads[i]
                .as_ref()
                .is_none_or(|(size, _)| *size != texture.size)
        {
            reads[i] = Some((
                texture.size,
                crate::sampling::WindowRead::new(&planes[i], prepared.to_device, texture.size),
            ));
        }
    }
    let pixel = (i64::from(px), i64::from(py));
    let plane = &planes[index];
    // Each geometric piece prepares the area samples for its own destination
    // pixels. Only D43 point reconstruction needs the physical centre owner,
    // which can be a different piece of this same logical source.
    let point = || {
        let owner = crate::sampling::owner(
            index,
            pixel,
            |i| planes[i].sample_family,
            |i| reads[i].and_then(|(_, read)| read),
            planes.len(),
        )?;
        let texels = textures[owner].as_ref()?;
        let read = reads[owner]?.1?;
        let (x, y) = read.point(pixel, plane.filter == crate::FilterQuality::Snap)?;
        let value = texels.sample_domain(
            Kernel::for_filter(plane.filter),
            x,
            y,
            read.offset,
            read.grid,
            read.domain,
        );
        if trace_cpu_area_pixel(px, py) {
            eprintln!(
                "CPU D43 point pixel=({px},{py}) coordinate=({x},{y}) filter={:?} offset={:?} grid={:?} domain={:?} raw={value:?} read={:?} source_grid={:?} bounds={:?} content={:?} shape={:?} window={:?} transform={:?}",
                plane.filter,
                read.offset,
                read.grid,
                read.domain,
                read.read,
                plane.sample_grid,
                plane.bounds,
                plane.content,
                plane.shape,
                plane.window,
                plane.transform
            );
        }
        Some(value)
    };
    let colour = match plane.snapshot_prepared.as_deref() {
        Some(snapshot) => {
            let Some(read) = reads[index].and_then(|(_, read)| read) else {
                return [0.0; 4];
            };
            let footprint = read.read.area_footprint(pixel);
            let sampled = snapshot.sample_read(read.read, pixel);
            if trace_cpu_area_pixel(px, py) {
                eprintln!(
                    "CPU area sample pixel=({px},{py}) plane={index} read={:?} footprint={footprint:?} sampled={sampled:?} transform={:?} shape={:?} sample_read={:?}",
                    read.read,
                    plane.transform,
                    plane.shape(),
                    plane.sample_read
                );
            }
            match sampled {
                Some(crate::snapshot_mip::ReadSample::Area(area)) => {
                    crate::diagnostics::add(|local| &local.snapshot_footprint_samples, 1);
                    if plane
                        .snapshot
                        .as_ref()
                        .is_some_and(|sampling| sampling.filtered)
                    {
                        crate::diagnostics::add(|local| &local.final_reader_footprint_samples, 1);
                    }
                    area
                }
                Some(crate::snapshot_mip::ReadSample::Point) => match point() {
                    Some(point) => match point_coverage {
                        PointCoverage::Sample => {
                            let Some(footprint) = footprint else {
                                return [0.; 4];
                            };
                            point.map(|channel| channel * footprint.visible_fraction)
                        }
                        PointCoverage::SourceGeometry => point,
                    },
                    None => return [0.0; 4],
                },
                None => panic!(
                    "invalid prepared snapshot area: pixel={pixel:?} read={:?} footprint={footprint:?} {}",
                    read.read,
                    snapshot.diagnostic_windows()
                ),
            }
        }
        None => match point() {
            Some(point) => point,
            None => return [0.0; 4],
        },
    };
    let opacity = match plane.op {
        crate::runs::RunOp::Over => f64::from(plane.opacity.clamp(0.0, 1.0)),
        crate::runs::RunOp::Replace { .. } => 1.0,
    };
    let a = colour[3].clamp(0.0, 255.0);
    let held = |c: f32| f64::from(c.clamp(0.0, a)) * opacity;
    [held(colour[0]), held(colour[1]), held(colour[2]), held(a)]
}

/// A normal CPU plane's canonical sample as exact encoded BGRA values.
#[cfg(feature = "tiny-skia")]
pub(crate) fn sample_at_exact(
    prepared: &Prepared,
    planes: &[ContextPlane],
    textures: &[Option<crate::resample::Texels<'_>>],
    index: usize,
    px: i32,
    py: i32,
) -> [crate::coverage::Q; 4] {
    use crate::coverage::{Q, q64};
    let unit = Q::from_integer(255.into());
    sample_at(prepared, planes, textures, index, px, py)
        .map(|v| q64(v).expect("finite canonical sample") / &unit)
}

/// Materialises one named-source backdrop pixel, before the final reader
/// applies its own geometry. An R2 source sample already includes source
/// bounds, source clip and near-cut visibility; source-plane coverage must
/// not multiply that result again. D43 retains its original geometric fold.
#[cfg(feature = "tiny-skia")]
pub(crate) fn named_source_pixel(
    prepared: &Prepared,
    plane: &ContextPlane,
    texture: Option<crate::resample::Texels<'_>>,
    read: Option<crate::sampling::WindowRead>,
    px: i32,
    py: i32,
) -> Result<[u8; 4], crate::coverage::run::DecisionError> {
    if let (Some(snapshot), Some(read)) = (&plane.snapshot_prepared, read) {
        let footprint = read.read.area_footprint((i64::from(px), i64::from(py)));
        match snapshot.sample_read(read.read, (i64::from(px), i64::from(py))) {
            Some(crate::snapshot_mip::ReadSample::Area(area)) => {
                // Named source storage excludes its picture's effects;
                // opacity and final Reader/P/G coverage belong downstream.
                debug_assert_eq!(plane.opacity, 1.0);
                crate::diagnostics::add(|local| &local.snapshot_footprint_samples, 1);
                if trace_cpu_area_pixel(px, py) {
                    eprintln!(
                        "CPU named source owns coverage pixel=({px},{py}) footprint={footprint:?} sampled={area:?}"
                    );
                }
                let byte = |value: f32| (f64::from(value).clamp(0.0, 255.0) + 0.5).floor() as u8;
                let alpha = byte(area[3]);
                return Ok([
                    byte(area[0]).min(alpha),
                    byte(area[1]).min(alpha),
                    byte(area[2]).min(alpha),
                    alpha,
                ]);
            }
            Some(crate::snapshot_mip::ReadSample::Point) => {} // Established D43 point reconstruction and coverage.
            None => panic!(
                "invalid prepared named snapshot area: pixel=({px},{py}) read={:?} footprint={footprint:?} {}",
                read.read,
                snapshot.diagnostic_windows()
            ),
        }
    }
    let planes = std::slice::from_ref(plane);
    let textures = [texture];
    let zero = std::array::from_fn(|_| crate::coverage::Q::from_integer(0.into()));
    pixel_over(
        prepared,
        planes,
        px,
        py,
        &|_| {
            let unit = crate::coverage::Q::from_integer(255.into());
            sample_at_with_point_coverage(
                prepared,
                planes,
                &textures,
                0,
                px,
                py,
                PointCoverage::SourceGeometry,
            )
            .map(|value| {
                crate::coverage::q64(value).expect("finite canonical point sample") / &unit
            })
        },
        &zero,
        crate::coverage::run::Space::Encoded,
    )
}

/// One final run pixel over its actual destination. Samples are supplied
/// separately from geometry so a resolved glass picture uses its own
/// reader-lattice map. Channel order must match `dst` (CPU callers use
/// encoded BGRA). No transparent intermediate store or Over substitution.
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) fn pixel_over(
    prepared: &Prepared,
    planes: &[ContextPlane],
    px: i32,
    py: i32,
    sample: &dyn Fn(usize) -> [crate::coverage::Q; 4],
    dst: &[crate::coverage::Q; 4],
    space: crate::coverage::run::Space,
) -> Result<[u8; 4], crate::coverage::run::DecisionError> {
    crate::coverage::run::resource_scope(px, py, || {
        use crate::coverage::run::{ElementOp, RunElement, evaluate_pixel};
        let elements: Vec<_> = prepared
            .context
            .elements
            .iter()
            .map(|e| RunElement {
                footprint: &e.footprint,
                block: e.block,
                op: match planes[e.plane].op {
                    crate::runs::RunOp::Over => ElementOp::Over,
                    crate::runs::RunOp::Replace { opacity } => ElementOp::Replace {
                        opacity: crate::coverage::q32(opacity.clamp(0.0, 1.0))
                            .expect("finite authored opacity"),
                    },
                },
            })
            .collect();
        let samples: Vec<_> = prepared
            .context
            .elements
            .iter()
            .map(|e| sample(e.plane))
            .collect();
        #[cfg(feature = "tiny-skia")]
        if trace_cpu_area_pixel(px, py) {
            let plan = prepare_gpu(
                &gpu_plan::Cache::default(),
                planes,
                &vec![true; planes.len()],
                prepared.to_device,
                Rectangle::new(Point::new(px as f32, py as f32), Size::new(1.0, 1.0)),
            );
            eprintln!(
                "CPU area source fold pixel=({px},{py}) samples={samples:?} geometry={:?}",
                plan.as_ref()
                    .map(|p| p.plan.at(px - p.plan.origin[0], py - p.plan.origin[1]))
            );
        }
        evaluate_pixel(&elements, &samples, dst, space, px, py).map(|d| d.byte)
    })
}

/// One final run pixel with logical glass Reader/P roles folded once at
/// their shared painting rank. Geometry and samples remain independent:
/// Reader supplies F, Picture supplies P, and the exact evaluator chooses
/// reader-only, overlap, picture-only or neither from their footprints.
#[cfg(all(feature = "tiny-skia", test))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirror the shared exact grouped evaluator"
)]
pub(crate) fn pixel_over_grouped(
    prepared: &Prepared,
    planes: &[ContextPlane],
    roles: &[crate::glass_graph::GroupPlane],
    px: i32,
    py: i32,
    sample: &dyn Fn(usize) -> [crate::coverage::Q; 4],
    dst: &[crate::coverage::Q; 4],
    space: crate::coverage::run::Space,
) -> Result<[u8; 4], crate::coverage::run::DecisionError> {
    pixel_over_grouped_masked(
        prepared,
        planes,
        roles,
        px,
        py,
        sample,
        &|_| crate::coverage::Q::from_integer(1.into()),
        dst,
        space,
    )
}

/// Builds the invariant exact program for the unmasked grouped CPU path.
/// Plane samples and destination bytes remain per-pixel.
#[cfg(feature = "tiny-skia")]
pub(crate) fn prepare_grouped_pixels<'a>(
    prepared: &'a Prepared,
    roles: &[crate::glass_graph::GroupPlane],
    px: i32,
    py: i32,
) -> Result<crate::coverage::run::GroupedProgram<'a>, crate::coverage::run::DecisionError> {
    use crate::coverage::run::{ElementOp, RunElement, prepare_grouped_program};
    let elements: Vec<_> = prepared
        .context
        .elements
        .iter()
        .map(|element| RunElement {
            footprint: &element.footprint,
            block: element.block,
            op: ElementOp::Over,
        })
        .collect();
    let paintings: Vec<_> = prepared
        .context
        .elements
        .iter()
        .map(|element| roles[element.plane].painting)
        .collect();
    let groups: Vec<_> = prepared
        .context
        .elements
        .iter()
        .map(|element| roles[element.plane].group.clone())
        .collect();
    prepare_grouped_program(&elements, &paintings, &groups, px, py)
}

/// Evaluates one pixel with [`prepare_grouped_pixels`], reusing `samples`'s
/// allocation. The sample callback is still invoked exactly once for every
/// prepared element at every pixel.
#[cfg(all(feature = "tiny-skia", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pixel_over_prepared_grouped(
    program: &crate::coverage::run::GroupedProgram<'_>,
    prepared: &Prepared,
    px: i32,
    py: i32,
    sample: &dyn Fn(usize) -> [crate::coverage::Q; 4],
    samples: &mut Vec<[crate::coverage::Q; 4]>,
    dst: &[crate::coverage::Q; 4],
    space: crate::coverage::run::Space,
) -> Result<[u8; 4], crate::coverage::run::DecisionError> {
    crate::coverage::run::resource_scope(px, py, || {
        samples.clear();
        samples.extend(
            prepared
                .context
                .elements
                .iter()
                .map(|element| sample(element.plane)),
        );
        crate::coverage::run::evaluate_grouped_program(program, samples, dst, space, px, py)
            .map(|decided| decided.byte)
    })
}

/// Grouped final store with independent unmasked colour operands and exact
/// per-role coverage masks. Picture supplies outer mask `m`; Reader supplies
/// inverse-warp membership `r`. Keeping these separate from operand alpha is
/// required by Replace when a filter produces transparent output.
#[cfg(all(feature = "tiny-skia", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pixel_over_grouped_masked(
    prepared: &Prepared,
    planes: &[ContextPlane],
    roles: &[crate::glass_graph::GroupPlane],
    px: i32,
    py: i32,
    sample: &dyn Fn(usize) -> [crate::coverage::Q; 4],
    mask: &dyn Fn(usize) -> crate::coverage::Q,
    dst: &[crate::coverage::Q; 4],
    space: crate::coverage::run::Space,
) -> Result<[u8; 4], crate::coverage::run::DecisionError> {
    crate::coverage::run::resource_scope(px, py, || {
        use crate::coverage::run::{ElementOp, RunElement, evaluate_pixel_grouped_masked};
        let elements: Vec<_> = prepared
            .context
            .elements
            .iter()
            .map(|element| RunElement {
                footprint: &element.footprint,
                block: element.block,
                op: ElementOp::Over,
            })
            .collect();
        let paintings: Vec<_> = prepared
            .context
            .elements
            .iter()
            .map(|element| roles[element.plane].painting)
            .collect();
        let groups: Vec<_> = prepared
            .context
            .elements
            .iter()
            .map(|element| roles[element.plane].group.clone())
            .collect();
        let samples: Vec<_> = prepared
            .context
            .elements
            .iter()
            .map(|element| sample(element.plane))
            .collect();
        let masks: Vec<_> = prepared
            .context
            .elements
            .iter()
            .map(|element| mask(element.plane))
            .collect();
        debug_assert_eq!(planes.len(), roles.len());
        evaluate_pixel_grouped_masked(
            &elements, &paintings, &groups, None, &samples, &masks, dst, space, px, py,
        )
        .map(|decided| decided.byte)
    })
}

/// The last placement used for input. Keep one lazy set of exact elements per
/// live context, only while the inputs to `exact_elements` still match.
#[derive(Debug, Default)]
pub(crate) struct LastContext {
    scale: f32,
    planes: Vec<ContextPlane>,
    ids: Vec<crate::TextureCacheId>,
    elements: std::cell::OnceCell<Vec<certified::Element>>,
}

impl LastContext {
    pub(crate) fn update(
        &mut self,
        scale: f32,
        planes: &[ContextPlane],
        ids: &[crate::TextureCacheId],
    ) {
        if self.elements.get().is_some()
            && (self.scale != scale
                || self.planes.len() != planes.len()
                || !self
                    .planes
                    .iter()
                    .zip(planes)
                    .all(|(a, b)| a.same_hit_geometry(b)))
        {
            self.elements.take();
        }
        self.scale = scale;
        planes.clone_into(&mut self.planes);
        ids.clone_into(&mut self.ids);
    }

    pub(crate) fn hit(&self, point: Point) -> Option<(crate::TextureCacheId, Point)> {
        let elements = self.elements.get_or_init(|| {
            exact_elements(&self.planes, Affine::with_scale(self.scale, self.scale))
        });
        // Test baked corners in source space, after undoing the warp.
        let source = |i: usize, local| {
            self.planes[i].warp.map_or(Some(local), |warp| {
                warp.warp.source_point(true, warp.content, local)
            })
        };
        let (i, local) = front_most(elements, &self.planes, self.scale, point, |i, local| {
            source(i, local).is_some_and(|p| self.planes[i].hits_source(p))
        })?;
        Some((self.ids[i], source(i, local)?))
    }

    pub(crate) fn captured_point(
        &self,
        owner: crate::TextureCacheId,
        point: Point,
    ) -> Option<Point> {
        let plane = &self.planes[self.ids.iter().position(|id| *id == owner)?];
        let local = plane.transform.flatten().inverse()?.map_point(point)?;
        plane.warp.map_or(Some(local), |warp| {
            warp.warp.source_point(true, warp.content, local)
        })
    }
}

/// D78: the plane of `planes` (the context's, as drawn at `scale` device
/// pixels per unit of the space they are drawn into) front-most at `point`
/// (in that space), by the drawing's own geometry and depth, and the point
/// of its box there. `hits(plane, local)` filters candidates (a filtered
/// plane is hit as its box only).
fn front_most(
    elements: &[certified::Element],
    planes: &[ContextPlane],
    scale: f32,
    point: Point,
    hits: impl Fn(usize, Point) -> bool,
) -> Option<(usize, Point)> {
    use crate::coverage::partition::{Visible, front_first};
    let to_device = Affine::with_scale(scale, scale);
    let device = to_device.map_point(point);
    let (x, y) = (
        crate::coverage::q32(device.x)?,
        crate::coverage::q32(device.y)?,
    );
    let local = |index: usize| {
        let inverse = planes[index].transform.flatten().inverse()?;
        inverse.map_point(point)
    };
    let visible: Vec<Visible<'_>> = elements
        .iter()
        .map(|e| Visible {
            footprint: &e.footprint,
            block: e.block,
            painting: None,
        })
        .collect();
    // D78, one definition with the drawing: the exact footprints, the
    // exact depth, ties by painting order.
    let best = (0..elements.len())
        .filter(|&i| {
            elements[i].footprint.may_contain_point(device)
                && elements[i].footprint.contains(&x, &y)
                && local(elements[i].plane).is_some_and(|at| hits(elements[i].plane, at))
        })
        .min_by(|&i, &j| front_first(&visible, &x, &y, i, j))?;
    let index = elements[best].plane;
    Some((index, local(index)?))
}

/// The certified tier's elements of `planes`, drawn into a space that
/// `to_device` maps to device pixels: each plane's exact footprint (D97,
/// its corners the exact conics, D79) and its supporting plane carried into
/// device pixels (D110), in painting order. A plane seen edge on, from
/// behind when hidden so, or covering no area has none.
#[allow(
    clippy::too_many_lines,          // one plane's declared inputs, in order
    clippy::many_single_char_names,  // matrix entries and lines
    clippy::single_match_else
)]
pub(crate) fn exact_elements(
    planes: &[ContextPlane],
    to_device: Affine,
) -> Vec<certified::Element> {
    use crate::coverage::coplanar::{SupportPlane, same_plane, supporting_plane};
    use crate::coverage::geometry::{self, DLine, Homography};
    use crate::coverage::{Q, q32};
    use num_traits::Zero;

    let forced = forced(planes);
    let device = to_device.to_array();
    let Some([da, db, dc, dd, de, df]) = device
        .map(q32)
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .and_then(|v| <[Q; 6]>::try_from(v).ok())
    else {
        return Vec::new();
    };
    let det = &da * &dd - &db * &dc;
    if det.is_zero() {
        return Vec::new();
    }
    // Device to the drawn space: x = ia·X + ic·Y + ie, y = ib·X + id·Y + if.
    let (ia, ib, ic, id) = (&dd / &det, -(&db / &det), -(&dc / &det), &da / &det);
    let (ie, i_f) = (
        (&dc * &df - &dd * &de) / &det,
        (&db * &de - &da * &df) / &det,
    );
    let to_screen = |p: &Point| -> Option<(Q, Q)> {
        let (x, y) = (q32(p.x)?, q32(p.y)?);
        Some((&da * &x + &dc * &y + &de, &db * &x + &dd * &y + &df))
    };
    // The inward lines of a convex polygon in device pixels.
    let lines_of = |points: &[Point]| -> Option<Vec<DLine>> {
        let poly: Vec<(Q, Q)> = points.iter().map(to_screen).collect::<Option<_>>()?;
        let n = poly.len();
        let mut twice = Q::zero();
        for i in 0..n {
            let (p, q) = (&poly[i], &poly[(i + 1) % n]);
            twice += &p.0 * &q.1 - &q.0 * &p.1;
        }
        if n < 3 || twice.is_zero() {
            return None;
        }
        let mut out = Vec::new();
        for i in 0..n {
            let (p, q) = (&poly[i], &poly[(i + 1) % n]);
            let (a, b) = (-(&q.1 - &p.1), &q.0 - &p.0);
            if a.is_zero() && b.is_zero() {
                continue;
            }
            let c = -(&a * &p.0 + &b * &p.1);
            let line = DLine { a, b, c };
            out.push(if twice.is_positive() {
                line
            } else {
                line.negated()
            });
        }
        Some(out)
    };

    let mut supports: Vec<SupportPlane> = Vec::new();
    let mut out = Vec::new();
    for (index, plane) in planes.iter().enumerate() {
        if plane.sample_only {
            continue;
        }
        if !plane.as_scene_plane().is_shown() {
            continue;
        }
        let m = plane.transform.to_array();
        let shape = plane.shape();
        let rect = [shape.x, shape.y, shape.width, shape.height];
        let Some(near) = geometry::near_w(&m, rect) else {
            continue;
        };
        let Some(e) = m.map(q32).into_iter().collect::<Option<Vec<Q>>>() else {
            continue;
        };
        let row = |i: usize, j: usize, k: usize| [e[i].clone(), e[j].clone(), e[k].clone()];
        let (rx, ry, rw) = (row(0, 4, 12), row(1, 5, 13), row(3, 7, 15));
        let mix = |p: &Q, q: &Q, t: &Q| -> [Q; 3] {
            std::array::from_fn(|k| p * &rx[k] + q * &ry[k] + t * &rw[k])
        };
        let rows = [mix(&da, &dc, &de), mix(&db, &dd, &df), rw.clone()];
        let radii =
            crate::geometry::clamp_radii(shape.size(), plane.corners.into()).map(|r| [r, r]);
        let mut clips: Vec<Vec<DLine>> = Vec::new();
        if plane.content != shape {
            // A tile of a rounded layer: its own box cuts the layer's shape.
            let h = Homography::from_rows(rows.clone());
            let c = plane.content;
            let (Some(x0), Some(y0), Some(x1), Some(y1)) =
                (q32(c.x), q32(c.y), q32(c.x + c.width), q32(c.y + c.height))
            else {
                continue;
            };
            let (one, zero) = (Q::from_integer(1.into()), Q::zero());
            clips.push(
                [
                    [one.clone(), zero.clone(), -x0],
                    [-one.clone(), zero.clone(), x1],
                    [zero.clone(), one.clone(), -y0],
                    [zero, -one, y1],
                ]
                .into_iter()
                .map(|l| h.device_line(l))
                .collect(),
            );
        }
        let mut empty = false;
        for cut in plane
            .clip
            .iter()
            .map(|clip| clip.points().to_vec())
            .chain(plane.piece.iter().cloned())
        {
            match lines_of(&cut) {
                Some(lines) => clips.push(lines),
                None => empty = true,
            }
        }
        if empty {
            continue;
        }
        // D110 in device pixels: `n' = n · (device → drawn space)`.
        let in_device = |matrix: Matrix3d| {
            supporting_plane(&matrix.to_array()).map(|s| {
                let [al, be, ga, de_] = s.n;
                SupportPlane {
                    n: [
                        &al * &ia + &be * &ib,
                        &al * &ic + &be * &id,
                        ga,
                        &al * &ie + &be * &i_f + de_,
                    ],
                }
            })
        };
        let support = if forced {
            None
        } else {
            in_device(plane.support.unwrap_or(plane.transform))
        };
        let class = match &support {
            None if forced => 0,
            None => usize::MAX - index,
            Some(s) => match supports.iter().position(|p| same_plane(p, s)) {
                Some(class) => class,
                None => {
                    supports.push(s.clone());
                    supports.len() - 1
                }
            },
        };
        let mut key: Vec<u64> = m.iter().map(|v| u64::from(v.to_bits())).collect();
        key.extend(
            rect.iter()
                .chain(&[
                    plane.content.x,
                    plane.content.y,
                    plane.content.width,
                    plane.content.height,
                ])
                .chain(radii.iter().flatten())
                .chain(device.iter())
                .map(|v| u64::from(v.to_bits())),
        );
        for cut in plane
            .clip
            .iter()
            .map(crate::clip::ClipPolygon::points)
            .chain(plane.piece.as_deref())
        {
            key.push(u64::MAX);
            key.extend(
                cut.iter()
                    .flat_map(|p| [p.x, p.y])
                    .map(|v| u64::from(v.to_bits())),
            );
        }
        if let Some(s) = plane.support {
            key.extend(s.to_array().iter().map(|v| u64::from(v.to_bits())));
        }
        key.push(plane.nested_order.len() as u64);
        for (scope, matrix) in &plane.nested_order {
            key.push(*scope);
            key.extend(matrix.to_array().iter().map(|v| u64::from(v.to_bits())));
        }
        let Ok(Some(mut footprint)) =
            geometry::footprint_device(rows, near, rect, radii, clips, support, key)
        else {
            continue;
        };
        if !forced {
            // Every nested order map has the displayed map's X/Y/W rows:
            // only its Z row is lifted to retain local context depth. A
            // visible nondegenerate homography therefore gives a nonzero
            // gamma minor of the supporting plane. Failure here is an
            // internal provenance error, never an approximate fallback.
            footprint.nested_order = plane
                .nested_order
                .iter()
                .map(|(scope, matrix)| {
                    (
                        *scope,
                        in_device(*matrix)
                            .expect("a visible nested context has a supporting plane"),
                    )
                })
                .collect();
        }
        if let Some(mut element) = certified::Element::new(index, footprint, class) {
            element.block = plane.block;
            out.push(element);
        } else {
            log::error!("a 3D context plane's exact geometry is not representable in f64");
        }
    }
    out
}

/// D111: the exact evaluator's byte for a pixel the certified tier did not
/// decide (CPU encoded store, over transparent).
#[cfg(feature = "tiny-skia")]
fn exactly(
    context: &certified::Context,
    px: i32,
    py: i32,
    sample: &dyn Fn(usize) -> [f64; 4],
) -> Result<[u8; 4], crate::coverage::run::DecisionError> {
    crate::coverage::run::resource_scope(px, py, || {
        use crate::coverage::run::{ElementOp, RunElement, Space, evaluate_pixel};
        use crate::coverage::{Q, q64};
        use num_traits::Zero;

        let elements: Vec<RunElement<'_>> = context
            .elements
            .iter()
            .map(|e| RunElement {
                footprint: &e.footprint,
                block: e.block,
                op: ElementOp::Over,
            })
            .collect();
        let steps = Q::from_integer(255.into());
        let samples: Vec<[Q; 4]> = context
            .elements
            .iter()
            .enumerate()
            .map(|(i, e)| {
                if e.footprint.classify(px, py) == crate::coverage::geometry::Class::Outside {
                    return std::array::from_fn(|_| Q::zero());
                }
                sample(i).map(|v| q64(v).map_or_else(Q::zero, |q| q / &steps))
            })
            .collect();
        let dst: [Q; 4] = std::array::from_fn(|_| Q::zero());
        evaluate_pixel(&elements, &samples, &dst, Space::Encoded, px, py).map(|d| d.byte)
    })
}
