//! CSS filters on layers ([`Layer::filter`](crate::Layer::filter)): the
//! job a backend runs to filter a layer's picture into a texture of its
//! own, and the parts both backends share.
//!
//! The arithmetic is `iced_animate::filter`'s: a [`Plan`] resolved for the
//! picture's texel grid, run on its premultiplied texels with `f32`
//! intermediates. The software backend runs it directly
//! ([`Plan::run`]); the wgpu backend runs a shader that mirrors it step for
//! step. What this module adds is what a layer brings to it: where the
//! result lands relative to the picture, and the layer's own rounded
//! corners, cut before the filter (Filter Effects 1 §5 with CSS's overflow
//! clip: a shadow follows the rounding).

pub(crate) mod boundary;
#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
mod mapping;

pub use crate::publication::PublicationScope;
pub use mapping::{Anchor, DesktopOrigins, Fit, FitAlign, Mapping, Publisher, SourceMapping};

use std::sync::Arc;

use iced_animate::filter::Plan;
use iced_animate::filter::chain::TexelRect;
use iced_core::Size;

/// Frames a derived texture of a pane of glass ([`Frost`](crate::Frost)) may
/// go unused before it is released — about a second at 60 Hz.
pub(crate) const DERIVED_IDLE_FRAMES: u32 = 60;

/// Which derived texture of a pane of glass: its source, and the chain and
/// scale it was filtered with (hashed).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct FrostKey {
    source: crate::TextureCacheId,
    exact: Arc<[ExactFilter]>,
    scale: u32,
}

/// Bitwise identity of one used filter function. `Filter` deliberately uses
/// floating-point `PartialEq`; retained pixel caches require an equivalence
/// relation, including signed zero/NaN payload bits, not a digest or Debug
/// rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ExactFilter {
    Blur(u32),
    Amount(u8, u32),
    DropShadow([u32; 7]),
}

fn exact_filter(filter: iced_animate::filter::Filter) -> ExactFilter {
    use iced_animate::filter::Filter;
    match filter {
        Filter::Blur(length) => ExactFilter::Blur(length.to_px().to_bits()),
        Filter::Brightness(value) => ExactFilter::Amount(0, value.to_bits()),
        Filter::Contrast(value) => ExactFilter::Amount(1, value.to_bits()),
        Filter::Grayscale(value) => ExactFilter::Amount(2, value.to_bits()),
        Filter::HueRotate(value) => ExactFilter::Amount(3, value.0.to_bits()),
        Filter::Invert(value) => ExactFilter::Amount(4, value.to_bits()),
        Filter::Opacity(value) => ExactFilter::Amount(5, value.to_bits()),
        Filter::Saturate(value) => ExactFilter::Amount(6, value.to_bits()),
        Filter::Sepia(value) => ExactFilter::Amount(7, value.to_bits()),
        Filter::DropShadow(shadow) => {
            let offset = shadow.offset();
            let color = shadow.color();
            ExactFilter::DropShadow([
                offset.x.to_bits(),
                offset.y.to_bits(),
                shadow.blur().to_px().to_bits(),
                color.r.to_bits(),
                color.g.to_bits(),
                color.b.to_bits(),
                color.a.to_bits(),
            ])
        }
        _ => panic!("a new filter kind needs an exact retained-cache key"),
    }
}

/// Adds the authored Frost program to an exact semantic key. This is typed,
/// bitwise data—not `Debug` text and not the compact diagnostic chain hash.
pub(crate) fn hash_frost<H: std::hash::Hasher>(frost: &crate::Frost, state: &mut H) {
    use std::hash::Hash;
    frost.radius.to_bits().hash(state);
    for corner in [
        frost.corners.top_left,
        frost.corners.top_right,
        frost.corners.bottom_right,
        frost.corners.bottom_left,
    ] {
        corner.to_bits().hash(state);
    }
    let filters = frost.filter.filters();
    filters.len().hash(state);
    for filter in filters.iter().copied() {
        exact_filter(filter).hash(state);
    }
}

/// Adds an authored CSS filter program to an exact retained semantic key.
/// The compact resolved plan hash is deliberately not an equality token.
pub(crate) fn hash_filter_list<H: std::hash::Hasher>(
    filter: &iced_animate::filter::FilterList,
    state: &mut H,
) {
    use std::hash::Hash;
    let filters = filter.filters();
    filters.len().hash(state);
    for filter in filters.iter().copied() {
        exact_filter(filter).hash(state);
    }
}

/// A pane of glass's filter, resolved against its source's texel scale: the
/// plan the source's texture is filtered with whole (a derivative over the
/// source grown by the chain's reach, D13, at full resolution: Q6), how far
/// it reads, and the block
/// its reductions are anchored to.
#[derive(Debug, Clone)]
pub(crate) struct FrostPlan {
    plan: Arc<Plan>,
    chain: u64,
    exact: Arc<[ExactFilter]>,
    scale: u32,
    reach: i64,
    block: i64,
}

impl FrostPlan {
    /// `frost`'s chain at `scale` texels per logical pixel: its blur
    /// (`radius`, a standard deviation in logical pixels) first, then its
    /// filter. `None` when it draws nothing: a radius that is negative or not
    /// finite, or no blur and no filter at all (as before the shared
    /// kernel).
    pub(crate) fn resolve(frost: &crate::Frost, scale: f32) -> Option<Self> {
        use iced_animate::filter::{Filter, FilterList};
        use iced_animate::values::Length;
        if !frost.radius.is_finite() || frost.radius < 0.0 || !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let mut functions = Vec::new();
        if frost.radius > 0.0 {
            functions.push(Filter::Blur(Length::px(frost.radius)));
        }
        functions.extend(frost.filter.filters().iter().copied());
        if functions.is_empty() {
            return None;
        }
        let exact: Arc<[ExactFilter]> = functions.iter().copied().map(exact_filter).collect();
        let list = FilterList::new(functions);
        let scale_bits = scale.to_bits();
        let plan = list.plan(scale);
        let chain = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            exact.hash(&mut hasher);
            scale_bits.hash(&mut hasher);
            hasher.finish()
        };
        // How far an output texel reads, and the coarsest reduction block.
        let input = plan.input_for(&[TexelRect::new(0, 0, 1, 1)]);
        let reach = input.iter().fold(0, |reach, rect| {
            reach
                .max(rect.x0.saturating_neg())
                .max(rect.x1 - 1)
                .max(rect.y0.saturating_neg())
                .max(rect.y1 - 1)
        });
        let mut block = 1_u64;
        for pass in plan.passes() {
            let axes = match pass {
                iced_animate::filter::chain::Pass::Blur(blur) => [blur.x(), blur.y()],
                iced_animate::filter::chain::Pass::Shadow(shadow) => [shadow.x(), shadow.y()],
                iced_animate::filter::chain::Pass::Matrix(_) => continue,
            };
            for axis in axes {
                block = block.max(axis.downscale());
            }
        }
        Some(Self {
            plan: Arc::new(plan),
            chain,
            exact,
            scale: scale_bits,
            reach,
            block: i64::try_from(block).unwrap_or(i64::MAX),
        })
    }

    /// The derived texture's key for `source`.
    pub(crate) fn key(&self, source: crate::TextureCacheId) -> FrostKey {
        FrostKey {
            source,
            exact: Arc::clone(&self.exact),
            scale: self.scale,
        }
    }

    /// The chain's hash.
    pub(crate) fn chain(&self) -> u64 {
        self.chain
    }

    /// Where the whole chain can draw for a source of `size` texels, in the
    /// source's texels (D13): the source's extent grown by every pass's
    /// reach — each blur's support under the error budget, each shadow's
    /// offset and blur — as [`Plan::extent`] gives it. `None` when it is
    /// empty or its size does not fit `u32`.
    ///
    /// `anchor` is where the source's corner lies in the lattice the chain
    /// runs in ([`FilterJob::with_anchor`]): the reductions' grid, and so the
    /// reach, depend on it.
    pub(crate) fn grown(&self, size: Size<u32>, anchor: (i64, i64)) -> Option<TexelRect> {
        let source = TexelRect::new(
            anchor.0,
            anchor.1,
            anchor.0.checked_add(i64::from(size.width))?,
            anchor.1.checked_add(i64::from(size.height))?,
        );
        let rect = self.plan.extent(&[source]).into_iter().reduce(|a, b| {
            TexelRect::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        })?;
        let rect = TexelRect::new(
            rect.x0.checked_sub(anchor.0)?,
            rect.y0.checked_sub(anchor.1)?,
            rect.x1.checked_sub(anchor.0)?,
            rect.y1.checked_sub(anchor.1)?,
        );
        let width = u32::try_from(rect.x1.checked_sub(rect.x0)?).ok()?;
        let height = u32::try_from(rect.y1.checked_sub(rect.y0)?).ok()?;
        (width > 0 && height > 0).then_some(rect)
    }

    /// The job filtering a source of `size` texels into a derivative over
    /// `rect` (source texels: [`grown`](Self::grown), or the source itself
    /// for a glass input cut from a tiled layer): what lies past the source
    /// transparent, the reductions anchored at the lattice's origin, the
    /// source's corner at `anchor` in it ([`FilterJob::with_anchor`]),
    /// whatever `rect` is, so derivatives over different rects agree texel
    /// for texel where both draw.
    pub(crate) fn job_over(&self, rect: TexelRect, scale: f32, anchor: (i64, i64)) -> FilterJob {
        let size = Size::new(
            u32::try_from(rect.x1 - rect.x0).unwrap_or(0),
            u32::try_from(rect.y1 - rect.y0).unwrap_or(0),
        );
        FilterJob::new(
            Arc::clone(&self.plan),
            (rect.x0, rect.y0),
            size,
            scale,
            None,
        )
        .with_anchor(anchor)
    }

    /// Texels an output texel reads past itself, along either axis.
    pub(crate) fn reach(&self) -> i64 {
        self.reach
    }

    /// Source regions read by this output, including distant shadow branches.
    pub(crate) fn inputs(&self, output: TexelRect) -> Vec<TexelRect> {
        self.plan.input_for(&[output])
    }

    /// The coarsest reduction block of the chain, in texels: a part of a
    /// picture filtered on its own agrees with the whole when it starts on
    /// a multiple of it (the reductions are anchored at the part's corner).
    pub(crate) fn block(&self) -> i64 {
        self.block
    }

    /// Matrix passes read only the texel at their relative output coordinate.
    /// Moving every source/target/mirror domain by one integer offset therefore
    /// has no phase. Spatial passes retain their complete lattice anchor.
    #[cfg(feature = "wgpu")]
    pub(crate) fn position_independent(&self) -> bool {
        self.plan
            .passes()
            .iter()
            .all(|pass| matches!(pass, iced_animate::filter::chain::Pass::Matrix(_)))
    }
}

/// What a [`Layer::backdrop_filter`](crate::Layer::backdrop_filter) reads,
/// and how it treats the backdrop's edges.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Backdrop {
    edge: BackdropEdge,
    source: Option<crate::TextureCache>,
    mapping: SourceMapping,
    publisher: Option<Publisher>,
}

impl Backdrop {
    /// CSS's backdrop: what lies behind the layer, painted from its nearest
    /// backdrop root up to it (Filter Effects 2 §3), with mirrored edges.
    #[must_use]
    pub fn root() -> Self {
        Self::default()
    }

    /// A named source's backdrop, as [`frosted`](crate::frosted) reads one:
    /// the flattened picture `source` was last drawn with — another layer's
    /// [`cache`](crate::Layer::cache), its members composited in — under
    /// the layer, wherever it was drawn, read past the layer as far as the
    /// filter reaches ([`BackdropEdge::Surrounding`]), shared and cached as
    /// glass is: moving the layer costs no filtering.
    ///
    /// With [`BackdropEdge::Mirror`] (D5), a grouped (translucent) layer, a
    /// filtered layer or a non-rectangular clip (D6), the source is mapped
    /// into the layer's own coordinates and filtered exactly as a backdrop
    /// root is: mirrored at the layer's box, the backdrop and the layer's
    /// content combined in one group surface, the opacity applied once and
    /// the clip's true shape kept. This path is not shared or cached
    /// between layers. Either way the filter reads what lies past the
    /// source as transparent and draws its spill past the source alike
    /// (D13): adding corners, opacity or members to the layer changes its
    /// shape and compositing, not where its filter draws.
    ///
    /// **Snapshot reads (D8, D11, D19, D20).** Every named read uses the
    /// source's immutable frame-boundary snapshot: the source as the latest
    /// completed frame left it, over its whole drawable extent, shared by
    /// `Backdrop::of` and [`Frosted`](crate::Frosted) and by every reader in
    /// that reader frame. Draw order and whether the source belongs to the
    /// same scene never select a mutable live texture. A source with no
    /// completed publication yet gives a transparent backdrop for that
    /// frame — the layer's content still draws — and the next frame is
    /// asked for. While a snapshot changes the layer asks for the next
    /// frame; it stops once the snapshots settle and nothing else is
    /// pending (D12). Feedback that changes forever keeps running.
    #[must_use]
    pub fn of(source: crate::TextureCache) -> Self {
        Self {
            edge: BackdropEdge::Surrounding,
            source: Some(source),
            mapping: SourceMapping::default(),
            publisher: None,
        }
    }

    /// The named source, if any ([`of`](Self::of)); `None`: the backdrop
    /// root ([`root`](Self::root)).
    #[must_use]
    pub fn source(&self) -> Option<&crate::TextureCache> {
        self.source.as_ref()
    }

    /// How the named source is placed under this reader.
    ///
    /// The default is [`SourceMapping::AsDrawn`]. A backdrop root has no
    /// named source, so a mapping on it is a programming error and is
    /// ignored.
    #[must_use]
    pub fn mapping(&self) -> SourceMapping {
        self.mapping
    }

    /// Reads the named source through `mapping`.
    #[must_use]
    pub fn with_mapping(mut self, mapping: impl Into<SourceMapping>) -> Self {
        if self.source.is_none() {
            log::error!("a backdrop root has no named source to map");
            debug_assert!(false, "a backdrop root has no named source to map");
            return self;
        }
        self.mapping = mapping.into();
        self
    }

    /// The application identity of the window publishing the named source.
    #[must_use]
    pub fn publisher(&self) -> Option<Publisher> {
        self.publisher
    }

    /// Selects the window renderer publishing the named source.
    ///
    /// A backdrop root has no named source, so a publisher on it is a
    /// programming error and is ignored.
    #[must_use]
    pub fn with_publisher(mut self, publisher: Publisher) -> Self {
        if self.source.is_none() {
            log::error!("a backdrop root has no named source publisher");
            debug_assert!(false, "a backdrop root has no named source publisher");
            return self;
        }
        self.publisher = Some(publisher);
        self
    }

    /// How its edges are treated.
    #[must_use]
    pub fn edge(&self) -> BackdropEdge {
        self.edge
    }

    /// With another treatment of its edges.
    #[must_use]
    pub fn with_edge(mut self, edge: BackdropEdge) -> Self {
        self.edge = edge;
        self
    }
}

/// How a backdrop filter reads past the layer's border box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum BackdropEdge {
    /// CSS: the backdrop is cut to the border box and every blur reads it
    /// mirrored across the box's edges (`edgeMode="mirror"`).
    #[default]
    Mirror,
    /// An extension of CSS (the look of `frosted`): the backdrop is read past
    /// the box as far as the filter reaches, so what lies beside the layer
    /// bleeds in.
    Surrounding,
}

/// A filter to run on a picture's texture: the plan, and where its result
/// lands.
///
/// The target's texel `(0, 0)` is the source's texel
/// [`offset`](Self::offset) (negative to the left of and above it): the
/// result covers the plan's extent, larger than the picture by every blur's
/// and shadow's reach.
#[derive(Debug, Clone, PartialEq)]
pub struct FilterJob {
    plan: Arc<Plan>,
    offset: (i64, i64),
    size: Size<u32>,
    scale: f32,
    corners: Option<CornerMask>,
    mirror: Option<TexelRect>,
    /// Where the source's texel `(0, 0)` lies in the lattice the job runs
    /// in: see [`with_anchor`](Self::with_anchor).
    anchor: (i64, i64),
}

impl FilterJob {
    /// A job writing `size` texels from source texel `offset`, at
    /// `scale` texels per logical pixel, the source cut by `corners` first.
    #[must_use]
    pub fn new(
        plan: Arc<Plan>,
        offset: (i64, i64),
        size: Size<u32>,
        scale: f32,
        corners: Option<CornerMask>,
    ) -> Self {
        Self {
            plan,
            offset,
            size,
            scale,
            corners,
            mirror: None,
            anchor: (0, 0),
        }
    }

    /// The job run in a lattice whose texel `anchor` is the source's texel
    /// `(0, 0)` (D44 point 3, D57.0): every reduction (a blur's halvings) is
    /// anchored at the lattice's origin, not at the source's corner, so two
    /// sources of the same picture placed differently in one lattice — glass's
    /// source, a pane's capture of it — are reduced over the same texels.
    /// Offsets, sizes and the mirror's box stay in the source's texels.
    /// `(0, 0)`, the default: the source's corner is the lattice's origin.
    #[must_use]
    pub(crate) fn with_anchor(mut self, anchor: (i64, i64)) -> Self {
        self.anchor = anchor;
        self
    }

    /// `rect`, in the source's texels, in the lattice's: moved by the
    /// anchor.
    pub(crate) fn in_lattice(&self, rect: TexelRect) -> TexelRect {
        TexelRect::new(
            rect.x0.saturating_add(self.anchor.0),
            rect.y0.saturating_add(self.anchor.1),
            rect.x1.saturating_add(self.anchor.0),
            rect.y1.saturating_add(self.anchor.1),
        )
    }

    /// `rect`, in the lattice's texels, in the source's: moved back (the
    /// GPU filter's load).
    #[cfg(feature = "wgpu")]
    pub(crate) fn in_source(&self, rect: TexelRect) -> TexelRect {
        TexelRect::new(
            rect.x0.saturating_sub(self.anchor.0),
            rect.y0.saturating_sub(self.anchor.1),
            rect.x1.saturating_sub(self.anchor.0),
            rect.y1.saturating_sub(self.anchor.1),
        )
    }

    /// The plan run as a backdrop filter: cut to `bounds` (source texels),
    /// its blurs mirrored at the box's edges
    /// ([`Plan::run_mirrored`](iced_animate::filter::Plan::run_mirrored)).
    #[must_use]
    pub fn with_mirror(mut self, bounds: TexelRect) -> Self {
        self.mirror = Some(bounds);
        self
    }

    /// The box a backdrop filter is mirrored at, if any.
    #[must_use]
    pub fn mirror(&self) -> Option<TexelRect> {
        self.mirror
    }

    /// The plan.
    #[must_use]
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The source texel the target's first texel is.
    #[must_use]
    pub fn offset(&self) -> (i64, i64) {
        self.offset
    }

    /// Where this bounded source window begins in the whole canonical
    /// filter lattice. Storage parts with identical local offsets but
    /// different anchors are not semantically interchangeable.
    #[must_use]
    pub fn anchor(&self) -> (i64, i64) {
        self.anchor
    }

    /// The target's size, in texels.
    #[must_use]
    pub fn size(&self) -> Size<u32> {
        self.size
    }

    /// Texels per logical pixel, of source and target alike.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// The source's rounded corners, cut before the filter.
    #[must_use]
    pub fn corners(&self) -> Option<&CornerMask> {
        self.corners.as_ref()
    }

    /// The target's texels in the source's grid.
    #[must_use]
    pub fn target_rect(&self) -> TexelRect {
        TexelRect::new(
            self.offset.0,
            self.offset.1,
            self.offset.0.saturating_add(i64::from(self.size.width)),
            self.offset.1.saturating_add(i64::from(self.size.height)),
        )
    }

    /// The same canonical filter/lattice job restricted to one half-open
    /// output window in source texel coordinates. This changes storage only:
    /// the plan, source anchor, corner cut and mirror box remain those of the
    /// whole logical operation, so adjacent output windows agree at seams.
    #[cfg(feature = "wgpu")]
    pub(crate) fn output_window(&self, rect: TexelRect) -> Option<Self> {
        let whole = self.target_rect();
        if rect.x0 < whole.x0
            || rect.y0 < whole.y0
            || rect.x1 > whole.x1
            || rect.y1 > whole.y1
            || rect.x1 < rect.x0
            || rect.y1 < rect.y0
        {
            return None;
        }
        Some(Self {
            plan: Arc::clone(&self.plan),
            offset: (rect.x0, rect.y0),
            size: Size::new(
                u32::try_from(rect.x1 - rect.x0).ok()?,
                u32::try_from(rect.y1 - rect.y0).ok()?,
            ),
            scale: self.scale,
            corners: self.corners,
            mirror: self.mirror,
            anchor: self.anchor,
        })
    }
}

/// A rounded rectangle in a texture's texels: a texel keeps the fraction of
/// its square that lies inside, exactly (the area, not a ramp).
///
/// Radii are clamped as the composite clamps them: scaled down together
/// where two on one side would overlap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CornerMask {
    /// `[x0, y0, x1, y1]`, texels.
    rect: [f64; 4],
    /// Top-left, top-right, bottom-right, bottom-left, texels.
    radii: [f64; 4],
    /// The texel of `rect`'s lattice that this mask's texel `(0, 0)` is
    /// ([`translated`](Self::translated)): whole texels, applied to the
    /// texel's index, never to the geometry, so a moved mask cuts every
    /// texel exactly as the unmoved one cuts it.
    shift: (i64, i64),
}

impl CornerMask {
    /// The rectangle `[x0, y0, x1, y1]` with `radii` (top-left, top-right,
    /// bottom-right, bottom-left), all in texels.
    #[must_use]
    pub fn new(rect: [f32; 4], radii: [f32; 4]) -> Self {
        let size = iced_core::Size::new(rect[2] - rect[0], rect[3] - rect[1]);
        let radii = crate::geometry::clamp_radii(size, radii);
        Self {
            rect: rect.map(f64::from),
            radii: radii.map(f64::from),
            shift: (0, 0),
        }
    }

    /// The same cut for a texture whose texel `(0, 0)` is this mask's texel
    /// `(dx, dy)`: texel `(x, y)` of the result keeps exactly the coverage
    /// texel `(x + dx, y + dy)` keeps here (D75: a part of a picture cut as
    /// the whole picture is cut, bit for bit, with no coordinate recomputed).
    #[must_use]
    pub(crate) fn translated(mut self, dx: i64, dy: i64) -> Self {
        self.shift = (self.shift.0 + dx, self.shift.1 + dy);
        self
    }

    /// The rectangle, texels (in this mask's own texels: moved back by its
    /// translation).
    #[must_use]
    pub fn rect(&self) -> [f64; 4] {
        let (dx, dy) = (self.shift.0 as f64, self.shift.1 as f64);
        [
            self.rect[0] - dx,
            self.rect[1] - dy,
            self.rect[2] - dx,
            self.rect[3] - dy,
        ]
    }

    /// The clamped radii, texels.
    #[must_use]
    pub fn radii(&self) -> [f64; 4] {
        self.radii
    }

    /// The fraction of texel `(x, y)`'s square inside the rounded
    /// rectangle: inside a corner's square, the exact area (rounded to
    /// `f32` once); elsewhere, the `f32` product of the column's and the
    /// row's overlaps with the rectangle — the same `f32` operations the GPU
    /// makes from [`gpu_data`](Self::gpu_data), so both cut alike.
    #[must_use]
    pub fn coverage(&self, x: i64, y: i64) -> f32 {
        self.coverage_in_lattice(x + self.shift.0, y + self.shift.1)
    }

    /// [`coverage`](Self::coverage) of texel `(x, y)` of `rect`'s own
    /// lattice (before any translation).
    fn coverage_in_lattice(&self, x: i64, y: i64) -> f32 {
        if self
            .corner_squares()
            .iter()
            .flatten()
            .any(|s| s.contains(x, y))
        {
            return self.area(x, y) as f32;
        }
        self.overlap(x, 0) * self.overlap(y, 1)
    }

    /// Texel `i`'s overlap with the rectangle along `axis` (0: x, 1: y).
    fn overlap(&self, i: i64, axis: usize) -> f32 {
        let (lo, hi) = (self.rect[axis], self.rect[axis + 2]);
        let t = i as f64;
        ((t + 1.0).min(hi) - t.max(lo)).max(0.0) as f32
    }

    /// The texels each corner's square touches (`None` for a square
    /// corner): top-left, top-right, bottom-right, bottom-left.
    fn corner_squares(&self) -> [Option<Span>; 4] {
        let [x0, y0, x1, y1] = self.rect;
        let [tl, tr, br, bl] = self.radii;
        let span = |r: f64, ax: f64, ay: f64| {
            (r > 0.0).then(|| Span {
                x0: ax.floor() as i64,
                y0: ay.floor() as i64,
                x1: (ax + r).ceil() as i64,
                y1: (ay + r).ceil() as i64,
            })
        };
        [
            span(tl, x0, y0),
            span(tr, x1 - tr, y0),
            span(br, x1 - br, y1 - br),
            span(bl, x0, y1 - bl),
        ]
    }

    /// The mask over the texels of `rect` for the GPU: per column, then per
    /// row, the overlap; then per corner square, its texels `[x, y, width,
    /// height]` relative to `rect` and their coverages, row by row.
    #[must_use]
    pub fn gpu_data(&self, rect: TexelRect) -> Vec<f32> {
        // In `rect`'s own lattice; positions below are relative to `rect`,
        // so they are the same either way.
        let rect = TexelRect::new(
            rect.x0 + self.shift.0,
            rect.y0 + self.shift.1,
            rect.x1 + self.shift.0,
            rect.y1 + self.shift.1,
        );
        let mut data: Vec<f32> = (rect.x0..rect.x1).map(|x| self.overlap(x, 0)).collect();
        data.extend((rect.y0..rect.y1).map(|y| self.overlap(y, 1)));
        for square in self.corner_squares().into_iter().flatten() {
            let s = Span {
                x0: square.x0.max(rect.x0),
                y0: square.y0.max(rect.y0),
                x1: square.x1.min(rect.x1),
                y1: square.y1.min(rect.y1),
            };
            let (w, h) = ((s.x1 - s.x0).max(0), (s.y1 - s.y0).max(0));
            data.extend([
                (s.x0 - rect.x0) as f32,
                (s.y0 - rect.y0) as f32,
                w as f32,
                h as f32,
            ]);
            for y in s.y0..s.y0 + h {
                for x in s.x0..s.x0 + w {
                    data.push(self.coverage_in_lattice(x, y));
                }
            }
        }
        data
    }

    /// The exact area of texel `(x, y)`'s square inside the rounded
    /// rectangle.
    fn area(&self, x: i64, y: i64) -> f64 {
        let (tx0, ty0) = (x as f64, y as f64);
        let (tx1, ty1) = (tx0 + 1.0, ty0 + 1.0);
        let [x0, y0, x1, y1] = self.rect;
        let overlap = |a0: f64, a1: f64, b0: f64, b1: f64| (a1.min(b1) - a0.max(b0)).max(0.0);
        let mut area = overlap(tx0, tx1, x0, x1) * overlap(ty0, ty1, y0, y1);
        if area == 0.0 {
            return 0.0;
        }
        let [tl, tr, br, bl] = self.radii;
        // Each corner: its square, the arc's centre, and the texel in the
        // quadrant's (u, v) = distances in from the centre towards the
        // corner, so the outside of the arc is u² + v² > r².
        // Each corner by its radius, the rectangle's edges it touches and
        // the directions towards them.
        let corners = [
            (tl, x0, y0, -1.0, -1.0),
            (tr, x1, y0, 1.0, -1.0),
            (br, x1, y1, 1.0, 1.0),
            (bl, x0, y1, -1.0, 1.0),
        ];
        for (r, ex, ey, sx, sy) in corners {
            if r <= 0.0 {
                continue;
            }
            // The texel in (u, v): u = sx·(x − cx) with the arc's centre
            // cx = ex − sx·r, formed as sx·(x − ex) + r — the difference
            // of two nearby coordinates first, so a large radius keeps the
            // texel's position exact rather than rounding it at r's scale
            // (review r1 #11) — then cut to the corner's square [0, r]².
            let (u_a, u_b) = order(sx * (tx0 - ex) + r, sx * (tx1 - ex) + r);
            let (v_a, v_b) = order(sy * (ty0 - ey) + r, sy * (ty1 - ey) + r);
            let (ua, ub) = (u_a.max(0.0), u_b.min(r));
            let (va, vb) = (v_a.max(0.0), v_b.min(r));
            if ub <= ua || vb <= va {
                continue;
            }
            let square = (ub - ua) * (vb - va);
            area -= square - disc_part(r, ua, ub, va, vb);
        }
        area.clamp(0.0, 1.0)
    }
}

/// A half-open rectangle of texels.
#[derive(Debug, Clone, Copy)]
struct Span {
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
}

impl Span {
    fn contains(&self, x: i64, y: i64) -> bool {
        x >= self.x0 && x < self.x1 && y >= self.y0 && y < self.y1
    }
}

fn order(a: f64, b: f64) -> (f64, f64) {
    if a <= b { (a, b) } else { (b, a) }
}

/// The most a corner texel's area as [`CornerMask`] evaluates it in `f64`
/// may differ from the exact area: five times the analysis of `disc_part`
/// (about ten roundings of the texel's unit area, 2e-15), which also
/// covers the reference's quadrature (`filter_reference::disc`, within
/// 1e-14 of the analytic cases).
#[cfg(all(test, workspace_reference_tests))]
const AREA_ERROR: f64 = 1e-14;

/// The area of `[ua, ub] × [va, vb]` (within `[0, r]²`) inside the disc of
/// radius `r` about the origin: `∫ (clamp(s(u), va, vb) − va) du` with
/// `s(u) = √(r² − u²)`.
///
/// Numerically stable at any radius (review r1 #11): the closed form's
/// antiderivatives are of size `r²` and their difference, the texel's area,
/// of size 1, so at a radius of 1e8 the subtraction kept no correct digit.
/// Here every quantity that is subtracted is small, and the large ones only
/// divide. Along `u` the texel is measured from its own edge, `u = ua + t`:
///
/// - `s(u) ≥ vb` for `t ≤ t₁` and `s(u) ≥ va` for `t ≤ t₂`, with `t₁ = (r²
///   − ua² − vb²)/(u₁ + ua)` (and `t₂` with `va`), `u₁ = √((r − vb)(r +
///   vb))`; the numerator is [`excess`], exact but for a final rounding;
/// - the texel's full height up to `t₁`;
/// - from `a = max(t₁, 0)` to `b = min(t₂, width)`, the height above `va`,
///   `g(t) = s − va = (excess(ua, va) − t·(2ua + t))/(s + va)`, integrated
///   as the trapezoid of its ends plus the circular segment between that
///   chord and the arc: `(r²/2)(θ − sin θ)`, `θ = 2·asin(c/2r)` for the
///   chord's length `c`, whose `s` difference is
///   `(b − a)(2ua + a + b)/(s(a) + s(b))`; `θ − sin θ` by its series where
///   it would cancel.
///
/// Each term is a product or quotient of quantities computed to within a
/// few units of `f64` roundoff, relatively, and summed at the texel's
/// scale, so the area is within about ten roundings of 1 (2e-15; the test
/// allows `AREA_ERROR`, 1e-14). Where `g` is evaluated near the arc's
/// tangents its absolute error grows as `1/(s + va)`, but there `b − a`,
/// the width it is integrated over, shrinks as `s + va` does.
fn disc_part(r: f64, ua: f64, ub: f64, va: f64, vb: f64) -> f64 {
    let width = ub - ua;
    // s at u = ua + t: √((r − u)(r + u)), each factor formed without
    // rounding u at r's scale.
    let s = |t: f64| (((r - ua) - t) * (r + ua + t)).max(0.0).sqrt();
    let offset = |v: f64| {
        let u = ((r - v) * (r + v)).max(0.0).sqrt();
        let denominator = u + ua;
        if denominator > 0.0 {
            excess(r, ua, v) / denominator
        } else {
            0.0
        }
    };
    let (t1, t2) = (offset(vb), offset(va));
    let full = t1.clamp(0.0, width) * (vb - va);
    let (a, b) = (t1.max(0.0), t2.min(width));
    if b <= a {
        return full;
    }
    let e0 = excess(r, ua, va);
    let height = |t: f64, st: f64| {
        let denominator = st + va;
        if denominator > 0.0 {
            ((e0 - t * (2.0 * ua + t)) / denominator).clamp(0.0, vb - va)
        } else {
            0.0
        }
    };
    let (sa, sb) = (s(a), s(b));
    let trapezoid = (b - a) * f64::midpoint(height(a, sa), height(b, sb));
    let drop = if sa + sb > 0.0 {
        (b - a) * (2.0 * ua + a + b) / (sa + sb)
    } else {
        0.0
    };
    let chord = (b - a).hypot(drop);
    let theta = 2.0 * (chord / (2.0 * r)).min(1.0).asin();
    let segment = 0.5 * r * r * theta_minus_sine(theta);
    full + trapezoid + segment
}

/// `r² − u² − v²`, exact but for its final rounding: each square split
/// into its rounded value and the rounding's error (a fused multiply-add),
/// the six parts summed with Neumaier's compensation (error within 2 units
/// of roundoff of the result plus `O(u²)` of the parts).
fn excess(r: f64, u: f64, v: f64) -> f64 {
    let split = |a: f64| {
        let p = a * a;
        (p, a.mul_add(a, -p))
    };
    let ((r2, re), (u2, ue), (v2, ve)) = (split(r), split(u), split(v));
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    for term in [r2, -u2, -v2, re, -ue, -ve] {
        let t = sum + term;
        compensation += if sum.abs() >= term.abs() {
            (sum - t) + term
        } else {
            (term - t) + sum
        };
        sum = t;
    }
    sum + compensation
}

/// `θ − sin θ` for `θ` in `[0, π]`: its series below 0.1 (where the
/// difference would cancel; the first omitted term is below `θ³·1e-13`),
/// directly above.
fn theta_minus_sine(theta: f64) -> f64 {
    if theta < 0.1 {
        let t2 = theta * theta;
        theta * t2 * (1.0 / 6.0 - t2 * (1.0 / 120.0 - t2 * (1.0 / 5040.0 - t2 / 362_880.0)))
    } else {
        theta - theta.sin()
    }
}

/// The software backend's run of `job` on premultiplied BGRA8 `pixels` of
/// `size` (`iced_tiny_skia`'s pixmaps): decoded to `f32` RGBA (`byte /
/// 255`), cut by the corners, filtered, rounded to nearest, written as
/// BGRA8 of the job's size. The texels hold the encoded values luminate
/// stores, which is the space filters work in (Filter Effects 1 §5).
#[cfg(feature = "tiny-skia")]
pub(crate) fn run_software(pixels: &[u8], size: Size<u32>, job: &FilterJob) -> Vec<u8> {
    run_image(
        pixels,
        size,
        job,
        |[b, g, r, a]| [r, g, b, a].map(|v| f32::from(v) / 255.0),
        |[r, g, b, a]| [b, g, r, a].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8),
    )
}

/// A single materialized pass holds its source, gathered input, horizontal
/// intermediate and output images concurrently. Keep large or multi-stage
/// jobs on the existing tiled GPU path. The dimensional bound includes the
/// horizontal pass (target columns by source rows).
#[cfg(feature = "wgpu")]
pub(crate) fn fits_native_image(size: Size<u32>, job: &FilterJob) -> bool {
    let width = u64::from(size.width.max(job.size.width));
    let height = u64::from(size.height.max(job.size.height));
    // Reserve up to eight f32 RGBA images against the filter pool's budget.
    job.mirror.is_none()
        && job.plan.passes().len() <= 1
        && width * height <= gpu::POOL_BUDGET / (8 * 16)
}

/// Exact layer filter on lavapipe's native cache bytes. The boundary table
/// includes the white-at-alpha cap and the executor's working-byte rounding.
#[cfg(feature = "wgpu")]
pub(crate) fn run_native_image(pixels: &[u8], size: Size<u32>, job: &FilterJob) -> Vec<u8> {
    run_image(pixels, size, job, boundary::load, boundary::store)
}

fn run_image(
    pixels: &[u8],
    size: Size<u32>,
    job: &FilterJob,
    load: impl Fn([u8; 4]) -> [f32; 4],
    store: impl Fn([f32; 4]) -> [u8; 4],
) -> Vec<u8> {
    use iced_animate::filter::Image;
    let (width, height) = (i64::from(size.width), i64::from(size.height));
    // In the job's lattice (`FilterJob::with_anchor`): the source moved by
    // the anchor, the target and the mirror's box with it.
    let (ax, ay) = job.anchor;
    let mut input = Image::new(job.in_lattice(TexelRect::new(0, 0, width, height)));
    for y in 0..height {
        for x in 0..width {
            let at = usize::try_from((y * width + x) * 4).expect("a texel of the pixmap");
            let cut = job.corners.map_or(1.0, |mask| mask.coverage(x, y));
            let texel = load(pixels[at..at + 4].try_into().expect("four cache bytes"));
            input.set(
                x.saturating_add(ax),
                y.saturating_add(ay),
                texel.map(|v| v * cut),
            );
        }
    }
    let output = match job.mirror {
        Some(bounds) => {
            let mirrored = job.plan.run_mirrored(&input, job.in_lattice(bounds));
            let target = job.in_lattice(job.target_rect());
            let mut out = Image::new(target);
            for y in target.y0..target.y1 {
                for x in target.x0..target.x1 {
                    out.set(x, y, mirrored.at(x, y));
                }
            }
            out
        }
        None => job.plan.run(&input, job.in_lattice(job.target_rect())),
    };
    let mut bytes = vec![0; job.size.width as usize * job.size.height as usize * 4];
    for (pixel, &texel) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(output.texels()) {
        *pixel = store(texel);
    }
    bytes
}

/// The software backend's exact unmirrored run of `job` over a finite
/// logical source supplied texel by texel as premultiplied BGRA8. Unlike
/// [`run_software`], this never materialises the source rectangle as one 2D
/// image; callers may assemble it from immutable storage windows.
#[cfg(feature = "tiny-skia")]
pub(crate) fn run_software_streamed(
    source: TexelRect,
    job: &FilterJob,
    sample: impl Fn(i64, i64) -> [u8; 4],
) -> Vec<u8> {
    // RGBA from BGRA, and back.
    const ORDER: [usize; 4] = [2, 1, 0, 3];
    debug_assert!(
        job.mirror.is_none(),
        "mirrored B uses its dedicated streamed executor"
    );
    let source_lattice = job.in_lattice(source);
    let (ax, ay) = job.anchor;
    let input = |x: i64, y: i64| {
        let (sx, sy) = (x.saturating_sub(ax), y.saturating_sub(ay));
        let texel = sample(sx, sy);
        let cut = job.corners.map_or(1.0, |mask| mask.coverage(sx, sy));
        std::array::from_fn(|channel| f32::from(texel[ORDER[channel]]) / 255.0 * cut)
    };
    let output = job
        .plan
        .run_streamed(source_lattice, job.in_lattice(job.target_rect()), input);
    let target = job.size;
    let mut bytes = vec![0_u8; target.width as usize * target.height as usize * 4];
    for (index, texel) in output.texels().iter().enumerate() {
        let at = index * 4;
        for channel in 0..4 {
            bytes[at + ORDER[channel]] = (texel[channel].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    bytes
}

/// Backend-independent exact run over one finite logical source supplied as
/// canonical premultiplied encoded-RGBA bytes. This is the transport-space
/// form of [`run_software_streamed`]: both backends export bounded cache
/// windows to this representation, the filter executes once in its authored
/// working space, and the imported result crosses the backend boundary once.
/// The complete source rectangle is never materialised.
pub(crate) fn run_transfer_streamed(
    source: TexelRect,
    job: &FilterJob,
    sample: impl Fn(i64, i64) -> [u8; 4],
) -> Vec<u8> {
    let source_lattice = job.in_lattice(source);
    let (ax, ay) = job.anchor;
    let input = |x: i64, y: i64| {
        let (sx, sy) = (x.saturating_sub(ax), y.saturating_sub(ay));
        let texel = sample(sx, sy);
        let cut = job.corners.map_or(1.0, |mask| mask.coverage(sx, sy));
        std::array::from_fn(|channel| f32::from(texel[channel]) / 255.0 * cut)
    };
    let target = job.in_lattice(job.target_rect());
    let output = match job.mirror {
        Some(bounds) => job
            .plan
            .run_mirrored_streamed(job.in_lattice(bounds), target, input),
        None => job.plan.run_streamed(source_lattice, target, input),
    };
    let mut bytes = vec![0_u8; job.size.width as usize * job.size.height as usize * 4];
    for (index, texel) in output.texels().iter().enumerate() {
        let at = index * 4;
        for channel in 0..4 {
            bytes[at + channel] = (texel[channel].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// D4: the callback executor used by multipart C/B preserves every
    /// working-value bit of the ordinary image executor across reduced blur
    /// levels. This lives here as well as the animate property control so the
    /// texture-cache build exercises the production dependency even when
    /// unrelated widget tests prevent an `iced_animate --lib` test build.
    #[test]
    fn streamed_filter_executor_matches_the_whole_image() {
        use iced_animate::filter::{Filter, FilterList, Image};
        use iced_animate::values::Length;

        let rect = TexelRect::new(-7, 3, 14, 16);
        let mut input = Image::new(rect);
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                let alpha = ((x * 17 + y * 29).rem_euclid(251) as f32 + 1.0) / 252.0;
                input.set(
                    x,
                    y,
                    [
                        alpha * ((x - rect.x0) as f32 / (rect.x1 - rect.x0) as f32),
                        alpha * ((y - rect.y0) as f32 / (rect.y1 - rect.y0) as f32),
                        alpha * 0.37,
                        alpha,
                    ],
                );
            }
        }
        let plan = FilterList::new([Filter::Blur(Length::px(30.0))]).plan(1.0);
        let output = TexelRect::new(-3, 6, 5, 11);
        let whole = plan.run(&input, output);
        let streamed = plan.run_streamed(rect, output, |x, y| input.at(x, y));
        let bits = |image: &Image| -> Vec<u32> {
            image
                .texels()
                .iter()
                .flatten()
                .map(|channel| channel.to_bits())
                .collect()
        };
        assert_eq!(bits(&streamed), bits(&whole));
    }

    #[test]
    fn streamed_transfer_job_matches_whole_encoded_rgba_storage() {
        use iced_animate::filter::{Filter, FilterList, Image};
        use iced_animate::values::Length;

        let source = TexelRect::new(0, 0, 40, 1);
        let mut bytes = [0_u8; 40 * 4];
        for (index, texel) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let alpha = u8::try_from(80 + index * 4).unwrap_or(255);
            texel.copy_from_slice(&[alpha, alpha / 3, alpha / 5, alpha]);
        }
        let plan = Arc::new(FilterList::new([Filter::Blur(Length::px(20.0))]).plan(1.0));
        let job = FilterJob::new(Arc::clone(&plan), (-1, 0), Size::new(18, 1), 1.0, None)
            .with_anchor((0, 0));
        let mut image = Image::new(source);
        for x in source.x0..source.x1 {
            let at = usize::try_from(x).unwrap() * 4;
            image.set(
                x,
                0,
                std::array::from_fn(|channel| f32::from(bytes[at + channel]) / 255.0),
            );
        }
        let whole = plan.run(&image, job.in_lattice(job.target_rect()));
        let mut expected = Vec::with_capacity(18 * 4);
        for texel in whole.texels() {
            for channel in texel {
                expected.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        let streamed = run_transfer_streamed(source, &job, |x, y| {
            if !(0..40).contains(&x) || y != 0 {
                return [0; 4];
            }
            let at = usize::try_from(x).unwrap() * 4;
            bytes[at..at + 4].try_into().unwrap()
        });
        assert_eq!(streamed, expected);
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn streamed_software_job_matches_whole_bgra_storage() {
        use iced_animate::filter::{Filter, FilterList};
        use iced_animate::values::Length;

        let size = Size::new(40, 1);
        let mut bgra = vec![0_u8; size.width as usize * size.height as usize * 4];
        for texel in bgra[..8 * 4].as_chunks_mut::<4>().0.iter_mut() {
            texel.copy_from_slice(&[0, 0, 255, 255]);
        }
        let plan = Arc::new(FilterList::new([Filter::Blur(Length::px(20.0))]).plan(1.0));
        // The simulated 32-texel planner uses 16-texel owned cells plus a
        // one-texel reconstruction gutter. This is the cell containing the
        // fixture's visible origin; its finite read is all 40 source texels.
        let job = FilterJob::new(plan, (-1, -1), Size::new(18, 18), 1.0, None);
        let whole = run_software(&bgra, size, &job);
        let streamed = run_software_streamed(TexelRect::new(0, 0, 40, 1), &job, |x, y| {
            if !(0..40).contains(&x) || y != 0 {
                return [0; 4];
            }
            let at = usize::try_from(x).unwrap() * 4;
            bgra[at..at + 4].try_into().unwrap()
        });
        assert_eq!(streamed, whole);
    }

    /// A pane of glass's chain resolved: the reach and block for a few
    /// radii (printed), and nothing to draw without blur or filter.
    #[test]
    fn frost_plans_resolve() {
        let frost = |radius: f32| crate::Frost {
            radius,
            corners: iced_core::border::Radius::default(),
            filter: iced_animate::filter::FilterList::none(),
        };
        for radius in [1.0, 3.0, 6.0, 12.0, 40.0] {
            let plan = FrostPlan::resolve(&frost(radius), 1.0).expect("a blur");
            eprintln!(
                "frost σ {radius}: reach {}, block {}",
                plan.reach(),
                plan.block()
            );
            assert!(plan.reach() > 0 && plan.block() >= 1);
        }
        assert!(FrostPlan::resolve(&frost(0.0), 1.0).is_none());
        assert!(FrostPlan::resolve(&frost(-1.0), 1.0).is_none());
        assert!(FrostPlan::resolve(&frost(f32::NAN), 1.0).is_none());
    }

    /// A compact chain digest is diagnostic only: even an injected digest
    /// collision cannot make two different resolved filter programs share a
    /// retained derivative.
    #[test]
    fn frost_keys_compare_the_exact_filter_program_not_its_digest() {
        use iced_animate::filter::{Filter, FilterList};

        let frost = |filter| crate::Frost {
            radius: 0.0,
            corners: iced_core::border::Radius::default(),
            filter: FilterList::new([filter]),
        };
        let a =
            FrostPlan::resolve(&frost(Filter::Brightness(0.25)), 1.25).expect("brightness filter");
        let mut b =
            FrostPlan::resolve(&frost(Filter::Brightness(0.75)), 1.25).expect("brightness filter");
        b.chain = a.chain;
        let source = crate::TextureCache::new().id();

        assert_eq!(a.chain(), b.chain(), "the test injects a digest collision");
        assert_ne!(
            a.key(source),
            b.key(source),
            "retained derivative equality is the exact filter program"
        );
    }

    /// Exact area: a square texel fully in, fully out, halved by an edge,
    /// and the corner texel of a radius-1 arc, which keeps `π/4`.
    #[test]
    fn coverage_is_the_exact_area() {
        let mask = CornerMask::new([0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(mask.coverage(5, 5), 1.0);
        assert_eq!(mask.coverage(-1, 5), 0.0);
        assert!((mask.coverage(0, 0) - std::f32::consts::FRAC_PI_4).abs() < 1e-6);
        let half = CornerMask::new([0.5, 0.0, 10.0, 10.0], [0.0; 4]);
        assert!((half.coverage(0, 3) - 0.5).abs() < 1e-7);
        // A large radius: the covered area over the corner's texels sums to
        // the quarter disc's, r² − (1 − π/4)·r² taken away.
        let r = 6.0_f32;
        let big = CornerMask::new([0.0, 0.0, 20.0, 20.0], [r, 0.0, 0.0, 0.0]);
        let mut sum = 0.0_f64;
        for y in 0..6 {
            for x in 0..6 {
                sum += f64::from(big.coverage(x, y));
            }
        }
        let want = f64::from(r * r) * std::f64::consts::FRAC_PI_4;
        assert!((sum - want).abs() < 1e-5, "{sum} vs {want}");
    }

    /// D75: a translated mask cuts each texel bit for bit as the original
    /// cuts the texel it stands for (fractional rectangles and radii, every
    /// corner, shifts small and large), and gives the GPU the same data for
    /// the same texels.
    #[test]
    fn a_translated_mask_cuts_exactly_as_the_original() {
        let mask = CornerMask::new([3.3, 1.7, 61.45, 47.9], [12.6, 5.25, 20.1, 0.75]);
        for (dx, dy) in [(0, 0), (1, 0), (0, -3), (17, 29), (-40, 5), (4096, 2047)] {
            let moved = mask.translated(dx, dy);
            for y in -2..52 {
                for x in -2..66 {
                    assert_eq!(
                        moved.coverage(x - dx, y - dy).to_bits(),
                        mask.coverage(x, y).to_bits(),
                        "texel ({x}, {y}) shifted by ({dx}, {dy})"
                    );
                }
            }
            let rect = TexelRect::new(-2, -2, 66, 52);
            let moved_rect = TexelRect::new(-2 - dx, -2 - dy, 66 - dx, 52 - dy);
            let bits = |data: Vec<f32>| data.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(moved.gpu_data(moved_rect)), bits(mask.gpu_data(rect)));
        }
    }

    /// Review r1 #11: a corner's coverage against the independent reference
    /// (`filter_reference::disc`: quadrature in double-double, no closed
    /// form), for radii from 1 to 1e9 and texels on and beside the arc at
    /// angles from the tangents to the diagonal (the review's texel
    /// (29289321, 29289321) at radius 1e8 among them). The coverage is the
    /// `f32` rounding of the area, so it may differ from the reference by
    /// half an `f32` step of the value; past that, [`AREA_ERROR`] for the
    /// `f64` evaluation (see `disc_part`).
    #[test]
    #[cfg(workspace_reference_tests)]
    fn large_corners_keep_their_coverage() {
        use filter_reference::disc::disc_cell_area;
        let mut worst = (0.0_f64, 0.0_f64, 0_i64, 0_i64);
        let mut worst64 = 0.0_f64;
        let mut failures = Vec::new();
        for radius in [
            1.0_f32, 2.5, 7.3, 64.0, 1000.25, 1e5, 1e6, 1e7, 1e8, 3e8, 1e9,
        ] {
            let side = 2.0 * radius + 4.0;
            let mask = CornerMask::new([0.0, 0.0, side, side], [radius, 0.0, 0.0, 0.0]);
            let r = mask.radii()[0];
            let [x0, y0, x1, y1] = mask.rect();
            let mut texels = vec![(29_289_321, 29_289_321)];
            for degrees in [
                0.0_f64, 0.01, 1.0, 5.0, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0, 89.0, 89.99, 90.0,
            ] {
                let angle = degrees.to_radians();
                let (px, py) = (r - r * angle.cos(), r - r * angle.sin());
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        texels.push((px.floor() as i64 + dx, py.floor() as i64 + dy));
                    }
                }
            }
            for (x, y) in texels {
                let (tx0, ty0) = (x as f64, y as f64);
                let (tx1, ty1) = (tx0 + 1.0, ty0 + 1.0);
                let overlap =
                    |a0: f64, a1: f64, b0: f64, b1: f64| (a1.min(b1) - a0.max(b0)).max(0.0);
                // The texel in the rectangle, less what of its part in the
                // corner's square lies outside the disc.
                let inside = overlap(tx0, tx1, x0, x1) * overlap(ty0, ty1, y0, y1);
                let (sx0, sx1) = (tx0.max(x0), tx1.min(x0 + r));
                let (sy0, sy1) = (ty0.max(y0), ty1.min(y0 + r));
                let cut = if sx1 > sx0 && sy1 > sy0 {
                    (sx1 - sx0) * (sy1 - sy0)
                        - disc_cell_area(r, x0 + r, y0 + r, sx0, sx1, sy0, sy1)
                } else {
                    0.0
                };
                let want = (inside - cut).clamp(0.0, 1.0);
                // The `f64` area itself, where the corner's square holds the
                // texel: within `AREA_ERROR`.
                if mask
                    .corner_squares()
                    .iter()
                    .flatten()
                    .any(|s| s.contains(x, y))
                {
                    let error = (mask.area(x, y) - want).abs();
                    worst64 = worst64.max(error);
                    if error > AREA_ERROR {
                        failures.push(format!(
                            "radius {radius}, texel ({x}, {y}): f64 area {} vs {want}",
                            mask.area(x, y)
                        ));
                    }
                }
                let got = f64::from(mask.coverage(x, y));
                let half_step =
                    f64::from(f32::EPSILON) * want.max(f64::from(f32::MIN_POSITIVE)) / 2.0;
                let error = (got - want).abs();
                if error > worst.0 {
                    worst = (error, f64::from(radius), x, y);
                }
                if error > half_step + AREA_ERROR {
                    failures.push(format!(
                        "radius {radius}, texel ({x}, {y}): {got} vs {want}"
                    ));
                }
            }
        }
        eprintln!(
            "corner coverage: worst {:e} at radius {}, texel ({}, {}); f64 area worst {worst64:e}",
            worst.0, worst.1, worst.2, worst.3
        );
        assert!(failures.is_empty(), "{failures:#?}");
    }
}
