//! CSS filters on layers ([`Layer::filter`](crate::Layer::filter)): the
//! job a backend runs to filter a layer's picture into a texture of its
//! own, and the parts both backends share.
//!
//! The arithmetic is the executor here: a [`Plan`] resolved for the
//! picture's texel grid, run on its premultiplied texels with `f32`
//! intermediates. The software backend runs it directly
//! ([`Plan::run`]); the wgpu backend runs a shader that mirrors it step for
//! step. What this module adds is what a layer brings to it: where the
//! result lands relative to the picture, and the layer's own rounded
//! corners, cut before the filter (Filter Effects 1 §5 with CSS's overflow
//! clip: a shadow follows the rounding).

#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
mod mapping;

pub use crate::publication::PublicationScope;
pub use mapping::{Anchor, DesktopOrigins, Fit, FitAlign, Mapping, Publisher, SourceMapping};

/// Analytic IEC 61966-2-1 sRGB decode (encoded `0..=1` to linear).
#[must_use]
pub(crate) fn srgb_to_linear(encoded: f32) -> f32 {
    let c = encoded.clamp(0.0, 1.0);
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Analytic IEC 61966-2-1 sRGB encode (linear `0..=1` to encoded).
#[must_use]
pub(crate) fn linear_to_srgb(linear: f32) -> f32 {
    let c = linear.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts a premultiplied linear-light sRGB cache texel (as stored in
/// [`CACHE_FORMAT`](crate::CACHE_FORMAT)) into CSS Filter Effects'
/// premultiplied encoded-sRGB working space analytically, keeping full
/// floating-point precision at low alphas without quantising to 8-bit
/// working bytes.
#[must_use]
pub(crate) fn cache_to_working(texel: [u8; 4]) -> [f32; 4] {
    let a = f32::from(texel[3]) / 255.0;
    if a <= 0.0 {
        return [0.0; 4];
    }
    let channel = |byte: u8| {
        let straight = (srgb_to_linear(f32::from(byte) / 255.0) / a).clamp(0.0, 1.0);
        linear_to_srgb(straight) * a
    };
    [channel(texel[0]), channel(texel[1]), channel(texel[2]), a]
}

/// Converts a premultiplied encoded-sRGB filter working value into a
/// [`CACHE_FORMAT`](crate::CACHE_FORMAT) (linear-light premultiplied,
/// sRGB-encoded) RGBA8 texel analytically.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn working_to_cache(texel: [f32; 4]) -> [u8; 4] {
    let a = texel[3].clamp(0.0, 1.0);
    if a <= 0.0 {
        return [0; 4];
    }
    let alpha = (a * 255.0).round().clamp(0.0, 255.0) as u8;
    if alpha == 0 {
        return [0; 4];
    }
    let channel = |p: f32| {
        let straight = (p / a).clamp(0.0, 1.0);
        (linear_to_srgb(srgb_to_linear(straight) * a) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    [
        channel(texel[0]),
        channel(texel[1]),
        channel(texel[2]),
        alpha,
    ]
}

use std::sync::{Arc, Mutex};

use iced_animate::filter::FilterList;
use iced_animate::shadow::TextShadowList;
use iced_core::{Rectangle, Size};

/// The filter executor: a list resolved for a texel grid ([`Plan`]), its
/// blur kernel, matrices and CPU run. Public for the workspace's reference
/// tests only, not part of the API.
#[doc(hidden)]
pub mod chain;
#[doc(hidden)]
pub mod kernel;
#[doc(hidden)]
pub mod matrix;
#[doc(hidden)]
pub mod run;

#[cfg(test)]
mod executor_tests;

#[doc(hidden)]
pub use chain::{
    GaussianPass, MAX_MATRIX_STAGES, MatrixPass, PRECISE_GAIN, Pass, Plan, STORED_GAIN,
    STORED_PASSES, ShadowPass, TexelRect,
};
#[doc(hidden)]
pub use kernel::{Accuracy, Axis, Taps};
#[doc(hidden)]
pub use matrix::ColorMatrix;
#[doc(hidden)]
pub use run::{AlphaImage, Image, blur_alpha, try_blur_alpha};

/// How many resolved plans [`plan`] keeps: every filtered layer of a frame,
/// with room (a plan is a few hundred bytes to a few kilobytes).
const PLAN_CACHE: usize = 128;

/// Recently resolved plans: `(hash, text_shadows, list, scale bits, plan, last use)`.
type PlanCache = Vec<(u64, TextShadowList, FilterList, u32, Arc<Plan>, u64)>;

static PLANS: Mutex<(PlanCache, u64)> = Mutex::new((Vec::new(), 0));

/// `list` resolved for a grid of `scale` texels per logical pixel, shared:
/// the same list (bitwise, [`FilterList::exact_eq`]) at the same scale
/// returns the same plan without resolving it again, so the many callers a
/// filtered layer has in a frame (its extent, damage, input and job) pay for
/// one resolution between them.
pub(crate) fn plan(list: &FilterList, scale: f32) -> Arc<Plan> {
    plan_with_text_shadows(&TextShadowList::none(), list, scale)
}

/// `text_shadows` followed by `list`, resolved for a grid of `scale` texels per
/// logical pixel and cached in the shared plan cache.
pub(crate) fn plan_with_text_shadows(
    text_shadows: &TextShadowList,
    list: &FilterList,
    scale: f32,
) -> Arc<Plan> {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text_shadows.hash_exact(&mut hasher);
    list.hash_exact(&mut hasher);
    scale.to_bits().hash(&mut hasher);
    let hash = hasher.finish();
    let find = |cache: &mut (PlanCache, u64)| {
        cache.1 += 1;
        let now = cache.1;
        cache
            .0
            .iter_mut()
            .find(|(h, ts, l, s, _, _)| {
                *h == hash && *s == scale.to_bits() && ts.exact_eq(text_shadows) && l.exact_eq(list)
            })
            .map(|entry| {
                entry.5 = now;
                Arc::clone(&entry.4)
            })
    };
    let lock = || {
        PLANS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    if let Some(found) = find(&mut lock()) {
        return found;
    }
    // Resolved outside the lock: two threads may both resolve one list,
    // which costs time, never correctness.
    let resolved = Arc::new(if text_shadows.is_invisible() {
        Plan::new(list, scale)
    } else {
        Plan::new_with_text_shadows(text_shadows, list, scale).unwrap_or_default()
    });
    let mut cache = lock();
    if let Some(found) = find(&mut cache) {
        return found;
    }
    let now = cache.1;
    if cache.0.len() >= PLAN_CACHE
        && let Some(oldest) = cache
            .0
            .iter()
            .enumerate()
            .min_by_key(|(_, entry)| entry.5)
            .map(|(at, _)| at)
    {
        cache.0.swap_remove(oldest);
    }
    cache.0.push((
        hash,
        text_shadows.clone(),
        list.clone(),
        scale.to_bits(),
        Arc::clone(&resolved),
        now,
    ));
    resolved
}

/// What `list` draws for content within `bounds` (logical pixels, on a grid
/// of `scale` texels per pixel): `bounds` grown by every blur's reach and
/// every shadow's offset and reach (Filter Effects 1's ink overflow).
/// Conservative: rounded outward to whole texels, plus one for the grid's
/// unknown phase.
pub(crate) fn extent(list: &FilterList, bounds: Rectangle, scale: f32) -> Rectangle {
    layout_region(&TextShadowList::none(), list, bounds, scale, Plan::extent)
}

/// [`extent`] for `text_shadows` followed by `list`.
pub(crate) fn extent_with_text_shadows(
    text_shadows: &TextShadowList,
    list: &FilterList,
    bounds: Rectangle,
    scale: f32,
) -> Rectangle {
    layout_region(text_shadows, list, bounds, scale, Plan::extent)
}

/// What `list` reads to draw its output within `bounds` (logical pixels, on a
/// grid of `scale` texels per pixel): `bounds` grown the other way from
/// [`extent`] (a shadow offset to the right reads what lies to its left).
/// Conservative as `extent` is. What a backdrop filter must capture to draw
/// its pane.
pub(crate) fn input_for(list: &FilterList, bounds: Rectangle, scale: f32) -> Rectangle {
    layout_region(
        &TextShadowList::none(),
        list,
        bounds,
        scale,
        Plan::input_for,
    )
}

/// `bounds` (logical pixels) carried through `region` on the texel grid of
/// `scale`, conservatively: rounded outward to whole texels, plus one for
/// the grid's unknown phase, and the result's bounding box.
fn layout_region(
    text_shadows: &TextShadowList,
    list: &FilterList,
    bounds: Rectangle,
    scale: f32,
    region: fn(&Plan, &[TexelRect]) -> Vec<TexelRect>,
) -> Rectangle {
    let s = if scale.is_finite() && scale > 0.0 {
        f64::from(scale)
    } else {
        1.0
    };
    let plan = plan_with_text_shadows(text_shadows, list, s as f32);
    if plan.is_identity() {
        return bounds;
    }
    let (x, y) = (f64::from(bounds.x), f64::from(bounds.y));
    let (right, bottom) = (x + f64::from(bounds.width), y + f64::from(bounds.height));
    if !x.is_finite() || !y.is_finite() || !right.is_finite() || !bottom.is_finite() {
        return bounds;
    }
    let texels = TexelRect::new(
        ((x * s).floor() as i64).saturating_sub(1),
        ((y * s).floor() as i64).saturating_sub(1),
        ((right * s).ceil() as i64).saturating_add(1),
        ((bottom * s).ceil() as i64).saturating_add(1),
    );
    let Some(out) = region(&plan, &[texels])
        .into_iter()
        .filter(|r| !r.is_empty())
        .reduce(|a, b| {
            TexelRect::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        })
    else {
        return bounds;
    };
    let (x0, y0) = (out.x0 as f64 / s, out.y0 as f64 / s);
    let (x1, y1) = (out.x1 as f64 / s, out.y1 as f64 / s);
    let max = f64::from(f32::MAX);
    Rectangle {
        x: x0.clamp(-max, max) as f32,
        y: y0.clamp(-max, max) as f32,
        width: (x1 - x0).clamp(0.0, max) as f32,
        height: (y1 - y0).clamp(0.0, max) as f32,
    }
}

/// The coarsest reduction of `list` at `scale`, in texels: `2^halvings` of
/// its most reduced blur; 1 when nothing halves. A part of a picture
/// filtered on its own agrees with the whole when it starts on a multiple of
/// it (the reductions are anchored at the lattice's origin).
pub(crate) fn reduction_block(list: &FilterList, scale: f32) -> u64 {
    plan_block(&plan(list, scale))
}

fn plan_block(plan: &Plan) -> u64 {
    plan.passes().iter().fold(1_u64, |acc, pass| match pass {
        Pass::Blur(blur) => acc.max(blur.x().downscale()).max(blur.y().downscale()),
        Pass::Shadow(shadow) => acc.max(shadow.x().downscale()).max(shadow.y().downscale()),
        Pass::TextShadows(shadows) => shadows.iter().fold(acc, |a, shadow| {
            a.max(shadow.x().downscale()).max(shadow.y().downscale())
        }),
        Pass::Matrix(_) => acc,
    })
}

/// Frames a derived texture of a pane of glass ([`Frost`](crate::Frost)) may
/// go unused before it is released — about a second at 60 Hz.
#[cfg(feature = "wgpu")]
pub(crate) const DERIVED_IDLE_FRAMES: u32 = 60;

/// Which derived texture of a pane of glass: its source, and the chain
/// (compared bitwise) and scale it was filtered with.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct FrostKey {
    source: crate::TextureCacheId,
    list: FilterList,
    scale: u32,
}

#[cfg(test)]
impl PartialEq for FrostKey {
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source && self.scale == other.scale && self.list.exact_eq(&other.list)
    }
}

#[cfg(test)]
impl Eq for FrostKey {}

/// Adds the authored Frost program to an exact semantic key: typed, bitwise
/// data ([`FilterList::hash_exact`]), not a digest or `Debug` text.
pub(crate) fn hash_frost<H: std::hash::Hasher>(frost: &crate::Frost, state: &mut H) {
    use std::hash::Hash;
    frost.radius.to_bits().hash(state);
    for corner in frost.corners.radii().as_flattened() {
        corner.to_bits().hash(state);
    }
    frost.filter.hash_exact(state);
}

/// A pane of glass's filter, resolved against its source's texel scale: the
/// plan the source's texture is filtered with whole (a derivative over the
/// source grown by the chain's reach, at full resolution), and how far it
/// reads.
#[derive(Debug, Clone)]
pub(crate) struct FrostPlan {
    plan: Arc<Plan>,
    /// The chain: the frost's blur, then its filter.
    #[cfg_attr(not(test), allow(dead_code))]
    list: FilterList,
    #[cfg_attr(not(test), allow(dead_code))]
    scale: f32,
    reach: i64,
}

impl FrostPlan {
    /// `frost`'s chain at `scale` texels per logical pixel: its blur
    /// (`radius`, a standard deviation in logical pixels) first, then its
    /// filter. `None` when it draws nothing: a radius that is negative or not
    /// finite, or no blur and no filter at all.
    pub(crate) fn resolve(frost: &crate::Frost, scale: f32) -> Option<Self> {
        use iced_animate::filter::Filter;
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
        let list = FilterList::new(functions);
        let plan = plan(&list, scale);
        // How far an output texel reads.
        let input = plan.input_for(&[TexelRect::new(0, 0, 1, 1)]);
        let reach = input.iter().fold(0, |reach, rect| {
            reach
                .max(rect.x0.saturating_neg())
                .max(rect.x1.saturating_sub(1))
                .max(rect.y0.saturating_neg())
                .max(rect.y1.saturating_sub(1))
        });
        Some(Self {
            plan,
            list,
            scale,
            reach,
        })
    }

    /// The derived texture's key for `source`.
    #[cfg(test)]
    pub(crate) fn key(&self, source: crate::TextureCacheId) -> FrostKey {
        FrostKey {
            source,
            list: self.list.clone(),
            scale: self.scale.to_bits(),
        }
    }

    /// The job filtering a source into a derivative over `rect` (source
    /// texels): what lies past the source transparent, the reductions
    /// anchored at the lattice's origin, the source's corner at `anchor`
    /// in it ([`FilterJob::with_anchor`]), whatever `rect` is, so
    /// derivatives over different rects agree texel for texel where both draw.
    pub(crate) fn job_over(&self, rect: TexelRect, scale: f32, anchor: (i64, i64)) -> FilterJob {
        let size = Size::new(
            rect.x1
                .checked_sub(rect.x0)
                .and_then(|w| u32::try_from(w).ok())
                .unwrap_or(0),
            rect.y1
                .checked_sub(rect.y0)
                .and_then(|h| u32::try_from(h).ok())
                .unwrap_or(0),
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

    /// Exact bounded source rectangle within `mirror` read by this mirrored
    /// plan to produce `output`.
    pub(crate) fn mirrored_input(&self, mirror: TexelRect, output: TexelRect) -> TexelRect {
        run::mirrored_domains(&self.plan, mirror, output)[0]
    }

    /// The coarsest reduction block of the chain, in texels
    /// ([`reduction_block`]).
    #[cfg(test)]
    pub(crate) fn block(&self) -> u64 {
        plan_block(&self.plan)
    }

    /// Matrix passes read only the texel at their relative output coordinate.
    /// Moving every source/target/mirror domain by one integer offset therefore
    /// has no phase. Spatial passes retain their complete lattice anchor.
    #[cfg(feature = "wgpu")]
    pub(crate) fn position_independent(&self) -> bool {
        self.plan
            .passes()
            .iter()
            .all(|pass| matches!(pass, Pass::Matrix(_)))
    }
}

/// Configuration for a CSS backdrop-root read ([`Backdrop::root`]).
///
/// Converts into [`Backdrop`] via [`From`] (so it can be passed directly to
/// [`Layer::backdrop`](crate::Layer::backdrop)). Because a backdrop root has
/// no named source, only [`edge`](Self::edge) can be configured; source
/// mapping and publisher selection are compile-time errors on this type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RootBackdrop {
    edge: BackdropEdge,
}

impl RootBackdrop {
    /// Sets how edges past the layer's border box are treated (default
    /// [`BackdropEdge::Mirror`]).
    #[must_use]
    pub fn edge(mut self, edge: BackdropEdge) -> Self {
        self.edge = edge;
        self
    }

    /// How edges past the layer's border box are treated.
    #[must_use]
    pub fn edge_mode(&self) -> BackdropEdge {
        self.edge
    }
}

impl From<RootBackdrop> for Backdrop {
    fn from(root: RootBackdrop) -> Self {
        Self::Root { edge: root.edge }
    }
}

/// Configuration for a named-source backdrop read ([`Backdrop::of`]).
///
/// Converts into [`Backdrop`] via [`From`] (so it can be passed directly to
/// [`Layer::backdrop`](crate::Layer::backdrop)).
#[derive(Debug, Clone, PartialEq)]
pub struct NamedBackdrop {
    source: crate::TextureCache,
    edge: BackdropEdge,
    mapping: SourceMapping,
    publisher: Option<Publisher>,
}

impl NamedBackdrop {
    /// Sets how edges past the layer's border box are treated (default
    /// [`BackdropEdge::Surrounding`]).
    #[must_use]
    pub fn edge(mut self, edge: BackdropEdge) -> Self {
        self.edge = edge;
        self
    }

    /// Reads the named source through `mapping` (default
    /// [`SourceMapping::AsDrawn`]).
    #[must_use]
    pub fn mapping(mut self, mapping: impl Into<SourceMapping>) -> Self {
        self.mapping = mapping.into();
        self
    }

    /// Selects the window renderer publishing the named source.
    #[must_use]
    pub fn publisher(mut self, publisher: Publisher) -> Self {
        self.publisher = Some(publisher);
        self
    }

    /// The named source texture cache.
    #[must_use]
    pub fn source(&self) -> &crate::TextureCache {
        &self.source
    }

    /// How edges past the layer's border box are treated.
    #[must_use]
    pub fn edge_mode(&self) -> BackdropEdge {
        self.edge
    }

    /// How the named source is placed under this reader.
    #[must_use]
    pub fn source_mapping(&self) -> SourceMapping {
        self.mapping
    }

    /// The application identity of the window publishing the named source.
    #[must_use]
    pub fn target_publisher(&self) -> Option<Publisher> {
        self.publisher
    }
}

impl From<NamedBackdrop> for Backdrop {
    fn from(named: NamedBackdrop) -> Self {
        Self::Source(named)
    }
}

/// What a [`Layer::backdrop_filter`](crate::Layer::backdrop_filter) reads,
/// and how it treats the backdrop's edges.
///
/// Build a CSS backdrop-root configuration with [`Backdrop::root`] or a
/// named-source configuration with [`Backdrop::of`]. Source-only options
/// (`.mapping(...)` and `.publisher(...)`) exist only on [`NamedBackdrop`], so
/// attaching them to a backdrop root is rejected at compile time:
///
/// ```compile_fail,E0599
/// use iced_texture_cache::effect::{Backdrop, Mapping};
///
/// let _ = Backdrop::root().mapping(Mapping::at_origin());
/// ```
///
/// ```compile_fail,E0599
/// use iced_texture_cache::effect::{Backdrop, Publisher};
/// use iced_texture_cache::PublicationScope;
///
/// let scope = PublicationScope::new();
/// let publisher: Publisher = scope.publisher(iced_core::window::Id::unique());
/// let _ = Backdrop::root().publisher(publisher);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Backdrop {
    /// CSS's backdrop: what lies behind the layer, painted from its nearest
    /// backdrop root up to it (Filter Effects 2 §3).
    Root {
        /// How edges past the layer's border box are treated.
        edge: BackdropEdge,
    },
    /// A named source's backdrop, as [`frosted`](crate::frosted) reads one.
    Source(NamedBackdrop),
}

impl Default for Backdrop {
    fn default() -> Self {
        Self::Root {
            edge: BackdropEdge::Mirror,
        }
    }
}

impl Backdrop {
    pub(crate) fn hash_canonical(&self, hasher: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        match self {
            Self::Root { edge } => {
                0_u8.hash(hasher);
                (*edge as u8).hash(hasher);
            }
            Self::Source(named) => {
                1_u8.hash(hasher);
                (named.edge as u8).hash(hasher);
                named.source.id().hash(hasher);
                named.mapping.hash_canonical(hasher);
                named.publisher.hash(hasher);
            }
        }
    }

    /// CSS's backdrop: what lies behind the layer, painted from its nearest
    /// backdrop root up to it (Filter Effects 2 §3), with mirrored edges.
    #[must_use]
    pub fn root() -> RootBackdrop {
        RootBackdrop::default()
    }

    /// A named source's backdrop, as [`frosted`](crate::frosted) reads one:
    /// the flattened picture `source` was last drawn with — another layer's
    /// [`cache`](crate::Layer::cache), its members composited in — under
    /// the layer, wherever it was drawn, read past the layer as far as the
    /// filter reaches ([`BackdropEdge::Surrounding`]), shared and cached as
    /// glass is: moving the layer costs no filtering.
    ///
    /// With [`BackdropEdge::Mirror`], a grouped (translucent) layer, a
    /// filtered layer or a non-rectangular clip, the source is mapped
    /// into the layer's own coordinates and filtered exactly as a backdrop
    /// root is: mirrored at the layer's box, the backdrop and the layer's
    /// content combined in one group surface, the opacity applied once and
    /// the clip's true shape kept. This path is not shared or cached
    /// between layers. Either way the filter reads what lies past the
    /// source as transparent and draws its spill past the source alike
    /// adding corners, opacity or members to the layer changes its
    /// shape and compositing, not where its filter draws.
    ///
    /// **Snapshot reads.** Every named read uses the
    /// source's immutable frame-boundary snapshot: the source as the latest
    /// completed frame left it, over its whole drawable extent, shared by
    /// `Backdrop::of` and [`Frosted`](crate::Frosted) and by every reader in
    /// that reader frame. Draw order and whether the source belongs to the
    /// same scene never select a mutable live texture. A source with no
    /// completed publication yet gives a transparent backdrop for that
    /// frame — the layer's content still draws — and the next frame is
    /// asked for. While a snapshot changes the layer asks for the next
    /// frame; it stops once the snapshots settle and nothing else is
    /// pending. Feedback that changes forever keeps running.
    #[must_use]
    pub fn of(source: crate::TextureCache) -> NamedBackdrop {
        NamedBackdrop {
            source,
            edge: BackdropEdge::Surrounding,
            mapping: SourceMapping::default(),
            publisher: None,
        }
    }

    /// The named source, if any ([`of`](Self::of)); `None`: the backdrop
    /// root ([`root`](Self::root)).
    #[must_use]
    pub fn source(&self) -> Option<&crate::TextureCache> {
        match self {
            Self::Root { .. } => None,
            Self::Source(named) => Some(&named.source),
        }
    }

    /// How the named source is placed under this reader, or `None` for a
    /// backdrop root.
    #[must_use]
    pub fn mapping(&self) -> Option<SourceMapping> {
        match self {
            Self::Root { .. } => None,
            Self::Source(named) => Some(named.mapping),
        }
    }

    /// The application identity of the window publishing the named source.
    #[must_use]
    pub fn publisher(&self) -> Option<Publisher> {
        match self {
            Self::Root { .. } => None,
            Self::Source(named) => named.publisher,
        }
    }

    /// How its edges are treated.
    #[must_use]
    pub fn edge(&self) -> BackdropEdge {
        match self {
            Self::Root { edge } => *edge,
            Self::Source(named) => named.edge,
        }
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
    /// Optional single-channel alpha mask (`clip-path` and/or `mask`) fused
    /// into the final write pass, aligned 1:1 with the job's target rectangle.
    alpha_mask: Option<crate::mask::AlphaMaskJob>,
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
            alpha_mask: None,
        }
    }

    /// Attaches a single-channel alpha mask (`clip-path` and/or `mask`)
    /// aligned 1:1 with this job's target rectangle, multiplied into the
    /// premultiplied output during the final store pass.
    #[must_use]
    pub(crate) fn with_alpha_mask(mut self, mask: crate::mask::AlphaMaskJob) -> Self {
        self.alpha_mask = Some(mask);
        self
    }

    /// The single-channel alpha mask fused into this job's final store pass,
    /// if any.
    #[must_use]
    pub(crate) fn alpha_mask(&self) -> Option<&crate::mask::AlphaMaskJob> {
        self.alpha_mask.as_ref()
    }

    /// The job run in a lattice whose texel `anchor` is the source's texel
    /// `(0, 0)`: every reduction (a blur's halvings) is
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
    /// ([`Plan::run_mirrored`]).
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
        let size = Size::new(
            rect.x1
                .checked_sub(rect.x0)
                .and_then(|w| u32::try_from(w).ok())?,
            rect.y1
                .checked_sub(rect.y0)
                .and_then(|h| u32::try_from(h).ok())?,
        );
        let alpha_mask = match &self.alpha_mask {
            Some(mask) => Some(mask.sub_window(rect.x0 - whole.x0, rect.y0 - whole.y0, size)?),
            None => None,
        };
        Some(Self {
            plan: Arc::clone(&self.plan),
            offset: (rect.x0, rect.y0),
            size,
            scale: self.scale,
            corners: self.corners,
            mirror: self.mirror,
            anchor: self.anchor,
            alpha_mask,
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
    /// Top-left, top-right, bottom-right, bottom-left, texels: `[rx, ry]`
    /// each (equal for a circle).
    radii: [[f64; 2]; 4],
    /// The texel of `rect`'s lattice that this mask's texel `(0, 0)` is
    /// ([`translated`](Self::translated)): whole texels, applied to the
    /// texel's index, never to the geometry, so a moved mask cuts every
    /// texel exactly as the unmoved one cuts it.
    shift: (i64, i64),
}

impl CornerMask {
    pub(crate) fn hash_canonical(&self, hasher: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        for v in self.rect {
            crate::node::hash_f64(v, hasher);
        }
        for v in self.radii.as_flattened() {
            crate::node::hash_f64(*v, hasher);
        }
        self.shift.hash(hasher);
    }

    /// The rectangle `[x0, y0, x1, y1]` with `radii` (top-left, top-right,
    /// bottom-right, bottom-left), all in texels.
    #[must_use]
    pub fn new(rect: [f32; 4], radii: [f32; 4]) -> Self {
        Self::elliptical(rect, radii.map(|r| [r, r]))
    }

    /// [`new`](Self::new) with elliptical corners `[rx, ry]`, clamped as
    /// the composite clamps them ([`clamp_corners`](crate::geometry::clamp_corners)).
    #[must_use]
    pub(crate) fn elliptical(rect: [f32; 4], radii: crate::geometry::Radii) -> Self {
        let size = iced_core::Size::new(rect[2] - rect[0], rect[3] - rect[1]);
        let radii = crate::geometry::clamp_corners(size, radii);
        Self {
            rect: rect.map(f64::from),
            radii: radii.map(|pair| pair.map(f64::from)),
            shift: (0, 0),
        }
    }

    /// The same cut for a texture whose texel `(0, 0)` is this mask's texel
    /// `(dx, dy)`: texel `(x, y)` of the result keeps exactly the coverage
    /// texel `(x + dx, y + dy)` keeps here: a part of a picture is cut as the
    /// whole picture is, bit for bit, with no coordinate recomputed.
    #[cfg(test)]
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

    /// The clamped radii `[rx, ry]`, texels.
    #[must_use]
    pub fn radii(&self) -> [[f64; 2]; 4] {
        self.radii
    }

    /// The fraction of texel `(x, y)`'s square inside the rounded
    /// rectangle: inside a corner's square, the exact area (rounded to
    /// `f32` once); elsewhere, the `f32` product of the column's and the
    /// row's overlaps with the rectangle.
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
        let span = |[rx, ry]: [f64; 2], ax: f64, ay: f64| {
            (rx > 0.0 && ry > 0.0).then(|| Span {
                x0: ax.floor() as i64,
                y0: ay.floor() as i64,
                x1: (ax + rx).ceil() as i64,
                y1: (ay + ry).ceil() as i64,
            })
        };
        [
            span(tl, x0, y0),
            span(tr, x1 - tr[0], y0),
            span(br, x1 - br[0], y1 - br[1]),
            span(bl, x0, y1 - bl[1]),
        ]
    }

    /// The mask for analytic WGSL evaluation over a texture whose texel
    /// `(0, 0)` is mask texel `origin`: the rectangle `[x0, y0, x1, y1]`
    /// and the clamped horizontal corner radii `[tl, tr, br, bl]` as `f32`,
    /// and the whole-texel offset the shader adds to a texel's index.
    ///
    /// The rectangle is measured from a fixed lattice texel (its own
    /// top-left, rounded down), never from `origin`: a part of a picture
    /// (a tile, a chunk) and the whole picture then hand the shader the
    /// same `f32` rectangle and the same exact integer texel positions,
    /// so they cut every texel with the same arithmetic, bit for bit.
    #[cfg(any(feature = "wgpu", test))]
    #[must_use]
    pub(crate) fn relative_to(&self, origin: (i64, i64)) -> ([f32; 4], [f32; 4], [i32; 2]) {
        // Whole lattice texels: exact in f64 for any rectangle a texture
        // can hold.
        let anchor = (self.rect[0].floor(), self.rect[1].floor());
        // Clamped far past any texture: a texel that far off is outside the
        // rectangle either way.
        let offset = |shift: i64, origin: i64, anchor: f64| {
            let offset = i128::from(shift) + i128::from(origin) - anchor as i128;
            offset.clamp(-(1 << 30), 1 << 30) as i32
        };
        let rect = [
            (self.rect[0] - anchor.0) as f32,
            (self.rect[1] - anchor.1) as f32,
            (self.rect[2] - anchor.0) as f32,
            (self.rect[3] - anchor.1) as f32,
        ];
        (
            rect,
            self.radii.map(|[x, _]| x as f32),
            [
                offset(self.shift.0, origin.0, anchor.0),
                offset(self.shift.1, origin.1, anchor.1),
            ],
        )
    }

    /// The clamped vertical radii `[tl, tr, br, bl]` as `f32`, beside the
    /// horizontal ones [`relative_to`](Self::relative_to) gives.
    #[cfg(any(feature = "wgpu", test))]
    #[must_use]
    pub(crate) fn vertical_radii(&self) -> [f32; 4] {
        self.radii.map(|[_, y]| y as f32)
    }

    /// Whether `(x, y)` falls in one of the four corner squares.
    #[cfg(any(test, feature = "internal-testing"))]
    #[must_use]
    pub(crate) fn in_corner_square(&self, x: i64, y: i64) -> bool {
        self.corner_squares()
            .iter()
            .flatten()
            .any(|s| s.contains(x, y))
    }

    /// Exact `f64` coverage area of texel `(x, y)` for workspace reference tests.
    #[cfg(any(test, feature = "internal-testing"))]
    #[must_use]
    pub(crate) fn exact_area(&self, x: i64, y: i64) -> f64 {
        self.area(x, y)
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
        for ([rx, ry], ex, ey, sx, sy) in corners {
            if rx <= 0.0 || ry <= 0.0 {
                continue;
            }
            // The texel in (u, v): u = sx·(x − cx) with the arc's centre
            // cx = ex − sx·r, formed as sx·(x − ex) + r — the difference
            // of two nearby coordinates first, so a large radius keeps the
            // texel's position exact rather than rounding it at r's scale
            // — then cut to the corner's square [0, r]².
            let (u_a, u_b) = order(sx * (tx0 - ex) + rx, sx * (tx1 - ex) + rx);
            let (v_a, v_b) = order(sy * (ty0 - ey) + ry, sy * (ty1 - ey) + ry);
            let (ua, ub) = (u_a.max(0.0), u_b.min(rx));
            let (va, vb) = (v_a.max(0.0), v_b.min(ry));
            if ub <= ua || vb <= va {
                continue;
            }
            let square = (ub - ua) * (vb - va);
            // An ellipse is a circle of radius `ry` stretched along `u` by
            // `rx / ry`: its area is the circle's over `u` scaled by
            // `ry / rx`, divided back. A circle takes the circle as is.
            let inside = if rx == ry {
                disc_part(rx, ua, ub, va, vb)
            } else {
                let s = ry / rx;
                disc_part(ry, ua * s, ub * s, va, vb) / s
            };
            area -= square - inside;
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

/// The area of `[ua, ub] × [va, vb]` (within `[0, r]²`) inside the disc of
/// radius `r` about the origin: `∫ (clamp(s(u), va, vb) − va) du` with
/// `s(u) = √(r² − u²)`.
///
/// Numerically stable at any radius: the closed form's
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

/// Borrowed view of a single-channel `u8` alpha mask aligned with a
/// [`FilterJob`]'s target rectangle, for CPU mask multiplication.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AlphaMaskSlice<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) size: Size<u32>,
    pub(crate) origin: [i32; 2],
}

impl AlphaMaskSlice<'_> {
    /// Returns the mask byte at target texel `(tx, ty)`, or `0` outside the
    /// backing mask dimensions.
    #[inline]
    pub(crate) fn at(&self, tx: usize, ty: usize) -> u8 {
        let Ok(mx) = i64::try_from(tx)
            .ok()
            .and_then(|x| x.checked_add(i64::from(self.origin[0])))
            .and_then(|x| usize::try_from(x).ok())
            .ok_or(())
        else {
            return 0;
        };
        let Ok(my) = i64::try_from(ty)
            .ok()
            .and_then(|y| y.checked_add(i64::from(self.origin[1])))
            .and_then(|y| usize::try_from(y).ok())
            .ok_or(())
        else {
            return 0;
        };
        let width = self.size.width as usize;
        let height = self.size.height as usize;
        if mx >= width || my >= height {
            return 0;
        }
        self.bytes.get(my * width + mx).copied().unwrap_or(0)
    }
}

/// The software backend's run of `job` on premultiplied BGRA8 `pixels` of
/// `size` (`iced_tiny_skia`'s pixmaps): decoded to `f32` RGBA (`byte /
/// 255`), cut by the corners, filtered, rounded to nearest, written as
/// BGRA8 of the job's size. The texels hold the encoded values luminate
/// stores, which is the space filters work in (Filter Effects 1 §5).
#[cfg(feature = "tiny-skia")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run_software(pixels: &[u8], size: Size<u32>, job: &FilterJob) -> Vec<u8> {
    run_software_masked(pixels, size, job, None)
}

/// [`run_software`] with an optional single-channel alpha mask multiplied
/// into the premultiplied output before final quantisation.
///
/// When `job.plan` has no filter passes and no `CornerMask`, executes a fast
/// single-pass integer premultiplied BGRA multiply directly into the output
/// buffer without allocating an `f32` working image.
#[cfg(feature = "tiny-skia")]
pub(crate) fn run_software_masked(
    pixels: &[u8],
    size: Size<u32>,
    job: &FilterJob,
    alpha_mask: Option<AlphaMaskSlice<'_>>,
) -> Vec<u8> {
    if let Some(mask) = alpha_mask
        && job.plan.passes().is_empty()
        && job.corners.is_none()
    {
        return run_software_mask_direct(pixels, size, job, mask);
    }
    run_image(
        pixels,
        size,
        job,
        alpha_mask,
        |[b, g, r, a]| decode_rgba([r, g, b, a]),
        |texel| {
            let [r, g, b, a] = encode_rgba(texel);
            [b, g, r, a]
        },
    )
}

/// Fast single-pass integer premultiplied BGRA multiply for clip-path/mask-only
/// jobs (`passes.is_empty()` and `corners.is_none()`).
#[cfg(feature = "tiny-skia")]
fn run_software_mask_direct(
    pixels: &[u8],
    size: Size<u32>,
    job: &FilterJob,
    mask: AlphaMaskSlice<'_>,
) -> Vec<u8> {
    let out_w = job.size.width as usize;
    let out_h = job.size.height as usize;
    let mut bytes = vec![0_u8; out_w * out_h * 4];
    let src_w = i64::from(size.width);
    let src_h = i64::from(size.height);
    let (ox, oy) = job.offset;
    for ty in 0..out_h {
        let sy = oy.saturating_add(i64::try_from(ty).unwrap_or(i64::MAX));
        if sy < 0 || sy >= src_h {
            continue;
        }
        if let Some(bounds) = job.mirror
            && (sy < bounds.y0 || sy >= bounds.y1)
        {
            continue;
        }
        let src_row = usize::try_from(sy * src_w).unwrap_or(0) * 4;
        let dst_row = ty * out_w * 4;
        for tx in 0..out_w {
            let mask_alpha = mask.at(tx, ty);
            if mask_alpha == 0 {
                continue;
            }
            let sx = ox.saturating_add(i64::try_from(tx).unwrap_or(i64::MAX));
            if sx < 0 || sx >= src_w {
                continue;
            }
            if let Some(bounds) = job.mirror
                && (sx < bounds.x0 || sx >= bounds.x1)
            {
                continue;
            }
            let src_at = src_row + usize::try_from(sx).unwrap_or(0) * 4;
            let dst_at = dst_row + tx * 4;
            let b = pixels[src_at];
            let g = pixels[src_at + 1];
            let r = pixels[src_at + 2];
            let a = pixels[src_at + 3];
            if mask_alpha == 255 {
                bytes[dst_at..dst_at + 4].copy_from_slice(&[b, g, r, a]);
            } else {
                let m16 = u16::from(mask_alpha);
                let na = ((u16::from(a) * m16 + 127) / 255) as u8;
                let nb = (((u16::from(b) * m16 + 127) / 255) as u8).min(na);
                let ng = (((u16::from(g) * m16 + 127) / 255) as u8).min(na);
                let nr = (((u16::from(r) * m16 + 127) / 255) as u8).min(na);
                bytes[dst_at..dst_at + 4].copy_from_slice(&[nb, ng, nr, na]);
            }
        }
    }
    bytes
}

#[cfg(feature = "tiny-skia")]
fn run_image(
    pixels: &[u8],
    size: Size<u32>,
    job: &FilterJob,
    alpha_mask: Option<AlphaMaskSlice<'_>>,
    load: impl Fn([u8; 4]) -> [f32; 4],
    store: impl Fn([f32; 4]) -> [u8; 4],
) -> Vec<u8> {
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
        Some(bounds) => job.plan.run_mirrored_over(
            &input,
            job.in_lattice(bounds),
            job.in_lattice(job.target_rect()),
        ),
        None => job.plan.run(&input, job.in_lattice(job.target_rect())),
    };
    let out_w = job.size.width as usize;
    let mut bytes = vec![0; out_w * job.size.height as usize * 4];
    match alpha_mask {
        None => {
            for (pixel, &texel) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(output.texels()) {
                *pixel = store(texel);
            }
        }
        Some(mask) => {
            for (idx, (pixel, &texel)) in bytes
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(output.texels())
                .enumerate()
            {
                let tx = idx % out_w;
                let ty = idx / out_w;
                let m = f32::from(mask.at(tx, ty)) / 255.0;
                *pixel = store(texel.map(|c| c * m));
            }
        }
    }
    bytes
}

/// Premultiplied RGBA8 as working texels (`byte / 255`).
pub(crate) fn decode_rgba(texel: [u8; 4]) -> [f32; 4] {
    texel.map(|v| f32::from(v) / 255.0)
}

/// Working texels as premultiplied RGBA8, rounded to nearest.
pub(crate) fn encode_rgba(texel: [f32; 4]) -> [u8; 4] {
    texel.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
}

/// Runs `job` over one finite logical source supplied texel by texel
/// (`sample` gives its bytes, `decode` makes them working texels, `encode`
/// makes the result bytes again), cut by the job's corners and mirrored at
/// its box when it has one, returning the bytes of the job's target. The
/// source is never materialised whole: each backend's oversized and
/// multipart paths read bounded windows of it through `sample`.
#[cfg(any(test, feature = "tiny-skia"))]
pub(crate) fn run_streamed_bytes(
    source: TexelRect,
    job: &FilterJob,
    sample: impl Fn(i64, i64) -> [u8; 4],
    decode: impl Fn([u8; 4]) -> [f32; 4],
    encode: impl Fn([f32; 4]) -> [u8; 4],
) -> Vec<u8> {
    run_streamed_bytes_masked(source, job, None, sample, decode, encode)
}

/// [`run_streamed_bytes`] with an optional single-channel alpha mask
/// multiplied into the premultiplied output before `encode`.
pub(crate) fn run_streamed_bytes_masked(
    source: TexelRect,
    job: &FilterJob,
    alpha_mask: Option<AlphaMaskSlice<'_>>,
    sample: impl Fn(i64, i64) -> [u8; 4],
    decode: impl Fn([u8; 4]) -> [f32; 4],
    encode: impl Fn([f32; 4]) -> [u8; 4],
) -> Vec<u8> {
    let (ax, ay) = job.anchor;
    let input = |x: i64, y: i64| {
        let (sx, sy) = (x.saturating_sub(ax), y.saturating_sub(ay));
        let cut = job.corners.map_or(1.0, |mask| mask.coverage(sx, sy));
        decode(sample(sx, sy)).map(|v| v * cut)
    };
    let target = job.in_lattice(job.target_rect());
    let output = match job.mirror {
        Some(bounds) => job
            .plan
            .run_mirrored_streamed(job.in_lattice(bounds), target, input),
        None => job.plan.run_streamed(job.in_lattice(source), target, input),
    };
    let out_w = job.size.width as usize;
    match alpha_mask {
        None => output
            .texels()
            .iter()
            .flat_map(|&texel| encode(texel))
            .collect(),
        Some(mask) => output
            .texels()
            .iter()
            .enumerate()
            .flat_map(|(idx, &texel)| {
                let tx = idx % out_w;
                let ty = idx / out_w;
                let m = f32::from(mask.at(tx, ty)) / 255.0;
                encode(texel.map(|c| c * m))
            })
            .collect(),
    }
}

/// The software backend's run of `job` over a finite logical source
/// supplied texel by texel as premultiplied BGRA8 ([`run_streamed_bytes`]).
#[cfg(feature = "tiny-skia")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run_software_streamed(
    source: TexelRect,
    job: &FilterJob,
    sample: impl Fn(i64, i64) -> [u8; 4],
) -> Vec<u8> {
    run_software_streamed_masked(source, job, None, sample)
}

/// [`run_software_streamed`] with an optional single-channel alpha mask.
#[cfg(feature = "tiny-skia")]
pub(crate) fn run_software_streamed_masked(
    source: TexelRect,
    job: &FilterJob,
    alpha_mask: Option<AlphaMaskSlice<'_>>,
    sample: impl Fn(i64, i64) -> [u8; 4],
) -> Vec<u8> {
    run_streamed_bytes_masked(
        source,
        job,
        alpha_mask,
        sample,
        |[b, g, r, a]| decode_rgba([r, g, b, a]),
        |texel| {
            let [r, g, b, a] = encode_rgba(texel);
            [b, g, r, a]
        },
    )
}

/// The run of `job` over a finite logical source supplied as premultiplied
/// encoded RGBA8 ([`run_streamed_bytes`]): the software glass's multipart
/// filter input (`glass_graph::soft::filter_inputs`). A source in another
/// encoding goes through [`run_transfer_streamed_in`].
#[cfg(any(feature = "tiny-skia", test))]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run_transfer_streamed(
    source: TexelRect,
    job: &FilterJob,
    sample: impl Fn(i64, i64) -> [u8; 4],
) -> Vec<u8> {
    run_streamed_bytes(source, job, sample, decode_rgba, encode_rgba)
}

/// [`run_transfer_streamed`] in `encoding`, for a source sampled and a
/// result imported in that encoding: a wgpu cache's own bytes
/// (`LinearPremultipliedEncodedSrgbRgba8`) go through the working space in
/// `f32` (`cache_to_working`/`working_to_cache`, what the wgpu shader's
/// load and store do), so the streamed result is stored as the whole
/// texture's would be. Converting through 8-bit premultiplied encoded sRGB
/// instead rounds a colour to its alpha's steps: at an alpha of 3/255 that
/// is 3 levels off once stored (red 28 where the whole run stores 25).
///
/// When `alpha_mask` is supplied, the mask is multiplied into the
/// premultiplied working texels before encoding.
pub(crate) fn run_transfer_streamed_in_masked(
    source: TexelRect,
    job: &FilterJob,
    encoding: crate::TransferEncoding,
    alpha_mask: Option<AlphaMaskSlice<'_>>,
    sample: impl Fn(i64, i64) -> [u8; 4],
) -> Vec<u8> {
    match encoding {
        crate::TransferEncoding::EncodedSrgbPremultipliedRgba8 => {
            run_streamed_bytes_masked(source, job, alpha_mask, sample, decode_rgba, encode_rgba)
        }
        crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8 => run_streamed_bytes_masked(
            source,
            job,
            alpha_mask,
            sample,
            cache_to_working,
            working_to_cache,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The streamed executor (what the multipart and oversized paths run)
    /// gives every bit the whole-image executor gives, across reduced blur
    /// levels.
    #[test]
    fn streamed_filter_executor_matches_the_whole_image() {
        use crate::effect::Image;
        use iced_animate::filter::{Filter, FilterList};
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
        let plan = Plan::new(&FilterList::new([Filter::Blur(Length::px(30.0))]), 1.0);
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
        use crate::effect::Image;
        use iced_animate::filter::{Filter, FilterList};
        use iced_animate::values::Length;

        let source = TexelRect::new(0, 0, 40, 1);
        let mut bytes = [0_u8; 40 * 4];
        for (index, texel) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let alpha = u8::try_from(80 + index * 4).unwrap_or(255);
            texel.copy_from_slice(&[alpha, alpha / 3, alpha / 5, alpha]);
        }
        let plan = Arc::new(Plan::new(
            &FilterList::new([Filter::Blur(Length::px(20.0))]),
            1.0,
        ));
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
        let plan = Arc::new(Plan::new(
            &FilterList::new([Filter::Blur(Length::px(20.0))]),
            1.0,
        ));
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

    /// A pane of glass's chain resolved: a positive reach and block for a
    /// few radii, and nothing to draw without blur or filter.
    #[test]
    fn frost_plans_resolve() {
        let frost = |radius: f32| crate::Frost {
            radius,
            corners: iced_animate::Corners::ZERO,
            filter: iced_animate::filter::FilterList::none(),
        };
        for radius in [1.0, 3.0, 6.0, 12.0, 40.0] {
            let plan = FrostPlan::resolve(&frost(radius), 1.0).expect("a blur");
            assert!(plan.reach() > 0 && plan.block() >= 1);
        }
        assert!(FrostPlan::resolve(&frost(0.0), 1.0).is_none());
        assert!(FrostPlan::resolve(&frost(-1.0), 1.0).is_none());
        assert!(FrostPlan::resolve(&frost(f32::NAN), 1.0).is_none());
    }

    /// A retained derivative's key is the exact filter program: different
    /// arguments differ (even `0.0` against `-0.0`), equal ones agree.
    #[test]
    fn frost_keys_compare_the_exact_filter_program() {
        use iced_animate::filter::{Filter, FilterList};

        let frost = |filter| crate::Frost {
            radius: 0.0,
            corners: iced_animate::Corners::ZERO,
            filter: FilterList::new([filter]),
        };
        let key = |filter| {
            FrostPlan::resolve(&frost(filter), 1.25)
                .expect("a filter")
                .key(crate::TextureCache::new().id())
        };
        let source = crate::TextureCache::new().id();
        let resolve = |filter| FrostPlan::resolve(&frost(filter), 1.25).expect("a filter");
        assert_ne!(
            resolve(Filter::Brightness(0.25)).key(source),
            resolve(Filter::Brightness(0.75)).key(source)
        );
        assert_eq!(
            resolve(Filter::Brightness(0.25)).key(source),
            resolve(Filter::Brightness(0.25)).key(source)
        );
        assert_ne!(
            resolve(Filter::HueRotate(iced_core::Degrees(0.0))).key(source),
            resolve(Filter::HueRotate(iced_core::Degrees(-0.0))).key(source)
        );
        // Another source is another derivative.
        assert_ne!(key(Filter::Sepia(0.5)), key(Filter::Sepia(0.5)));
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

    /// An elliptical corner keeps the quarter ellipse's area, `π·rx·ry/4`,
    /// over its texels, and the texels outside its `rx × ry` box are whole.
    /// Tolerance: the summed `f32` coverages, 1e-5 as above.
    #[test]
    fn an_elliptical_corner_keeps_the_quarter_ellipse() {
        let (rx, ry) = (7.5_f32, 3.25_f32);
        let mask = CornerMask::elliptical(
            [0.0, 0.0, 20.0, 20.0],
            [[rx, ry], [0.0; 2], [0.0; 2], [0.0; 2]],
        );
        let mut sum = 0.0_f64;
        for y in 0..4 {
            for x in 0..8 {
                sum += f64::from(mask.coverage(x, y));
            }
        }
        let box_area = 8.0 * 4.0 - f64::from(rx * ry);
        let want = box_area + f64::from(rx * ry) * std::f64::consts::FRAC_PI_4;
        assert!((sum - want).abs() < 1e-5, "{sum} vs {want}");
        assert_eq!(mask.coverage(8, 0), 1.0);
        assert_eq!(mask.coverage(0, 4), 1.0);
    }

    /// A translated mask cuts each texel bit for bit as the original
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
            let (moved_rect, moved_radii, moved_offset) = moved.relative_to((-2 - dx, -2 - dy));
            let (orig_rect, orig_radii, orig_offset) = mask.relative_to((-2, -2));
            assert_eq!(moved_rect.map(f32::to_bits), orig_rect.map(f32::to_bits));
            assert_eq!(moved_radii.map(f32::to_bits), orig_radii.map(f32::to_bits));
            assert_eq!(moved_offset, orig_offset);
        }
    }

    /// A tile of a picture and the whole picture give the shader the same
    /// rectangle and, for the same lattice texel, the same position: the
    /// texture's origin only moves the whole-texel offset. Far from the
    /// origin, a rectangle measured from the texture's own origin rounds
    /// differently in `f32` per tile (a filtered tile differed from one
    /// texture by a level on its corner arcs).
    #[test]
    fn a_tile_and_the_whole_picture_give_the_shader_the_same_mask() {
        let mask = CornerMask::new([28.3, 30.0, 2431.7, 2457.15], [24.0, 24.0, 24.0, 24.0]);
        let (whole_rect, whole_radii, whole_offset) = mask.relative_to((-2, -2));
        for origin in [(2074, 30), (2048, 2048), (-6, 1000), (17, -3)] {
            let (rect, radii, offset) = mask.relative_to(origin);
            assert_eq!(rect.map(f32::to_bits), whole_rect.map(f32::to_bits));
            assert_eq!(radii.map(f32::to_bits), whole_radii.map(f32::to_bits));
            // Texel `at` of the tile is texel `at + origin + 2` of the whole.
            assert_eq!(
                [
                    i64::from(offset[0]) - origin.0,
                    i64::from(offset[1]) - origin.1
                ],
                [
                    i64::from(whole_offset[0]) + 2,
                    i64::from(whole_offset[1]) + 2
                ]
            );
        }
        // The rectangle starts within a texel of the shader's origin.
        assert!((0.0..1.0).contains(&whole_rect[0]) && (0.0..1.0).contains(&whole_rect[1]));
    }

    /// `run_streamed_bytes_masked` with a `mirror` box partially overlapping or
    /// disjoint from `job.target_rect()` must always return `w * h * 4` bytes,
    /// index `alpha_mask` by the full un-shrunk target stride, keep pixels
    /// outside `mirror` transparent, and match `Plan::run_mirrored_over`.
    #[test]
    fn run_streamed_bytes_masked_preserves_size_and_mask_alignment_with_mirror() {
        use iced_animate::filter::Filter;
        use iced_animate::values::Length;

        let source = TexelRect::new(0, 0, 20, 12);
        let mirror = TexelRect::new(0, 0, 12, 10);
        let plan = Arc::new(Plan::new(
            &FilterList::new([Filter::Blur(Length::px(2.5))]),
            1.0,
        ));
        let source_px = |x: i64, y: i64| -> [u8; 4] {
            if x < source.x0 || x >= source.x1 || y < source.y0 || y >= source.y1 {
                return [0; 4];
            }
            let r = ((x * 19 + 40).rem_euclid(200) + 40) as u8;
            let g = ((y * 23 + 30).rem_euclid(200) + 30) as u8;
            [r, g, 180, 255]
        };

        let mut source_image = Image::new(TexelRect::new(3, -2, 23, 10));
        for y in source.y0..source.y1 {
            for x in source.x0..source.x1 {
                source_image.set(x + 3, y - 2, decode_rgba(source_px(x, y)));
            }
        }

        let cases = [
            // Partially overlapping mirror on both axes.
            ("partial", (-4_i64, -2_i64), Size::new(24, 16)),
            // Disjoint mirror on the right.
            ("disjoint_right", (20_i64, 0_i64), Size::new(16, 10)),
            // Disjoint mirror below.
            ("disjoint_below", (0_i64, 15_i64), Size::new(12, 8)),
        ];

        for (label, offset, size) in cases {
            let job = FilterJob::new(Arc::clone(&plan), offset, size, 1.0, None)
                .with_anchor((3, -2))
                .with_mirror(mirror);
            let out_w = size.width as usize;
            let out_h = size.height as usize;
            let expected_len = out_w * out_h * 4;

            let expected_img = job.plan.run_mirrored_over(
                &source_image,
                job.in_lattice(mirror),
                job.in_lattice(job.target_rect()),
            );

            // Unmasked.
            let unmasked =
                run_streamed_bytes_masked(source, &job, None, source_px, decode_rgba, encode_rgba);
            assert_eq!(unmasked.len(), expected_len, "{label} unmasked byte length");
            let expected_unmasked: Vec<u8> = expected_img
                .texels()
                .iter()
                .flat_map(|&t| encode_rgba(t))
                .collect();
            assert_eq!(unmasked, expected_unmasked, "{label} unmasked pixels");

            // Spatially varying mask whose non-uniform stride immediately
            // exposes any target-width truncation.
            let mask_bytes: Vec<u8> = (0..out_w * out_h)
                .map(|i| {
                    let tx = i % out_w;
                    let ty = i / out_w;
                    ((tx * 17 + ty * 31 + 11) % 256) as u8
                })
                .collect();
            let mask = AlphaMaskSlice {
                bytes: &mask_bytes,
                size,
                origin: [0, 0],
            };
            let masked = run_streamed_bytes_masked(
                source,
                &job,
                Some(mask),
                source_px,
                decode_rgba,
                encode_rgba,
            );
            assert_eq!(masked.len(), expected_len, "{label} masked byte length");
            let expected_masked: Vec<u8> = expected_img
                .texels()
                .iter()
                .enumerate()
                .flat_map(|(idx, &t)| {
                    let m = f32::from(mask.at(idx % out_w, idx / out_w)) / 255.0;
                    encode_rgba(t.map(|c| c * m))
                })
                .collect();
            assert_eq!(masked, expected_masked, "{label} masked pixels");
        }
    }
}
