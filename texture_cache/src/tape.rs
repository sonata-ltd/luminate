//! The software backend's frame, held until it ends and handed to
//! `iced_tiny_skia` in iced's own order with every quad shadow drawn apart.
//!
//! `iced_tiny_skia` 0.14.1 paints a quad's shadow inside the quad's draw
//! (`Engine::draw_quad`): through no clip mask, culled by the quad's bounds
//! alone, and outside the quad's damage (`Layer::damage` grows the quad's
//! bounds by one pixel, not by its shadow). A frame redrawn from its damage
//! then keeps a moved shadow behind, paints a shadow twice where a damage
//! rectangle meets its quad, erases it where one meets only the shadow, and
//! a whole frame draws a shadow past its layer's clip. Stock iced is binding,
//! so the shadow is taken out of the quad here and drawn as what iced's
//! raster path draws exactly and correctly: an image of the very pixels
//! `draw_quad` would have painted, placed one texel per device pixel with an
//! identity transform, clipped by its layer and damaged by its bounds.
//!
//! A shadow must keep its place in iced's order: within a layer iced draws
//! every quad (each shadow just before its quad), then primitives, then
//! images, then text, and layers in the order they were opened, a nested
//! layer after the whole of the layer it was opened in. An image of a shadow
//! can only keep that place in a layer of its own between the quads before
//! and after it, and `iced_graphics`' layer stack only appends: so the
//! frame's drawing is held here until the frame ends (`FrameEnd`: a present, a
//! capture, a recording's end) and then handed to `iced_tiny_skia` layer by
//! layer in the order they were opened, each layer cut at its shadowed quads
//! into runs of quads, every cut holding the shadow in a layer with the
//! layer's clip, the last run holding the layer's other drawing. Every call
//! is handed over with the transformations it was made under, pushed in the
//! same order from the identity, and every layer's clip as iced computed it
//! (its bounds times the transformation it was opened under), opened under
//! the identity: `iced_tiny_skia` stores exactly what it would have stored.
//!
//! The pixels of a shadow follow `iced_tiny_skia` 0.14.1
//! (`src/engine.rs`, `Engine::draw_quad`, `rounded_box_sdf`, `smoothstep`,
//! `into_color`; MIT licence, (c) 2019 Héctor Ramón, iced contributors),
//! copied operation for operation.

use std::collections::HashMap;

use iced_core::renderer::{self, Headless, Quad};
use iced_core::{
    Background, Color, Font, Pixels, Point, Rectangle, Shadow, Size, Transformation, Vector, image,
    text,
};
use iced_graphics::mesh;

use crate::glass_graph::{AuthoredRunScope, ScopeOccurrence, StockScope};
use crate::renderer::FrameEnd;

thread_local! {
    /// `testing::stock_software_frames`; on by default when the
    /// `LUMINATE_STOCK_SOFTWARE` environment variable is set.
    static STOCK: std::cell::Cell<bool> =
        std::cell::Cell::new(std::env::var_os("LUMINATE_STOCK_SOFTWARE").is_some());
}

/// Whether frames drawn on this thread reach `iced_tiny_skia` as stock iced
/// draws them: shadows inside their quads, iced's own damage. Diagnostics
/// only (`testing::stock_software_frames`).
pub(crate) fn stock() -> bool {
    STOCK.with(std::cell::Cell::get)
}

/// See [`stock`].
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn set_stock(on: bool) {
    STOCK.with(|stock| stock.set(on));
}

/// Clamps `bounds` into finite `[-max_coord, max_coord]` coordinates, returning
/// `None` for empty or NaN rectangles so `raster_damage` never panics on
/// `Rectangle::INFINITE` or extreme coordinates.
fn clamp_finite_bounds(bounds: Rectangle, max_coord: f32) -> Option<Rectangle> {
    if bounds.x.is_nan()
        || bounds.y.is_nan()
        || bounds.width.is_nan()
        || bounds.height.is_nan()
        || bounds.width <= 0.0
        || bounds.height <= 0.0
    {
        return None;
    }
    let clamp_axis = |origin: f32, extent: f32| -> (f32, f32) {
        let start = origin.clamp(-max_coord, max_coord);
        let end = if extent.is_infinite() && extent.is_sign_positive() {
            max_coord
        } else {
            #[allow(clippy::cast_possible_truncation)] // clamped inside f32 range
            {
                (f64::from(origin) + f64::from(extent))
                    .clamp(f64::from(-max_coord), f64::from(max_coord)) as f32
            }
        };
        (start, (end - start).max(0.0))
    };
    let (x, width) = clamp_axis(bounds.x, bounds.width);
    let (y, height) = clamp_axis(bounds.y, bounds.height);
    (width > 0.0 && height > 0.0).then_some(Rectangle {
        x,
        y,
        width,
        height,
    })
}

/// Outward-rounds `damage` and falls back to `base` if multiplying by
/// `safe_scale` would leave finite device coordinates.
fn round_damage_outward(damage: Rectangle, base: Rectangle, safe_scale: f32) -> Rectangle {
    let left = damage.x.next_down();
    let top = damage.y.next_down();
    let right = (damage.x + damage.width).next_up();
    let bottom = (damage.y + damage.height).next_up();
    let rounded = Rectangle {
        x: left,
        y: top,
        width: (right - left).next_up(),
        height: (bottom - top).next_up(),
    };
    let physical = rounded * safe_scale;
    if [
        physical.x,
        physical.y,
        physical.width,
        physical.height,
        physical.x + physical.width,
        physical.y + physical.height,
    ]
    .into_iter()
    .all(f32::is_finite)
    {
        rounded
    } else {
        base
    }
}

/// The physical destination clips writes; it is not an authored clip. Stock
/// iced chooses different (and differently rounded) mask pipelines when a
/// primitive crosses its damage rectangle. Include every recorded primitive
/// in that rectangle so storage partitioning cannot choose that pipeline.
/// Genuine layer and item clips remain in the stock display list.
pub(crate) fn raster_damage(
    renderer: &mut iced_tiny_skia::Renderer,
    viewport: &iced_graphics::Viewport,
) -> Rectangle {
    let scale = viewport.scale_factor();
    let safe_scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    // Keep logical coordinates safely within `i32` device coordinates even
    // after multiplying by `scale_factor` and outward rounding, while still
    // covering coarse tiles (`safe_scale < 1`) whose logical extent is large.
    #[allow(clippy::cast_possible_truncation)] // clamped inside f32::MAX / 8.0
    let max_coord =
        (f64::from(i32::MAX / 4) / f64::from(safe_scale)).min(f64::from(f32::MAX / 8.0)) as f32;

    let logical = viewport.logical_size();
    let base = clamp_finite_bounds(Rectangle::with_size(logical), max_coord).unwrap_or_else(|| {
        Rectangle::with_size(Size::new(
            if logical.width.is_finite() && logical.width > 0.0 {
                logical.width.min(max_coord)
            } else {
                1.0
            },
            if logical.height.is_finite() && logical.height > 0.0 {
                logical.height.min(max_coord)
            } else {
                1.0
            },
        ))
    });
    let mut damage = base;
    let mut include = |bounds: Rectangle| {
        if let Some(finite) = clamp_finite_bounds(bounds, max_coord) {
            damage = damage.union(&finite);
        }
    };
    for layer in renderer.layers() {
        for (quad, _) in &layer.quads {
            include(quad.bounds);
            if quad.shadow.color.a > 0.0 {
                include(Rectangle {
                    x: quad.bounds.x + quad.shadow.offset.x - quad.shadow.blur_radius,
                    y: quad.bounds.y + quad.shadow.offset.y - quad.shadow.blur_radius,
                    width: quad.bounds.width + 2.0 * quad.shadow.blur_radius,
                    height: quad.bounds.height + 2.0 * quad.shadow.blur_radius,
                });
            }
        }
        for group in &layer.primitives {
            for primitive in group.as_slice() {
                let bounds = primitive.visible_bounds();
                // visible_bounds is the path's bounds in stock iced. Include
                // stroke caps and miter reach too, not just its centre line.
                let bounds = match primitive {
                    iced_tiny_skia::Primitive::Stroke { stroke, .. } => {
                        bounds.expand(stroke.width * 0.5 * stroke.miter_limit.max(1.0))
                    }
                    iced_tiny_skia::Primitive::Fill { .. } => bounds,
                };
                include(bounds * group.transformation());
            }
        }
        for image in &layer.images {
            include(image.bounds());
        }
        for group in &layer.text {
            for text in group.as_slice() {
                if let iced_graphics::text::Text::Raw {
                    raw,
                    transformation,
                } = text
                {
                    if let Some(buffer) = raw.buffer.upgrade() {
                        let (measured, _) = iced_graphics::text::measure(&buffer);
                        let (width, height) = buffer.size();
                        include(
                            Rectangle::new(
                                raw.position,
                                Size::new(
                                    width.unwrap_or(measured.width),
                                    height.unwrap_or(measured.height),
                                ),
                            ) * *transformation
                                * group.transformation(),
                        );
                    }
                } else if let Some(bounds) = text.visible_bounds() {
                    include(bounds * group.transformation());
                }
            }
        }
    }
    // Outward rounding also covers division/multiplication by the viewport
    // scale in stock draw. This is a containing damage bound, not geometry.
    round_damage_outward(damage, base, safe_scale)
}

/// Stock iced's premultiplied BGRA raster and RGBA readback, with the same
/// allocation-independent damage selection as cache recording. There is one
/// destination and one draw; no intermediate colour store or replay.
fn screenshot_canonical(
    renderer: &mut iced_tiny_skia::Renderer,
    size: Size<u32>,
    scale_factor: f32,
    background: Color,
) -> Vec<u8> {
    let viewport = iced_graphics::Viewport::with_physical_size(size, scale_factor);
    let damage = raster_damage(renderer, &viewport);
    let mut pixels = tiny_skia::Pixmap::new(size.width, size.height)
        .expect("software screenshot destination fits");
    let mut mask =
        tiny_skia::Mask::new(size.width, size.height).expect("software screenshot clip mask fits");
    renderer.draw(
        &mut pixels.as_mut(),
        &mut mask,
        &viewport,
        &[damage],
        background,
    );
    let mut rgba = pixels.take();
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
    rgba
}

type Paragraph = <iced_tiny_skia::Renderer as text::Renderer>::Paragraph;
type Editor = <iced_tiny_skia::Renderer as text::Renderer>::Editor;

/// A drawing call other than a quad, as handed to `iced_tiny_skia`.
enum Op {
    Paragraph(Paragraph, Point, Color, Rectangle),
    /// An editor's text item, built as `iced_tiny_skia` builds it (an editor
    /// cannot be held, only its weak handle): handed over as a one-item text
    /// group under the identity, which draws as the item does.
    Editor(iced_graphics::text::Text),
    Text(text::Text<String, Font>, Point, Color, Rectangle),
    Raw(iced_graphics::text::Raw),
    Mesh(mesh::Mesh),
    MeshCache(mesh::Cache),
    #[cfg(feature = "svg")]
    Svg(iced_core::Svg, Rectangle, Rectangle),
    Image(image::Image<image::Handle>, Rectangle, Rectangle),
    Geometry(iced_tiny_skia::Geometry),
    /// A deferred luminate composition run. It is resolved only once the
    /// target's initial background is known, at this exact ordering point.
    DeferredSegment(u64),
}

fn clone_stock(op: &Op) -> Option<Op> {
    let replay = match op {
        Op::Paragraph(paragraph, position, color, clip) => {
            Op::Paragraph(paragraph.clone(), *position, *color, *clip)
        }
        Op::Editor(editor) => Op::Editor(editor.clone()),
        Op::Text(text, position, color, clip) => Op::Text(text.clone(), *position, *color, *clip),
        Op::Raw(raw) => Op::Raw(raw.clone()),
        Op::Mesh(mesh) => Op::Mesh(mesh.clone()),
        Op::MeshCache(cache) => Op::MeshCache(cache.clone()),
        #[cfg(feature = "svg")]
        Op::Svg(svg, bounds, clip) => Op::Svg(svg.clone(), *bounds, *clip),
        Op::Image(image, bounds, clip) => Op::Image(image.clone(), *bounds, *clip),
        Op::Geometry(iced_tiny_skia::Geometry::Live {
            text,
            images,
            primitives,
            clip_bounds,
        }) => Op::Geometry(iced_tiny_skia::Geometry::Live {
            text: text.clone(),
            images: images.clone(),
            primitives: primitives.clone(),
            clip_bounds: *clip_bounds,
        }),
        Op::Geometry(iced_tiny_skia::Geometry::Cache(cache)) => {
            Op::Geometry(iced_tiny_skia::Geometry::Cache(cache.clone()))
        }
        // Exact semantic barriers stay in the frame tape. They are never a
        // copyable ordinary command or an opportunity to add another store.
        Op::DeferredSegment(_) => return None,
    };
    Some(replay)
}

/// One resolved image inserted at a deferred segment's exact position in
/// iced's layer order.
pub(crate) struct SegmentImage {
    pub(crate) image: image::Image<image::Handle>,
    pub(crate) bounds: Rectangle,
    pub(crate) clip: Rectangle,
}

#[derive(Clone, Copy)]
pub(crate) struct ScopeItinerary {
    first: u64,
    last: u64,
}

pub(crate) enum ResolveHistory {
    Actual,
    Opening,
    Continued {
        scope: std::sync::Arc<[u8]>,
        outside: std::sync::Arc<[u8]>,
    },
}

#[derive(Default)]
pub(crate) struct ResolvedImages {
    pub(crate) actual: Vec<SegmentImage>,
    pub(crate) seed: Option<Vec<SegmentImage>>,
}

type HeldQuad = (Quad, Background, usize, StockScope);

/// One layer as opened: its clip as `iced_graphics` computes it, its quads
/// and its other drawing, in order, each with the transformations it was
/// drawn under (an index into [`Tape::states`]).
struct Held {
    bounds: Rectangle,
    quads: Vec<HeldQuad>,
    rest: Vec<(Op, usize, StockScope)>,
}

/// A frame's drawing, held.
#[derive(Default)]
struct Tape {
    /// The bounds of the last reset, if there was one: the root's clip.
    root: Option<Rectangle>,
    /// Every layer in the order it was opened; the first is the root.
    layers: Vec<Held>,
    /// The layers the open ones were opened in (`iced_graphics`'
    /// `Stack::previous`).
    previous: Vec<usize>,
    current: usize,
    /// The transformations pushed, outermost first, each as pushed.
    pushed: Vec<Transformation>,
    /// Every distinct stack of pushed transformations a call was made
    /// under; the last is the current one once `fresh` is false.
    states: Vec<Vec<Transformation>>,
    fresh: bool,
    /// Whether anything was drawn, opened or reset since the last hand-over.
    dirty: bool,
    stock_scope: StockScope,
}

impl Tape {
    fn new() -> Self {
        Self {
            layers: vec![Held::new(Rectangle::INFINITE)],
            states: vec![Vec::new()],
            ..Self::default()
        }
    }

    fn state(&mut self) -> usize {
        if self.fresh {
            self.states.push(self.pushed.clone());
            self.fresh = false;
        }
        self.states.len() - 1
    }

    /// The transformation `iced_graphics`' stack composes for `pushed`:
    /// the identity times each, in order.
    fn composed(pushed: &[Transformation]) -> Transformation {
        pushed
            .iter()
            .fold(Transformation::IDENTITY, |composed, pushed| {
                composed * *pushed
            })
    }

    fn current(&mut self) -> &mut Held {
        let current = self.current;
        &mut self.layers[current]
    }
}

impl Held {
    fn new(bounds: Rectangle) -> Self {
        Self {
            bounds,
            quads: Vec::new(),
            rest: Vec::new(),
        }
    }
}

/// The exact image of one quad's shadow: its handle and logical bounds.
type Placed = (image::Handle, Rectangle);

/// A shadow (but for a layer's first run) and the quads drawn from it to
/// the next shadow, each with its transformations.
type Run = (Option<Placed>, Vec<HeldQuad>);

/// What a shadow's image is a function of, bit for bit.
type ShadowKey = [u32; 16];

/// How a quad's shadow is handed over.
#[derive(Clone)]
enum Shadowed {
    /// `iced_tiny_skia` paints nothing for it.
    Nothing,
    /// As an exact image, in a layer of its own.
    Image(Placed),
    /// Left in the quad, as stock iced draws it: no `f32` placement draws
    /// the image exactly (logged).
    Iced,
}

/// `iced_tiny_skia::Renderer` behind a frame held until it ends: see the
/// module documentation. Public only as the software half's backend (in
/// its associated types); not nameable outside the crate.
#[derive(Default)]
pub struct TapeRenderer {
    real: Option<iced_tiny_skia::Renderer>,
    tape: Tape,
    /// Shadow images by what they depend on: the ones handed over in the
    /// last frame and in this one, so a shadow that did not change keeps its
    /// handle (and causes no damage).
    shadows: HashMap<ShadowKey, Shadowed>,
    shadows_now: HashMap<ShadowKey, Shadowed>,
}

impl std::fmt::Debug for TapeRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TapeRenderer").finish_non_exhaustive()
    }
}

impl TapeRenderer {
    pub(crate) fn new(real: iced_tiny_skia::Renderer) -> Self {
        Self {
            real: Some(real),
            tape: Tape::new(),
            shadows: HashMap::new(),
            shadows_now: HashMap::new(),
        }
    }

    fn real_ref(&self) -> &iced_tiny_skia::Renderer {
        self.real
            .as_ref()
            .expect("TapeRenderer has an active software backend")
    }
}

impl From<iced_tiny_skia::Renderer> for TapeRenderer {
    fn from(real: iced_tiny_skia::Renderer) -> Self {
        Self::new(real)
    }
}

impl TapeRenderer {
    /// The renderer the frame was handed to: what a present or a screenshot
    /// draws. Holds the last frame handed over.
    pub(crate) fn real(&mut self) -> &mut iced_tiny_skia::Renderer {
        self.real
            .as_mut()
            .expect("TapeRenderer has an active software backend")
    }

    fn rest(&mut self, op: Op) {
        let state = self.tape.state();
        self.tape.dirty = true;
        let owner = self.tape.stock_scope;
        self.tape.current().rest.push((op, state, owner));
    }

    pub(crate) fn note_stock_scope(&mut self, owner: Option<ScopeOccurrence>, replayable: bool) {
        self.tape.stock_scope = StockScope::default();
        self.tape.stock_scope.note(owner, replayable);
    }

    /// Inserts a run marker into the held frame. The owner retains the run
    /// payload under `token`; this tape owns only its exact ordering point.
    pub(crate) fn defer_segment(&mut self, token: u64) {
        self.rest(Op::DeferredSegment(token));
    }

    /// Each candidate records only the existing order from its first run through each
    /// intervening native paint. The eligible pair must own every one of those paints.
    pub(crate) fn history_itinerary(
        &self,
        scope: impl Fn(u64) -> Option<(AuthoredRunScope, (i32, i32))>,
    ) -> Vec<ScopeItinerary> {
        type Opening = (u64, AuthoredRunScope, (i32, i32), bool);
        let mut candidates = Vec::new();
        if self.tape.root.is_none() {
            return candidates;
        }
        let mut opening = None::<Opening>;
        let note = |opening: &mut Option<Opening>, owner| {
            if let Some((_, scope, _, seen)) = opening {
                if owner == StockScope::Scope(scope.owner) {
                    *seen = true;
                } else {
                    *opening = None;
                }
            }
        };
        for layer in &self.tape.layers {
            for (_, _, _, owner) in &layer.quads {
                note(&mut opening, *owner);
            }
            for (op, _, owner) in &layer.rest {
                if let Op::DeferredSegment(token) = op {
                    let next = scope(*token);
                    if let Some((first, begin, grid, true)) = opening.take()
                        && next
                            .is_some_and(|(end, end_grid)| end_grid == grid && end.continues(begin))
                    {
                        candidates.push(ScopeItinerary {
                            first,
                            last: *token,
                        });
                    }
                    opening = next.map(|(scope, grid)| (*token, scope, grid, false));
                } else {
                    note(&mut opening, *owner);
                }
            }
        }
        candidates
    }

    /// Hands every held layer over, in order: see the module documentation.
    #[allow(clippy::too_many_lines)] // one pass, read top to bottom
    fn hand_over(
        &mut self,
        scale_factor: f32,
        physical: Option<Size<u32>>,
        background: Color,
        replay: Option<NativeReplay<'_>>,
        resolve: &mut impl FnMut(u64, &[u8], ResolveHistory) -> ResolvedImages,
    ) {
        let start = std::time::Instant::now();
        let trace_root_history = {
            static TRACE_AUTHORED_HISTORY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *TRACE_AUTHORED_HISTORY
                .get_or_init(|| std::env::var_os("LUMINATE_TRACE_AUTHORED_STOCK_HISTORY").is_some())
        };
        let held = self.tape.layers.len();
        if trace_root_history {
            eprintln!("authored-root tape target={physical:?} scale={scale_factor} layers={held}");
        }
        let tape = std::mem::replace(&mut self.tape, Tape::new());
        std::mem::swap(&mut self.shadows, &mut self.shadows_now);
        self.shadows_now.clear();

        let root = tape.root;
        if let Some(root) = root {
            renderer::Renderer::reset(self.real(), root);
        }
        let mut handed = Handed {
            pushed: Vec::new(),
            states: &tape.states,
        };
        let mut replay = replay.map(|replay| ActiveReplay {
            itinerary: replay.itinerary.iter(),
            current: None,
            renderer: replay.renderer,
            handed: Handed {
                pushed: Vec::new(),
                states: &tape.states,
            },
        });
        let stock = stock();
        for (index, layer) in tape.layers.into_iter().enumerate() {
            let Held {
                bounds,
                quads,
                rest,
            } = layer;
            // The runs of quads between shadows, each shadow before its
            // quad: (shadow, quads).
            let mut runs: Vec<Run> = vec![(None, Vec::new())];
            for (quad, background, state, owner) in quads {
                let shadowed = quad.shadow.color.a > 0.0;
                if !shadowed || stock {
                    runs.last_mut()
                        .expect("a run")
                        .1
                        .push((quad, background, state, owner));
                    continue;
                }
                let logical = quad.bounds * Tape::composed(&tape.states[state]);
                let bare = Quad {
                    shadow: Shadow::default(),
                    ..quad
                };
                match self.shadow(&quad, logical, scale_factor) {
                    Shadowed::Image(placed) => {
                        runs.push((Some(placed), vec![(bare, background, state, owner)]));
                    }
                    Shadowed::Nothing => {
                        runs.last_mut()
                            .expect("a run")
                            .1
                            .push((bare, background, state, owner));
                    }
                    Shadowed::Iced => {
                        runs.last_mut()
                            .expect("a run")
                            .1
                            .push((quad, background, state, owner));
                    }
                }
            }
            let last = runs.len() - 1;
            let mut rest = Some(rest);
            for (run, (shadow, quads)) in runs.into_iter().enumerate() {
                if let Some((handle, image_bounds)) = shadow {
                    let image = image::Image {
                        handle,
                        filter_method: image::FilterMethod::Nearest,
                        rotation: iced_core::Radians(0.0),
                        border_radius: iced_core::border::Radius::default(),
                        opacity: 1.0,
                        snap: false,
                    };
                    if let Some(replay) = replay.as_mut().filter(|track| track.current.is_some()) {
                        replay.handed.open(replay.renderer, bounds);
                        image::Renderer::draw_image(
                            replay.renderer,
                            image.clone(),
                            image_bounds,
                            image_bounds,
                        );
                        replay.handed.close(replay.renderer);
                    }
                    handed.open(self.real(), bounds);
                    image::Renderer::draw_image(self.real(), image, image_bounds, image_bounds);
                    handed.close(self.real());
                }
                let ops = if run == last { rest.take() } else { None };
                if quads.is_empty() && ops.as_ref().is_none_or(Vec::is_empty) {
                    continue;
                }
                // The root's first run is drawn into the root itself.
                let own = index != 0 || run != 0;
                if own {
                    handed.open(self.real(), bounds);
                }
                let mut replay_layer =
                    own && replay.as_ref().is_some_and(|track| track.current.is_some());
                if replay_layer && let Some(replay) = &mut replay {
                    replay.handed.open(replay.renderer, bounds);
                }
                for (quad, background, state, _) in quads {
                    if let Some(replay) = replay.as_mut().filter(|track| track.current.is_some()) {
                        replay.handed.under(replay.renderer, state);
                        renderer::Renderer::fill_quad(replay.renderer, quad, background);
                    }
                    handed.under(self.real(), state);
                    if trace_root_history {
                        eprintln!(
                            "authored-root tape native layer={index} quad={:?} background={background:?} transform={:?}",
                            quad.bounds,
                            Tape::composed(&tape.states[state]),
                        );
                    }
                    renderer::Renderer::fill_quad(self.real(), quad, background);
                }
                for (op, state, _) in ops.into_iter().flatten() {
                    if let Op::DeferredSegment(token) = op {
                        let Some(physical) = physical else {
                            log::error!(
                                "deferred software composition segment {token} reached a frame \
                                 boundary without its target size; it is not drawn"
                            );
                            continue;
                        };
                        let prefix =
                            screenshot_canonical(self.real(), physical, scale_factor, background);
                        if trace_root_history && physical.width >= 88 && physical.height > 30 {
                            let at = |x: usize| {
                                let start = (30 * physical.width as usize + x) * 4;
                                &prefix[start..start + 4]
                            };
                            eprintln!(
                                "authored-root tape run={token} prefix pixels x52={:?} x67={:?} x87={:?}",
                                at(52),
                                at(67),
                                at(87),
                            );
                        }
                        let history = replay.as_mut().map_or(ResolveHistory::Actual, |replay| {
                            replay.at_token(token, &prefix, physical, scale_factor)
                        });
                        let at_opening = matches!(history, ResolveHistory::Opening);
                        if trace_root_history && !matches!(history, ResolveHistory::Actual) {
                            eprintln!(
                                "authored-root tape history boundary run={token} opening={at_opening}"
                            );
                        }
                        let resolved = resolve(token, &prefix, history);
                        if at_opening && let (Some(replay), Some(root)) = (&mut replay, root) {
                            if let Some(images) = resolved.seed {
                                seed(replay.renderer, &mut replay.handed, root, images);
                                if own {
                                    replay.handed.open(replay.renderer, bounds);
                                    replay_layer = true;
                                }
                            } else {
                                replay.current = None;
                            }
                        }
                        // No emitted replacement means this segment did not
                        // draw. Keep the actual target prefix: resetting here
                        // would erase earlier segments and unrelated content.
                        if resolved.actual.is_empty() {
                            continue;
                        }
                        let Some(root) = root else {
                            log::error!("deferred software segment has no root viewport");
                            continue;
                        };
                        // The resolver returns the complete target prefix
                        // after the exact run. Reseed it as the first root
                        // image over transparent, then restore the current
                        // layer before later iced operations. The handle's
                        // straight bytes are chosen to premultiply back to
                        // the exact target bytes.
                        seed(self.real(), &mut handed, root, resolved.actual);
                        if own {
                            handed.open(self.real(), bounds);
                        }
                        continue;
                    }
                    if let Some(replay) = replay.as_mut().filter(|track| track.current.is_some()) {
                        let copy =
                            clone_stock(&op).expect("an admitted native operation is replayable");
                        replay.handed.draw(replay.renderer, state, copy);
                    }
                    handed.draw(self.real(), state, op);
                }
                if own {
                    handed.close(self.real());
                }
                if replay_layer && let Some(replay) = &mut replay {
                    replay.handed.close(replay.renderer);
                }
            }
        }
        handed.under_identity(self.real());
        log::trace!(
            "software frame handed over: layers={held} handed={} shadows={} us={}",
            self.real().layers().len(),
            self.shadows_now
                .values()
                .filter(|shadowed| matches!(shadowed, Shadowed::Image(_)))
                .count(),
            start.elapsed().as_micros()
        );
    }

    /// How `quad`'s shadow is handed over at `scale_factor`, `logical`
    /// being the quad's bounds as `iced_tiny_skia` stores them.
    fn shadow(&mut self, quad: &Quad, logical: Rectangle, scale_factor: f32) -> Shadowed {
        let shadow = quad.shadow;
        let radius = <[f32; 4]>::from(quad.border.radius);
        let key: ShadowKey = [
            logical.x.to_bits(),
            logical.y.to_bits(),
            logical.width.to_bits(),
            logical.height.to_bits(),
            radius[0].to_bits(),
            radius[1].to_bits(),
            radius[2].to_bits(),
            radius[3].to_bits(),
            shadow.color.r.to_bits(),
            shadow.color.g.to_bits(),
            shadow.color.b.to_bits(),
            shadow.color.a.to_bits(),
            shadow.offset.x.to_bits(),
            shadow.offset.y.to_bits(),
            shadow.blur_radius.to_bits(),
            scale_factor.to_bits(),
        ];
        let found = self
            .shadows_now
            .get(&key)
            .or_else(|| self.shadows.get(&key))
            .cloned();
        let shadowed = found.unwrap_or_else(|| {
            let quad = Quad {
                bounds: logical,
                ..*quad
            };
            let Some(raster) = shadow_raster(quad, scale_factor) else {
                return Shadowed::Nothing;
            };
            let Some((bounds, padded)) = exact_placement(raster.origin, raster.size, scale_factor)
            else {
                log::error!(
                    "no f32 placement draws a {}x{} shadow at ({}, {}) one texel per pixel at \
                     scale {scale_factor}: it is left to iced, unclipped",
                    raster.size.0,
                    raster.size.1,
                    raster.origin.0,
                    raster.origin.1
                );
                return Shadowed::Iced;
            };
            Shadowed::Image((
                image::Handle::from_rgba(padded.0, padded.1, raster.padded(padded)),
                bounds,
            ))
        });
        let _ = self.shadows_now.insert(key, shadowed.clone());
        shadowed
    }
}

/// The transformations handed over so far, as pushed.
pub(crate) struct NativeReplay<'a> {
    pub(crate) itinerary: &'a [ScopeItinerary],
    pub(crate) renderer: &'a mut iced_tiny_skia::Renderer,
}

struct ActiveReplay<'a, 'states> {
    itinerary: std::slice::Iter<'a, ScopeItinerary>,
    current: Option<(u64, std::sync::Arc<[u8]>)>,
    renderer: &'a mut iced_tiny_skia::Renderer,
    handed: Handed<'states>,
}

impl ActiveReplay<'_, '_> {
    fn at_token(
        &mut self,
        token: u64,
        prefix: &[u8],
        physical: Size<u32>,
        scale: f32,
    ) -> ResolveHistory {
        if let Some((expected, outside)) = self.current.take() {
            assert_eq!(
                expected, token,
                "the checked native tape has exactly two barriers"
            );
            return ResolveHistory::Continued {
                scope: screenshot_canonical(self.renderer, physical, scale, Color::TRANSPARENT)
                    .into(),
                outside,
            };
        }
        if self
            .itinerary
            .as_slice()
            .first()
            .is_some_and(|next| next.first == token)
        {
            let next = self.itinerary.next().expect("checked itinerary item");
            self.current = Some((next.last, prefix.into()));
            return ResolveHistory::Opening;
        }
        ResolveHistory::Actual
    }
}

fn seed(
    real: &mut iced_tiny_skia::Renderer,
    handed: &mut Handed<'_>,
    root: Rectangle,
    images: Vec<SegmentImage>,
) {
    renderer::Renderer::reset(real, root);
    handed.pushed.clear();
    for image in images {
        image::Renderer::draw_image(real, image.image, image.bounds, image.clip);
    }
}

struct Handed<'a> {
    pushed: Vec<Transformation>,
    states: &'a [Vec<Transformation>],
}

impl Handed<'_> {
    /// Pushes and pops so that exactly `state`'s transformations are pushed.
    fn under(&mut self, real: &mut iced_tiny_skia::Renderer, state: usize) {
        let target = &self.states[state];
        let common = self
            .pushed
            .iter()
            .zip(target)
            .take_while(|(a, b)| a == b)
            .count();
        while self.pushed.len() > common {
            let _ = self.pushed.pop();
            renderer::Renderer::end_transformation(real);
        }
        for transformation in &target[common..] {
            self.pushed.push(*transformation);
            renderer::Renderer::start_transformation(real, *transformation);
        }
    }

    fn draw(&mut self, real: &mut iced_tiny_skia::Renderer, state: usize, op: Op) {
        if matches!(op, Op::Editor(_)) {
            self.under_identity(real);
        } else {
            self.under(real, state);
        }
        draw(real, op);
    }

    fn under_identity(&mut self, real: &mut iced_tiny_skia::Renderer) {
        while self.pushed.pop().is_some() {
            renderer::Renderer::end_transformation(real);
        }
    }

    /// Opens a layer clipped to `bounds` as `iced_graphics` stored them.
    fn open(&mut self, real: &mut iced_tiny_skia::Renderer, bounds: Rectangle) {
        self.under_identity(real);
        renderer::Renderer::start_layer(real, bounds);
    }

    fn close(&mut self, real: &mut iced_tiny_skia::Renderer) {
        self.under_identity(real);
        renderer::Renderer::end_layer(real);
    }
}

fn draw(real: &mut iced_tiny_skia::Renderer, op: Op) {
    use iced_graphics::geometry::Renderer as _;
    use text::Renderer as _;
    match op {
        Op::Paragraph(paragraph, position, color, clip) => {
            real.fill_paragraph(&paragraph, position, color, clip);
        }
        Op::Editor(text) => real.draw_geometry(iced_tiny_skia::Geometry::Live {
            text: vec![text],
            images: Vec::new(),
            primitives: Vec::new(),
            clip_bounds: Rectangle::INFINITE,
        }),
        Op::Text(text, position, color, clip) => real.fill_text(text, position, color, clip),
        Op::Raw(raw) => iced_graphics::text::Renderer::fill_raw(real, raw),
        Op::Mesh(mesh) => mesh::Renderer::draw_mesh(real, mesh),
        Op::MeshCache(cache) => mesh::Renderer::draw_mesh_cache(real, cache),
        #[cfg(feature = "svg")]
        Op::Svg(svg, bounds, clip) => iced_core::svg::Renderer::draw_svg(real, svg, bounds, clip),
        Op::Image(image, bounds, clip) => image::Renderer::draw_image(real, image, bounds, clip),
        Op::Geometry(geometry) => real.draw_geometry(geometry),
        Op::DeferredSegment(_) => unreachable!("deferred segments are handled before drawing"),
    }
}

impl FrameEnd for TapeRenderer {
    type Ended = iced_tiny_skia::Renderer;

    fn end_frame(&mut self, scale_factor: f32) {
        if std::mem::take(&mut self.tape.dirty) {
            self.hand_over(
                scale_factor,
                None,
                Color::TRANSPARENT,
                None,
                &mut |_, _, _| ResolvedImages::default(),
            );
        }
    }

    fn into_ended(mut self, scale_factor: f32) -> iced_tiny_skia::Renderer {
        self.end_frame(scale_factor);
        self.real
            .expect("TapeRenderer has an active software backend")
    }
}

impl TapeRenderer {
    /// Ends a frame while resolving deferred composition segments against
    /// the actual target prefix. `background` is the destination iced
    /// Source-clears before drawing the first layer.
    #[cfg(test)]
    pub(crate) fn end_frame_resolving(
        &mut self,
        physical: Size<u32>,
        scale_factor: f32,
        background: Color,
        mut resolve: impl FnMut(u64, &[u8]) -> Vec<SegmentImage>,
    ) {
        self.end_frame_resolving_with_history(
            physical,
            scale_factor,
            background,
            None,
            |token, prefix, _| ResolvedImages {
                actual: resolve(token, prefix),
                seed: None,
            },
        );
    }

    pub(crate) fn end_frame_resolving_with_history(
        &mut self,
        physical: Size<u32>,
        scale_factor: f32,
        background: Color,
        replay: Option<NativeReplay<'_>>,
        mut resolve: impl FnMut(u64, &[u8], ResolveHistory) -> ResolvedImages,
    ) {
        if std::mem::take(&mut self.tape.dirty) {
            self.hand_over(
                scale_factor,
                Some(physical),
                background,
                replay,
                &mut resolve,
            );
        }
    }
}

impl renderer::Renderer for TapeRenderer {
    fn start_layer(&mut self, bounds: Rectangle) {
        let tape = &mut self.tape;
        tape.dirty = true;
        let bounds = bounds * Tape::composed(&tape.pushed);
        tape.previous.push(tape.current);
        tape.current = tape.layers.len();
        tape.layers.push(Held::new(bounds));
    }

    fn end_layer(&mut self) {
        let tape = &mut self.tape;
        tape.current = tape.previous.pop().unwrap_or(0);
    }

    fn start_transformation(&mut self, transformation: Transformation) {
        self.tape.pushed.push(transformation);
        self.tape.fresh = true;
    }

    fn end_transformation(&mut self) {
        let _ = self.tape.pushed.pop();
        self.tape.fresh = true;
    }

    fn fill_quad(&mut self, quad: Quad, background: impl Into<Background>) {
        let state = self.tape.state();
        self.tape.dirty = true;
        let owner = self.tape.stock_scope;
        self.tape
            .current()
            .quads
            .push((quad, background.into(), state, owner));
    }

    fn reset(&mut self, new_bounds: Rectangle) {
        self.tape = Tape::new();
        self.tape.root = Some(new_bounds);
        self.tape.layers[0].bounds = new_bounds;
        self.tape.dirty = true;
    }

    fn allocate_image(
        &mut self,
        handle: &image::Handle,
        callback: impl FnOnce(Result<image::Allocation, image::Error>) + Send + 'static,
    ) {
        self.real().allocate_image(handle, callback);
    }
}

impl text::Renderer for TapeRenderer {
    type Font = <iced_tiny_skia::Renderer as text::Renderer>::Font;
    type Paragraph = Paragraph;
    type Editor = Editor;

    const ICON_FONT: Font = <iced_tiny_skia::Renderer as text::Renderer>::ICON_FONT;
    const CHECKMARK_ICON: char = <iced_tiny_skia::Renderer as text::Renderer>::CHECKMARK_ICON;
    const ARROW_DOWN_ICON: char = <iced_tiny_skia::Renderer as text::Renderer>::ARROW_DOWN_ICON;
    const SCROLL_UP_ICON: char = <iced_tiny_skia::Renderer as text::Renderer>::SCROLL_UP_ICON;
    const SCROLL_DOWN_ICON: char = <iced_tiny_skia::Renderer as text::Renderer>::SCROLL_DOWN_ICON;
    const SCROLL_LEFT_ICON: char = <iced_tiny_skia::Renderer as text::Renderer>::SCROLL_LEFT_ICON;
    const SCROLL_RIGHT_ICON: char = <iced_tiny_skia::Renderer as text::Renderer>::SCROLL_RIGHT_ICON;
    const ICED_LOGO: char = <iced_tiny_skia::Renderer as text::Renderer>::ICED_LOGO;

    fn default_font(&self) -> Self::Font {
        self.real_ref().default_font()
    }

    fn default_size(&self) -> Pixels {
        self.real_ref().default_size()
    }

    fn fill_paragraph(
        &mut self,
        paragraph: &Self::Paragraph,
        position: Point,
        color: Color,
        clip_bounds: Rectangle,
    ) {
        self.rest(Op::Paragraph(
            paragraph.clone(),
            position,
            color,
            clip_bounds,
        ));
    }

    fn fill_editor(
        &mut self,
        editor: &Self::Editor,
        position: Point,
        color: Color,
        clip_bounds: Rectangle,
    ) {
        // As `iced_tiny_skia`'s `Layer::draw_editor` builds it.
        let transformation = Tape::composed(&self.tape.pushed);
        self.rest(Op::Editor(iced_graphics::text::Text::Editor {
            editor: editor.downgrade(),
            position,
            color,
            clip_bounds,
            transformation,
        }));
    }

    fn fill_text(
        &mut self,
        text: text::Text<String, Self::Font>,
        position: Point,
        color: Color,
        clip_bounds: Rectangle,
    ) {
        self.rest(Op::Text(text, position, color, clip_bounds));
    }
}

impl iced_graphics::text::Renderer for TapeRenderer {
    fn fill_raw(&mut self, raw: iced_graphics::text::Raw) {
        self.rest(Op::Raw(raw));
    }
}

impl mesh::Renderer for TapeRenderer {
    fn draw_mesh(&mut self, mesh: mesh::Mesh) {
        self.rest(Op::Mesh(mesh));
    }

    fn draw_mesh_cache(&mut self, cache: mesh::Cache) {
        self.rest(Op::MeshCache(cache));
    }
}

#[cfg(feature = "svg")]
impl iced_core::svg::Renderer for TapeRenderer {
    fn measure_svg(&self, handle: &iced_core::svg::Handle) -> Size<u32> {
        self.real_ref().measure_svg(handle)
    }

    fn draw_svg(&mut self, svg: iced_core::Svg, bounds: Rectangle, clip_bounds: Rectangle) {
        self.rest(Op::Svg(svg, bounds, clip_bounds));
    }
}

impl iced_graphics::geometry::Renderer for TapeRenderer {
    type Geometry = iced_tiny_skia::Geometry;
    type Frame = <iced_tiny_skia::Renderer as iced_graphics::geometry::Renderer>::Frame;

    fn new_frame(&self, bounds: Rectangle) -> Self::Frame {
        self.real_ref().new_frame(bounds)
    }

    fn draw_geometry(&mut self, geometry: Self::Geometry) {
        self.rest(Op::Geometry(geometry));
    }
}

impl image::Renderer for TapeRenderer {
    type Handle = image::Handle;

    fn load_image(&self, handle: &Self::Handle) -> Result<image::Allocation, image::Error> {
        self.real_ref().load_image(handle)
    }

    fn measure_image(&self, handle: &Self::Handle) -> Option<Size<u32>> {
        self.real_ref().measure_image(handle)
    }

    fn draw_image(
        &mut self,
        image: image::Image<Self::Handle>,
        bounds: Rectangle,
        clip_bounds: Rectangle,
    ) {
        self.rest(Op::Image(image, bounds, clip_bounds));
    }
}

impl Headless for TapeRenderer {
    async fn new(
        default_font: Font,
        default_text_size: Pixels,
        backend: Option<&str>,
    ) -> Option<Self> {
        <iced_tiny_skia::Renderer as Headless>::new(default_font, default_text_size, backend)
            .await
            .map(Self::new)
    }

    fn name(&self) -> String {
        Headless::name(self.real_ref())
    }

    fn screenshot(
        &mut self,
        size: Size<u32>,
        scale_factor: f32,
        background_color: Color,
    ) -> Vec<u8> {
        self.end_frame(scale_factor);
        screenshot_canonical(self.real(), size, scale_factor, background_color)
    }
}

/// A shadow as `iced_tiny_skia` 0.14.1's `Engine::draw_quad` paints it: the
/// device pixel it is drawn at, its size in pixels, and its pixels as
/// straight RGBA bytes laid out so that `iced_tiny_skia`'s raster cache
/// (`ColorU8::from_rgba(b, g, r, a).premultiply()`) stores exactly the bytes
/// `draw_quad` builds.
pub(crate) struct ShadowRaster {
    pub(crate) origin: (i32, i32),
    pub(crate) size: (u32, u32),
    pub(crate) rgba: Vec<u8>,
}

impl ShadowRaster {
    /// The pixels padded to `padded` with fully transparent texels on the
    /// right and at the bottom.
    fn padded(self, padded: (u32, u32)) -> Vec<u8> {
        if padded == self.size {
            return self.rgba;
        }
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let row = padded.0 as usize * 4;
        let mut rgba = vec![0_u8; row * padded.1 as usize];
        for (y, source) in self.rgba.chunks_exact(width * 4).enumerate().take(height) {
            rgba[y * row..y * row + width * 4].copy_from_slice(source);
        }
        rgba
    }
}

struct ShadowRegion {
    origin: (i32, i32),
    end: (i32, i32),
    size: (u32, u32),
    byte_len: usize,
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn shadow_pixel_region(
    physical_bounds: Rectangle,
    shadow_bounds: Rectangle,
) -> Option<ShadowRegion> {
    if ![
        physical_bounds.x,
        physical_bounds.y,
        physical_bounds.width,
        physical_bounds.height,
        shadow_bounds.x,
        shadow_bounds.y,
        shadow_bounds.width,
        shadow_bounds.height,
    ]
    .into_iter()
    .all(f32::is_finite)
        || shadow_bounds.width <= 0.0
        || shadow_bounds.height <= 0.0
    {
        return None;
    }
    let x_f = f64::from(shadow_bounds.x).trunc();
    let y_f = f64::from(shadow_bounds.y).trunc();
    let w_f = f64::from(shadow_bounds.width).trunc();
    let h_f = f64::from(shadow_bounds.height).trunc();
    if x_f < f64::from(i32::MIN)
        || x_f > f64::from(i32::MAX)
        || y_f < f64::from(i32::MIN)
        || y_f > f64::from(i32::MAX)
        || w_f < 1.0
        || h_f < 1.0
        || w_f > f64::from(crate::record::CPU_MAX_DIMENSION)
        || h_f > f64::from(crate::record::CPU_MAX_DIMENSION)
    {
        return None;
    }
    let (x, y, width, height) = (x_f as i32, y_f as i32, w_f as u32, h_f as u32);
    if !crate::record::fits_cpu(Size::new(width, height)) {
        return None;
    }
    let x_end = x.checked_add(i32::try_from(width).ok()?)?;
    let y_end = y.checked_add(i32::try_from(height).ok()?)?;
    let byte_len = usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?
        .checked_mul(4)?;
    let _ = tiny_skia::IntSize::from_wh(width, height)?;
    Some(ShadowRegion {
        origin: (x, y),
        end: (x_end, y_end),
        size: (width, height),
        byte_len,
    })
}

/// See [`ShadowRaster`]; `quad.bounds` as `iced_tiny_skia` stores them
/// (logical, after the layer's transformation). `None` when iced paints
/// nothing.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)] // iced's own casts, kept as they are
pub(crate) fn shadow_raster(quad: Quad, scale_factor: f32) -> Option<ShadowRaster> {
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
        return None;
    }
    let transformation = Transformation::scale(scale_factor);
    let physical_bounds = quad.bounds * transformation;

    let mut fill_border_radius = <[f32; 4]>::from(quad.border.radius);
    for radius in &mut fill_border_radius {
        *radius = (*radius)
            .min(quad.bounds.width / 2.0)
            .min(quad.bounds.height / 2.0);
    }

    let shadow = quad.shadow;
    // iced's own test (`if shadow.color.a > 0.0`), a NaN alpha included.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(shadow.color.a > 0.0) {
        return None;
    }
    let shadow_bounds = Rectangle {
        x: quad.bounds.x + shadow.offset.x - shadow.blur_radius,
        y: quad.bounds.y + shadow.offset.y - shadow.blur_radius,
        width: quad.bounds.width + shadow.blur_radius * 2.0,
        height: quad.bounds.height + shadow.blur_radius * 2.0,
    } * transformation;
    let region = shadow_pixel_region(physical_bounds, shadow_bounds)?;

    let radii = fill_border_radius
        .into_iter()
        .map(|radius| radius * transformation.scale_factor())
        .collect::<Vec<_>>();
    let half_width = physical_bounds.width / 2.0;
    let half_height = physical_bounds.height / 2.0;
    let size = tiny_skia::Size::from_wh(half_width, half_height)?;
    let color = into_color(shadow.color)?;

    let mut rgba = Vec::with_capacity(region.byte_len);
    for py in region.origin.1..region.end.1 {
        for px in region.origin.0..region.end.0 {
            let (px, py) = (px as f32, py as f32);
            let shadow_distance = rounded_box_sdf(
                Vector::new(
                    px - physical_bounds.position().x
                        - (shadow.offset.x * transformation.scale_factor())
                        - half_width,
                    py - physical_bounds.position().y
                        - (shadow.offset.y * transformation.scale_factor())
                        - half_height,
                ),
                size,
                &radii,
            )
            .max(0.0);
            let shadow_alpha = 1.0
                - smoothstep(
                    -shadow.blur_radius * transformation.scale_factor(),
                    shadow.blur_radius * transformation.scale_factor(),
                    shadow_distance,
                );

            let mut color = color;
            color.apply_opacity(shadow_alpha);
            let color = color.to_color_u8();
            // The raster cache swaps red and blue back as iced's own colours
            // are swapped (`into_color`).
            rgba.extend_from_slice(&[color.blue(), color.green(), color.red(), color.alpha()]);
        }
    }

    Some(ShadowRaster {
        origin: region.origin,
        size: region.size,
        rgba,
    })
}

/// `iced_tiny_skia`'s `into_color`, which `expect`s a colour in range.
fn into_color(color: Color) -> Option<tiny_skia::Color> {
    tiny_skia::Color::from_rgba(color.b, color.g, color.r, color.a)
}

/// `iced_tiny_skia`'s `smoothstep`.
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let x = ((x - a) / (b - a)).clamp(0.0, 1.0);

    x * x * (3.0 - 2.0 * x)
}

/// `iced_tiny_skia`'s `rounded_box_sdf`.
fn rounded_box_sdf(to_center: Vector, size: tiny_skia::Size, radii: &[f32]) -> f32 {
    let radius = match (to_center.x > 0.0, to_center.y > 0.0) {
        (true, true) => radii[2],
        (true, false) => radii[1],
        (false, true) => radii[3],
        (false, false) => radii[0],
    };

    let x = (to_center.x.abs() - size.width() + radius).max(0.0);
    let y = (to_center.y.abs() - size.height() + radius).max(0.0);

    (x.powf(2.0) + y.powf(2.0)).sqrt() - radius
}

/// Logical bounds for an image of `size` texels that `iced_tiny_skia`'s
/// raster path draws with its pixel `(0, 0)` at device pixel `origin`, one
/// texel per pixel through an identity transform, at `scale_factor`.
///
/// The raster path draws at `(bounds.x / texel) as i32` (and likewise in
/// `y`) through the transform `scale_factor × texel`, where
/// `texel = bounds.width / size`: the bounds are found whose `texel`, times
/// the scale factor, rounds to exactly 1 and whose origin truncates to
/// `origin`. `None` if none of the candidates near the exact values does.
///
/// Not every size has such bounds (`bounds.width / size` cannot reach every
/// `f32` near `1 / scale_factor` when `size` is large against the `f32`
/// steps of `bounds.width`), so the image may be padded on its right and
/// bottom with fully transparent texels, which a source-over draw leaves
/// as they were: the padded size is returned with the bounds.
pub(crate) fn exact_placement(
    origin: (i32, i32),
    size: (u32, u32),
    scale_factor: f32,
) -> Option<(Rectangle, (u32, u32))> {
    let (x, width, columns) = padded_axis(origin.0, size.0, scale_factor)?;
    let (y, height, rows) = padded_axis(origin.1, size.1, scale_factor)?;
    Some((
        Rectangle {
            x,
            y,
            width,
            height,
        },
        (columns, rows),
    ))
}

/// [`exact_axis`] for the fewest padded texels that has a solution.
fn padded_axis(origin: i32, texels: u32, scale_factor: f32) -> Option<(f32, f32, u32)> {
    (texels..texels.saturating_add(64)).find_map(|padded| {
        exact_axis(origin, padded, scale_factor)
            .map(|(position, extent)| (position, extent, padded))
    })
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp
)]
fn exact_axis(origin: i32, texels: u32, scale_factor: f32) -> Option<(f32, f32)> {
    const STEPS: i32 = 64;
    let n = texels as f32;
    let ideal = (f64::from(texels) / f64::from(scale_factor)) as f32;
    for step in 0..=2 * STEPS {
        // 0, +1, -1, +2, -2, … units in the last place around the ideal.
        let offset = if step % 2 == 0 {
            step / 2
        } else {
            -(step + 1) / 2
        };
        let extent = nudge(ideal, offset)?;
        let texel = extent / n;
        // The raster path's transform: `scale_factor × texel` (tiny-skia's
        // scale-and-translate `concat`, one `f32` product).
        if scale_factor * texel != 1.0 {
            continue;
        }
        // `f32 as i32` truncates toward zero, so valid quotients lie in
        // `[origin, origin + 1)` when `origin >= 0` and in
        // `(origin - 1, origin]` when `origin < 0`. Search outward from the
        // nearest `f32` position, trying the away-from-zero direction first.
        let base = (f64::from(origin) * f64::from(texel)) as f32;
        let prefer = if origin < 0 { -1 } else { 1 };
        for step in 0..=2 * STEPS {
            let delta = if step == 0 {
                0
            } else if step % 2 == 1 {
                prefer * ((step + 1) / 2)
            } else {
                -prefer * (step / 2)
            };
            let Some(position) = nudge(base, delta) else {
                continue;
            };
            let drawn = position / texel;
            if drawn.is_finite()
                && drawn >= i32::MIN as f32
                && drawn < 2_147_483_648.0_f32
                && drawn as i32 == origin
            {
                return Some((position, extent));
            }
        }
    }
    None
}

/// `value` moved by `ulps` representable `f32` steps; `None` past a
/// non-finite value.
fn nudge(value: f32, ulps: i32) -> Option<f32> {
    let mut value = value;
    for _ in 0..ulps.unsigned_abs() {
        value = if ulps > 0 {
            value.next_up()
        } else {
            value.next_down()
        };
    }
    value.is_finite().then_some(value)
}

#[cfg(test)]
mod tests {
    use super::{SegmentImage, TapeRenderer, exact_placement};
    use iced_core::renderer::{self, Headless, Quad};
    use iced_core::{Background, Color, Rectangle, Size, image};

    /// A deferred run reads the target prefix after iced's real initial
    /// destination, not a recomposition over transparent. The control uses
    /// iced's own complete-frame screenshot as the independent expected
    /// bytes; the marker must observe those same bytes mid hand-over.
    #[test]
    fn a_deferred_segment_reads_the_actual_translucent_prefix() {
        let new = || {
            let real = iced_test::futures::futures::executor::block_on(
                <iced_tiny_skia::Renderer as Headless>::new(
                    iced_core::Font::DEFAULT,
                    iced_core::Pixels(16.0),
                    None,
                ),
            )
            .expect("a software renderer");
            TapeRenderer::new(real)
        };
        let bounds = Rectangle::with_size(Size::new(1.0, 1.0));
        let background = Color::from_rgb(0.0, 0.0, 1.0);
        let foreground = Color::from_rgba(1.0, 0.0, 0.0, 0.5);
        let draw = |renderer: &mut TapeRenderer| {
            renderer::Renderer::reset(renderer, bounds);
            renderer::Renderer::fill_quad(
                renderer,
                Quad {
                    bounds,
                    ..Quad::default()
                },
                Background::Color(foreground),
            );
        };

        let mut control = new();
        draw(&mut control);
        let expected = Headless::screenshot(&mut control, Size::new(1, 1), 1.0, background);

        let mut marked = new();
        draw(&mut marked);
        marked.defer_segment(7);
        let mut observed = None;
        marked.end_frame_resolving(Size::new(1, 1), 1.0, background, |token, prefix| {
            assert_eq!(token, 7);
            observed = Some(prefix.to_vec());
            Vec::new()
        });
        assert_eq!(observed.as_deref(), Some(expected.as_slice()));
        let result = Headless::screenshot(marked.real(), Size::new(1, 1), 1.0, background);
        assert_eq!(
            result, expected,
            "an empty deferred segment preserves its prefix"
        );
    }

    /// Reseeding at a marker is a byte-preserving target replacement, even
    /// when the marker is inside a nested iced layer and the target scale is
    /// fractional. In particular, the lowest nonzero premultiplied texels
    /// must not disappear at the recording hand-over.
    #[test]
    fn a_nested_deferred_segment_keeps_a_low_alpha_texel() {
        let mut renderer = TapeRenderer::new(
            iced_test::futures::futures::executor::block_on(
                <iced_tiny_skia::Renderer as Headless>::new(
                    iced_core::Font::DEFAULT,
                    iced_core::Pixels(16.0),
                    None,
                ),
            )
            .expect("a software renderer"),
        );
        let physical = Size::new(131, 131);
        let scale = 1.25;
        let (bounds, padded) = exact_placement((0, 0), (physical.width, physical.height), scale)
            .expect("an exact target placement");
        let mut rgba = vec![0; padded.0 as usize * padded.1 as usize * 4];
        let at = (15 * padded.0 as usize + 55) * 4;
        rgba[at..at + 4].copy_from_slice(&[191, 0, 0, 4]);

        renderer::Renderer::reset(&mut renderer, bounds);
        renderer::Renderer::start_layer(&mut renderer, bounds);
        renderer.defer_segment(9);
        renderer.defer_segment(10);
        renderer::Renderer::end_layer(&mut renderer);
        renderer.end_frame_resolving(physical, scale, Color::TRANSPARENT, |token, _| {
            if token == 10 {
                return Vec::new();
            }
            assert_eq!(token, 9);
            vec![SegmentImage {
                image: image::Image {
                    handle: image::Handle::from_rgba(padded.0, padded.1, rgba.clone()),
                    filter_method: image::FilterMethod::Nearest,
                    rotation: iced_core::Radians(0.0),
                    border_radius: iced_core::border::Radius::default(),
                    opacity: 1.0,
                    snap: false,
                },
                bounds,
                clip: bounds,
            }]
        });
        let result = Headless::screenshot(renderer.real(), physical, scale, Color::TRANSPARENT);
        let at = (15 * physical.width as usize + 55) * 4;
        // `Headless::screenshot` exposes the target's premultiplied bytes.
        assert_eq!(&result[at..at + 4], &[3, 0, 0, 4]);
    }

    /// The raster path's own arithmetic (`iced_tiny_skia` `raster.rs`
    /// `Pipeline::draw` and tiny-skia's scale `concat`) on the bounds found:
    /// the transform is exactly the identity and the image lands at the
    /// origin asked for.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::float_cmp
    )]
    fn lands(origin: (i32, i32), size: (u32, u32), scale: f32) -> bool {
        let Some((bounds, padded)) = exact_placement(origin, size, scale) else {
            return false;
        };
        let width_scale = bounds.width / padded.0 as f32;
        let height_scale = bounds.height / padded.1 as f32;
        padded.0 >= size.0
            && padded.1 >= size.1
            && scale * width_scale == 1.0
            && scale * height_scale == 1.0
            && (bounds.x / width_scale) as i32 == origin.0
            && (bounds.y / height_scale) as i32 == origin.1
    }

    /// Every shadow of up to 1 024 pixels a side, anywhere in an 8K window,
    /// at the scale factors in use: an exact placement exists. (A strided
    /// sweep: every size, origins in steps of 7.)
    /// Some sizes have no unpadded placement: 25 texels at 0.75 (the
    /// raster path's `bounds.width / 25` steps over the one `f32` whose
    /// product with 0.75 rounds to 1).
    #[test]
    fn some_shadows_are_padded() {
        let (_, padded) = exact_placement((0, 0), (25, 25), 0.75).expect("a placement");
        assert!(padded.0 > 25 && padded.1 > 25, "{padded:?}");
        assert!(lands((0, 0), (25, 25), 0.75));
    }

    #[test]
    fn every_shadow_has_an_exact_placement() {
        for scale in [
            0.5, 0.75, 1.0, 1.1, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0,
        ] {
            for size in 1..=1024_u32 {
                for origin in (0..8192).step_by(7) {
                    assert!(
                        lands((origin, origin / 2), (size, size.max(3) - 2), scale),
                        "scale {scale}, size {size}, origin {origin}"
                    );
                }
            }
        }
    }

    #[test]
    fn exact_axis_succeeds_for_negative_origins() {
        for scale in [1.0_f32, 1.25, 1.5, 2.0] {
            for origin in [-1_i32, -17, -1000] {
                for size in [1_u32, 17, 64, 257] {
                    assert!(
                        lands((origin, origin), (size, size), scale),
                        "negative origin {origin}, size {size}, scale {scale} must land exactly"
                    );
                }
            }
        }
    }

    #[test]
    fn shadow_raster_and_raster_damage_handle_infinite_huge_and_negative_bounds() {
        use super::{raster_damage, shadow_raster};
        use iced_core::{Point, Shadow, Vector};

        let shadow = Shadow {
            color: Color::from_rgba(0.0, 0.0, 0.0, 0.5),
            offset: Vector::ZERO,
            blur_radius: 10.0,
        };
        // Infinite and huge bounds must return `None` without panicking or OOMing.
        assert!(
            shadow_raster(
                Quad {
                    bounds: Rectangle::INFINITE,
                    shadow,
                    ..Quad::default()
                },
                1.0
            )
            .is_none()
        );
        assert!(
            shadow_raster(
                Quad {
                    bounds: Rectangle::new(Point::ORIGIN, Size::new(1e7, 1e7)),
                    shadow,
                    ..Quad::default()
                },
                1.0
            )
            .is_none()
        );
        // Negative shadow origins must remain signed rather than saturating to 0.
        let negative = shadow_raster(
            Quad {
                bounds: Rectangle::new(Point::new(0.0, 0.0), Size::new(20.0, 20.0)),
                shadow,
                ..Quad::default()
            },
            1.0,
        )
        .expect("bounded negative-origin shadow rasterises");
        assert_eq!(negative.origin, (-10, -10));
        assert_eq!(negative.size, (40, 40));

        // `raster_damage` must clamp/reject non-finite & huge bounds without panicking.
        let mut renderer =
            iced_tiny_skia::Renderer::new(iced_core::Font::DEFAULT, iced_core::Pixels(16.0));
        let viewport = iced_graphics::Viewport::with_physical_size(Size::new(64, 64), 2.0);
        renderer::Renderer::reset(&mut renderer, Rectangle::with_size(Size::new(32.0, 32.0)));
        renderer::Renderer::fill_quad(
            &mut renderer,
            Quad {
                bounds: Rectangle::INFINITE,
                ..Quad::default()
            },
            Background::Color(Color::BLACK),
        );
        renderer::Renderer::fill_quad(
            &mut renderer,
            Quad {
                bounds: Rectangle::new(Point::new(-1e30, -1e30), Size::new(2e30, 2e30)),
                ..Quad::default()
            },
            Background::Color(Color::WHITE),
        );
        let damage = raster_damage(&mut renderer, &viewport);
        let physical = damage * viewport.scale_factor();
        assert!(
            [
                damage.x,
                damage.y,
                damage.width,
                damage.height,
                physical.x,
                physical.y,
                physical.width,
                physical.height,
                physical.x + physical.width,
                physical.y + physical.height,
            ]
            .into_iter()
            .all(f32::is_finite),
            "raster_damage must stay finite: {damage:?}"
        );
    }
}
