//! [`Frosted`]: composite somebody else's cached texture, blurred, as the
//! backdrop of a pane of glass.

use std::cell::RefCell;
use std::marker::PhantomData;

use iced_animate::transform::Transform;
use iced_animate::{Anim, Tier};
use iced_core::layout::{self, Layout};
use iced_core::widget::{Tree, Widget, tree};
use iced_core::{Element, Length, Rectangle, Size, mouse, renderer};

use crate::record::SnapshotRenderer;
use crate::texture_cache::TextureCache;

/// The generic parameters `Frosted` is generic over but owns none of.
/// Factored out so the marker field itself does not read as a "complex
/// type" to clippy.
type Generics<Message, Theme, Renderer> = fn() -> (Message, Theme, Renderer);

/// A pane of frosted glass over the texture of another widget's
/// [`TextureCache`].
///
/// `Frosted` records nothing. It reads the texture some other
/// [`Layer`](crate::Layer) wrote and composites a blurred copy of the
/// part of it that lies **under the pane's own bounds on screen** — the
/// backdrop, not the source stretched across the pane, read through the map
/// the source was drawn under, so a source turned or skewed by
/// [`Layer::transform`](crate::Layer::transform) shows through it as
/// drawn. It has no content and no children: it is a leaf that draws a
/// backdrop.
///
/// Generic views using this widget require [`SnapshotRenderer`].
///
/// # What costs what
///
/// A settled pane reuses the blur of its published source snapshot. For
/// a plain blur of a window-anchored source drawn directly in the window,
/// the renderer keeps the whole blurred source and its spill when they fit
/// its retention budget. Moving or resizing the pane within that area, or
/// fading it, only recomposites the retained pixels. Changing the published
/// source or selecting a new radius requires another blur.
///
/// Partitioned sources, larger derivatives, recordings, additional filter
/// functions and mapped or cropped reads can use a pane-sized result.
/// Changing the pane's sampling region can then require filtering again.
///
/// # Past the source's edge
///
/// What lies past the source reads as transparent, and the blur spills
/// past the source's edge as far as it reaches (its support under the error
/// budget, and a drop shadow's offset): the pane shows that spill, not the
/// source cut at its own edge. The pane's corners and clip cut the result,
/// not the filter's input.
///
/// # Ordering within a frame
///
/// Like [`Backdrop::of`](crate::effect::Backdrop::of), this reads the
/// source-owned immutable snapshot selected at the frame boundary. Every
/// reader in that frame sees the same completed source version whatever draw
/// order the widgets use. Before the source has completed a publishable frame,
/// the read is transparent; it never falls back to the mutable live texture.
///
/// So the pane shows the source's content as of the previous frame: when the
/// source's content changes, the pane follows one frame later. Its placement
/// is current, so moving the source or the pane does not lag.
///
/// # Degenerate cases
///
/// A source that was never recorded, one too large to cache, and one that
/// does not lie under the pane all draw nothing, create nothing and do not
/// panic.
///
/// # Examples
///
/// ```no_run
/// use iced::widget::{stack, text};
/// use iced_texture_cache::{TextureCache, frosted, layer};
///
/// let page = TextureCache::new();
/// let _: iced_texture_cache::Element<'_, ()> = stack![
///     layer(text("the page behind")).cache(page.clone()),
///     frosted(page).radius(12.0),
/// ]
/// .into();
/// ```
pub struct Frosted<Message, Theme = iced_core::Theme, Renderer = crate::Renderer> {
    source: TextureCache,
    mapping: crate::effect::SourceMapping,
    publisher: Option<crate::effect::Publisher>,
    radius: f32,
    filter: iced_animate::filter::FilterList,
    opacity: Anim<f32>,
    corners: Anim<iced_animate::Corners>,
    width: Length,
    height: Length,
    // `fn() -> (...)` rather than `(...)`: `Frosted` owns none of these
    // type parameters, so the marker must not claim ownership either — that
    // would affect auto-trait inference (`Send`/`Sync`) and drop-check for
    // types that do not need it.
    marker: PhantomData<Generics<Message, Theme, Renderer>>,
}

/// The plane identity lives in the retained widget tree, not the rebuilt
/// `Frosted` value. It is generation-aware (a `TextureCacheId`) and distinct
/// from the named source, which several panes may read.
#[derive(Debug)]
struct State {
    identity: TextureCache,
    read: RefCell<crate::node::ReadInstance>,
    bootstrap: Option<(
        usize,
        crate::TextureCacheId,
        Option<crate::effect::Publisher>,
    )>,
    pane_to_window: std::cell::Cell<Option<iced_animate::transform::Homography>>,
    uncovered_demand: Option<crate::node::DemandRegion>,
}

impl State {
    fn new() -> Self {
        Self {
            identity: TextureCache::new(),
            read: RefCell::new(crate::node::ReadInstance::default()),
            bootstrap: None,
            pane_to_window: std::cell::Cell::new(None),
            uncovered_demand: None,
        }
    }
}

impl<Message, Theme, Renderer> std::fmt::Debug for Frosted<Message, Theme, Renderer> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frosted")
            .field("source", &self.source)
            .field("mapping", &self.mapping)
            .field("publisher", &self.publisher)
            .field("radius", &self.radius)
            .field("filter", &self.filter)
            .field("opacity", &self.opacity)
            .field("corners", &self.corners.get())
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

/// A pane of frosted glass over the texture written under `source`. See
/// [`Frosted`].
#[must_use]
pub fn frosted<Message, Theme, Renderer>(
    source: TextureCache,
) -> Frosted<Message, Theme, Renderer> {
    Frosted::new(source)
}

impl<Message, Theme, Renderer> Frosted<Message, Theme, Renderer> {
    /// A pane over the texture written under `source`.
    #[must_use]
    pub fn new(source: TextureCache) -> Self {
        Self {
            source,
            mapping: crate::effect::SourceMapping::default(),
            publisher: None,
            radius: 0.0,
            filter: iced_animate::filter::FilterList::none(),
            opacity: Anim::constant(1.0),
            corners: Anim::constant(iced_animate::Corners::default()),
            width: Length::Fill,
            height: Length::Fill,
            marker: PhantomData,
        }
    }

    fn effective_radius(&self) -> f32 {
        if self.radius.is_finite() && self.radius > 0.0 {
            self.radius
        } else {
            0.0
        }
    }

    fn has_effect(&self) -> bool {
        self.effective_radius() > 0.0 || !self.filter.filters().is_empty()
    }

    fn frost(&self) -> crate::Frost {
        use iced_animate::filter::{Filter, FilterList};

        let radius = self.effective_radius();
        if radius == 0.0
            && let [Filter::Blur(length), rest @ ..] = self.filter.filters()
        {
            let px = length.to_px();
            if px.is_finite() && px > 0.0 {
                return crate::Frost::new(px)
                    .with_corners(self.corners.get())
                    .with_filter(if rest.is_empty() {
                        FilterList::none()
                    } else {
                        FilterList::new(rest.iter().copied())
                    });
            }
        }
        crate::Frost::new(radius)
            .with_corners(self.corners.get())
            .with_filter(self.filter.clone())
    }

    fn visible_clip(
        &self,
        bounds: Rectangle,
        viewport: &Rectangle,
        opacity: f32,
    ) -> Option<Rectangle> {
        if self.has_effect() && opacity > 0.0 {
            bounds.intersection(viewport)
        } else {
            None
        }
    }

    /// Places the immutable named-source snapshot under this reader.
    #[must_use]
    pub fn mapping(mut self, mapping: impl Into<crate::effect::SourceMapping>) -> Self {
        self.mapping = mapping.into();
        self
    }

    /// Selects the application/window publisher of the named source.
    #[must_use]
    pub fn publisher(mut self, publisher: crate::effect::Publisher) -> Self {
        self.publisher = Some(publisher);
        self
    }

    /// The blur radius: the standard deviation of a true Gaussian, in
    /// **logical** pixels — CSS's `blur()`, on the kernel both backends
    /// share ([`iced_animate::filter`]), so it is the same picture on wgpu
    /// and `tiny_skia`. It runs before [`filter`](Self::filter). Zero,
    /// negative, and non-finite values apply no blur (so with no
    /// [`filter`](Self::filter) either, the pane draws nothing, while any
    /// attached [`filter`](Self::filter) still runs). Changing it is a
    /// re-filter, so animate [`opacity`](Self::opacity) instead.
    #[must_use]
    pub fn radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    /// CSS filter functions run on what the pane reads, after the
    /// [`radius`](Self::radius)'s blur — `backdrop-filter`'s chain over this
    /// pane's named source, read past the pane as far as the chain reaches
    /// (the look of glass; a layer's
    /// [`backdrop_filter`](crate::Layer::backdrop_filter) mirrors at its box
    /// instead, as CSS does). Changing it is a re-filter.
    #[must_use]
    pub fn filter(mut self, filter: impl Into<iced_animate::filter::FilterList>) -> Self {
        self.filter = filter.into();
        self
    }

    /// Group opacity of the composited pane; the cheapest thing to animate,
    /// exactly as on [`Layer::opacity`](crate::Layer::opacity). It never
    /// re-blurs.
    #[must_use]
    pub fn opacity(mut self, opacity: impl Into<Anim<f32>>) -> Self {
        self.opacity = opacity.into();
        self.opacity.mark_tier(Tier::Composite);
        self
    }

    /// Rounds the corners of the pane. Zero (the default) is a rectangle.
    /// Each corner may be elliptical ([`Corners`](iced_animate::Corners)), and
    /// the radii animate (an [`Anim`]), redrawing without re-blurring.
    ///
    /// This is the pane's own shape, not the backdrop's. It is needed even
    /// when the source is already rounded, because a blur spreads outwards:
    /// an opaque source under a rounded pane bleeds past the rounding, and
    /// without this there is nothing to cut it back. Nothing in iced does it
    /// for you — `iced_tiny_skia` never reads `image::Image::border_radius`,
    /// and this crate's wgpu composite draws an unmasked quad.
    ///
    /// Changing it never re-blurs; it is a property of the composite.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use iced_texture_cache::{TextureCache, frosted};
    ///
    /// let page = TextureCache::new();
    /// let _: iced_texture_cache::Element<'_, ()> =
    ///     frosted(page).radius(12.0).border_radius(24.0).into();
    /// ```
    #[must_use]
    pub fn border_radius(mut self, radius: impl Into<Anim<iced_animate::Corners>>) -> Self {
        self.corners = radius.into();
        self.corners.mark_tier(Tier::Composite);
        self
    }

    /// The width of the pane (default [`Length::Fill`]).
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    /// The height of the pane (default [`Length::Fill`]).
    #[must_use]
    pub fn height(mut self, height: impl Into<Length>) -> Self {
        self.height = height.into();
        self
    }
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer>
    for Frosted<Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::new())
    }

    fn size(&self) -> Size<Length> {
        Size {
            width: self.width,
            height: self.height,
        }
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        // Laid out before anything is drawn: the layer drawing the source,
        // and every layer inside it, draws its content in full from now on,
        // for the blur reads past what is in view (`crate::discovery`).
        self.source.mark_glass_source();
        // Keep a slot even for an inactive pane: two panes can trade
        // visibility while reading the same source with the same paint.
        crate::layer_context::declare_reader(crate::node::ReaderDeclaration {
            source: self.source.id(),
            publisher: self.publisher,
            mapping: self.mapping,
            opacity: self.opacity.clone(),
            frost: self.has_effect().then(|| self.frost()),
        });
        layout::atomic(limits, self.width, self.height)
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &iced_core::Event,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        renderer: &Renderer,
        _clipboard: &mut dyn iced_core::Clipboard,
        shell: &mut iced_core::Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        if matches!(
            event,
            iced_core::Event::Window(iced_core::window::Event::RedrawRequested(_))
        ) {
            let state = tree.state.downcast_mut::<State>();
            if !self.has_effect() {
                state.bootstrap = None;
                state.uncovered_demand = None;
                *state.read.get_mut() = crate::node::ReadInstance::default();
                return;
            }
            // Do not drop `ReadInstance` publication interest or `bootstrap`
            // while transiently scrolled offscreen or faded to zero opacity;
            // retaining interest avoids a 1-frame transparent flash on return.
            let Some(clip) = self.visible_clip(layout.bounds(), viewport, self.opacity.get())
            else {
                return;
            };
            let pane_to_window = state.pane_to_window.get().or_else(|| {
                (crate::ancestors::enclosing_layer().is_none()
                    && viewport.x == 0.0
                    && viewport.y == 0.0)
                    .then_some(iced_animate::transform::Homography::IDENTITY)
            });
            let region = crate::node::DemandRegion::for_frosted(
                self.mapping,
                layout.bounds(),
                clip,
                &self.frost(),
                renderer.scale_factor(),
                pane_to_window,
                renderer.snapshots().window_scale(),
            );
            let read = crate::node::SourceRead::configured(
                self.source.clone(),
                self.publisher,
                self.mapping,
            )
            .with_demand(region);
            if let Some(snapshot) = read.resolve(renderer, state.read.get_mut()) {
                state.bootstrap = None;
                if snapshot.covers_demand(region) {
                    state.uncovered_demand = None;
                } else if state.uncovered_demand.replace(region) != Some(region) {
                    shell.request_redraw();
                }
            } else {
                state.uncovered_demand = None;
                // Give a source first drawn this frame a boundary to publish
                // at. The retained publication interest and source updates
                // handle later changes while a missing source stays idle.
                let key = (renderer.frames_of(), self.source.id(), self.publisher);
                if state.bootstrap.replace(key) != Some(key) {
                    shell.request_redraw();
                }
            }
        }
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        _theme: &Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let opacity = self.opacity.get();
        let bounds = layout.bounds();
        let Some(clip) = self.visible_clip(bounds, viewport, opacity) else {
            return;
        };

        let state = tree.state.downcast_ref::<State>();
        let identity = state.identity.id();
        let pane_to_window =
            crate::node::to_window(renderer, iced_animate::transform::Homography::IDENTITY);
        state.pane_to_window.set(pane_to_window);
        let region = crate::node::DemandRegion::for_frosted(
            self.mapping,
            bounds,
            clip,
            &self.frost(),
            renderer.scale_factor(),
            pane_to_window,
            renderer.snapshots().window_scale(),
        );
        let read =
            crate::node::SourceRead::configured(self.source.clone(), self.publisher, self.mapping)
                .with_demand(region);
        let Some(snapshot) = read.resolve(renderer, &mut state.read.borrow_mut()) else {
            return;
        };
        let input =
            snapshot.frosted_input(self.source.id(), identity, crate::FilterQuality::Bilinear);
        renderer.draw_frosted_snapshot(
            &input,
            bounds,
            clip,
            Transform::IDENTITY,
            opacity.min(1.0),
            self.frost(),
        );
    }
}

impl<'a, Message, Theme, Renderer> From<Frosted<Message, Theme, Renderer>>
    for Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: 'a,
    Renderer: renderer::Renderer + SnapshotRenderer + 'a,
{
    fn from(frosted: Frosted<Message, Theme, Renderer>) -> Self {
        Element::new(frosted)
    }
}

// The harness is software-only (see `test_support`).
#[cfg(all(test, feature = "tiny-skia"))]
mod tests {
    use super::*;
    use crate::layer;
    use crate::stack;
    use crate::test_support::Harness;
    use iced_animate::widget::shape;

    #[test]
    fn pane_identity_is_retained_and_distinct_from_its_source() {
        type Pane = Frosted<(), iced_core::Theme, crate::Renderer>;

        let source = TextureCache::new();
        let first = Pane::new(source.clone());
        let mut tree = Tree::new(&first as &dyn Widget<(), iced_core::Theme, crate::Renderer>);
        let identity = tree.state.downcast_ref::<State>().identity.id();
        assert_ne!(identity, source.id());

        // A rebuilt view in the same widget-tree slot keeps the plane.
        let rebuilt = Pane::new(source.clone());
        rebuilt.diff(&mut tree);
        assert_eq!(tree.state.downcast_ref::<State>().identity.id(), identity);

        // Another pane reading the same named source is another plane.
        let other = Pane::new(source);
        let second = Tree::new(&other as &dyn Widget<(), iced_core::Theme, crate::Renderer>);
        assert_ne!(second.state.downcast_ref::<State>().identity.id(), identity);
    }
    use iced_core::time::Instant;
    use iced_core::{Color, Size};

    const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);

    #[test]
    fn a_pane_over_nothing_draws_nothing_and_does_not_panic() {
        // A source handle nobody ever recorded into.
        let orphan = TextureCache::new();
        let element: crate::Element<'_, ()> = frosted(orphan).radius(6.0).into();
        let mut harness = Harness::new(Size::new(50.0, 50.0), element);
        harness.redraw(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(
            shot.pixel(25, 25),
            [255, 255, 255, 255],
            "the white background"
        );
    }

    #[test]
    fn a_pane_lays_out_at_the_size_it_was_given() {
        use iced_core::Widget as _;
        use iced_core::layout;
        use iced_core::widget::Tree;

        let renderer = crate::testing::headless_tiny_skia();
        let limits = layout::Limits::new(Size::ZERO, Size::new(100.0, 100.0));

        let mut fixed: Frosted<()> = frosted(TextureCache::new()).width(20.0).height(10.0);
        assert_eq!(
            fixed.size(),
            Size::new(Length::Fixed(20.0), Length::Fixed(10.0))
        );
        let mut tree = Tree::empty();
        assert_eq!(
            fixed.layout(&mut tree, &renderer, &limits).size(),
            Size::new(20.0, 10.0)
        );

        // No size asked for: a pane fills whatever it is given, so that
        // stacking one over a layer covers that layer.
        let mut filling: Frosted<()> = frosted(TextureCache::new());
        assert_eq!(filling.size(), Size::new(Length::Fill, Length::Fill));
        assert_eq!(
            filling.layout(&mut tree, &renderer, &limits).size(),
            Size::new(100.0, 100.0)
        );
    }

    /// The glass is a rectangle unless told otherwise, and a blur spreads
    /// outwards — so a rounded source under a square pane bleeds past its
    /// own rounding with nothing to cut it back.
    #[test]
    fn a_border_radius_cuts_the_corners_off_the_pane() {
        use iced::widget::container;

        let source = TextureCache::new();
        let square = |color| shape().width(40.0).height(40.0).fill(color);
        // Same arrangement as the blur test above, and for the same reason:
        // the pane has to be able to overhang the square before anything it
        // does is visible at all.
        let pane = |corners: f32| -> crate::Element<'_, ()> {
            stack![
                container(layer(square(RED)).cache(source.clone()))
                    .width(60.0)
                    .height(60.0),
                frosted(source.clone())
                    .radius(6.0)
                    .border_radius(corners)
                    .width(50.0)
                    .height(50.0),
            ]
            .into()
        };

        let mut rounded = Harness::new(Size::new(60.0, 60.0), pane(25.0));
        let now = Instant::now();
        rounded.frame(now);
        // Named source snapshots publish at a presented frame boundary;
        // draw-only updates do not make their pixels available to glass.
        let _ = rounded.screenshot(1.0);
        rounded.frame(now + std::time::Duration::from_millis(16));
        let cut = rounded.screenshot(1.0);

        let mut square_pane = Harness::new(Size::new(60.0, 60.0), pane(0.0));
        square_pane.frame(now);
        let _ = square_pane.screenshot(1.0);
        square_pane.frame(now + std::time::Duration::from_millis(16));
        let uncut = square_pane.screenshot(1.0);

        // (41, 1) is the one place the radius can be seen: outside the
        // square (so the glass is the only thing colouring it) and outside
        // the pane's top-right arc — centre (25, 25), radius 25, and the
        // point is 28.7 away. Anywhere over the square itself, a blurred red
        // copy composited on sharp red is the same red whatever its alpha,
        // which is the trap the blur test above documents.
        //
        // The margin matters: at a radius of 20 the point sits 1.8 px
        // outside the arc and comes out at 244 rather than 255, because the
        // software mask is computed in the derived texture's pixels (half
        // resolution here) and the bilinear upscale softens its edge across
        // about two device pixels. That is the documented cost of masking a
        // downscaled buffer, not a leak.
        assert_eq!(
            cut.pixel(41, 1),
            [255, 255, 255, 255],
            "the pane's corner should be cut away"
        );
        assert_ne!(
            uncut.pixel(41, 1),
            [255, 255, 255, 255],
            "without a radius the same point is covered"
        );

        // The middle of the pane's right edge is reached by no arc.
        assert_eq!(cut.pixel(41, 20), uncut.pixel(41, 20));
    }

    #[test]
    fn a_pane_blurs_the_texture_of_its_source() {
        use iced::widget::container;

        let source = TextureCache::new();
        let square = |color| shape().width(40.0).height(40.0).fill(color);
        // The square and the pane cannot simply be stacked at matching
        // sizes: a plain `stack![cached(..), frosted(..)]` shrinks to the
        // size of its first (base) layer, so a `frosted(..).width(40.0)`
        // alongside it is silently forced back to 40x40 too (`Limits`
        // clamps a nested `Fixed` both up and down once the enclosing box
        // is itself fixed). At that size the pane can never look any
        // different from the square: every pixel it covers is *also*
        // covered by the square's own opaque red, so blending a blurred
        // (but identically red) copy over identically red content is
        // invisible however the alpha comes out.
        //
        // `container` gives the base layer a bigger footprint (60x60)
        // without changing the square drawn inside it (still 40x40, at the
        // container's default top-left alignment), which lets the pane
        // below be genuinely larger than the square and spill over its
        // edge — into the transparent bleed `Cached` records around its
        // content (`BLEED` in `cached.rs`). That is the one place the blur
        // is visible: white bleeding into the red the blur pulled past the
        // square's own edge.
        let tree: crate::Element<'_, ()> = stack![
            container(layer(square(RED)).cache(source.clone()))
                .width(60.0)
                .height(60.0),
            frosted(source.clone()).radius(6.0).width(50.0).height(50.0),
        ]
        .into();

        let mut harness = Harness::new(Size::new(60.0, 60.0), tree);
        let now = Instant::now();
        harness.frame(now);
        harness.frame(now + std::time::Duration::from_millis(16));
        let shot = harness.screenshot(1.0);

        // Just past the square's bottom-right corner (its own edge sits at
        // 40, 40): the blur carried its red beyond the object it covers,
        // and white bleeds into that red.
        let [r, g, b, _] = shot.pixel(41, 41);
        assert!(g > 40 && b > 40, "the corner is softened, got {r},{g},{b}");
        // The centre, far from any edge, is still solid red.
        let [r, g, b, _] = shot.pixel(20, 20);
        assert!(
            r > 200 && g < 60 && b < 60,
            "the centre stays red, got {r},{g},{b}"
        );
    }

    #[test]
    fn negative_radius_still_applies_attached_filter() {
        use iced::widget::container;
        use iced_animate::filter::Filter;

        let source = TextureCache::new();
        let tree: crate::Element<'_, ()> = stack![
            container(crate::Layer::with_cache(
                source.clone(),
                shape().width(40.0).height(40.0).fill(RED)
            ))
            .width(40.0)
            .height(40.0),
            frosted(source.clone())
                .radius(-1.0)
                .filter(Filter::Brightness(0.5))
                .width(40.0)
                .height(40.0),
        ]
        .into();

        let mut harness = Harness::new(Size::new(40.0, 40.0), tree);
        let now = Instant::now();
        harness.frame(now);
        let _ = harness.screenshot(1.0);
        harness.frame(now + std::time::Duration::from_millis(16));
        let shot = harness.screenshot(1.0);
        let [r, g, b, a] = shot.pixel(20, 20);
        assert_eq!(a, 255);
        assert!(
            r < 210 && r > 80 && g == 0 && b == 0,
            "Brightness(0.5) must still darken red even with radius(-1.0), got [{r},{g},{b},{a}]"
        );
    }

    #[test]
    fn filter_blur_normalises_to_radius_fast_path() {
        use iced_animate::filter::Filter;
        use iced_animate::values::Length as AnimLength;

        let source = TextureCache::new();
        let via_radius: Frosted<()> = frosted(source.clone()).radius(8.0);
        let via_filter: Frosted<()> = frosted(source).filter(Filter::Blur(AnimLength::px(8.0)));
        assert!(via_filter.has_effect());
        assert_eq!(via_filter.frost().radius, via_radius.frost().radius);
        assert_eq!(via_filter.frost().filter.filters(), []);
    }

    #[test]
    fn transient_offscreen_update_preserves_publication_interest() {
        use iced::widget::container;

        let source = TextureCache::new();
        let make_tree = |offscreen: bool| -> crate::Element<'_, ()> {
            let pane = frosted(source.clone()).radius(4.0).width(40.0).height(40.0);
            let placed: crate::Element<'_, ()> = if offscreen {
                container(pane)
                    .padding(iced_core::Padding {
                        top: 200.0,
                        ..iced_core::Padding::ZERO
                    })
                    .width(40.0)
                    .height(40.0)
                    .into()
            } else {
                pane.into()
            };
            stack![
                container(layer(shape().width(40.0).height(40.0).fill(RED)).cache(source.clone()),)
                    .width(40.0)
                    .height(40.0),
                placed,
            ]
            .into()
        };

        let mut harness = Harness::new(Size::new(40.0, 40.0), make_tree(false));
        let now = Instant::now();
        harness.frame(now);
        let _ = harness.screenshot(1.0);
        harness.frame(now + std::time::Duration::from_millis(16));
        let _ = harness.screenshot(1.0);
        // Scroll offscreen for a frame: publication interest must remain held.
        harness = harness.rebuild(make_tree(true));
        harness.frame(now + std::time::Duration::from_millis(32));
        let _ = harness.screenshot(1.0);
        // Scroll back onscreen: snapshot is already available immediately.
        harness = harness.rebuild(make_tree(false));
        harness.frame(now + std::time::Duration::from_millis(48));
        let shot = harness.screenshot(1.0);
        let [r, g, b, a] = shot.pixel(20, 20);
        assert!(
            r > 200 && g < 40 && b < 40 && a == 255,
            "got [{r},{g},{b},{a}]"
        );
    }
}
