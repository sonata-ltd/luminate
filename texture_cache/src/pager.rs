//! [`Pager`]: a horizontal row of pages that slides between them.

use iced_animate::curves::STRUCTURAL;
use iced_animate::{Anim, Curve, Motion, MotionKey, Tier};
use iced_core::layout::{Layout, Limits, Node};
use iced_core::widget::{Id, Operation, Tree, tree};
use iced_core::{
    Clipboard, Element, Event, Length, Pixels, Point, Rectangle, Shell, Size, Vector, Widget,
    mouse, overlay, renderer, window,
};

use crate::cached::PixelSnap;
use crate::filter::FilterQuality;
use crate::geometry::lerp;
use crate::record::SnapshotRenderer;

/// A horizontal row of pages that slides between them.
///
/// Only the page(s) the "camera" can see are laid out and drawn. While the
/// slide runs, each visible page is recorded once into its own texture and
/// composited under the slide offset; at rest the current page is drawn
/// directly (snapped to the device grid), so the idle frame costs nothing
/// extra and stays sharp. The pager's height interpolates between the
/// outgoing and incoming page, which is why the slide is a layout-tier
/// animation.
///
/// Mid-slide, pages are centred vertically in the interpolated height (the
/// taller page is clipped equally top and bottom), and the slide position is
/// clamped to the first and last page, so a bouncy curve never overshoots
/// past the ends. A view rebuild during a slide re-records the visible pages,
/// so content that changes without an event (a subscription tick) is not
/// shown stale.
///
/// This is the crate's one *composed* widget: it binds an `iced_animate`
/// [`Motion`] and a [`Curve`] itself, where [`Layer`](crate::Layer) only
/// consumes [`Anim`] values.
///
/// # Pages and `current`
///
/// Pages are addressed by index, so every pushed page counts, including
/// zero-sized ones. [`current`](Self::current) is clamped to the last page
/// (a `current` of 7 on a three-page pager shows page 2); an empty pager
/// lays out and draws nothing. Pages removed by a rebuild clamp the current
/// and pending indices the same way.
///
/// # Width and height
///
/// * [`width`](Self::width): `Fill` (the default) and `FillPortion` take the
///   available width, or, inside a parent with unbounded width, the width of
///   the widest visible page; `Fixed` sets it exactly; `Shrink` is the width
///   of the widest visible page. A page whose own width is `Fill` contributes
///   nothing to that measurement.
/// * [`max_height`](Self::max_height) caps the pager's height; pages are laid
///   out within it and anything that overflows is clipped.
/// * [`lock_height`](Self::lock_height) keeps the height of the page a slide
///   arrived at, instead of following its later size changes: explicit
///   state, with what it keeps, when it is taken again and what resets it
///   documented there.
///
/// # Motion
///
/// Bind it to a [`Motion`] with [`motion`](Self::motion) and place it inside
/// a [`Host`](iced_animate::widget::Host); without an engine the pager
/// switches pages in one frame.
/// [`curve`](Self::curve) picks the slide curve (default
/// [`STRUCTURAL`]).
///
/// # Examples
///
/// ```no_run
/// use iced::widget::text;
/// use iced_texture_cache::iced_animate::Motion;
/// use iced_texture_cache::pager;
///
/// struct App { motion: Motion, page: usize }
///
/// impl App {
///     fn view(&self) -> iced_texture_cache::Element<'_, ()> {
///         let pages = [text("first"), text("second"), text("third")];
///         self.motion
///             .host(pager(pages).current(self.page).motion(self.motion.clone()))
///             .into()
///     }
/// }
/// ```
pub struct Pager<'a, Message, Theme = iced_core::Theme, Renderer = crate::Renderer> {
    id: Option<Id>,
    /// Every page owns its layer as soon as it is pushed, including when
    /// the pager is used directly as a widget.
    children: Vec<crate::Layer<'a, Message, Theme, Renderer>>,
    width: Length,
    max_height: f32,
    lock_height: bool,
    current: usize,
    /// Engine driving the slide. Without one the pager jumps straight to the
    /// requested page instead of animating against a clock nothing ticks.
    motion: Option<Motion>,
    curve: Curve,
    /// `None` inherits the renderer's tier; see [`Pager::filter_quality`].
    filter: Option<FilterQuality>,
    pixel_snap: PixelSnap,
}

impl<Message, Theme, Renderer> std::fmt::Debug for Pager<'_, Message, Theme, Renderer> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pager")
            .field("id", &self.id)
            .field("pages", &self.children.len())
            .field("width", &self.width)
            .field("max_height", &self.max_height)
            .field("lock_height", &self.lock_height)
            .field("current", &self.current)
            .field("motion", &self.motion)
            .field("curve", &self.curve)
            .field("filter", &self.filter)
            .field("pixel_snap", &self.pixel_snap)
            .finish_non_exhaustive()
    }
}

/// A [`Pager`] over `children`. See [`Pager`].
#[must_use]
pub fn pager<'a, Message, Theme, Renderer>(
    children: impl IntoIterator<Item = impl Into<Element<'a, Message, Theme, Renderer>>>,
) -> Pager<'a, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer,
{
    Pager::new(children)
}

/// The height a [`Pager::lock_height`] pager holds once a slide has arrived.
#[derive(Debug, Clone, Copy)]
struct Locked {
    page: usize,
    /// The width it was measured at: a different width re-wraps the content,
    /// so the height is measured again.
    width: f32,
    height: f32,
}

/// Where the pager is and where it is heading.
#[derive(Debug)]
struct Switch {
    current: usize,
    pending: Option<usize>,
}

#[derive(Debug)]
struct State {
    contacts: crate::pointer::ClipContacts,
    switch: Switch,
    /// Identity of this pager's slide track: it has the lifetime of this
    /// `tree::State`, not an application-level identity.
    key: MotionKey,
    /// Position in page units: `1.5` is half way between pages 1 and 2.
    slide: Anim<f32>,
    /// Pages laid out this frame, ascending and without duplicates: the one
    /// or two under the camera, plus the page a pending switch is heading
    /// for so operations (focus) reach it. Layout children are emitted in
    /// this order, so index order == layout-child order.
    visible: [Option<usize>; 3],
    /// Set by `layout` while [`Pager::lock_height`] is on, cleared by it
    /// when the lock is off or there are no pages. Taken at rest when the
    /// page or the width differs from it; kept as is mid-slide. See
    /// [`Pager::lock_height`].
    locked: Option<Locked>,
}

/// The one or two pages under the camera at a clamped `position`.
#[derive(Debug, Clone, Copy)]
struct Camera {
    first: usize,
    second: usize,
    position: f32,
}

fn camera(position: f32, page_count: usize) -> Camera {
    let last = page_count.saturating_sub(1) as f32;
    let position = if position.is_nan() {
        0.0
    } else {
        position.clamp(0.0, last)
    };
    Camera {
        first: position.floor() as usize,
        second: position.ceil() as usize,
        position,
    }
}

/// The canonical visible set: camera pages plus the pending target, in
/// range, ascending, deduplicated.
fn visible_indices(
    camera: Camera,
    pending: Option<usize>,
    page_count: usize,
) -> [Option<usize>; 3] {
    let mut set = [Some(camera.first), Some(camera.second), pending];
    for slot in &mut set {
        if slot.is_some_and(|i| i >= page_count) {
            *slot = None;
        }
    }
    // `None` sorts first; push it to the back so `laid_out_indices` sees a prefix.
    set.sort_unstable_by_key(|slot| slot.unwrap_or(usize::MAX));
    for i in 1..set.len() {
        if set[i].is_some() && set[i] == set[i - 1] {
            set[i] = None;
        }
    }
    set.sort_unstable_by_key(|slot| slot.unwrap_or(usize::MAX));
    set
}

/// Iterates the laid-out page indices in layout-child order.
fn laid_out_indices(visible: &[Option<usize>; 3]) -> impl Iterator<Item = usize> + '_ {
    visible.iter().flatten().copied()
}

/// Pairs every laid-out page index with its layout.
fn visible_pages(
    visible: [Option<usize>; 3],
    layout: Layout<'_>,
) -> impl Iterator<Item = (usize, Layout<'_>)> {
    visible.into_iter().flatten().zip(layout.children())
}

impl State {
    fn new(motion: Option<&Motion>, curve: &Curve, page_count: usize, current: usize) -> Self {
        let mut state = Self {
            contacts: crate::pointer::ClipContacts::default(),
            switch: Switch {
                current: current.min(page_count.saturating_sub(1)),
                pending: None,
            },
            key: MotionKey::unique(),
            slide: Anim::constant(0.0),
            visible: [None; 3],
            locked: None,
        };

        state.retarget(motion, curve);
        state
    }

    /// Points the slide track at the page the pager is heading for.
    ///
    /// Idempotent, and called on every rebuild so the track is touched each
    /// build and never collected by the engine while the pager lives.
    fn retarget(&mut self, motion: Option<&Motion>, curve: &Curve) {
        let target = self.switch.pending.unwrap_or(self.switch.current) as f32;

        let Some(motion) = motion else {
            self.slide = Anim::constant(target);
            return;
        };

        self.slide = motion.to(self.key, curve, target);

        // `layout` interpolates the pager's height from this value, so it
        // is a layout-tier animation.
        self.slide.mark_tier(Tier::Layout);
    }

    fn position(&self) -> f32 {
        self.slide.get()
    }

    fn is_sliding(&self) -> bool {
        self.slide.is_animating()
    }
}

impl<'a, Message, Theme, Renderer> Pager<'a, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer,
{
    /// A pager over `children`, showing page 0.
    #[must_use]
    pub fn new(
        children: impl IntoIterator<Item = impl Into<Element<'a, Message, Theme, Renderer>>>,
    ) -> Self {
        let iterator = children.into_iter();
        Self::with_capacity(iterator.size_hint().0).extend(iterator)
    }

    /// An empty pager with room for `capacity` pages.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            id: None,
            children: Vec::with_capacity(capacity),
            width: Length::Fill,
            max_height: f32::INFINITY,
            lock_height: false,
            current: 0,
            motion: None,
            curve: STRUCTURAL,
            filter: None,
            pixel_snap: PixelSnap::default(),
        }
    }

    /// Sets the [`PixelSnap`] policy for the sliding pages (default
    /// [`PixelSnap::Auto`]).
    ///
    /// Only the *sliding* frames are affected: a resting page is drawn
    /// directly on the device grid, with no texture and so nothing to
    /// resample, and that stays true under every policy.
    ///
    /// A slide is horizontal, so the two axes are not alike here. `x` carries
    /// the motion and has to stay fractional or the page steps by whole
    /// device pixels. `y` moves only because the pager interpolates its
    /// height between the two pages and centres each one in the result — a
    /// side effect of the transition, not motion anyone follows. Leaving `y`
    /// fractional costs a great deal: with both axes off the grid the
    /// composite shader runs its full 9-tap kernel and resamples the page
    /// *vertically*, which is the direction text can least afford to lose.
    /// Snapping `y` puts that axis at integer phase, collapses the kernel to
    /// 3 taps, and keeps the slide just as smooth.
    ///
    /// * [`Auto`](PixelSnap::Auto) snaps `y` and leaves `x` alone: smooth
    ///   horizontally, crisp vertically. The default, and what you want.
    /// * [`LayoutOnly`](PixelSnap::LayoutOnly) also snaps the *pager's* own
    ///   `x` origin, keeping only the slide itself fractional, so the
    ///   resampling phase cannot shift when the surrounding layout moves
    ///   mid-slide (a window resize, a scrollbar appearing) — which would
    ///   otherwise make the blur level visibly breathe.
    /// * [`Always`](PixelSnap::Always) snaps both axes: crisp throughout, but
    ///   the slide steps by whole device pixels.
    /// * [`Never`](PixelSnap::Never) snaps neither and resamples both axes.
    ///   The escape hatch, not a good default.
    ///
    /// [`FilterQuality::Snap`] overrides all of them.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use iced::widget::text;
    /// use iced_texture_cache::{PixelSnap, pager};
    ///
    /// let _: iced_texture_cache::Element<'_, ()> = pager([text("one"), text("two")])
    ///     .pixel_snap(PixelSnap::LayoutOnly)
    ///     .into();
    /// ```
    #[must_use]
    pub fn pixel_snap(mut self, mode: PixelSnap) -> Self {
        self.pixel_snap = mode;
        for page in &mut self.children {
            page.configure_page(self.filter, mode);
        }
        self
    }

    /// Overrides the [`FilterQuality`] used to composite the sliding pages.
    ///
    /// Without it the pager inherits the renderer's tier. Only the sliding
    /// frames are composited, so this changes nothing at rest, where a page is
    /// drawn directly on the device grid. [`FilterQuality::Snap`] snaps each
    /// page's texture onto that grid while it slides.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use iced::widget::text;
    /// use iced_texture_cache::{FilterQuality, pager};
    ///
    /// let _: iced_texture_cache::Element<'_, ()> = pager([text("one"), text("two")])
    ///     .filter_quality(FilterQuality::Bilinear)
    ///     .into();
    /// ```
    #[must_use]
    pub fn filter_quality(mut self, quality: FilterQuality) -> Self {
        self.filter = Some(quality);
        for page in &mut self.children {
            page.configure_page(self.filter, self.pixel_snap);
        }
        self
    }

    /// The page to show (default 0). Clamped to the last page; see
    /// "Pages and `current`" on [`Pager`].
    #[must_use]
    pub fn current(mut self, index: usize) -> Self {
        self.current = index;
        self
    }

    /// Binds this pager's slide animation to `motion`. Without it the pager
    /// still works, but switches pages in one frame. The pager must sit
    /// inside a [`Host`](iced_animate::widget::Host) for the engine to advance.
    #[must_use]
    pub fn motion(mut self, motion: Motion) -> Self {
        self.motion = Some(motion);
        self
    }

    /// The curve of the slide (default [`STRUCTURAL`]). Only used with
    /// [`motion`](Self::motion).
    #[must_use]
    pub fn curve(mut self, curve: Curve) -> Self {
        self.curve = curve;
        self
    }

    /// Appends a page. Pages are addressed by index, so every push counts,
    /// including zero-sized ones.
    #[must_use]
    pub fn push(mut self, child: impl Into<Element<'a, Message, Theme, Renderer>>) -> Self {
        self.children.push(crate::cached::page_layer(
            child.into(),
            self.filter,
            self.pixel_snap,
        ));
        self
    }

    /// Appends several pages.
    #[must_use]
    pub fn extend(
        self,
        children: impl IntoIterator<Item = impl Into<Element<'a, Message, Theme, Renderer>>>,
    ) -> Self {
        children.into_iter().fold(self, Self::push)
    }

    /// Sets the widget id used by operations.
    #[must_use]
    pub fn id(mut self, id: impl Into<Id>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Caps the pager's height; pages are laid out within it and anything
    /// that overflows is clipped.
    #[must_use]
    pub fn max_height(mut self, max_height: impl Into<Pixels>) -> Self {
        self.max_height = max_height.into().0;
        self
    }

    /// Holds the pager's height once a slide has arrived (default `false`).
    ///
    /// This is deliberate layout state, kept in the pager's widget tree:
    ///
    /// * **What is kept:** one record, the height of the page under the
    ///   camera at rest, as that page measured when the record was taken
    ///   (laid out at the pager's width, within the height available then),
    ///   together with that page's index and that width.
    /// * **When it is taken:** at a layout at rest (no slide in progress)
    ///   whose page or width differs from the record's (widths compared
    ///   exactly): the first layout at rest, the first layout at rest after
    ///   a switch arrives at another page (with or without a
    ///   [`Motion`]), after pages are removed so the shown page changes,
    ///   and after the width changes.
    /// * **What it does not follow:** changes to the page's own height
    ///   (it grows: clipped; it shrinks: the pager stays as tall) and changes
    ///   to the height available. The held height is cut to what is
    ///   available ([`max_height`](Self::max_height) or the parent's
    ///   limit) and comes back when more is available again, without being
    ///   measured again. A slide that turns back and comes to rest on the
    ///   held page without having rested on another keeps the record.
    /// * **During a slide:** the height interpolates between the two pages
    ///   under the camera; the held page contributes its held height, any
    ///   other page its measured one. The record is unchanged until the
    ///   slide comes to rest.
    /// * **What resets it:** turning `lock_height` off (dropped at the next
    ///   layout; turning it back on takes a new one), a pager with no pages,
    ///   and a new widget tree state (the pager replaced in the view).
    ///
    /// At rest the page is aligned to the top instead of being centred, and
    /// is laid out within the held height, so a page that fills its height
    /// fills the held one.
    #[must_use]
    pub fn lock_height(mut self, lock: bool) -> Self {
        self.lock_height = lock;
        self
    }

    /// Sets the width. See "Width and height" on [`Pager`].
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer>
    for Pager<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::new(
            self.motion.as_ref(),
            &self.curve,
            self.children.len(),
            self.current,
        ))
    }

    fn children(&self) -> Vec<Tree> {
        self.children
            .iter()
            .map(|page| Tree::new(page as &dyn Widget<Message, Theme, Renderer>))
            .collect()
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children_custom(
            &self.children,
            |tree, page| page.diff(tree),
            |page| Tree::new(page as &dyn Widget<Message, Theme, Renderer>),
        );

        let state = tree.state.downcast_mut::<State>();

        // Pages may have been removed since the indices were recorded.
        let last = self.children.len().saturating_sub(1);
        state.switch.current = state.switch.current.min(last);
        state.switch.pending = state.switch.pending.map(|pending| pending.min(last));

        let current = self.current.min(last);
        let heading_to = state.switch.pending.unwrap_or(state.switch.current);

        if heading_to != current {
            state.switch.pending = Some(current);
        }

        state.retarget(self.motion.as_ref(), &self.curve);
    }

    fn size(&self) -> Size<Length> {
        Size {
            width: self.width,
            height: Length::Shrink,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &Limits) -> Node {
        let max_height = limits.max().height.min(self.max_height);
        // Inside a scroll the height is compressed: a page that fills it has
        // nothing to fill and is measured instead. `Limits::new` would drop
        // that and stretch the page to an unbounded height.
        let compression = Size::new(false, limits.compression().height);
        let page_count = self.children.len();

        let (camera, pending, sliding, locked) = {
            let state = tree.state.downcast_ref::<State>();
            (
                camera(state.position(), page_count),
                state.switch.pending,
                state.is_sliding(),
                state.locked,
            )
        };
        let visible = visible_indices(camera, pending, page_count);

        // The width is either known up front or the widest visible page,
        // measured unbounded. Each page is laid out once: a measured node is
        // reused when it already has the final width.
        let known_width = match self.width {
            Length::Fixed(width) => Some(width),
            Length::Shrink => None,
            _ => limits.max().width.is_finite().then_some(limits.max().width),
        };

        let mut nodes: [Option<(usize, Node)>; 3] = [None, None, None];
        let width = if let Some(width) = known_width {
            width
        } else {
            {
                let measure = Limits::with_compression(
                    Size::ZERO,
                    Size::new(f32::INFINITY, max_height),
                    compression,
                );
                let mut widest: f32 = 0.0;
                for (slot, i) in nodes.iter_mut().zip(laid_out_indices(&visible)) {
                    let node = self.children[i].layout(&mut tree.children[i], renderer, &measure);
                    let page_width = node.size().width;
                    if page_width.is_finite() {
                        widest = widest.max(page_width);
                    }
                    *slot = Some((i, node));
                }
                widest
            }
        };

        // A locked pager at rest holds the height its page arrived at: the
        // page is laid out within it, so a `Fill` page fills the held height
        // instead of the whole available one.
        let held_cap = locked
            .filter(|held| {
                self.lock_height && !sliding && held.page == camera.first && held.width == width
            })
            .map(|held| held.height);
        let child_limits = Limits::with_compression(
            Size::new(width, 0.0),
            Size::new(
                width,
                held_cap.map_or(max_height, |cap| cap.min(max_height)),
            ),
            compression,
        );
        for (slot, i) in nodes.iter_mut().zip(laid_out_indices(&visible)) {
            let reusable = held_cap.is_none()
                && slot
                    .as_ref()
                    .is_some_and(|(_, node)| node.size().width == width);
            if !reusable {
                *slot = Some((
                    i,
                    self.children[i].layout(&mut tree.children[i], renderer, &child_limits),
                ));
            }
        }

        let height_of = |index: usize| -> f32 {
            nodes
                .iter()
                .flatten()
                .find(|(i, _)| *i == index)
                .map_or(0.0, |(_, node)| node.size().height)
        };
        let lock = self.lock_height && page_count > 0;
        // A locked height outlives the page's own measurement, so the slide
        // leaves the page it started from at the height it was held at.
        let slide_height_of = |index: usize| -> f32 {
            locked
                .filter(|held| lock && held.page == index && held.width == width)
                .map_or_else(|| height_of(index), |held| held.height)
        };

        let mut held = None;
        let height = if lock && !sliding {
            let kept = held.insert(
                locked
                    .filter(|held| held.page == camera.first && held.width == width)
                    .unwrap_or(Locked {
                        page: camera.first,
                        width,
                        height: height_of(camera.first),
                    }),
            );
            kept.height.min(max_height)
        } else {
            lerp(
                slide_height_of(camera.first),
                slide_height_of(camera.second),
                camera.position.fract(),
            )
        };
        let top_aligned = held.is_some();

        // Pages are positioned by the slide itself, so every walk (operate,
        // events, overlays, draw) sees them where they really are.
        let offset_x = camera.position * width;
        let children = nodes
            .into_iter()
            .flatten()
            .map(|(i, node)| {
                let page_height = node.size().height;
                node.move_to(Point::new(
                    i as f32 * width - offset_x,
                    if top_aligned {
                        0.0
                    } else {
                        (height - page_height) / 2.0
                    },
                ))
            })
            .collect();

        let state = tree.state.downcast_mut::<State>();
        state.visible = visible;
        if lock {
            // Mid-slide the held height is kept: it is the departure height.
            state.locked = held.or(state.locked);
        } else {
            state.locked = None;
        }

        Node::with_children(Size { width, height }, children)
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        let bounds = layout.bounds();
        operation.container(self.id.as_ref(), bounds);
        crate::discovery::announce(operation, bounds, crate::discovery::Announcement::Clip);
        let visible = tree.state.downcast_ref::<State>().visible;
        operation.traverse(&mut |operation| {
            for (page, child_layout) in visible_pages(visible, layout) {
                self.children[page].operate(
                    &mut tree.children[page],
                    child_layout,
                    renderer,
                    operation,
                );
            }
        });
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        let redraw_now = match event {
            Event::Window(window::Event::RedrawRequested(now)) => Some(*now),
            _ => None,
        };

        let Tree {
            state,
            children: trees,
            ..
        } = tree;
        let State {
            contacts,
            switch,
            slide,
            visible,
            ..
        } = state.downcast_mut::<State>();

        // `iced_animate::widget::Host` has already advanced the clock for this
        // frame, so the arrival can simply be observed here. The pending page
        // must leave the layout (and `visible`) once it is current.
        if redraw_now.is_some()
            && !slide.is_animating()
            && let Some(next) = switch.pending.take()
        {
            switch.current = next;
            shell.invalidate_layout();
            shell.request_redraw();
        }

        let clip = layout.bounds().intersection(viewport).unwrap_or_default();
        let was_captured = shell.is_event_captured();
        let (event, cursor, pending_press) = contacts.route(event, cursor, clip);

        // Each page is a layer and keeps its own texture fresh.
        for (i, child_layout) in visible_pages(*visible, layout) {
            self.children[i].update(
                &mut trees[i],
                event,
                child_layout,
                cursor,
                renderer,
                clipboard,
                shell,
                &clip,
            );
        }
        if let Some(press) = pending_press
            && !was_captured
            && shell.is_event_captured()
        {
            contacts.claim(press);
        }
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        let clip = layout.bounds().intersection(viewport).unwrap_or_default();
        if !cursor.is_over(clip) {
            return mouse::Interaction::None;
        }
        let visible = tree.state.downcast_ref::<State>().visible;

        visible_pages(visible, layout)
            .map(|(i, child_layout)| {
                self.children[i].mouse_interaction(
                    &tree.children[i],
                    child_layout,
                    cursor,
                    &clip,
                    renderer,
                )
            })
            .max()
            .unwrap_or_default()
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        if self.children.is_empty() {
            return;
        }

        let state = tree.state.downcast_ref::<State>();
        let bounds = layout.bounds();
        let scale = renderer.scale_factor();

        // Every page is a layer: it records, snaps and composites itself,
        // and while it slides it moves only by its layout. The pager clips.
        let _ = (state, scale);
        // Outside the viewport it shows nothing: an empty clip is no
        // drawing, not the pager's whole box.
        let Some(visible_viewport) = bounds.intersection(viewport) else {
            return;
        };
        let cursor = crate::pointer::clipped_cursor(cursor, visible_viewport);
        renderer.with_layer(visible_viewport, |renderer| {
            for (i, child_layout) in visible_pages(state.visible, layout) {
                if child_layout
                    .bounds()
                    .intersection(&visible_viewport)
                    .is_none()
                {
                    continue;
                }
                self.children[i].draw(
                    &tree.children[i],
                    renderer,
                    theme,
                    style,
                    child_layout,
                    cursor,
                    &visible_viewport,
                );
            }
        });
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        let visible = tree.state.downcast_ref::<State>().visible;
        let bounds = layout.bounds();

        let mut overlays = Vec::new();
        // `visible` is ascending and layout children are emitted in that
        // order, so walking the children in index order pairs each visible
        // page with its own layout.
        let mut layouts = layout.children();

        for (i, (child, child_tree)) in self.children.iter_mut().zip(&mut tree.children).enumerate()
        {
            if !visible.contains(&Some(i)) {
                continue;
            }

            let Some(child_layout) = layouts.next() else {
                break;
            };

            // The page a switch is heading for may be laid out entirely
            // off-pager: it is not drawn, so it opens no overlay either.
            if !child_layout.bounds().intersects(&bounds) {
                continue;
            }

            if let Some(overlay) =
                child.overlay(child_tree, child_layout, renderer, viewport, translation)
            {
                overlays.push(overlay);
            }
        }

        if overlays.is_empty() {
            None
        } else {
            Some(overlay::Group::with_children(overlays).overlay())
        }
    }
}

impl<'a, Message, Theme, Renderer> From<Pager<'a, Message, Theme, Renderer>>
    for Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: 'a,
    Renderer: renderer::Renderer + SnapshotRenderer + 'a,
{
    fn from(pager: Pager<'a, Message, Theme, Renderer>) -> Self {
        Self::new(pager)
    }
}

// The harness is software-only (see `test_support`).
#[cfg(all(test, feature = "tiny-skia"))]
mod tests {
    use super::*;
    use crate::test_support::Harness;
    use iced::widget::text;
    use iced::widget::{button, column};
    use iced_animate::widget::shape;
    use iced_core::clipboard;
    use iced_core::time::Instant;
    use iced_core::{Color, Theme};
    use std::time::Duration;

    #[derive(Debug, Clone, PartialEq)]
    enum Message {
        A,
        B,
    }

    fn two_pages<'a>(motion: Option<&Motion>, current: usize) -> crate::Element<'a, Message> {
        let mut pager = Pager::new([
            column![button("a").on_press(Message::A)],
            column![button("b").on_press(Message::B)],
        ])
        .current(current);
        if let Some(motion) = motion {
            pager = pager.motion(motion.clone());
        }
        match motion {
            Some(motion) => motion.host(pager).into(),
            None => pager.into(),
        }
    }

    #[test]
    fn the_initial_current_page_is_honoured() {
        let mut harness = Harness::new(Size::new(300.0, 200.0), two_pages(None, 1));
        harness.click("b");
        assert_eq!(harness.into_messages(), vec![Message::B]);
    }

    /// Builds page 0, rebuilds with page 1 requested (which runs `diff`),
    /// drives `frames` redraws, then clicks where page 1's button sits and
    /// returns the messages produced.
    fn switch_then_click(motion: Option<&Motion>, frames: u64) -> Vec<Message> {
        let size = Size::new(300.0, 200.0);
        // The switch is declared at `start`, so the frames below are the
        // first 16 ms steps of the slide whatever the build costs.
        let start = Instant::now();
        if let Some(motion) = motion {
            iced_animate::testing::declare_at(motion, Some(start));
        }
        let mut harness = Harness::new(size, two_pages(motion, 0)).rebuild(two_pages(motion, 1));
        for frame in 1..=frames {
            harness.redraw(start + Duration::from_millis(16 * frame));
        }
        // Page 1's button is laid out at the page's top-left; after the
        // slide the page sits at x = 0.
        harness.click_at(Point::new(12.0, 12.0));
        harness.into_messages()
    }

    #[test]
    fn without_an_engine_the_switch_is_immediate() {
        assert_eq!(switch_then_click(None, 1), vec![Message::B]);
    }

    #[test]
    fn with_an_engine_the_slide_settles_and_clicks_land_on_the_new_page() {
        let motion = Motion::new();
        assert_eq!(switch_then_click(Some(&motion), 120), vec![Message::B]);
    }

    #[test]
    fn mid_slide_the_outgoing_page_is_still_where_it_is_drawn() {
        let motion = Motion::new();
        // One frame (16 ms) in, page 0 has moved only a few pixels: its
        // button is still under the cursor and gets the click. Hit-testing follows the
        // drawn position.
        assert_eq!(switch_then_click(Some(&motion), 1), vec![Message::A]);
    }

    type TestPager<'a> = Pager<'a, (), Theme, crate::Renderer>;

    fn pages<'a>(n: usize) -> Vec<crate::Element<'a, ()>> {
        (0..n).map(|i| text(i).into()).collect()
    }

    fn state(tree: &Tree) -> &State {
        tree.state.downcast_ref::<State>()
    }

    fn tree_of(pager: &TestPager<'_>) -> Tree {
        Tree::new(pager as &dyn Widget<(), Theme, crate::Renderer>)
    }

    fn limits(width: f32, height: f32) -> Limits {
        Limits::new(Size::ZERO, Size::new(width, height))
    }

    fn viewport() -> Rectangle {
        Rectangle::with_size(Size::new(300.0, 200.0))
    }

    #[test]
    fn visible_indices_are_ascending_in_range_and_deduplicated() {
        let cam = |first, second| Camera {
            first,
            second,
            position: first as f32,
        };
        assert_eq!(
            visible_indices(cam(2, 2), Some(0), 3),
            [Some(0), Some(2), None]
        );
        assert_eq!(
            visible_indices(cam(0, 1), Some(1), 3),
            [Some(0), Some(1), None]
        );
        assert_eq!(
            visible_indices(cam(1, 2), Some(0), 3),
            [Some(0), Some(1), Some(2)]
        );
        assert_eq!(
            visible_indices(cam(0, 0), Some(9), 3),
            [Some(0), None, None]
        );
        assert_eq!(visible_indices(cam(0, 0), None, 0), [None, None, None]);
    }

    #[test]
    fn current_is_clamped_to_the_page_count() {
        let tree = tree_of(&Pager::new(pages(2)).current(7));
        assert_eq!(state(&tree).switch.current, 1);
        let tree = tree_of(&Pager::new(pages(0)).current(3));
        assert_eq!(state(&tree).switch.current, 0);
    }

    #[test]
    fn removing_pages_while_the_last_is_current_does_not_panic() {
        let three: TestPager<'_> = Pager::new(pages(3)).current(2);
        let mut tree = tree_of(&three);
        assert_eq!(state(&tree).switch.current, 2);

        // Rebuild with fewer pages and a different current index: the stale
        // `current` must be clamped before it indexes the page list.
        let two: TestPager<'_> = Pager::new(pages(2)).current(0);
        two.diff(&mut tree);
        assert_eq!(state(&tree).switch.current, 1);
        assert_eq!(state(&tree).switch.pending, Some(0));
    }

    #[test]
    fn the_slide_track_survives_idle_rebuilds() {
        let motion = Motion::new();
        let build = |current: usize| -> TestPager<'_> {
            Pager::new(pages(2)).current(current).motion(motion.clone())
        };

        let start = Instant::now();
        iced_animate::testing::declare_at(&motion, Some(start));
        let mut tree = tree_of(&build(0));
        build(1).diff(&mut tree);

        let _ = motion.tick(start);
        for frame in 1..=200 {
            let _ = motion.tick(start + Duration::from_millis(16 * frame));
        }
        assert!(!state(&tree).is_sliding(), "the first slide has settled");

        // Four idle rebuilds with garbage collection in between.
        for _ in 0..4 {
            motion.end_build();
            build(1).diff(&mut tree);
            motion.collect();
        }

        // Switching again must still slide rather than jump. Declared at
        // frame 201, so frames 202 and 203 are 16 and 32 ms into it.
        iced_animate::testing::declare_at(&motion, Some(start + Duration::from_millis(16 * 201)));
        build(0).diff(&mut tree);
        let _ = motion.tick(start + Duration::from_millis(16 * 202));
        let _ = motion.tick(start + Duration::from_millis(16 * 203));
        let position = state(&tree).position();
        assert!(
            position > 0.0 && position < 1.0,
            "still sliding after idle rebuilds: {position}"
        );
    }

    #[test]
    fn a_custom_curve_is_used_for_the_slide() {
        use iced_animate::curves::SMOOTH;
        let motion = Motion::new();
        let mut tree = tree_of(&Pager::new(pages(2)).motion(motion.clone()).curve(SMOOTH));
        Pager::new(pages(2))
            .current(1)
            .motion(motion.clone())
            .curve(SMOOTH)
            .diff(&mut tree);
        let start = Instant::now();
        let _ = motion.tick(start);
        let _ = motion.tick(start + Duration::from_millis(16));
        let position = state(&tree).position();
        assert!(
            position > 0.0 && position < 1.0,
            "sliding under SMOOTH: {position}"
        );
    }

    #[test]
    fn a_switch_lays_out_the_target_page_so_operations_reach_it() {
        let motion = Motion::new();
        let build = |current: usize| -> TestPager<'_> {
            Pager::new(pages(3)).current(current).motion(motion.clone())
        };
        let renderer = crate::testing::headless_tiny_skia();
        let mut tree = tree_of(&build(0));
        let mut pager = build(2);
        pager.diff(&mut tree);
        let node = pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        assert!(
            state(&tree).visible.contains(&Some(2)),
            "the pending page is laid out: {:?}",
            state(&tree).visible
        );
        assert_eq!(node.children().len(), 2, "the current page and the target");
    }

    #[test]
    fn visible_is_ascending_so_layout_children_pair_with_indices_backwards_too() {
        let motion = Motion::new();
        let build = |current: usize| -> TestPager<'_> {
            Pager::new(pages(3)).current(current).motion(motion.clone())
        };
        let renderer = crate::testing::headless_tiny_skia();
        let mut tree = tree_of(&build(2));
        let mut pager = build(0);
        pager.diff(&mut tree);
        let node = pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));

        assert_eq!(state(&tree).visible, [Some(0), Some(2), None]);
        let layout = Layout::new(&node);
        let pairs: Vec<(usize, f32)> = visible_pages(state(&tree).visible, layout)
            .map(|(i, l)| (i, l.bounds().x))
            .collect();
        // Page 0 sits two page-widths to the left of page 2.
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].0, 0);
        assert_eq!(pairs[1].0, 2);
        assert!((pairs[1].1 - pairs[0].1 - 600.0).abs() < 1e-3, "{pairs:?}");
    }

    #[test]
    fn arriving_invalidates_the_layout_once() {
        let motion = Motion::new();
        let build = |current: usize| -> TestPager<'_> {
            Pager::new(pages(2)).current(current).motion(motion.clone())
        };
        let renderer = crate::testing::headless_tiny_skia();
        let mut tree = tree_of(&build(0));
        let mut pager = build(1);
        pager.diff(&mut tree);
        let start = Instant::now();
        let _ = motion.tick(start);
        for frame in 1..=200 {
            let _ = motion.tick(start + Duration::from_millis(16 * frame));
        }
        assert!(!state(&tree).is_sliding());

        let node = pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        let mut messages: Vec<()> = Vec::new();
        let mut shell = Shell::new(&mut messages);
        pager.update(
            &mut tree,
            &Event::Window(window::Event::RedrawRequested(start)),
            Layout::new(&node),
            mouse::Cursor::Unavailable,
            &renderer,
            &mut clipboard::Null,
            &mut shell,
            &viewport(),
        );
        assert_eq!(state(&tree).switch.current, 1);
        assert!(
            shell.is_layout_invalid(),
            "the pending page must leave the layout"
        );
    }

    #[test]
    fn a_non_redraw_event_does_not_commit_the_switch() {
        let renderer = crate::testing::headless_tiny_skia();
        let mut tree = tree_of(&Pager::new(pages(2)));
        let mut pager: TestPager<'_> = Pager::new(pages(2)).current(1);
        pager.diff(&mut tree);
        assert_eq!(state(&tree).switch.pending, Some(1));
        let node = pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        let mut messages: Vec<()> = Vec::new();
        let mut shell = Shell::new(&mut messages);
        pager.update(
            &mut tree,
            &Event::Mouse(mouse::Event::CursorMoved {
                position: Point::ORIGIN,
            }),
            Layout::new(&node),
            mouse::Cursor::Unavailable,
            &renderer,
            &mut clipboard::Null,
            &mut shell,
            &viewport(),
        );
        assert_eq!(
            state(&tree).switch.pending,
            Some(1),
            "only a redraw commits the switch"
        );
    }

    #[test]
    fn a_slide_records_each_visible_page_once() {
        let motion = Motion::new();
        let build = |current: usize| -> TestPager<'_> {
            Pager::new(pages(2)).current(current).motion(motion.clone())
        };
        let mut renderer = crate::testing::headless_tiny_skia();
        let mut tree = tree_of(&build(0));
        let mut pager = build(1);
        pager.diff(&mut tree);

        let start = Instant::now();
        let _ = motion.tick(start);
        let style = renderer::Style {
            text_color: Color::BLACK,
        };
        let mut frame = 0;
        loop {
            frame += 1;
            assert!(frame < 600, "the slide never settled");
            let now = start + Duration::from_millis(16 * frame);
            let _ = motion.tick(now);
            let node = pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));
            let mut messages: Vec<()> = Vec::new();
            let mut shell = Shell::new(&mut messages);
            pager.update(
                &mut tree,
                &Event::Window(window::Event::RedrawRequested(now)),
                Layout::new(&node),
                mouse::Cursor::Unavailable,
                &renderer,
                &mut clipboard::Null,
                &mut shell,
                &viewport(),
            );
            iced_core::Renderer::reset(&mut renderer, viewport());
            pager.draw(
                &tree,
                &mut renderer,
                &Theme::Light,
                &style,
                Layout::new(&node),
                mouse::Cursor::Unavailable,
                &viewport(),
            );
            if !state(&tree).is_sliding() {
                break;
            }
        }
        // Each page is a layer: recorded once when the slide starts moving
        // it, composited from there all slide long.
        let counts: Vec<u64> = tree
            .children
            .iter()
            .map(|page| crate::cached::record_count(page).expect("a page is a layer"))
            .collect();
        assert_eq!(
            counts,
            vec![1, 1],
            "each page is recorded exactly once per slide"
        );
    }

    #[test]
    fn max_height_and_unbounded_width_are_handled() {
        let renderer = crate::testing::headless_tiny_skia();
        let mut pager: TestPager<'_> = Pager::new(pages(2)).max_height(5.0);
        let mut tree = tree_of(&pager);
        let node = pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        assert!(node.size().height <= 5.0, "clamped: {}", node.size().height);

        let node = pager.layout(&mut tree, &renderer, &limits(f32::INFINITY, 200.0));
        assert!(
            node.size().width.is_finite() && node.size().width > 0.0,
            "{:?}",
            node.size()
        );
    }

    fn filling_pages<'a>() -> Vec<crate::Element<'a, ()>> {
        (0..2)
            .map(|i| iced::widget::container(text(i)).height(Length::Fill).into())
            .collect()
    }

    /// Inside a vertical scroll the height is unbounded and compressed, the
    /// way iced's scrollable hands it down: a page that fills its height has
    /// nothing to fill and must be measured, not stretched to infinity —
    /// an infinite pager makes the whole scrolled content infinite.
    #[test]
    fn a_filling_page_inside_a_vertical_scroll_keeps_a_finite_height() {
        let renderer = crate::testing::headless_tiny_skia();
        let mut pager: TestPager<'_> = Pager::new(filling_pages()).width(300.0);
        let mut tree = tree_of(&pager);
        let scrolling = Limits::with_compression(
            Size::ZERO,
            Size::new(300.0, f32::INFINITY),
            Size::new(false, true),
        );

        let node = pager.layout(&mut tree, &renderer, &scrolling);

        assert!(
            node.size().height.is_finite() && node.size().height > 0.0,
            "{:?}",
            node.size()
        );
    }

    /// Outside a scroll nothing is compressed: a filling page still takes
    /// the height it is given.
    #[test]
    fn a_filling_page_outside_a_scroll_still_fills() {
        let renderer = crate::testing::headless_tiny_skia();
        let mut pager: TestPager<'_> = Pager::new(filling_pages()).width(300.0);
        let mut tree = tree_of(&pager);

        let node = pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));

        assert_eq!(node.size().height, 200.0);
    }

    /// A page whose height is set from outside the tree, so a test can grow
    /// it between layouts.
    fn growable_pages<'a>(heights: &[f32]) -> Vec<crate::Element<'a, ()>> {
        heights
            .iter()
            .map(|h| shape().width(40.0).height(*h).fill(Color::BLACK).into())
            .collect()
    }

    fn settle(motion: &Motion, tree: &Tree, start: Instant) {
        let _ = motion.tick(start);
        for frame in 1..=200 {
            let _ = motion.tick(start + Duration::from_millis(16 * frame));
        }
        assert!(!state(tree).is_sliding());
    }

    #[test]
    fn lock_height_keeps_the_arrived_height_when_the_page_grows() {
        let renderer = crate::testing::headless_tiny_skia();

        for (lock, expected) in [(true, 50.0), (false, 80.0)] {
            let motion = Motion::new();
            let build = |heights: &[f32], current: usize, lock: bool| -> TestPager<'static> {
                Pager::new(growable_pages(heights))
                    .width(300.0)
                    .current(current)
                    .motion(motion.clone())
                    .lock_height(lock)
            };
            let mut tree = tree_of(&build(&[10.0, 50.0], 0, lock));
            let mut pager = build(&[10.0, 50.0], 1, lock);
            pager.diff(&mut tree);
            settle(&motion, &tree, Instant::now());
            let node = pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));
            assert_eq!(node.size().height, 50.0, "arrived");

            // The page grows after arrival.
            let mut grown = build(&[10.0, 80.0], 1, lock);
            grown.diff(&mut tree);
            let node = grown.layout(&mut tree, &renderer, &limits(300.0, 200.0));
            assert_eq!(node.size().height, expected, "lock = {lock}");
        }
    }

    #[test]
    fn lock_height_interpolates_from_the_held_height_and_remeasures_on_the_next_switch() {
        let renderer = crate::testing::headless_tiny_skia();
        let motion = Motion::new();
        let build = |heights: &[f32], current: usize| -> TestPager<'static> {
            Pager::new(growable_pages(heights))
                .width(300.0)
                .current(current)
                .motion(motion.clone())
                .lock_height(true)
        };

        let mut tree = tree_of(&build(&[10.0, 50.0], 0));
        build(&[10.0, 50.0], 0).layout(&mut tree, &renderer, &limits(300.0, 200.0));

        // Page 0 grows, then a switch starts: it departs from the held 10.
        let mut pager = build(&[40.0, 50.0], 1);
        pager.diff(&mut tree);
        let start = Instant::now();
        let _ = motion.tick(start);
        let _ = motion.tick(start + Duration::from_millis(16));
        let node = pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        let height = node.size().height;
        assert!((10.0..50.0).contains(&height), "interpolating: {height}");

        settle(&motion, &tree, start + Duration::from_millis(32));
        let node = pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        assert_eq!(node.size().height, 50.0);

        // Back to page 0: measured again (now 40), not the stale 10.
        let mut back = build(&[40.0, 50.0], 0);
        back.diff(&mut tree);
        settle(&motion, &tree, start + Duration::from_secs(10));
        let node = back.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        assert_eq!(node.size().height, 40.0);
    }

    #[test]
    fn lock_height_is_remeasured_when_the_width_changes() {
        let renderer = crate::testing::headless_tiny_skia();
        let mut pager: TestPager<'_> = Pager::new(growable_pages(&[10.0, 20.0])).lock_height(true);
        let mut tree = tree_of(&pager);
        pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        assert_eq!(state(&tree).locked.map(|l| l.width), Some(300.0));
        pager.layout(&mut tree, &renderer, &limits(200.0, 200.0));
        assert_eq!(state(&tree).locked.map(|l| l.width), Some(200.0));
    }

    /// Locked pager over `heights`, no engine (a switch arrives at once),
    /// laid out `width` wide with `available` height.
    fn locked_height(
        tree: &mut Tree,
        heights: &[f32],
        current: usize,
        lock: bool,
        (width, available): (f32, f32),
    ) -> f32 {
        let renderer = crate::testing::headless_tiny_skia();
        let mut pager: TestPager<'static> = Pager::new(growable_pages(heights))
            .current(current)
            .lock_height(lock);
        pager.diff(tree);
        pager
            .layout(tree, &renderer, &limits(width, available))
            .size()
            .height
    }

    fn fresh_tree(heights: &[f32], current: usize) -> Tree {
        tree_of(&Pager::new(growable_pages(heights)).current(current))
    }

    /// [`locked_height`] locked, 300 wide with 200 available.
    fn at_rest(tree: &mut Tree, heights: &[f32], current: usize) -> f32 {
        locked_height(tree, heights, current, true, (300.0, 200.0))
    }

    /// The record is taken by the first layout at rest, not only by a slide.
    #[test]
    fn lock_height_is_taken_by_the_first_layout_at_rest() {
        let mut tree = fresh_tree(&[30.0], 0);
        assert_eq!(at_rest(&mut tree, &[30.0], 0), 30.0);
        let held = state(&tree).locked.expect("held");
        assert_eq!((held.page, held.width, held.height), (0, 300.0, 30.0));
        assert_eq!(at_rest(&mut tree, &[60.0], 0), 30.0);
    }

    #[test]
    fn lock_height_keeps_the_held_height_when_the_page_shrinks() {
        let mut tree = fresh_tree(&[50.0], 0);
        assert_eq!(at_rest(&mut tree, &[50.0], 0), 50.0);
        assert_eq!(at_rest(&mut tree, &[20.0], 0), 50.0);
    }

    /// The available height cuts the held height without measuring again:
    /// with more room the held height comes back, not the page's new one.
    #[test]
    fn lock_height_is_cut_to_the_available_height_and_comes_back() {
        let mut tree = fresh_tree(&[50.0], 0);
        assert_eq!(at_rest(&mut tree, &[50.0], 0), 50.0);
        let cut = locked_height(&mut tree, &[80.0], 0, true, (300.0, 30.0));
        assert_eq!(cut, 30.0);
        assert_eq!(state(&tree).locked.map(|held| held.height), Some(50.0));
        assert_eq!(at_rest(&mut tree, &[80.0], 0), 50.0);
    }

    /// A different width takes the record again: the page's current height,
    /// not only the new width.
    #[test]
    fn lock_height_takes_the_current_height_when_the_width_changes() {
        let mut tree = fresh_tree(&[10.0], 0);
        assert_eq!(at_rest(&mut tree, &[10.0], 0), 10.0);
        assert_eq!(at_rest(&mut tree, &[40.0], 0), 10.0);
        let narrower = locked_height(&mut tree, &[40.0], 0, true, (200.0, 200.0));
        assert_eq!(narrower, 40.0);
        // Back to the first width: a change again, so measured again.
        assert_eq!(at_rest(&mut tree, &[25.0], 0), 25.0);
    }

    /// Without an engine a switch arrives at once: the next layout takes
    /// the new page's height.
    #[test]
    fn lock_height_is_taken_again_when_a_switch_arrives_without_an_engine() {
        let mut tree = fresh_tree(&[10.0, 50.0], 0);
        assert_eq!(at_rest(&mut tree, &[10.0, 50.0], 0), 10.0);
        assert_eq!(at_rest(&mut tree, &[10.0, 50.0], 1), 50.0);
        assert_eq!(state(&tree).locked.map(|held| held.page), Some(1));
    }

    /// Removing pages so that the shown page changes takes the record again.
    #[test]
    fn lock_height_is_taken_again_when_removed_pages_change_the_shown_page() {
        let mut tree = fresh_tree(&[10.0, 50.0], 1);
        assert_eq!(at_rest(&mut tree, &[10.0, 50.0], 1), 50.0);
        assert_eq!(at_rest(&mut tree, &[10.0], 1), 10.0);
        assert_eq!(state(&tree).locked.map(|held| held.page), Some(0));
    }

    /// Turning the lock off drops the record at the next layout; turning it
    /// back on takes a new one from the page as it is then.
    #[test]
    fn lock_height_off_then_on_takes_a_new_record() {
        let mut tree = fresh_tree(&[10.0], 0);
        assert_eq!(at_rest(&mut tree, &[10.0], 0), 10.0);
        let unlocked = locked_height(&mut tree, &[40.0], 0, false, (300.0, 200.0));
        assert_eq!(unlocked, 40.0);
        assert!(state(&tree).locked.is_none());
        assert_eq!(at_rest(&mut tree, &[40.0], 0), 40.0);
        assert_eq!(at_rest(&mut tree, &[70.0], 0), 40.0);
    }

    #[test]
    fn lock_height_is_dropped_by_a_pager_with_no_pages() {
        let mut tree = fresh_tree(&[10.0], 0);
        assert_eq!(at_rest(&mut tree, &[10.0], 0), 10.0);
        assert_eq!(at_rest(&mut tree, &[], 0), 0.0);
        assert!(state(&tree).locked.is_none());
        assert_eq!(at_rest(&mut tree, &[40.0], 0), 40.0);
    }

    /// Mid-slide the record is unchanged; a slide that turns back and rests
    /// on the held page, never having rested on the other, keeps it.
    #[test]
    fn lock_height_survives_a_slide_that_turns_back_to_the_held_page() {
        let renderer = crate::testing::headless_tiny_skia();
        let motion = Motion::new();
        let build = |heights: &[f32], current: usize| -> TestPager<'static> {
            Pager::new(growable_pages(heights))
                .width(300.0)
                .current(current)
                .motion(motion.clone())
                .lock_height(true)
        };
        let mut tree = tree_of(&build(&[10.0, 50.0], 0));
        let node = build(&[10.0, 50.0], 0).layout(&mut tree, &renderer, &limits(300.0, 200.0));
        assert_eq!(node.size().height, 10.0);

        // Page 0 grows, a switch to page 1 starts and is under way.
        let mut away = build(&[40.0, 50.0], 1);
        away.diff(&mut tree);
        let start = Instant::now();
        let _ = motion.tick(start);
        let _ = motion.tick(start + Duration::from_millis(16));
        let _ = motion.tick(start + Duration::from_millis(32));
        assert!(state(&tree).is_sliding());
        let _ = away.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        let held = state(&tree).locked.expect("held");
        assert_eq!((held.page, held.height), (0, 10.0), "unchanged mid-slide");

        // It turns back to page 0 and comes to rest there.
        let mut back = build(&[40.0, 50.0], 0);
        back.diff(&mut tree);
        settle(&motion, &tree, start + Duration::from_millis(48));
        let node = back.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        assert_eq!(node.size().height, 10.0, "the record is kept, not 40");
    }

    /// A new widget tree state (the pager replaced in the view) starts
    /// without a record.
    #[test]
    fn lock_height_starts_afresh_with_a_new_tree() {
        let mut tree = fresh_tree(&[10.0], 0);
        assert_eq!(at_rest(&mut tree, &[10.0], 0), 10.0);
        let mut replaced = fresh_tree(&[40.0], 0);
        assert!(state(&replaced).locked.is_none());
        assert_eq!(at_rest(&mut replaced, &[40.0], 0), 40.0);
    }

    #[test]
    fn lock_height_off_holds_nothing() {
        let renderer = crate::testing::headless_tiny_skia();
        let mut pager: TestPager<'_> = Pager::new(pages(2));
        let mut tree = tree_of(&pager);
        pager.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        assert!(state(&tree).locked.is_none());
    }

    #[test]
    fn lock_height_makes_a_filling_page_fill_the_held_height() {
        let renderer = crate::testing::headless_tiny_skia();
        let build = |filling: bool| -> TestPager<'static> {
            let page: crate::Element<'static, ()> = if filling {
                iced::widget::container(text("e"))
                    .height(Length::Fill)
                    .into()
            } else {
                shape().width(40.0).height(70.0).fill(Color::BLACK).into()
            };
            Pager::new([page]).width(300.0).lock_height(true)
        };

        let mut tree = tree_of(&build(false));
        let node = build(false).layout(&mut tree, &renderer, &limits(300.0, 500.0));
        assert_eq!(node.size().height, 70.0, "arrived at the content height");

        // The same page is swapped for one that fills: it takes 70, not 500.
        let mut filling = build(true);
        filling.diff(&mut tree);
        let node = filling.layout(&mut tree, &renderer, &limits(300.0, 500.0));
        assert_eq!(node.size().height, 70.0);
        assert_eq!(node.children()[0].size().height, 70.0);
    }

    #[test]
    fn shrink_takes_the_width_of_the_visible_page() {
        let renderer = crate::testing::headless_tiny_skia();
        let squares = || -> Vec<crate::Element<'static, ()>> {
            vec![
                shape().width(40.0).height(10.0).fill(Color::BLACK).into(),
                shape().width(90.0).height(10.0).fill(Color::BLACK).into(),
            ]
        };
        let mut narrow: TestPager<'_> = Pager::new(squares()).width(Length::Shrink);
        let mut tree = tree_of(&narrow);
        let node = narrow.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        assert_eq!(node.size().width, 40.0, "page 0 is the only visible page");
        assert_eq!(
            narrow.size().width,
            Length::Shrink,
            "reported to the parent as well"
        );

        let mut wide: TestPager<'_> = Pager::new(squares()).width(Length::Shrink).current(1);
        let mut tree = tree_of(&wide);
        let node = wide.layout(&mut tree, &renderer, &limits(300.0, 200.0));
        assert_eq!(node.size().width, 90.0);
    }

    #[test]
    fn an_empty_pager_lays_out_and_draws_nothing() {
        let mut harness = Harness::new(
            Size::new(300.0, 200.0),
            Pager::<'_, ()>::new(Vec::<crate::Element<'_, ()>>::new()),
        );
        harness.frame(Instant::now());
    }
}
