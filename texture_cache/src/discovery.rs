//! Universal culled discovery for [`Layer`](crate::Layer): finding a layer's
//! visible members without drawing what is out of view, working directly with
//! stock `iced::widget::*` and third-party widgets without any custom widget
//! forks or reporting trait.
//!
//! - *The walk* ([`discover`]): a standard `Widget::operate` walk over the
//!   layer's content (no drawing, no text shaping, no canvas generation). It
//!   observes standard `Operation::scrollable` scopes (clip bounds and scroll
//!   offset), `Operation::container` / leaf layout bounds, luminate's own
//!   clipping containers ([`Announcement::Clip`]), and nested candidate member
//!   [`Layer`](crate::Layer)s ([`Announcement::Layer`]). Every stock and
//!   third-party container traverses naturally.
//! - *Selection* ([`Culling::new`]): a candidate member is selected when it is
//!   reachable through its ancestor scroll/clip scopes and either a visible
//!   reader demands its publication or its transformed footprint — its own
//!   extent and its members', recursively, grown by their reach — meets the
//!   part of the layer in view. The culled viewport is that visible region,
//!   widened by each selected candidate's box mapped back through its scroll
//!   scopes, expanded by a small rounding margin and cut to the layer's box.
//! - *Refresh* ([`still_covers`]): whenever the visible region inside the
//!   layer's box leaves the last culled viewport (so any clip opened by a
//!   stock `Scrollable` or clipping container under the culled viewport is
//!   re-evaluated for the new view), or a newly visible candidate falls
//!   outside it, or the walk observes any layout/scroll/structure/transform
//!   change, the layer runs a fresh culled pass.
//! - *The safety check* ([`with_pass`], [`note_join`]): every member joining
//!   during a culled pass must be a known candidate from the walk, joining in
//!   increasing candidate order and at its predicted scroll translation. Any
//!   unexpected translation (e.g. a custom widget shifting children without
//!   `Operation::scrollable`) marks the pass unsound and falls back to a full
//!   traversal.
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use iced_animate::transform::Matrix3d;
use iced_core::widget::Operation;
use iced_core::{Rectangle, Transformation, Vector};

use crate::clip::ClipPolygon;
use crate::node::{Node, NodeId, matrix_of};

/// What luminate's own widgets announce during `Widget::operate`.
#[derive(Debug)]
pub(crate) enum Announcement {
    /// A layer: a member of the layer walking, whose content is its own.
    Layer(Rc<Node>),
    /// A luminate container (`Stack::clip(true)`, `Pager`)
    /// that clips its children to its layout bounds.
    Clip,
    /// An explicit state token (such as a fixed-layout `Pager`'s slide offset) that
    /// refreshes discovery when it changes.
    Token(u64),
}

/// Announces `announcement` at `bounds` through `Operation::custom`.
pub(crate) fn announce(
    operation: &mut dyn Operation,
    bounds: Rectangle,
    announcement: Announcement,
) {
    let mut announcement = announcement;
    operation.custom(None, bounds, &mut announcement as &mut dyn Any);
}

/// One ancestor clip/translation scope (a stock `Scrollable`, or a clipping
/// `Stack`, or `Pager`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Scope {
    /// The clip rectangle in the scope's own coordinate space.
    pub(crate) clip: Rectangle,
    /// The translation applied to children inside the scope (negative scroll
    /// offset for a `Scrollable`, zero for a pure clip).
    pub(crate) translation: Vector,
}

/// A layer found in a walk: a candidate member of the layer walking.
#[derive(Debug, Clone)]
pub(crate) struct Candidate {
    pub(crate) node: Rc<Node>,
    /// A named reader needs this member (or a descendant) to publish its
    /// completed frame.
    needed_by_reader: bool,
    /// Its layout bounds in its innermost scope's coordinate space.
    pub(crate) bounds: Rectangle,
    /// Ancestor scroll/clip scopes on the way to it, outermost first.
    pub(crate) scopes: Vec<Scope>,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.node, &other.node)
            && self.needed_by_reader == other.needed_by_reader
            && self.bounds == other.bounds
            && self.scopes == other.scopes
    }
}

impl Candidate {
    /// The net translation its ancestor scopes apply.
    fn translation(&self) -> Vector {
        self.scopes
            .iter()
            .fold(Vector::ZERO, |sum, scope| sum + scope.translation)
    }

    /// The box in the walking layer's space that must intersect a culled
    /// viewport for the containers on the way to draw this candidate.
    fn required_box(&self) -> Rectangle {
        let mut rect = self.bounds;
        for scope in self.scopes.iter().rev() {
            rect = rect + scope.translation;
            rect = cut(scope.clip, rect).unwrap_or(scope.clip);
        }
        rect
    }
}

/// What a walk of a layer's content found.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Discovery {
    /// The layer's layout bounds when walked.
    pub(crate) bounds: Rectangle,
    /// Its candidate members, in operation/drawing order.
    pub(crate) candidates: Vec<Candidate>,
    /// Hash of all container/leaf layout bounds, scrollable offsets, and
    /// explicit state tokens observed during the walk: any layout or scroll
    /// change updates this hash and refreshes culled passes.
    pub(crate) state: u64,
    /// Where each candidate shows now, as far as its walk could tell
    /// ([`Node::walked`](crate::node::Node::walked)), hashed in order: a
    /// member moved into or out of view by its own transform alone changes
    /// this hash, refreshing selection.
    pub(crate) shown: u64,
}

thread_local! {
    /// The candidates of the walk running (`Operation` must be `Send`; a
    /// node is not).
    static FOUND: RefCell<Vec<Candidate>> = const { RefCell::new(Vec::new()) };
    /// The passes of the drawing running, innermost last.
    static STACK: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
}

/// The `Widget::operate` walk: observes standard iced widgets and luminate
/// announcements without requiring custom container forks.
#[derive(Debug, Default)]
struct Walk {
    scopes: Vec<Scope>,
    pending: Pending,
    state: std::collections::hash_map::DefaultHasher,
}

#[derive(Debug, Default)]
enum Pending {
    #[default]
    None,
    Scope(Scope),
    Layer,
}

impl Walk {
    fn hash_rect(&mut self, tag: u8, rect: Rectangle) {
        self.state.write_u8(tag);
        for value in [rect.x, rect.y, rect.width, rect.height] {
            self.state.write_u32(value.to_bits());
        }
    }
}

impl Operation for Walk {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        match std::mem::take(&mut self.pending) {
            // A member layer: its content is its own.
            Pending::Layer => {}
            Pending::Scope(scope) => {
                self.scopes.push(scope);
                operate(self);
                let _ = self.scopes.pop();
            }
            Pending::None => {
                operate(self);
            }
        }
    }

    fn container(&mut self, _id: Option<&iced_core::widget::Id>, bounds: Rectangle) {
        self.pending = Pending::None;
        self.hash_rect(0, bounds);
    }

    fn scrollable(
        &mut self,
        _id: Option<&iced_core::widget::Id>,
        bounds: Rectangle,
        content_bounds: Rectangle,
        translation: Vector,
        _state: &mut dyn iced_core::widget::operation::Scrollable,
    ) {
        self.hash_rect(1, bounds);
        self.hash_rect(2, content_bounds);
        self.state.write_u32(translation.x.to_bits());
        self.state.write_u32(translation.y.to_bits());
        self.pending = Pending::Scope(Scope {
            clip: bounds,
            translation: -translation,
        });
    }

    fn focusable(
        &mut self,
        _id: Option<&iced_core::widget::Id>,
        bounds: Rectangle,
        _state: &mut dyn iced_core::widget::operation::Focusable,
    ) {
        self.pending = Pending::None;
        self.hash_rect(3, bounds);
    }

    fn text_input(
        &mut self,
        _id: Option<&iced_core::widget::Id>,
        bounds: Rectangle,
        _state: &mut dyn iced_core::widget::operation::TextInput,
    ) {
        self.pending = Pending::None;
        self.hash_rect(4, bounds);
    }

    fn text(&mut self, _id: Option<&iced_core::widget::Id>, bounds: Rectangle, _text: &str) {
        self.pending = Pending::None;
        self.hash_rect(5, bounds);
    }

    fn custom(
        &mut self,
        _id: Option<&iced_core::widget::Id>,
        bounds: Rectangle,
        state: &mut dyn Any,
    ) {
        let Some(announcement) = state.downcast_mut::<Announcement>() else {
            return;
        };
        match announcement {
            Announcement::Layer(node) => {
                FOUND.with(|found| {
                    found.borrow_mut().push(Candidate {
                        node: Rc::clone(node),
                        needed_by_reader: false,
                        bounds,
                        scopes: self.scopes.clone(),
                    });
                });
                self.pending = Pending::Layer;
            }
            Announcement::Clip => {
                self.hash_rect(6, bounds);
                self.pending = Pending::Scope(Scope {
                    clip: bounds,
                    translation: Vector::ZERO,
                });
            }
            Announcement::Token(token) => {
                self.state.write_u8(7);
                self.state.write_u64(*token);
            }
        }
    }
}

/// Walks a layer's content (`walk` runs the operation over it).
pub(crate) fn discover(
    renderer: &impl crate::SnapshotRenderer,
    bounds: Rectangle,
    walk: impl FnOnce(&mut dyn Operation),
) -> Discovery {
    struct RestoreFound(Vec<Candidate>);
    impl Drop for RestoreFound {
        fn drop(&mut self) {
            let outer = std::mem::take(&mut self.0);
            let _ = FOUND.try_with(|found| *found.borrow_mut() = outer);
        }
    }
    let outer = FOUND.with(|found| std::mem::take(&mut *found.borrow_mut()));
    let mut restore = RestoreFound(outer);
    let mut operation = Walk::default();
    walk(&mut operation);
    let outer = std::mem::take(&mut restore.0);
    let mut candidates = FOUND.with(|found| std::mem::replace(&mut *found.borrow_mut(), outer));
    std::mem::forget(restore);
    // A named source can contribute to a visible pane outside its own viewport.
    // Include its path while a reader is interested so the next boundary sees
    // the same completed placement as a full traversal. Reader removal changes
    // the discovery result and lets the next pass drop that path again.
    let mut demands = None;
    for candidate in &mut candidates {
        let own = candidate.node.own.borrow();
        candidate.needed_by_reader = (own.is_glass_source()
            && demands
                .get_or_insert_with(|| renderer.demanded_source_publications())
                .iter()
                .any(|demand| demand.source.id() == own.id()))
            || candidate
                .node
                .discovery_state
                .discovery
                .borrow()
                .as_ref()
                .is_some_and(|children| {
                    children
                        .candidates
                        .iter()
                        .any(|child| child.needed_by_reader)
                });
    }
    count(WALKS);
    let shown = {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for candidate in &candidates {
            match candidate.node.walked() {
                Some(picture) => {
                    1_u8.hash(&mut hasher);
                    for component in picture.composite.transform.to_matrix().to_array() {
                        crate::node::hash_f32(component, &mut hasher);
                    }
                    crate::node::hash_rect(picture.geometry.cache_bounds, &mut hasher);
                    picture.effects.ink_outset().hash_exact(&mut hasher);
                    for component in picture.children.to_array() {
                        crate::node::hash_f32(component, &mut hasher);
                    }
                    picture.hidden.hash(&mut hasher);
                }
                None => 0_u8.hash(&mut hasher),
            }
        }
        hasher.finish()
    };
    Discovery {
        bounds,
        candidates,
        state: operation.state.finish(),
        shown,
    }
}

// --- Geometry helpers ---------------------------------------------------

/// Whether `a` and `b` meet, edges included: a conservative "drawn".
fn meets(a: Rectangle, b: Rectangle) -> bool {
    a.x <= b.x + b.width && b.x <= a.x + a.width && a.y <= b.y + b.height && b.y <= a.y + a.height
}

/// `a` cut to `b`, edges included.
fn cut(a: Rectangle, b: Rectangle) -> Option<Rectangle> {
    let x = a.x.max(b.x);
    let y = a.y.max(b.y);
    let right = (a.x + a.width).min(b.x + b.width);
    let bottom = (a.y + a.height).min(b.y + b.height);
    (right >= x && bottom >= y).then_some(Rectangle {
        x,
        y,
        width: right - x,
        height: bottom - y,
    })
}

/// Whether `scopes` leave a non-empty viewport under `full`.
fn reaches_scopes(scopes: &[Scope], full: Rectangle) -> bool {
    let mut current = full;
    for scope in scopes {
        let Some(clipped) = cut(scope.clip, current) else {
            return false;
        };
        current = clipped - scope.translation;
    }
    true
}

// --- Footprints ---------------------------------------------------------

/// Where a layer may show, in some space.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Footprint {
    Nowhere,
    At(Rectangle),
    Anywhere,
}

impl Footprint {
    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Anywhere, _) | (_, Self::Anywhere) => Self::Anywhere,
            (Self::Nowhere, x) | (x, Self::Nowhere) => x,
            (Self::At(a), Self::At(b)) => Self::At(a.union(&b)),
        }
    }

    fn carried(self, map: Matrix3d) -> Self {
        match self {
            Self::At(rect) => match ClipPolygon::mapped_rect(map.flatten(), rect) {
                Some(polygon) => {
                    let bounds = polygon.bounds();
                    if crate::geometry::is_finite(bounds) {
                        Self::At(bounds)
                    } else {
                        Self::Anywhere
                    }
                }
                None => Self::Nowhere,
            },
            other => other,
        }
    }

    fn clipped_to(self, clip: Rectangle) -> Self {
        match self {
            Self::Nowhere => Self::Nowhere,
            Self::At(rect) => cut(rect, clip).map_or(Self::Nowhere, Self::At),
            Self::Anywhere => Self::At(clip),
        }
    }

    fn meets(self, rect: Rectangle) -> bool {
        match self {
            Self::Nowhere => false,
            Self::At(at) => meets(at, rect),
            Self::Anywhere => true,
        }
    }
}

/// Where `node` shows in the space of the layer around it, before its
/// attachment: its own texture's extent grown by its reach, and its members
/// carried by their attachments, under its composite.
fn footprint(node: &Node, depth: usize) -> Footprint {
    if depth > 64 {
        return Footprint::Anywhere;
    }
    // As it shows now where that could be worked out before drawing (its
    // transform standing still), as last drawn otherwise.
    let Some(picture) = node.walked().or_else(|| node.picture.get()) else {
        return Footprint::Anywhere;
    };
    if picture.hidden {
        return Footprint::Nowhere;
    }
    if picture.composite.warp.is_live() || picture.preserves {
        return Footprint::Anywhere;
    }
    // Its ink, as the damage path counts it (`node::tree::covered`):
    // `cache_bounds` already includes `ink_overflow`; expand only by shadow
    // outsets (omitting `text_shadow` when `extent_with_text_shadows` applies
    // below) and reach.
    let runs_filter_or_text_shadow =
        !picture.effects.filter.is_identity() || picture.effects.has_text_shadow();
    let own_base = if runs_filter_or_text_shadow {
        picture.effects.pre_filter_painted_bounds(
            picture.geometry.content_bounds,
            picture.geometry.cache_bounds,
        )
    } else {
        picture.effects.painted_bounds(
            picture.geometry.content_bounds,
            picture.geometry.cache_bounds,
        )
    };
    let own = Footprint::At(own_base.expand(node.reach()));
    let perspective = picture.perspective.unwrap_or(Matrix3d::IDENTITY);
    // Its members: those its own walk found, or those that joined it in a
    // full pass; otherwise unknown.
    let members = match node.discovery_state.discovery.borrow().as_deref() {
        Some(discovery) => discovery
            .candidates
            .iter()
            .fold(Footprint::Nowhere, |sum, candidate| {
                sum.union(candidate_footprint(candidate, perspective, depth + 1))
            }),
        None if node.discovery_state.joined_under.get().is_none()
            && node.discovery_state.joined.get() =>
        {
            node.members
                .borrow()
                .iter()
                .fold(Footprint::Nowhere, |sum, member| {
                    sum.union(
                        footprint(member, depth + 1)
                            .carried(perspective * matrix_of(member.attachment.get().relative)),
                    )
                })
        }
        None => Footprint::Anywhere,
    };
    if !picture.effects.filter.is_identity() || picture.effects.has_text_shadow() {
        // Drawn through its filter as one picture in its own layout space
        // (`node::tree::filtered_covered`): everything it and its members
        // show there, grown by every blur's and shadow's reach.
        let local = own.union(members);
        let grown = match local {
            Footprint::At(at) => Footprint::At(crate::effect::extent_with_text_shadows(
                &picture.effects.text_shadow,
                &picture.effects.filter,
                at,
                picture.geometry.texture_scale,
            )),
            other => other,
        };
        return grown.carried(picture.composite.transform.to_matrix());
    }
    own.carried(picture.composite.transform.to_matrix())
        .union(members.carried(picture.children))
}

/// Where `candidate` shows in its parent layer's space, carried through its
/// ancestor scroll/clip scopes and the parent's `perspective`.
fn candidate_footprint(candidate: &Candidate, perspective: Matrix3d, depth: usize) -> Footprint {
    let mut fp = footprint(&candidate.node, depth);
    for scope in candidate.scopes.iter().rev() {
        fp = fp
            .carried(matrix_of(Transformation::translate(
                scope.translation.x,
                scope.translation.y,
            )))
            .clipped_to(scope.clip);
    }
    fp.carried(perspective)
}

// --- Selection ----------------------------------------------------------

/// Whether `node`'s content may be drawn culled at all: it is not a 3D
/// rendering context nor a plane of one (a context orders and splits its
/// planes as a whole), and neither it nor any layer around it is a glass
/// source or filtered (a blur reads past what is in view).
pub(crate) fn may_cull(node: &Node) -> bool {
    let Some(picture) = node.picture.get() else {
        return false;
    };
    if picture.preserves
        || !picture.effects.filter.is_none()
        || !picture.effects.text_shadow.is_none()
        || picture.effects.backdrop.is_some()
    {
        return false;
    }
    if node.own.borrow().is_glass_source() {
        return false;
    }
    let mut parent = node.parent();
    let mut first = true;
    while let Some(around) = parent {
        let around_picture = around.picture.get();
        if around.own.borrow().is_glass_source()
            || around_picture.is_some_and(|p| {
                !p.effects.filter.is_none()
                    || !p.effects.text_shadow.is_none()
                    || p.effects.backdrop.is_some()
                    || (first && p.preserves)
            })
        {
            return false;
        }
        first = false;
        parent = around.parent();
    }
    true
}

/// A culled pass to draw: its viewport and the known candidates it validates
/// joining members against.
#[derive(Debug, Clone)]
pub(crate) struct Culling {
    /// The viewport the content is drawn for.
    pub(crate) viewport: Rectangle,
    /// Known candidates from the walk, in order, with their expected
    /// translations.
    candidates: Vec<(NodeId, Vector)>,
}

/// How far the culled viewport is grown past what it must hold: room for
/// rounding in the containers' own arithmetic.
const MARGIN: f32 = 1.0;

impl Culling {
    /// The culled pass for `node`, laid out at `bounds`, whose part in view
    /// is `visible` (its layout space); `None` when a full traversal is
    /// needed or no cheaper.
    pub(crate) fn new(node: &Node, bounds: Rectangle, visible: Rectangle) -> Option<Self> {
        let discovery = node.discovery_state.discovery.borrow().clone()?;
        if discovery.bounds != bounds || node.discovery_state.untrusted.get() {
            return None;
        }
        let picture = node.picture.get()?;
        let perspective = picture.perspective.unwrap_or(Matrix3d::IDENTITY);
        let mut needed = vec![visible];
        for candidate in &discovery.candidates {
            if !reaches_scopes(&candidate.scopes, bounds) {
                continue;
            }
            let fp = candidate_footprint(candidate, perspective, 0);
            if candidate.needed_by_reader || fp.meets(visible) {
                needed.push(candidate.required_box());
            }
        }
        let wanted = needed
            .into_iter()
            .reduce(|a, b| a.union(&b))?
            .expand(MARGIN);
        if !crate::geometry::is_finite(wanted) {
            return None;
        }
        let viewport = wanted
            .intersection(&bounds)
            .unwrap_or(Rectangle::new(bounds.position(), iced_core::Size::ZERO));
        // Nothing to save: all of it is in view (or on the way).
        if viewport == bounds {
            count(WHOLE_IN_VIEW);
            return None;
        }
        let candidates = discovery
            .candidates
            .iter()
            .map(|candidate| (candidate.node.id, candidate.translation()))
            .collect();
        Some(Self {
            viewport,
            candidates,
        })
    }
}

/// Whether what is in view of `node` (`visible`, its layout space) is
/// still served by its last culled passes: every candidate it would select
/// now was covered by its last culled membership pass, any clip opened under
/// that pass still covers what is in view inside the layer's box, and its
/// display list (when it is live) captured over all of it. If not, it must
/// draw its content again.
pub(crate) fn still_covers(node: &Node, visible: Rectangle) -> bool {
    if node
        .discovery_state
        .covered
        .get()
        .is_some_and(|covered| !contains(covered, visible))
    {
        return false;
    }
    let Some(under) = node.discovery_state.joined_under.get() else {
        return true;
    };
    let Some(discovery) = node.discovery_state.discovery.borrow().clone() else {
        return true;
    };
    // Any clip opened by a stock Scrollable or clipping container under
    // `under` was cut to `under`. If what is in view inside the layer's box
    // leaves `under`, re-run discovery for the new visible region so member
    // clips cover all of it.
    if let Some(in_box) = visible.intersection(&discovery.bounds)
        && !contains(under, in_box)
    {
        return false;
    }
    let Some(picture) = node.picture.get() else {
        return true;
    };
    let perspective = picture.perspective.unwrap_or(Matrix3d::IDENTITY);
    discovery.candidates.iter().all(|candidate| {
        if !reaches_scopes(&candidate.scopes, discovery.bounds) {
            return true;
        }
        let shows = candidate_footprint(candidate, perspective, 0).meets(visible);
        if !(candidate.needed_by_reader || shows) {
            return true;
        }
        candidate
            .required_box()
            .intersection(&discovery.bounds)
            .is_none_or(|needed| contains(under, needed))
    })
}

fn contains(outer: Rectangle, inner: Rectangle) -> bool {
    inner.width <= 0.0
        || inner.height <= 0.0
        || (inner.x >= outer.x
            && inner.y >= outer.y
            && inner.x + inner.width <= outer.x + outer.width
            && inner.y + inner.height <= outer.y + outer.height)
}

/// What of a member's layout space shows, from what of its parent's does:
/// `parent_visible` cut to the member's clip, carried back through the
/// member's map into the parent (perspective, attachment, composite) — not
/// cut to its own extent: its members may show past it. `None` when that
/// cannot be said.
pub(crate) fn member_visible(
    parent_visible: Rectangle,
    perspective: Option<Matrix3d>,
    node: &Node,
) -> Option<Rectangle> {
    let picture = node.picture.get()?;
    if picture.composite.warp.is_live() {
        return None;
    }
    let attachment = node.attachment.get();
    let visible = match attachment.clip {
        Some(clip) => match parent_visible.intersection(&clip) {
            Some(visible) => visible,
            None => {
                return Some(Rectangle::new(
                    picture.geometry.cache_bounds.position(),
                    iced_core::Size::ZERO,
                ));
            }
        },
        None => parent_visible,
    };
    let map = perspective.unwrap_or(Matrix3d::IDENTITY)
        * matrix_of(attachment.relative)
        * picture.composite.transform.to_matrix();
    // Not invertible in fact (edge-on): what shows cannot be said.
    let inverse = usable_inverse(map.flatten(), visible)?;
    let back = match ClipPolygon::mapped_rect(inverse, visible) {
        Some(polygon) => polygon.bounds(),
        None => {
            return Some(Rectangle::new(
                picture.geometry.cache_bounds.position(),
                iced_core::Size::ZERO,
            ));
        }
    };
    crate::geometry::is_finite(back).then_some(back)
}

/// The inverse of `map`, to carry `region` (of `map`'s target) back with,
/// when that can be done in `f32`: `None` when `map` is singular or so
/// nearly so that the inverse stretches some part of `region` a million
/// times (a plane turned edge-on: `rotateY(90°)` leaves a determinant of
/// order 1e-8 in `f32`, and preimages of order 1e17 whose edges round
/// away). Translations do not enter it.
pub(crate) fn usable_inverse(
    map: iced_animate::transform::Homography,
    region: Rectangle,
) -> Option<iced_animate::transform::Homography> {
    let inverse = map.inverse()?;
    if !inverse.to_array().iter().all(|value| value.is_finite()) {
        return None;
    }
    let corners = [
        iced_core::Point::new(region.x, region.y),
        iced_core::Point::new(region.x + region.width, region.y),
        iced_core::Point::new(region.x, region.y + region.height),
        iced_core::Point::new(region.x + region.width, region.y + region.height),
        region.center(),
    ];
    for point in corners {
        // Behind the eye: the cut at the eye's plane handles it.
        if inverse.w_at(point) <= 0.0 {
            continue;
        }
        let [a, b, c, d] = inverse.jacobian_at(point);
        let sum = a * a + b * b + c * c + d * d;
        if !sum.is_finite() || sum > 1e12 {
            return None;
        }
    }
    Some(inverse)
}

// --- The pass and its check ----------------------------------------------

#[derive(Debug)]
enum Entry {
    /// A culled pass of the layer whose node is `parent`.
    Pass {
        parent: NodeId,
        candidates: Vec<(NodeId, Vector)>,
        cursor: usize,
        sound: bool,
    },
    /// Drawing that is not a culled pass (a full pass, a member recording
    /// its own texture inside its parent's pass).
    Outside,
}

fn with_entry<R>(entry: Entry, f: impl FnOnce() -> R) -> (R, Entry) {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            STACK.with(|stack| {
                let _ = stack.borrow_mut().pop();
            });
        }
    }
    STACK.with(|stack| stack.borrow_mut().push(entry));
    let guard = Pop;
    let result = f();
    let entry = STACK
        .with(|stack| stack.borrow_mut().pop())
        .expect("pushed above");
    std::mem::forget(guard);
    (result, entry)
}

/// Runs `f` outside any culled pass.
pub(crate) fn outside<R>(f: impl FnOnce() -> R) -> R {
    with_entry(Entry::Outside, f).0
}

/// Runs `f`, the content of the layer whose node is `parent` drawn: a
/// culled pass under `culling`, or a full one. Returns whether the pass was
/// sound — always, for a full one.
pub(crate) fn with_pass(parent: &Node, culling: Option<&Culling>, f: impl FnOnce()) -> bool {
    let Some(culling) = culling else {
        if RECORDING.with(Cell::get) {
            count(TEXTURE_RECORDS);
        } else {
            count(FULL_PASSES);
        }
        outside(f);
        return true;
    };
    count(CULLED_PASSES);
    let entry = Entry::Pass {
        parent: parent.id,
        candidates: culling.candidates.clone(),
        cursor: 0,
        sound: true,
    };
    let ((), entry) = with_entry(entry, f);
    let Entry::Pass { sound, .. } = entry else {
        unreachable!("the entry pushed is the entry popped");
    };
    if !sound {
        count(FALLBACKS);
    }
    sound
}

/// `member` joins the layer whose node is `parent`, at `relative` from it.
pub(crate) fn note_join(parent: &Node, member: &Node, relative: Transformation) {
    let parent = parent.id;
    let member = member.id;
    STACK.with(|stack| {
        let mut stack = stack.borrow_mut();
        let Some(Entry::Pass {
            parent: passing,
            candidates,
            cursor,
            sound,
        }) = stack.last_mut()
        else {
            return;
        };
        if *passing != parent {
            *sound = false;
            return;
        }
        let found = candidates[*cursor..]
            .iter()
            .position(|(node, _)| *node == member)
            .map(|offset| *cursor + offset);
        let Some(index) = found else {
            *sound = false;
            return;
        };
        let (_, offset) = candidates[index];
        let translation = relative.translation();
        let tolerance = 1.0 / 64.0 + 1e-6 * (offset.x.abs() + offset.y.abs());
        let at = (relative.scale_factor() - 1.0).abs() <= 1e-6
            && (translation.x - offset.x).abs() <= tolerance
            && (translation.y - offset.y).abs() <= tolerance;
        if !at {
            *sound = false;
        }
        *cursor = index + 1;
    });
}

// --- Switches and counters ------------------------------------------------

thread_local! {
    /// What discovery did on this thread (see `testing::DiscoveryCounts`):
    /// walks, culled passes, full passes, fallbacks, unknown contents, text
    /// draws, texture records, full passes wholly in view. Per thread, as
    /// drawing is: tests running in parallel count their own.
    static COUNTS: [Cell<u64>; 8] = const {
        [
            Cell::new(0),
            Cell::new(0),
            Cell::new(0),
            Cell::new(0),
            Cell::new(0),
            Cell::new(0),
            Cell::new(0),
            Cell::new(0),
        ]
    };
}

const WALKS: usize = 0;
const CULLED_PASSES: usize = 1;
const FULL_PASSES: usize = 2;
const FALLBACKS: usize = 3;
const TEXT_DRAWS: usize = 5;
const TEXTURE_RECORDS: usize = 6;
const WHOLE_IN_VIEW: usize = 7;

/// Counts one of [`COUNTS`].
fn count(which: usize) {
    let _ = COUNTS.try_with(|counts| counts[which].set(counts[which].get() + 1));
}

thread_local! {
    /// Whether a texture is being recorded: its whole content, which no
    /// culled pass could draw (counted apart from full passes).
    static RECORDING: Cell<bool> = const { Cell::new(false) };
    /// Whether a display list is being replayed (no widget is drawing).
    static REPLAYING: Cell<u32> = const { Cell::new(0) };
}

/// Runs `f`, a layer's texture recorded in full (counted as such).
pub(crate) fn recording<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = RECORDING.try_with(|recording| recording.set(self.0));
        }
    }
    let before = RECORDING.with(|recording| recording.replace(true));
    let _restore = Restore(before);
    f()
}

/// Runs `f`, a display list replayed: text drawn there is not counted.
pub(crate) fn replaying<R>(f: impl FnOnce() -> R) -> R {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = REPLAYING.try_with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    REPLAYING.with(|depth| depth.set(depth.get() + 1));
    let _restore = Restore;
    f()
}

/// Whether culled passes are used at all: `testing::cull_members`, a
/// setting of the drawing thread.
pub(crate) fn enabled() -> bool {
    crate::diagnostics::settings().cull_members
}

pub(crate) fn count_text_draw() {
    if REPLAYING.with(Cell::get) == 0 {
        count(TEXT_DRAWS);
    }
}

/// This thread's counters: see `testing::DiscoveryCounts`.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn counts() -> [u64; 8] {
    COUNTS.with(|counts| counts.each_ref().map(Cell::get))
}

/// Zeroes this thread's counters.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn reset_counts() {
    COUNTS.with(|counts| {
        for counter in counts {
            counter.set(0);
        }
    });
}

#[cfg(test)]
mod footprint_tests {
    use super::*;
    use crate::TextureCache;
    use crate::filter::FilterQuality;
    use crate::geometry::composite_geometry;
    use crate::node::{Picture, VisualEffects};
    use crate::record::Composite;
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::transform::scene::BackfaceVisibility;
    use iced_animate::values::Length;
    use iced_core::{Point, Size};

    fn picture(bounds: Rectangle, effects: VisualEffects) -> Picture {
        let geometry = composite_geometry(0, bounds, 1.0, 1.0, None);
        Picture {
            layout_origin: bounds.position(),
            geometry,
            content: geometry.content_bounds,
            crop: None,
            composite: Composite::new(FilterQuality::Bilinear),
            children: Matrix3d::IDENTITY,
            perspective: None,
            preserves: false,
            grouped: false,
            backface: BackfaceVisibility::Visible,
            hidden: false,
            grown_from: None,
            effects,
        }
    }

    /// A member whose box lies just above the view, but whose blur halo
    /// reaches into it, is selected: its ink is in view.
    #[test]
    fn a_filtered_member_whose_halo_is_in_view_is_selected() {
        let node = Node::new(TextureCache::new());
        // Its members are known (none): only its own ink counts.
        node.discovery_state.joined.set(true);
        let boxed = Rectangle::new(Point::new(0.0, -60.0), Size::new(100.0, 50.0));
        let effects = VisualEffects {
            filter: FilterList::new([Filter::Blur(Length::px(30.0))]),
            ..VisualEffects::default()
        };
        node.picture.set(Some(picture(boxed, effects)));
        let visible = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        assert!(
            footprint(&node, 0).meets(visible),
            "the blur's halo (3σ = 90 px) reaches 80 px into the view"
        );
        // The same box without the filter shows nowhere in view.
        node.picture
            .set(Some(picture(boxed, VisualEffects::default())));
        assert!(!footprint(&node, 0).meets(visible));
    }

    #[test]
    fn s10_ink_overflow_is_not_double_counted_in_footprint() {
        use crate::geometry::composite_geometry_with_overflow;
        use crate::node::InkOutset;
        use iced_core::Padding;

        let node = Node::new(TextureCache::new());
        node.discovery_state.joined.set(true);
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(200.0, 200.0));
        let overflow = Padding::new(100.0);
        let geometry = composite_geometry_with_overflow(2, overflow, bounds, 1.0, 1.0, None);
        let effects = VisualEffects {
            ink_overflow: InkOutset::from_padding(overflow),
            ..VisualEffects::default()
        };
        let pic = Picture {
            layout_origin: bounds.position(),
            geometry,
            content: geometry.content_bounds,
            crop: None,
            composite: Composite::new(FilterQuality::Bilinear),
            children: Matrix3d::IDENTITY,
            perspective: None,
            preserves: false,
            grouped: false,
            backface: BackfaceVisibility::Visible,
            hidden: false,
            grown_from: None,
            effects,
        };
        node.picture.set(Some(pic));

        let Footprint::At(fp) = footprint(&node, 0) else {
            panic!("expected bounded footprint");
        };
        // 200 + 2*100 + 2*bleed(2) = 404 (not 604 from double-counting ink_overflow!).
        assert!(
            fp.width <= 410.0 && fp.height <= 410.0,
            "discovery::footprint double-counted ink_overflow: got {fp:?}"
        );
    }
}

#[cfg(test)]
mod unwind_tests {
    use super::*;

    #[test]
    fn panic_inside_recording_and_replaying_restores_tls() {
        assert!(!RECORDING.with(Cell::get));
        let res = std::panic::catch_unwind(|| {
            recording(|| {
                assert!(RECORDING.with(Cell::get));
                panic!("unwind during discovery::recording");
            });
        });
        assert!(res.is_err());
        assert!(!RECORDING.with(Cell::get));

        assert_eq!(REPLAYING.with(Cell::get), 0);
        let res = std::panic::catch_unwind(|| {
            replaying(|| {
                assert_eq!(REPLAYING.with(Cell::get), 1);
                panic!("unwind during discovery::replaying");
            });
        });
        assert!(res.is_err());
        assert_eq!(REPLAYING.with(Cell::get), 0);
    }
}
