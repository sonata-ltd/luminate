//! Finding a [`Layer`](crate::Layer)'s members without drawing what is out
//! of view: the walk of its content's reports, the members it selects, the
//! culled viewport it draws for, and the check of the culled pass. The
//! public half of the contract is [`crate::report`]; the design note has
//! the reasoning.
//!
//! - *The walk* ([`discover`]): an `operate` over the layer's content.
//!   Reporting widgets announce a [`DrawReport`]; a layer announces itself
//!   (a candidate member, with the steps on its way). A widget that asks to
//!   traverse its children without a report makes the content *unknown*.
//! - *Selection* ([`Culling::new`]): a candidate is selected when a full
//!   traversal would draw it (its steps, simulated for the layer's box) and
//!   its transformed footprint — its own texture's extent and its members',
//!   recursively, grown by their reach — meets the part of the layer in
//!   view. The culled viewport is that part, widened by the layout boxes on
//!   the way to every selected candidate, cut to the layer's box.
//! - *The check* ([`with_pass`], [`note_join`]): the members that join must
//!   be exactly those the steps predict under the culled viewport, in
//!   order, each at its predicted translation, with no clip of unknown
//!   provenance between; every viewport a reporting widget is handed must
//!   be the predicted one. Otherwise the pass is unsound and the caller
//!   traverses in full.
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use iced_animate::transform::Matrix3d;
use iced_core::widget::Operation;
use iced_core::{Rectangle, Transformation, Vector};

use crate::clip::ClipPolygon;
use crate::node::{Node, matrix_of};
use crate::report::{Announcement, DrawReport, Step};

/// A layer found in a walk: a member of the layer walking, if drawn.
#[derive(Debug, Clone)]
pub(crate) struct Candidate {
    pub(crate) node: Rc<Node>,
    /// A named reader needs this member (or a descendant) to publish its completed frame.
    needed_by_reader: bool,
    /// Its layout bounds.
    pub(crate) bounds: Rectangle,
    /// What the containers on its way do, outermost first.
    pub(crate) steps: Vec<Step>,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.node, &other.node)
            && self.needed_by_reader == other.needed_by_reader
            && self.bounds == other.bounds
            && self.steps == other.steps
    }
}

impl Candidate {
    /// The translation its steps apply: what its attachment must be.
    fn translation(&self) -> Vector {
        self.steps
            .iter()
            .fold(Vector::ZERO, |sum, step| match step {
                Step::Translated(offset) => sum + *offset,
                _ => sum,
            })
    }
}

/// What a walk of a layer's content found.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Discovery {
    /// Whether every container in the content reported.
    pub(crate) eligible: bool,
    /// The layer's layout bounds when walked.
    pub(crate) bounds: Rectangle,
    /// Its candidate members, in drawing order.
    pub(crate) candidates: Vec<Candidate>,
    /// Every report received, hashed (each child's steps, in order): a
    /// scroll offset or a layout change of a reporting container changes
    /// it, members or not.
    pub(crate) reports: u64,
    /// Where each candidate shows now, as far as its walk could tell
    /// ([`Node::walked`](crate::node::Node::walked)), hashed in order: a
    /// member moved into or out of view by its own transform alone changes
    /// it, so that the members are found again.
    pub(crate) shown: u64,
}

thread_local! {
    /// The candidates of the walk running (`Operation` must be `Send`; a
    /// node is not).
    static FOUND: RefCell<Vec<Candidate>> = const { RefCell::new(Vec::new()) };
    /// The passes and viewports of the drawing running, innermost last.
    static STACK: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
}

/// The walk: see the module.
#[derive(Debug, Default)]
struct Walk {
    unknown: bool,
    /// The reports of the containers being traversed, and the child each is
    /// on.
    frames: Vec<(DrawReport, Option<usize>)>,
    pending: Pending,
    reports: std::collections::hash_map::DefaultHasher,
}

#[derive(Debug, Default)]
enum Pending {
    #[default]
    None,
    Report(DrawReport),
    Layer,
}

impl Walk {
    fn steps(&self) -> Option<Vec<Step>> {
        let mut steps = Vec::new();
        for (report, child) in &self.frames {
            let child = report.children.get((*child)?)?;
            steps.extend_from_slice(&child.steps);
        }
        Some(steps)
    }
}

impl Operation for Walk {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        match std::mem::take(&mut self.pending) {
            // A member: its content is its own.
            Pending::Layer => {}
            Pending::Report(report) => {
                if self.unknown {
                    return;
                }
                hash_report(&report, &mut self.reports);
                self.frames.push((report, None));
                operate(self);
                let _ = self.frames.pop();
            }
            // A container that did not report: unknown, and nothing more to
            // learn.
            Pending::None => self.unknown = true,
        }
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
            Announcement::Report(report) => {
                self.pending = Pending::Report(std::mem::take(report));
            }
            Announcement::Child(index) => {
                if let Some((report, child)) = self.frames.last_mut() {
                    if *index < report.children.len() {
                        *child = Some(*index);
                    } else {
                        self.unknown = true;
                    }
                }
            }
            Announcement::Layer(node) => {
                match self.steps() {
                    Some(steps) => FOUND.with(|found| {
                        found.borrow_mut().push(Candidate {
                            node: Rc::clone(node),
                            needed_by_reader: false,
                            bounds,
                            steps,
                        });
                    }),
                    None => self.unknown = true,
                }
                self.pending = Pending::Layer;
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
    let outer = FOUND.with(|found| std::mem::take(&mut *found.borrow_mut()));
    let mut operation = Walk::default();
    walk(&mut operation);
    let mut candidates = FOUND.with(|found| std::mem::replace(&mut *found.borrow_mut(), outer));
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
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for candidate in &candidates {
            match candidate.node.walked.get() {
                Some(picture) => format!(
                    "{:?}",
                    (
                        picture.composite.transform.to_matrix(),
                        picture.geometry.cache_bounds,
                        picture.children,
                        picture.hidden,
                    )
                )
                .hash(&mut hasher),
                None => 0_u8.hash(&mut hasher),
            }
        }
        hasher.finish()
    };
    Discovery {
        eligible: !operation.unknown,
        bounds,
        candidates,
        reports: std::hash::Hasher::finish(&operation.reports),
        shown,
    }
}

/// Feeds `report` into `hasher`: its children's steps, every value by its
/// bits.
fn hash_report(report: &DrawReport, hasher: &mut impl std::hash::Hasher) {
    let rect = |hasher: &mut dyn std::hash::Hasher, r: Rectangle| {
        for v in [r.x, r.y, r.width, r.height] {
            hasher.write_u32(v.to_bits());
        }
    };
    // Each report's own generation, in order: independent change tokens
    // must not cancel out (a sum of (0, 1) and of (1, 0) is the same).
    hasher.write_u64(report.generation);
    hasher.write_usize(report.children.len());
    for child in &report.children {
        hasher.write_usize(child.steps.len());
        for step in &child.steps {
            match *step {
                Step::Culled(r) => {
                    hasher.write_u8(0);
                    rect(hasher, r);
                }
                Step::Narrowed(r) => {
                    hasher.write_u8(1);
                    rect(hasher, r);
                }
                Step::NarrowedOrKept(r) => {
                    hasher.write_u8(2);
                    rect(hasher, r);
                }
                Step::Clipped(r) => {
                    hasher.write_u8(3);
                    rect(hasher, r);
                }
                Step::Translated(v) => {
                    hasher.write_u8(4);
                    hasher.write_u32(v.x.to_bits());
                    hasher.write_u32(v.y.to_bits());
                }
            }
        }
    }
}

// --- Simulation ---------------------------------------------------------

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

/// iced's own test (`Rectangle::intersects`, and `intersection` being
/// `Some`): strict, as the containers cull.
fn strictly_meets(a: Rectangle, b: Rectangle) -> bool {
    a.intersection(&b).is_some()
}

/// Whether `steps` draw what they lead to under `culled` (`None`: not
/// asked) and under `full`, the layer's box: the pair a culled pass keeps.
/// The full traversal is simulated conservatively (edges meeting count:
/// "drawn" when in doubt), the culled one with iced's own tests, so that
/// what it predicts is what a culled pass does.
fn reaches(steps: &[Step], culled: Option<Rectangle>, full: Rectangle) -> (bool, bool) {
    let mut full = Some(full);
    let mut culled = culled;
    for step in steps {
        let Some(f) = full else {
            return (false, false);
        };
        match *step {
            Step::Culled(bounds) => {
                if !meets(bounds, f) {
                    full = None;
                }
                if culled.is_some_and(|c| !strictly_meets(bounds, c)) {
                    culled = None;
                }
            }
            Step::Narrowed(bounds) | Step::Clipped(bounds) => {
                full = cut(bounds, f);
                culled = culled.and_then(|c| bounds.intersection(&c));
            }
            Step::NarrowedOrKept(bounds) => {
                full = Some(cut(bounds, f).unwrap_or(f));
                culled = culled.map(|c| bounds.intersection(&c).unwrap_or(c));
            }
            Step::Translated(offset) => {
                full = full.map(|f| f - offset);
                culled = culled.map(|c| c - offset);
            }
        }
        // The culled viewport is handed cut to the full one (`report::hand`).
        culled = match (culled, full) {
            (Some(c), Some(f)) => c.intersection(&f),
            _ => None,
        };
    }
    (culled.is_some(), full.is_some())
}

/// What a culled viewport must hold, in the layer's space, for the
/// containers on `steps` to draw the member laid out at `member`: each box a
/// step tests the viewport against must meet it, so the part of that box
/// over the member (the box itself where the member lies outside it) is
/// held. Holding whole boxes would hold, say, a whole column.
fn boxes(steps: &[Step], member: Rectangle, into: &mut Vec<Rectangle>) {
    let total = steps.iter().fold(Vector::ZERO, |sum, step| match step {
        Step::Translated(by) => sum + *by,
        _ => sum,
    });
    let member = member + total;
    let mut offset = Vector::ZERO;
    for step in steps {
        match *step {
            Step::Culled(bounds)
            | Step::Narrowed(bounds)
            | Step::NarrowedOrKept(bounds)
            | Step::Clipped(bounds) => {
                let bounds = bounds + offset;
                into.push(cut(bounds, member).unwrap_or(bounds));
            }
            Step::Translated(by) => offset += by,
        }
    }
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
    let Some(picture) = node.walked.get().or_else(|| node.picture.get()) else {
        return Footprint::Anywhere;
    };
    if picture.hidden {
        return Footprint::Nowhere;
    }
    if picture.composite.warp.is_live() || picture.preserves {
        return Footprint::Anywhere;
    }
    let own = Footprint::At(picture.geometry.cache_bounds.expand(node.reach()));
    let perspective = picture.perspective.unwrap_or(Matrix3d::IDENTITY);
    // Its members: those its own walk found, or those that joined it in a
    // full pass; otherwise unknown.
    let members = match node.discovery.borrow().as_deref() {
        Some(discovery) if discovery.eligible => {
            discovery
                .candidates
                .iter()
                .fold(Footprint::Nowhere, |sum, candidate| {
                    let relative = Transformation::translate(
                        candidate.translation().x,
                        candidate.translation().y,
                    );
                    sum.union(
                        footprint(&candidate.node, depth + 1)
                            .carried(perspective * matrix_of(relative)),
                    )
                })
        }
        _ if node.joined_under.get().is_none() && node.joined.get() => node
            .members
            .borrow()
            .iter()
            .fold(Footprint::Nowhere, |sum, member| {
                sum.union(
                    footprint(member, depth + 1)
                        .carried(perspective * matrix_of(member.attachment.get().relative)),
                )
            }),
        _ => Footprint::Anywhere,
    };
    own.carried(picture.composite.transform.to_matrix())
        .union(members.carried(picture.children))
}

// --- Selection ----------------------------------------------------------

/// Whether `node`'s content may be drawn culled at all: it is not a 3D
/// rendering context nor a plane of one (a context orders and splits its
/// planes as a whole), and no pane of glass reads it or a layer around it
/// (a blur reads past what is in view).
pub(crate) fn may_cull(node: &Node) -> bool {
    if node.picture.get().is_none_or(|picture| picture.preserves) {
        return false;
    }
    if node.own.borrow().is_glass_source() {
        return false;
    }
    let mut parent = node.parent.borrow().upgrade();
    let mut first = true;
    while let Some(around) = parent {
        if around.own.borrow().is_glass_source()
            || (first
                && around
                    .picture
                    .get()
                    .is_some_and(|picture| picture.preserves))
        {
            return false;
        }
        first = false;
        parent = around.parent.borrow().upgrade();
    }
    true
}

/// A culled pass to draw: its viewport and what it must find.
#[derive(Debug, Clone)]
pub(crate) struct Culling {
    /// The viewport the content is drawn for.
    pub(crate) viewport: Rectangle,
    /// The layer's box: the viewport of a full traversal.
    pub(crate) full: Rectangle,
    /// The members that must join, in order, with their translations.
    predicted: Vec<(usize, Vector)>,
}

/// How far the culled viewport is grown past what it must hold: room for
/// rounding in the containers' own arithmetic.
const MARGIN: f32 = 1.0;

impl Culling {
    /// The culled pass for `node`, laid out at `bounds`, whose part in view
    /// is `visible` (its layout space); `None` when a full traversal is
    /// needed or no cheaper.
    pub(crate) fn new(node: &Node, bounds: Rectangle, visible: Rectangle) -> Option<Self> {
        let discovery = node.discovery.borrow().clone()?;
        if !discovery.eligible {
            count(UNKNOWN);
            return None;
        }
        if discovery.bounds != bounds || node.untrusted.get() {
            return None;
        }
        let picture = node.picture.get()?;
        let perspective = picture.perspective.unwrap_or(Matrix3d::IDENTITY);
        let mut needed = vec![visible];
        for candidate in &discovery.candidates {
            let (_, drawn) = reaches(&candidate.steps, None, bounds);
            if !drawn {
                continue;
            }
            let offset = candidate.translation();
            let footprint = footprint(&candidate.node, 0)
                .carried(perspective * matrix_of(Transformation::translate(offset.x, offset.y)));
            if candidate.needed_by_reader || footprint.meets(visible) {
                boxes(&candidate.steps, candidate.bounds, &mut needed);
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
        let mut predicted = Vec::new();
        for candidate in &discovery.candidates {
            match reaches(&candidate.steps, Some(viewport), bounds) {
                (true, true) => {
                    predicted.push((
                        Rc::as_ptr(&candidate.node) as usize,
                        candidate.translation(),
                    ));
                }
                // Drawn by the culled pass and not by a full one: never.
                (true, false) => return None,
                _ => {}
            }
        }
        Some(Self {
            viewport,
            full: bounds,
            predicted,
        })
    }
}

/// Whether what is in view of `node` (`visible`, its layout space) is
/// still served by its last culled passes: every candidate it would select
/// now among those its last culled membership pass drew, and its display
/// list (when it is live) captured over all of it. If not, it must draw its
/// content again.
pub(crate) fn still_covers(node: &Node, visible: Rectangle) -> bool {
    if node
        .covered
        .get()
        .is_some_and(|covered| !contains(covered, visible))
    {
        return false;
    }
    let Some(under) = node.joined_under.get() else {
        return true;
    };
    let Some(discovery) = node.discovery.borrow().clone() else {
        return true;
    };
    let Some(picture) = node.picture.get() else {
        return true;
    };
    let perspective = picture.perspective.unwrap_or(Matrix3d::IDENTITY);
    discovery.candidates.iter().all(|candidate| {
        if !reaches(&candidate.steps, None, discovery.bounds).1 {
            return true;
        }
        let offset = candidate.translation();
        let shows = footprint(&candidate.node, 0)
            .carried(perspective * matrix_of(Transformation::translate(offset.x, offset.y)))
            .meets(visible);
        !(candidate.needed_by_reader || shows)
            || reaches(&candidate.steps, Some(under), discovery.bounds).0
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
    /// A culled pass of the layer whose node is at `parent`.
    Pass {
        parent: usize,
        culled: Rectangle,
        full: Rectangle,
        predicted: Vec<(usize, Vector)>,
        joined: Vec<usize>,
        sound: bool,
    },
    /// The viewports a reporting widget hands its child in a culled pass.
    Viewports { culled: Rectangle, full: Rectangle },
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
        parent: std::ptr::from_ref(parent) as usize,
        culled: culling.viewport,
        full: culling.full,
        predicted: culling.predicted.clone(),
        joined: Vec::new(),
        sound: true,
    };
    let ((), entry) = with_entry(entry, f);
    let Entry::Pass {
        predicted,
        joined,
        sound,
        ..
    } = entry
    else {
        unreachable!("the entry pushed is the entry popped");
    };
    let sound = sound
        && joined.len() == predicted.len()
        && joined.iter().zip(&predicted).all(|(a, (b, _))| a == b);
    if !sound {
        count(FALLBACKS);
    }
    sound
}

/// The innermost pass entry, through any viewports, with `f`.
fn innermost_pass<R>(f: impl FnOnce(Option<&mut Entry>) -> R) -> R {
    STACK.with(|stack| {
        let mut stack = stack.borrow_mut();
        let entry = stack
            .iter_mut()
            .rev()
            .find(|entry| !matches!(entry, Entry::Viewports { .. }));
        f(entry.filter(|entry| matches!(entry, Entry::Pass { .. })))
    })
}

fn unsound() {
    innermost_pass(|entry| {
        if let Some(Entry::Pass { sound, .. }) = entry {
            *sound = false;
        }
    });
}

/// `member` joins the layer whose node is `parent`, at `relative` from it;
/// `raw_clips` says whether a clip of unknown provenance lies between.
pub(crate) fn note_join(parent: &Node, member: &Node, relative: Transformation, raw_clips: bool) {
    let parent = std::ptr::from_ref(parent) as usize;
    let member = std::ptr::from_ref(member) as usize;
    innermost_pass(|entry| {
        let Some(Entry::Pass {
            parent: passing,
            predicted,
            joined,
            sound,
            ..
        }) = entry
        else {
            return;
        };
        if *passing != parent {
            *sound = false;
            return;
        }
        let expected = predicted.iter().find(|(node, _)| *node == member);
        let translation = relative.translation();
        let at = expected.is_some_and(|(_, offset)| {
            let tolerance = 1.0 / 64.0 + 1e-6 * (offset.x.abs() + offset.y.abs());
            (relative.scale_factor() - 1.0).abs() <= 1e-6
                && (translation.x - offset.x).abs() <= tolerance
                && (translation.y - offset.y).abs() <= tolerance
        });
        if raw_clips || !at {
            *sound = false;
        }
        joined.push(member);
    });
}

/// The culled and full viewports a reporting widget handed `viewport` is
/// at, inside a culled pass; `None` outside one. A `viewport` other than
/// the predicted one (something unreported narrowed or moved it) makes the
/// pass unsound.
pub(crate) fn viewports(viewport: &Rectangle) -> Option<(Rectangle, Rectangle)> {
    let found = STACK.with(|stack| {
        stack.borrow().last().map(|entry| match entry {
            Entry::Pass { culled, full, .. } | Entry::Viewports { culled, full } => {
                Some((*culled, *full))
            }
            Entry::Outside => None,
        })
    })??;
    if found.0 != *viewport {
        unsound();
        return None;
    }
    Some(found)
}

/// Runs `f` with `culled` and `full` the viewports handed down.
pub(crate) fn with_viewports<R>(culled: Rectangle, full: Rectangle, f: impl FnOnce() -> R) -> R {
    with_entry(Entry::Viewports { culled, full }, f).0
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
const UNKNOWN: usize = 4;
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
    let before = RECORDING.with(|recording| recording.replace(true));
    let result = f();
    RECORDING.with(|recording| recording.set(before));
    result
}

/// Runs `f`, a display list replayed: text drawn there is not counted.
pub(crate) fn replaying<R>(f: impl FnOnce() -> R) -> R {
    REPLAYING.with(|depth| depth.set(depth.get() + 1));
    let result = f();
    REPLAYING.with(|depth| depth.set(depth.get() - 1));
    result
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
pub(crate) fn counts() -> [u64; 8] {
    COUNTS.with(|counts| counts.each_ref().map(Cell::get))
}

/// Zeroes this thread's counters.
pub(crate) fn reset_counts() {
    COUNTS.with(|counts| {
        for counter in counts {
            counter.set(0);
        }
    });
}
