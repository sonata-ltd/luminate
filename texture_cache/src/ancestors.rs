//! The ancestor protocol: how an inner texture's invalidation reaches the
//! outer textures it is baked into.
//!
//! A widget that records a texture wraps its content's `update` in
//! [`with_ancestor`]. Any texture-recording widget *inside* that content
//! then calls [`propagate`] after its own `update`: if its cache was
//! invalidated since the last time it propagated, every ancestor on the
//! stack is invalidated too, so the outer texture re-records in the same
//! frame. Propagation is keyed on [`TextureCache::generation`], not on the
//! invalidated *flag*: a cache that is invalidated but never drawn (hidden,
//! off-screen, fully transparent) keeps its flag set, and would otherwise
//! re-invalidate its ancestors on every event for as long as it is hidden.
//!
//! The stack is thread-local because iced's widget tree is updated on one
//! thread, re-entrantly; a third widget that records textures must follow
//! the same two calls.

use std::cell::RefCell;
use std::rc::Rc;

use iced_animate::transform::Matrix3d;
use iced_core::Rectangle;

use crate::clip::ClipPolygon;
use crate::node::Node;
use crate::texture_cache::{TextureCache, TextureCacheId};

/// What changed, as the ancestors around it need it: the layer's node (so
/// that the group around can account for each member on its own), its map
/// into the layout space of the layer around it, and how far a change of
/// its texels reaches through the composite that resamples them
/// ([`Node::reach`]).
#[derive(Debug, Clone)]
pub(crate) struct Source {
    pub(crate) node: Option<Rc<Node>>,
    pub(crate) place: Option<Matrix3d>,
    pub(crate) reach: f32,
}

impl Source {
    /// A layer, from its node as last drawn.
    pub(crate) fn of(node: &Rc<Node>) -> Self {
        Self {
            node: Some(Rc::clone(node)),
            place: node.place(),
            reach: node.reach(),
        }
    }
}

/// A texture-recording widget whose content `update` is on the stack.
#[derive(Debug, Clone)]
struct Ancestor {
    /// The texture its content is recorded into.
    cache: TextureCache,
    /// For a [`Layer`](crate::Layer), the surface it composites its own
    /// plane and its member layers into when it must draw them as one
    /// (see [`with_layer`]). `None` for any other widget, whose texture
    /// bakes in every layer inside it.
    surface: Option<TextureCache>,
    /// The perspective its members are seen through, in its layout space:
    /// part of the map from a member's layout space to its own.
    perspective: Option<Matrix3d>,
    /// Its own map into the layout space of the ancestor around it (its
    /// attachment and its composite's map, as last drawn), the perspective
    /// there left out. `None` when it is not one map (a warp) or unknown:
    /// regions go no further as regions.
    place: Option<Matrix3d>,
    /// Its node, for a layer: where a member's change is accounted.
    node: Option<Rc<Node>>,
    /// How far a change of its picture reaches when the layer around reads
    /// it: its own sampling reach ([`Node::reach`]) if it resamples what it
    /// holds (a group's surface), else nothing — its members are drawn
    /// straight into the next surface out.
    reach: f32,
}

/// What each ancestor was told: its texture's id, the regions in its layout
/// space (`None` for everything), and its own sampling reach there
/// ([`Node::reach`]; `0` for a widget that is not a layer).
pub(crate) type Received = (TextureCacheId, Option<Vec<Rectangle>>, f32);

thread_local! {
    static RECEIVED: RefCell<Vec<Received>> = const { RefCell::new(Vec::new()) };
}

/// Takes what ancestors were told since the last call (when logging).
pub(crate) fn take_received() -> Vec<Received> {
    RECEIVED.with(|received| std::mem::take(&mut *received.borrow_mut()))
}

thread_local! {
    /// The textures whose content `update` is currently on the stack,
    /// outermost first.
    static ANCESTORS: RefCell<Vec<Ancestor>> = const { RefCell::new(Vec::new()) };
}

/// The layer whose content `update` is innermost on the stack: the layer a
/// layer updated now is (or becomes) a member of.
pub(crate) fn enclosing_layer() -> Option<Rc<Node>> {
    ANCESTORS.with(|stack| {
        stack
            .borrow()
            .iter()
            .rev()
            .find(|ancestor| ancestor.surface.is_some())
            .and_then(|ancestor| ancestor.node.clone())
    })
}

/// The cache of the innermost layer around the widget being updated or
/// drawn: the texture a leaf's paint is baked into.
pub(crate) fn innermost_cache() -> Option<TextureCache> {
    ANCESTORS.with(|stack| stack.borrow().last().map(|ancestor| ancestor.cache.clone()))
}

/// Pops on the way out even if the scope unwinds, so a panic caught further
/// up cannot leave a dead ancestor on the stack.
struct Pop;

impl Drop for Pop {
    fn drop(&mut self) {
        ANCESTORS.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
    }
}

/// Runs `f` with `cache` registered as an ancestor of everything `f`
/// updates: a texture that bakes in all its content, layers included.
#[cfg(test)]
pub(crate) fn with_ancestor<R>(cache: &TextureCache, f: impl FnOnce() -> R) -> R {
    ANCESTORS.with(|stack| {
        stack.borrow_mut().push(Ancestor {
            cache: cache.clone(),
            surface: None,
            perspective: None,
            place: None,
            node: None,
            reach: 0.0,
        });
    });
    let _guard = Pop;
    f()
}

/// Runs `f` with a [`Layer`](crate::Layer) registered as an ancestor: its
/// texture `own` holds its own plane only, and the layers directly inside
/// it are members composited separately — into `surface` when it draws them
/// as one. Its `node`, as last drawn, gives the perspective its members are
/// seen through, its own map into the layer around it and its reach: see
/// [`Ancestor`].
pub(crate) fn with_layer<R>(
    own: &TextureCache,
    surface: &TextureCache,
    node: Option<&Rc<Node>>,
    f: impl FnOnce() -> R,
) -> R {
    let picture = node.and_then(|node| node.picture.get());
    ANCESTORS.with(|stack| {
        stack.borrow_mut().push(Ancestor {
            cache: own.clone(),
            surface: Some(surface.clone()),
            perspective: picture.as_ref().and_then(|picture| picture.perspective),
            place: node.and_then(|node| node.place()),
            reach: match (node, picture) {
                (Some(node), Some(picture)) if picture.grouped => node.reach(),
                _ => 0.0,
            },
            node: node.cloned(),
        });
    });
    let _guard = Pop;
    f()
}

/// Invalidates what a changed picture is part of, from the innermost
/// ancestor out.
///
/// A picture baked into a texture invalidates it. A layer's picture, seen
/// by the layer it is a member of, is not in that layer's texture: only its
/// surface goes stale. And whatever an ancestor holds, its own picture
/// changes with it, for the next ancestor out.
fn invalidate_outwards(member: bool, source: Option<&Rc<Node>>) {
    let source = Source {
        node: source.cloned(),
        place: None,
        reach: 0.0,
    };
    invalidate_regions_outwards(member, None, &source);
}

/// Below this, a map's determinant over its entries' scale cubed counts as
/// zero: not invertible.
const SINGULAR: f64 = 1e-6;

/// `regions` (rectangles of a layout space) carried by `map` (from that
/// space to an ancestor's, the ancestor's `perspective` then applied): the
/// bounds of each, cut at the eye's plane under perspective. `None` —
/// everything — when the map is not finite or not invertible.
fn map_regions(
    regions: &[Rectangle],
    reach: f32,
    perspective: Option<Matrix3d>,
    map: Matrix3d,
) -> Option<Vec<Rectangle>> {
    if !reach.is_finite() {
        return None;
    }
    let map = perspective.map_or(map, |perspective| perspective * map);
    let flat = map.flatten();
    let finite = |values: &[f32]| values.iter().all(|value| value.is_finite());
    if !finite(&map.to_array()) || !finite(&flat.to_array()) {
        return None;
    }
    // Invertible in fact, not only in rounding: a map that turns a plane
    // edge-on (`rotateY(90°)`) keeps a determinant of order 1e-8 of its
    // entries' scale in `f32`.
    let h = flat.to_array().map(f64::from);
    let determinant = h[0] * (h[4] * h[8] - h[5] * h[7]) - h[1] * (h[3] * h[8] - h[5] * h[6])
        + h[2] * (h[3] * h[7] - h[4] * h[6]);
    let size = h.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
    if size == 0.0 || (determinant / size.powi(3)).abs() < SINGULAR {
        return None;
    }
    let inverse = flat.inverse()?;
    if !finite(&inverse.to_array()) {
        return None;
    }
    // Each region grown by how far a change of its texels reaches through
    // the composite that resamples them (`reach`, in the region's units)
    // before it is carried: the pixels it changes. A region wholly behind
    // the eye shows nowhere: nothing to tell.
    Some(
        regions
            .iter()
            .map(|region| region.expand(reach))
            .filter_map(|region| ClipPolygon::mapped_rect(flat, region).map(|shown| shown.bounds()))
            .filter(|bounds| bounds.width.is_finite() && bounds.height.is_finite())
            .collect(),
    )
}

/// [`invalidate_outwards`], each ancestor told only where it changed when
/// that is known: `regions`, in the layout space of `source`, grown by its
/// reach and carried by its map into the innermost ancestor's, and then by
/// each ancestor's own reach and map into the next one's. Where a map is
/// missing, not finite or not invertible, that ancestor and every one
/// further out are invalidated whole. A layer around a member is told on
/// its node, per member (`Node::tell`), so that it accounts for each member
/// on its own.
fn invalidate_regions_outwards(member: bool, regions: Option<Vec<Rectangle>>, source: &Source) {
    invalidate_regions_from(member, regions, source, false);
}

/// [`invalidate_regions_outwards`]; `own_plane` when the regions are of
/// the innermost ancestor's own content (a leaf baked into its texture), so
/// its perspective — which applies to its members only — is not applied.
fn invalidate_regions_from(
    mut member: bool,
    mut regions: Option<Vec<Rectangle>>,
    source: &Source,
    own_plane: bool,
) {
    let mut map = source.place;
    let mut grow = source.reach;
    let mut child = source.node.clone();
    ANCESTORS.with(|stack| {
        for (depth, ancestor) in stack.borrow().iter().rev().enumerate() {
            let perspective = if own_plane && depth == 0 {
                None
            } else {
                ancestor.perspective
            };
            let here = regions
                .take()
                .zip(map)
                .and_then(|(regions, map)| map_regions(&regions, grow, perspective, map));
            if crate::diagnostics::settings().log_received_regions {
                let reach = ancestor.node.as_ref().map_or(0.0, |node| node.reach());
                RECEIVED.with(|received| {
                    received
                        .borrow_mut()
                        .push((ancestor.cache.id(), here.clone(), reach));
                });
            }
            match (&ancestor.surface, &here) {
                (Some(surface), _) if member => {
                    if let (Some(node), Some(child)) = (&ancestor.node, &child) {
                        node.tell(child, here.clone());
                    }
                    surface.invalidate();
                }
                (_, Some(here)) => {
                    for region in here {
                        ancestor.cache.invalidate_region(*region);
                    }
                }
                _ => ancestor.cache.invalidate(),
            }
            regions = here;
            map = ancestor.place;
            grow = ancestor.reach;
            child.clone_from(&ancestor.node);
            // A layer is a member of a layer around it; anything else is
            // baked into it.
            member = ancestor.surface.is_some();
        }
    });
}

/// For a widget whose picture changes without any cache being invalidated
/// (a `Pager` mid-slide composites its page textures at a moving offset):
/// everything it is drawn into is stale.
#[cfg(test)]
pub(crate) fn invalidate_ancestors() {
    invalidate_outwards(false, None);
}

/// Invalidates what a widget is drawn into, for a widget whose paint changed within
/// `region` only (in its own layout space, which is the innermost enclosing
/// layer's content space): each ancestor is told just that region, carried
/// outwards through the layers' maps.
pub(crate) fn invalidate_ancestors_region(region: Rectangle) {
    let source = Source {
        node: None,
        place: Some(Matrix3d::IDENTITY),
        reach: 0.0,
    };
    invalidate_regions_from(false, Some(vec![region]), &source, true);
}

/// Invalidates everything the widget being updated is drawn into: for a
/// change whose place in the enclosing texture is not known.
pub(crate) fn invalidate_ancestors_whole() {
    invalidate_outwards(false, None);
}

/// Invalidates what a [`Layer`](crate::Layer) is drawn into, when its composite
/// changed (a move, a fade, a warp): it is a member of the layer directly
/// around it, whose own texture does not hold it.
pub(crate) fn invalidate_from_layer(node: Option<&Rc<Node>>) {
    invalidate_outwards(true, node);
}

/// Invalidates what holds the picture of `cache` if `cache` was invalidated
/// since the generation stored in `propagated`, and records the new
/// generation. Returns whether it propagated. Call it *after* the content's
/// `update` (outside the widget's own [`with_ancestor`] scope).
#[cfg(test)]
pub(crate) fn propagate(cache: &TextureCache, propagated: &mut u64) -> bool {
    let generation = cache.generation();
    if generation == *propagated {
        return false;
    }
    *propagated = generation;
    invalidate_outwards(false, None);
    true
}

/// [`propagate`] for the texture of a [`Layer`](crate::Layer); see
/// [`invalidate_from_layer`]. A region invalidation of `cache` reaches every
/// ancestor as regions, from `source`; see [`invalidate_regions_outwards`].
pub(crate) fn propagate_from_layer(
    cache: &TextureCache,
    propagated: &mut u64,
    source: &Source,
) -> bool {
    let generation = cache.generation();
    if generation == *propagated {
        return false;
    }
    *propagated = generation;
    invalidate_regions_outwards(true, cache.damage_regions(), source);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn propagation_happens_once_per_invalidation() {
        let outer = TextureCache::new();
        let inner = TextureCache::new();
        let _ = outer.take_invalidated();
        let mut slot = 0;

        // A fresh cache counts as invalidated once.
        with_ancestor(&outer, || assert!(propagate(&inner, &mut slot)));
        assert!(outer.take_invalidated());

        // Nothing changed: the still-set flag of `inner` is not propagated again.
        assert!(inner.is_invalidated());
        with_ancestor(&outer, || assert!(!propagate(&inner, &mut slot)));
        assert!(!outer.is_invalidated());

        // An explicit invalidation reaches the outer exactly once more.
        inner.invalidate();
        with_ancestor(&outer, || assert!(propagate(&inner, &mut slot)));
        assert!(outer.take_invalidated());
        with_ancestor(&outer, || assert!(!propagate(&inner, &mut slot)));
        assert!(!outer.is_invalidated());
    }

    #[test]
    fn a_region_reaches_a_baking_ancestor_as_a_region_moved_by_the_offset() {
        use iced_core::{Point, Rectangle, Size, Vector};
        let outer = TextureCache::new();
        let inner = TextureCache::new();
        let _ = (outer.take_invalidated(), inner.take_invalidated());
        let mut slot = inner.generation();
        let rect = Rectangle::new(Point::new(10.0, 20.0), Size::new(5.0, 5.0));
        inner.invalidate_region(rect);
        with_ancestor(&outer, || {
            assert!(propagate_from_layer(
                &inner,
                &mut slot,
                &Source {
                    node: None,
                    place: Some(Matrix3d::with_translation(100.0, 0.0, 0.0)),
                    reach: 2.0,
                }
            ));
        });
        assert_eq!(
            outer.damage_regions(),
            Some(vec![rect.expand(2.0) + Vector::new(100.0, 0.0)]),
            "the region, grown by the filter's reach, carried by the map"
        );
        // Without a map: the whole ancestor.
        let _ = outer.take_invalidated();
        inner.invalidate_region(rect);
        with_ancestor(&outer, || {
            assert!(propagate_from_layer(
                &inner,
                &mut slot,
                &Source {
                    node: None,
                    place: None,
                    reach: 0.0,
                }
            ));
        });
        assert!(outer.is_invalidated());
        assert_eq!(outer.damage_regions(), None, "whole");
    }

    #[test]
    fn every_ancestor_on_the_stack_is_invalidated() {
        let grand = TextureCache::new();
        let parent = TextureCache::new();
        let child = TextureCache::new();
        let _ = (grand.take_invalidated(), parent.take_invalidated());
        let mut slot = 0;

        with_ancestor(&grand, || {
            with_ancestor(&parent, || {
                assert!(propagate(&child, &mut slot));
            });
        });
        assert!(grand.is_invalidated() && parent.is_invalidated());
    }

    #[test]
    fn invalidate_ancestors_reaches_every_registered_cache() {
        let outer = TextureCache::new();
        let _ = outer.take_invalidated();
        with_ancestor(&outer, invalidate_ancestors);
        assert!(outer.is_invalidated());
    }

    #[test]
    fn the_stack_is_empty_outside_with_ancestor() {
        let outer = TextureCache::new();
        let _ = outer.take_invalidated();
        with_ancestor(&outer, || {});
        let mut slot = 0;
        assert!(propagate(&TextureCache::new(), &mut slot));
        assert!(
            !outer.is_invalidated(),
            "nothing registered after the scope ended"
        );
    }

    #[test]
    fn a_panic_inside_the_scope_still_pops() {
        let outer = TextureCache::new();
        let _ = outer.take_invalidated();
        let result = std::panic::catch_unwind(|| {
            with_ancestor(&outer, || panic!("boom"));
        });
        assert!(result.is_err());
        let mut slot = 0;
        assert!(propagate(&TextureCache::new(), &mut slot));
        assert!(!outer.is_invalidated(), "the dead ancestor was popped");
    }

    /// A layer is not in the texture of the layer around it: a change to it
    /// stales that layer's surface only; a texture around that bakes it in
    /// goes stale, and so does the layer whose texture holds that one.
    #[test]
    fn a_member_layer_stales_its_parents_surface_not_its_texture() {
        let (outer, outer_surface) = (TextureCache::new(), TextureCache::new());
        let page = TextureCache::new();
        let (inner, inner_surface) = (TextureCache::new(), TextureCache::new());
        for cache in [&outer, &outer_surface, &page, &inner, &inner_surface] {
            let _ = cache.take_invalidated();
        }
        // outer layer > page (baked) > inner layer > a member layer changes.
        with_layer(&outer, &outer_surface, None, || {
            with_ancestor(&page, || {
                with_layer(&inner, &inner_surface, None, || invalidate_from_layer(None));
            });
        });
        assert!(inner_surface.is_invalidated() && !inner.is_invalidated());
        assert!(page.is_invalidated(), "the page bakes the inner layer in");
        assert!(outer.is_invalidated(), "the outer texture holds the page");
        assert!(!outer_surface.is_invalidated() || outer.is_invalidated());

        // A widget baked into a layer's own plane stales that texture.
        let _ = (outer.take_invalidated(), outer_surface.take_invalidated());
        with_layer(&outer, &outer_surface, None, invalidate_ancestors);
        assert!(outer.is_invalidated());
        assert!(!outer_surface.is_invalidated());

        // Two layers deep: surfaces all the way out.
        let _ = outer.take_invalidated();
        let _ = inner_surface.take_invalidated();
        with_layer(&outer, &outer_surface, None, || {
            with_layer(&inner, &inner_surface, None, || invalidate_from_layer(None));
        });
        assert!(inner_surface.is_invalidated() && outer_surface.is_invalidated());
        assert!(!inner.is_invalidated() && !outer.is_invalidated());
    }
}
