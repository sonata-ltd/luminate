//! The ancestor protocol: how an inner texture's invalidation reaches the
//! outer textures it is baked into.
//!
//! A [`Layer`](crate::Layer) wraps its content's `update` in [`with_layer`].
//! A layer *inside* that content then calls [`propagate_from_layer`] after
//! its own `update`: if its cache was invalidated since the last time it
//! propagated, every layer on the stack learns of it in the same frame (its
//! surface, or its own texture for a leaf baked into it). Propagation is
//! keyed on [`TextureCache::generation`], not on the invalidated *flag*: a
//! cache that is invalidated but never drawn (hidden, off-screen, fully
//! transparent) keeps its flag set, and would otherwise re-invalidate its
//! ancestors on every event for as long as it is hidden.
//!
//! The protocol is internal: only this crate's layers take part. A widget
//! outside the crate that records a texture of its own (a fade, say) is a
//! leaf to the layers around it: its paint is baked into their textures,
//! and it reaches them through the shell's redraw like any other widget.
//!
//! The stack is thread-local because iced's widget tree is updated on one
//! thread, re-entrantly.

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

/// A layer whose content `update` is on the stack.
#[derive(Debug, Clone)]
struct Ancestor {
    /// The texture its own plane is recorded into.
    cache: TextureCache,
    /// The surface it composites its own plane and its member layers into
    /// when it must draw them as one (see [`with_layer`]).
    surface: TextureCache,
    /// The perspective its members are seen through, in its layout space:
    /// part of the map from a member's layout space to its own.
    perspective: Option<Matrix3d>,
    /// Its own map into the layout space of the ancestor around it (its
    /// attachment and its composite's map, as last drawn), the perspective
    /// there left out. `None` when it is not one map (a warp) or unknown:
    /// regions go no further as regions.
    place: Option<Matrix3d>,
    /// The map carrying its members into the layout space of the ancestor
    /// around it when it is not grouped (`attachment.relative * picture.children`):
    /// matches drawing for non-grouped parents.
    children_place: Option<Matrix3d>,
    /// Whether this layer composites its members into its own surface before
    /// placing them in its parent.
    grouped: bool,
    /// Its node: where a member's change is accounted.
    node: Rc<Node>,
    /// Its own plane's sampling reach ([`Node::reach`]), used when its own
    /// texture (rather than a member passing through it ungrouped) changed.
    own_reach: f32,
}

/// What each ancestor was told: its texture's id, the regions in its layout
/// space (`None` for everything), and its own sampling reach there
/// ([`Node::reach`]; `0` for a widget that is not a layer).
pub(crate) type Received = (TextureCacheId, Option<Vec<Rectangle>>, f32);

thread_local! {
    static RECEIVED: RefCell<Vec<Received>> = const { RefCell::new(Vec::new()) };
}

/// Takes what ancestors were told since the last call (when logging).
#[cfg(any(test, feature = "internal-testing"))]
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
            .last()
            .map(|ancestor| Rc::clone(&ancestor.node))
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

/// Runs `f` with a [`Layer`](crate::Layer) registered as an ancestor: its
/// texture `own` holds its own plane only, and the layers directly inside
/// it are members composited separately — into `surface` when it draws them
/// as one. Its `node`, as last drawn, gives the perspective its members are
/// seen through, its own map into the layer around it and its reach: see
/// [`Ancestor`].
pub(crate) fn with_layer<R>(
    own: &TextureCache,
    surface: &TextureCache,
    node: &Rc<Node>,
    f: impl FnOnce() -> R,
) -> R {
    let picture = node.picture.get();
    let grouped = picture.as_ref().is_some_and(|picture| picture.grouped);
    let own_reach = node.reach();
    ANCESTORS.with(|stack| {
        stack.borrow_mut().push(Ancestor {
            cache: own.clone(),
            surface: surface.clone(),
            perspective: picture.as_ref().and_then(|picture| picture.perspective),
            place: node.place(),
            children_place: node.children_place(),
            grouped,
            own_reach,
            node: Rc::clone(node),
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

/// Below this, an affine map's linear 2×2 determinant over its linear scale
/// squared counts as zero: not invertible.
const SINGULAR: f64 = 1e-6;

/// Above this squared Frobenius norm of the inverse Jacobian (a millionfold
/// stretch in one direction, matching [`crate::discovery::usable_inverse`]),
/// the map is too ill-conditioned to carry regions reliably.
const MAX_INVERSE_JACOBIAN_NORM2: f64 = 1e12;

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
    // Translation-invariant linear conditioning for affine maps: exclude the
    // translation entries (`entries[2]`, `entries[5]`) so layers positioned past
    // 100 px do not degrade to whole-layer invalidation.
    let entries = flat.to_array().map(f64::from);
    if entries[6] == 0.0 && entries[7] == 0.0 {
        let linear_det = entries[0] * entries[4] - entries[1] * entries[3];
        let linear_size = entries[0]
            .abs()
            .max(entries[1].abs())
            .max(entries[3].abs())
            .max(entries[4].abs());
        if linear_size == 0.0 || (linear_det / (linear_size * linear_size)).abs() < SINGULAR {
            return None;
        }
    }
    let inverse = flat.inverse()?;
    if !finite(&inverse.to_array()) {
        return None;
    }
    // Each region grown by how far a change of its texels reaches through
    // the composite that resamples them (`reach`, in the region's units)
    // before it is carried: the pixels it changes. Check local Jacobian
    // conditioning at each region's corners and centre so an edge-on plane
    // (`rotateY(90°)`) falls back to whole-layer invalidation even if its
    // projected polygon collapses, while translations never affect conditioning.
    // A region wholly behind the eye shows nowhere: nothing to tell.
    let mut mapped = Vec::with_capacity(regions.len());
    for region in regions {
        let grown = region.expand(reach);
        let samples = [
            iced_core::Point::new(grown.x, grown.y),
            iced_core::Point::new(grown.x + grown.width, grown.y),
            iced_core::Point::new(grown.x, grown.y + grown.height),
            iced_core::Point::new(grown.x + grown.width, grown.y + grown.height),
            grown.center(),
        ];
        for point in samples {
            if flat.w_at(point) <= 0.0 {
                continue;
            }
            let [a, b, c, d] = flat.jacobian_at(point).map(f64::from);
            let det = a * d - b * c;
            let norm2 = a * a + b * b + c * c + d * d;
            let inv_norm2 = norm2 / (det * det);
            if !det.is_finite()
                || !norm2.is_finite()
                || norm2 == 0.0
                || !inv_norm2.is_finite()
                || inv_norm2 > MAX_INVERSE_JACOBIAN_NORM2
            {
                return None;
            }
        }
        if let Some(shown) = ClipPolygon::mapped_rect(flat, grown) {
            let bounds = shown.bounds();
            if !(bounds.width.is_finite() && bounds.height.is_finite()) {
                return None;
            }
            let _ = crate::discovery::usable_inverse(flat, bounds)?;
            mapped.push(bounds);
        }
    }
    Some(mapped)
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
                let reach = ancestor.node.reach();
                RECEIVED.with(|received| {
                    received
                        .borrow_mut()
                        .push((ancestor.cache.id(), here.clone(), reach));
                });
            }
            if member {
                // A member is composited into the surface, not baked into
                // the own texture: the group accounts for it on its own.
                if let Some(child) = &child {
                    ancestor.node.tell(child, here.clone());
                }
                ancestor.surface.invalidate();
            } else if let Some(here) = &here {
                for region in here {
                    ancestor.cache.invalidate_region(*region);
                }
            } else {
                ancestor.cache.invalidate();
            }
            regions = here;
            if member && !ancestor.grouped {
                map = ancestor.children_place;
                grow = 0.0;
            } else {
                map = ancestor.place;
                grow = ancestor.own_reach;
            }
            child = Some(Rc::clone(&ancestor.node));
            // Every layer is a member of the layer around it.
            member = true;
        }
    });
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

/// Tells the layers around what holds the picture of `cache` (the texture
/// of a [`Layer`](crate::Layer)) if `cache` was invalidated since the
/// generation stored in `propagated`, and records the new generation;
/// returns whether it told them. Call it *after* the content's `update`
/// (outside the layer's own [`with_layer`] scope). A region invalidation of
/// `cache` reaches every ancestor as regions, from `source`; see
/// [`invalidate_regions_outwards`] and [`invalidate_from_layer`].
pub(crate) fn propagate_from_layer(
    cache: &TextureCache,
    propagated: &mut u64,
    source: &Source,
) -> bool {
    let Some(damage) = cache.damage_since(propagated) else {
        return false;
    };
    invalidate_regions_outwards(true, damage, source);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::{Point, Size, Vector};

    fn layer() -> (TextureCache, TextureCache, Rc<Node>) {
        let own = TextureCache::new();
        let surface = TextureCache::new();
        let node = Node::new(own.clone());
        let _ = (own.take_invalidated(), surface.take_invalidated());
        (own, surface, node)
    }

    fn rect() -> Rectangle {
        Rectangle::new(Point::new(10.0, 20.0), Size::new(5.0, 5.0))
    }

    #[test]
    fn propagation_happens_once_per_invalidation() {
        let (outer, surface, node) = layer();
        let inner = TextureCache::new();
        let mut slot = 0;
        let source = Source {
            node: None,
            place: None,
            reach: 0.0,
        };

        // A fresh cache counts as invalidated once.
        with_layer(&outer, &surface, &node, || {
            assert!(propagate_from_layer(&inner, &mut slot, &source));
        });
        assert!(surface.take_invalidated());

        // Nothing changed: the still-set flag of `inner` is not propagated again.
        assert!(inner.is_invalidated());
        with_layer(&outer, &surface, &node, || {
            assert!(!propagate_from_layer(&inner, &mut slot, &source));
        });
        assert!(!surface.is_invalidated());

        // An explicit invalidation reaches the layer around exactly once more.
        inner.invalidate();
        with_layer(&outer, &surface, &node, || {
            assert!(propagate_from_layer(&inner, &mut slot, &source));
        });
        assert!(surface.take_invalidated());
        with_layer(&outer, &surface, &node, || {
            assert!(!propagate_from_layer(&inner, &mut slot, &source));
        });
        assert!(!surface.is_invalidated());
        assert!(
            !outer.is_invalidated(),
            "a member is not in the own texture"
        );
    }

    /// A member's region reaches the layer around as a region of its layout
    /// space, grown by the member's reach and carried by its map, at any
    /// distance from the origin.
    #[test]
    fn a_members_region_is_told_where_it_lands() {
        let (outer, surface, node) = layer();
        let member = Node::new(TextureCache::new());
        let inner = TextureCache::new();
        let _ = inner.take_invalidated();
        let mut slot = inner.generation();
        for offset in [
            Vector::new(100.0, 0.0),
            Vector::new(1000.0, 2000.0),
            Vector::new(50_000.0, 75_000.0),
        ] {
            inner.invalidate_region(rect());
            with_layer(&outer, &surface, &node, || {
                assert!(propagate_from_layer(
                    &inner,
                    &mut slot,
                    &Source {
                        node: Some(Rc::clone(&member)),
                        place: Some(Matrix3d::with_translation(offset.x, offset.y, 0.0)),
                        reach: 2.0,
                    },
                ));
            });
            let told = node
                .damage_state
                .member_told
                .borrow_mut()
                .remove(&member.id);
            assert_eq!(
                told,
                Some(Some(vec![rect().expand(2.0) + offset])),
                "translation {offset:?}: the region, grown by the reach, carried by the map"
            );
            assert!(surface.take_invalidated());
        }
        // Without a map: everything.
        inner.invalidate_region(rect());
        with_layer(&outer, &surface, &node, || {
            assert!(propagate_from_layer(
                &inner,
                &mut slot,
                &Source {
                    node: Some(Rc::clone(&member)),
                    place: None,
                    reach: 0.0,
                },
            ));
        });
        assert_eq!(
            node.damage_state.member_told.borrow().get(&member.id),
            Some(&None)
        );
    }

    #[test]
    fn every_layer_on_the_stack_learns_of_a_member() {
        let (grand, grand_surface, grand_node) = layer();
        let (parent, parent_surface, parent_node) = layer();
        with_layer(&grand, &grand_surface, &grand_node, || {
            with_layer(&parent, &parent_surface, &parent_node, || {
                invalidate_from_layer(None);
            });
        });
        assert!(grand_surface.is_invalidated() && parent_surface.is_invalidated());
        assert!(!grand.is_invalidated() && !parent.is_invalidated());
    }

    /// A widget baked into a layer's own plane stales that texture, and the
    /// surfaces of the layers further out.
    #[test]
    fn a_leaf_stales_the_own_texture_it_is_baked_into() {
        let (outer, outer_surface, outer_node) = layer();
        let (inner, inner_surface, inner_node) = layer();
        with_layer(&outer, &outer_surface, &outer_node, || {
            with_layer(
                &inner,
                &inner_surface,
                &inner_node,
                invalidate_ancestors_whole,
            );
        });
        assert!(inner.is_invalidated() && !inner_surface.is_invalidated());
        assert!(outer_surface.is_invalidated() && !outer.is_invalidated());

        let _ = (inner.take_invalidated(), outer_surface.take_invalidated());
        with_layer(&outer, &outer_surface, &outer_node, || {
            invalidate_ancestors_region(rect());
        });
        assert_eq!(outer.damage_regions(), Some(vec![rect()]));
    }

    #[test]
    fn the_stack_is_empty_outside_with_layer() {
        let (outer, surface, node) = layer();
        with_layer(&outer, &surface, &node, || {});
        invalidate_ancestors_whole();
        assert!(
            !outer.is_invalidated(),
            "nothing registered after the scope ended"
        );
        assert!(enclosing_layer().is_none());
    }

    #[test]
    fn a_panic_inside_the_scope_still_pops() {
        let (outer, surface, node) = layer();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_layer(&outer, &surface, &node, || panic!("boom"));
        }));
        assert!(result.is_err());
        invalidate_ancestors_whole();
        assert!(!outer.is_invalidated(), "the dead ancestor was popped");
    }

    #[test]
    fn regional_invalidation_preserves_localisation_under_perspective() {
        // Perspective combined with a large translation must also preserve localisation.
        let perspective = Matrix3d::with_translation(1050.0, 2050.0, 0.0)
            * Matrix3d::with_perspective(Some(800.0))
            * Matrix3d::with_translation(-1050.0, -2050.0, 0.0);
        let tilted = Matrix3d::with_translation(1000.0, 2000.0, 0.0)
            * Matrix3d::with_rotation_y(30.0_f32.to_radians());
        let mapped = map_regions(&[rect()], 1.0, Some(perspective), tilted);
        assert!(
            mapped.as_ref().is_some_and(|regions| regions.len() == 1),
            "tilted layer at (1000, 2000) under perspective must preserve localised regions"
        );
    }

    #[test]
    fn singular_and_edge_on_maps_invalidate_whole() {
        let rect = rect();

        // Zero scale: singular.
        let zero_scale =
            Matrix3d::with_translation(1000.0, 2000.0, 0.0) * Matrix3d::with_scale(0.0, 1.0, 1.0);
        assert_eq!(map_regions(&[rect], 0.0, None, zero_scale), None);

        // Edge-on rotateY(90°) without perspective.
        let edge_on = Matrix3d::with_translation(1000.0, 2000.0, 0.0)
            * Matrix3d::with_rotation_y(std::f32::consts::FRAC_PI_2);
        assert_eq!(map_regions(&[rect], 0.0, None, edge_on), None);

        // Edge-on rotateY(90°) under perspective whose eye lies on the rotated plane's axis.
        let perspective = Matrix3d::with_translation(1000.0, 2000.0, 0.0)
            * Matrix3d::with_perspective(Some(800.0))
            * Matrix3d::with_translation(-1000.0, -2000.0, 0.0);
        assert_eq!(map_regions(&[rect], 0.0, Some(perspective), edge_on), None);
    }
}
