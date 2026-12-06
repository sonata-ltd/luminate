//! Source-owned snapshot capture (`take_layer`, `take_context`), multipart
//! snapshot partitioning, frame-boundary publication, and feedback fixed-point
//! comparison.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use iced_animate::transform::{Homography, Matrix3d, Transform};
use iced_core::{Point, Rectangle, Size, Vector};

use crate::clip::ClipPolygon;
use crate::context::ContextPlane;
use crate::filter::FilterQuality;
use crate::record::{Composite, Record, SnapshotRenderer};
use crate::texture_cache::{TextureCache, TextureCacheId};

use super::{
    Damage, Node, Picture, RUNTIMES, ReadInstance, Reader, Registry, Shared, SnapshotVersion,
    SourceHeld, SourceRead, Strategy, TileKey, TiledSource, as_last_drawn, backdrop_stamp, clipped,
    context_entry, context_pieces, draw_own_plane, drawn_elsewhere, ensure_runtime, find_layer,
    footprint, hash_clip_polygon, hash_context_plane, hash_entry_placement, hash_opt_picture,
    hash_picture, is_closing, layer_entry, lock, matrix_of, matrix_of_homography, member_frame,
    note_foreign, overflowing, prune_runtimes, reader_layer, registry_of, release_closing, render,
    resolve, shared_id, then, tile_generations, to_root, total_records,
};

thread_local! {
    /// How many backdrop captures are being drawn (`Behind::draw`): a pane
    /// over a named source drawn inside one keeps its backdrop as it was
    /// last drawn (`prepare_backdrop`).
    pub(super) static CAPTURING: Cell<u32> = const { Cell::new(0) };
}

/// Runs `f` with [`CAPTURING`] incremented, decrementing on return or unwind.
pub(super) fn with_capturing<R>(f: impl FnOnce() -> R) -> R {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = CAPTURING.try_with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    CAPTURING.with(|depth| depth.set(depth.get() + 1));
    let _restore = Restore;
    f()
}
thread_local! {
    /// The placement of every recording being drawn this frame by an owner
    /// that knows where it will composite it (D44 P2, the revision's
    /// Q-R2 (i)): the texture recorded, and the map from its logical
    /// target's grid (the drawing's coordinates inside `record_window`, in
    /// logical pixels) to the window's logical pixels, through this frame's
    /// owner composite. Innermost last. The same for every window of one
    /// target, so a reader inside is placed alike whatever tile it is in,
    /// and this frame, not where the tile was last composited.
    pub(super) static PLACEMENTS: RefCell<Vec<(TextureCacheId, Homography)>> =
        const { RefCell::new(Vec::new()) };
}

/// From `map`'s domain (a space whose map into the renderer's current one
/// is `map`) to the window's logical pixels, this frame: through the
/// current transformation, then, inside a recording, through its owner's
/// placement ([`PLACEMENTS`]); a recording no owner placed (or placed by
/// earlier code) through where its texture was last composited
/// ([`resolve`]). `None` when a map collapses or nothing placed it.
pub(crate) fn to_window<R: SnapshotRenderer>(renderer: &R, map: Homography) -> Option<Homography> {
    use iced_animate::transform::Affine;
    let here = Homography::from(Affine::from(renderer.transformation())) * map;
    let Some(space) = renderer.recording() else {
        return Some(here);
    };
    let placed = PLACEMENTS.with(|placements| {
        placements
            .borrow()
            .iter()
            .rev()
            .find(|(id, _)| *id == space.0)
            .map(|(_, placed)| *placed)
    });
    if let Some(placed) = placed {
        return Some(placed * here);
    }
    let scale = renderer.scale_factor();
    let in_texels = in_own_pixels(
        renderer,
        Homography::from(Affine::with_scale(scale, scale)) * here,
    );
    resolve(renderer, in_texels, Some(space))
}

/// Runs `f` with `cache`'s recording placed at `placed` (see
/// [`PLACEMENTS`]); `None` places nothing.
pub(super) fn placing<T>(
    cache: &TextureCache,
    placed: Option<Homography>,
    f: impl FnOnce() -> T,
) -> T {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            PLACEMENTS.with(|placements| {
                let _ = placements.borrow_mut().pop();
            });
        }
    }
    let Some(placed) = placed else {
        return f();
    };
    PLACEMENTS.with(|placements| placements.borrow_mut().push((cache.id(), placed)));
    let _pop = Pop;
    f()
}

/// Where a recording an owner composites under `drawn` (from the owner's
/// layout space into its current one) lies this frame: the map from the
/// drawing's space inside it to the window's logical pixels, for
/// [`record_window`]'s `placed`. Its bits, hashed, are what a recording
/// holding a snapshot reader is kept by (`reads_placed`): moved, it is
/// recorded again (Q-R2 (i)).
pub(super) fn owner_placement<R: SnapshotRenderer>(
    renderer: &R,
    drawn: &Composite,
) -> Option<Homography> {
    to_window(renderer, drawn.transform.flatten())
}

/// Whether anything `node` draws reads a named source through its
/// placement (a `Backdrop::of` reader, itself or a member's, at any
/// depth): a recording holding it depends on where it is composited.
pub(super) fn reads_placed(node: &Node) -> bool {
    let has_named = |n: &Node| {
        n.picture.get().is_some_and(|picture| {
            picture
                .effects
                .backdrop
                .as_ref()
                .is_some_and(|(_, b)| b.source().is_some())
        })
    };
    if has_named(node) {
        return true;
    }
    let mut stack: Vec<Rc<Node>> = node.members.borrow().iter().rev().cloned().collect();
    while let Some(member) = stack.pop() {
        if has_named(&member) {
            return true;
        }
        let members = member.members.borrow();
        stack.extend(members.iter().rev().cloned());
    }
    false
}

/// The bits of `placed`, hashed, when `node`'s recording depends on them.
pub(super) fn placed_stamp(node: &Node, placed: Option<Homography>) -> u64 {
    use std::hash::{Hash, Hasher};
    if !reads_placed(node) {
        return 0;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    placed
        .map(|placed| placed.to_array().map(f32::to_bits))
        .hash(&mut hasher);
    hasher.finish()
}

/// `to_grid`, a map into the device grid the renderer's drawing computes
/// in, carried into the pixels of the texture it records into: less the
/// texture's whole-pixel place in that grid (`record_in_grid`), so that a
/// map noted inside a window of a logical target is in that window's own
/// pixels, as [`resolve`] reads it.
pub(super) fn in_own_pixels<R: SnapshotRenderer>(renderer: &R, to_grid: Homography) -> Homography {
    let (x, y) = renderer.recording_grid();
    if (x, y) == (0, 0) {
        return to_grid;
    }
    #[allow(clippy::cast_precision_loss)] // whole texels within `2^24`
    let shift = Homography::from(iced_animate::transform::Affine::with_translation(
        Vector::new(-(x as f32), -(y as f32)),
    ));
    shift * to_grid
}

/// Draws a named source's layer as a backdrop root is drawn behind its
/// panes (`render_prefix`'s root): its own plane without its own effects,
/// then all its members, in its parent's layout space carried by `map`.
pub(super) fn render_source<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    map: Matrix3d,
    viewport: Rectangle,
    elements: Option<&Elements>,
) {
    let Some(picture) = node.picture.get() else {
        return;
    };
    if picture.hidden {
        return;
    }
    let mut own = picture.composite.clone().opacity(1.0);
    // A snapshot part reads the source's own tiles as one picture.
    own.sample_family = crate::sampling::fresh_family();
    let to_own = map * own.transform.to_matrix();
    let drawn = own.transform(Transform::from(to_own)).clip(None);
    draw_own_plane(node, &picture, renderer, Some(drawn), viewport);
    let carried = map * picture.children;
    let members = node.members.borrow().clone();
    // A snapshot part used to visit every retained member, even when only
    // one small member damaged one part. That made each dirty COW tile cost
    // almost a whole-source replay (D24). Cull only when the entire source
    // is independently drawn and affine, and this member's exact retained
    // footprint misses the part. Requiring the whole source prevents an
    // earlier ordinary sibling being removed when a later Root/backdrop
    // sibling reads it. Context sample witnesses, backdrop/root reads,
    // filters and projective subtrees deliberately keep the conservative
    // full traversal.
    let spatial = map.flatten().to_affine().is_some()
        && independently_spatial(node)
        && elements.is_some_and(|elements| {
            elements.members.len() == members.len()
                && elements
                    .members
                    .iter()
                    .zip(&members)
                    .all(|((identity, _, _), member)| *identity == member.id.raw())
        });
    for (index, member) in members.iter().enumerate() {
        if spatial
            && elements
                .is_some_and(|elements| !damage_reaches(&elements.members[index].1, viewport))
        {
            continue;
        }
        crate::diagnostics::add(|local| &local.snapshot_member_draws, 1);
        if let Some((to_member, member_clip)) =
            member_frame(member, carried, picture.perspective, None)
        {
            render(
                member,
                renderer,
                Some(to_member),
                None,
                member_clip.as_ref(),
                viewport,
            );
        }
    }
}

/// Whether a retained subtree can affect only its conservative painted
/// footprint. This is intentionally narrower than what the geometry engine
/// can sometimes prove: D24's optimisation must not discard a backdrop
/// dependency, a D83 sampling-only witness, filter support, or projective
/// content merely because it paints outside the part being recorded.
pub(super) fn independently_spatial(node: &Node) -> bool {
    let Some(picture) = node.picture.get() else {
        return false;
    };
    if picture.preserves
        || picture.perspective.is_some()
        || picture.effects.backdrop.is_some()
        || !picture.effects.filter.is_identity()
        || !matches!(picture.composite.warp, crate::warp::Warp::None)
        || picture
            .composite
            .transform
            .to_matrix()
            .flatten()
            .to_affine()
            .is_none()
        || picture.children.flatten().to_affine().is_none()
    {
        return false;
    }
    node.members
        .borrow()
        .iter()
        .all(|member| independently_spatial(member))
}

/// Whether a conservative retained footprint can contribute to `viewport`.
/// Half-open rectangles agree with snapshot part ownership; gutters are
/// already part of the viewport handed to `render_source`.
pub(super) fn damage_reaches(damage: &Damage, viewport: Rectangle) -> bool {
    match damage {
        Damage::Whole => true,
        Damage::None => false,
        Damage::Regions(regions) => regions.iter().any(|region| {
            region.x < viewport.x + viewport.width
                && viewport.x < region.x + region.width
                && region.y < viewport.y + viewport.height
                && viewport.y < region.y + region.height
        }),
    }
}

/// Whether `pane`'s read of the named source `source` is feedback: the
/// source's picture holds the pane — it is the pane's own texture or an
/// ancestor's — or holds a pane over a named source whose picture does, at
/// any remove (A reads B while B reads A). Decided from the scene, not
/// from the order it is drawn in, so every read of one frame decides alike.
pub(super) fn is_feedback(pane: &Node, source: TextureCacheId) -> bool {
    let mut holders = std::collections::HashSet::new();
    let _ = holders.insert(pane.own.borrow().id());
    let mut ancestor = pane.parent.borrow().upgrade();
    let mut outermost = None;
    while let Some(layer) = ancestor {
        let _ = holders.insert(layer.own.borrow().id());
        ancestor = layer.parent.borrow().upgrade();
        outermost = Some(layer);
    }
    // A layer of the pane's own scene is found in it, drawn yet or not;
    // one of another scene where it was drawn.
    let lookup = |id: TextureCacheId| {
        let in_scene = match &outermost {
            Some(top) => find_layer(top, id),
            None => pane
                .members
                .borrow()
                .iter()
                .find_map(|member| find_layer(member, id)),
        };
        in_scene.or_else(|| {
            reader_layer(pane.lifecycle_state.drawn_by.get(), id)
                .and_then(|entry| entry.node.upgrade())
        })
    };
    let mut seen = std::collections::HashSet::new();
    let mut sources = vec![source];
    while let Some(id) = sources.pop() {
        if holders.contains(&id) {
            return true;
        }
        if !seen.insert(id) {
            continue;
        }
        let Some(node) = lookup(id) else {
            continue;
        };
        let mut layers = vec![node];
        while let Some(layer) = layers.pop() {
            if let Some(picture) = layer.picture.get()
                && let Some((_, backdrop)) = &picture.effects.backdrop
                && let Some(named) = backdrop.source()
            {
                sources.push(named.id());
            }
            layers.extend(layer.members.borrow().iter().cloned());
        }
    }
    false
}

/// A source-owned frame-boundary snapshot (D19): the source as a completed
/// frame left it, immutable until the next boundary, shared by every reader
/// of the source on one renderer — snapshot reads of `Backdrop::of` (D8
/// feedback and D11 cross-scene reads alike) and panes of glass over it.
///
/// It covers the source's drawable extent in the source's own coordinates:
/// a layer's own plane without its own effects and its members, over its
/// extent grown by their overflow (`overflowing`), at the layer's texture
/// scale; a texture no layer draws, its texels as last recorded. It is
/// placed in device pixels where that frame drew the source, and each
/// reader samples it through its own current transform (`pane_back`): a
/// reader that moves samples elsewhere in the same snapshot, never what an
/// earlier position of its own happened to cover.
///
/// **First read.** A snapshot is taken at a boundary for a source some
/// reader asked for (`demand_snapshot`) in the frame before or in this
/// frame's update, from the source as the frame before completed it. So a
/// reader added to an interface whose source was drawn in an earlier frame
/// reads it from its first frame; a source drawn for the first time in a
/// frame (the first frame of a window, a source just added) has no
/// snapshot in that frame: its readers read a transparent backdrop (their
/// own content still draws) and the frame after asks for the next.
///
/// **Frame consistency.** Every read on one renderer between two boundaries
/// sees the same snapshot: the source as the latest frame completed before
/// the boundary left it — its pictures as they stood when that frame drew
/// them (`as_last_drawn`), its textures, its placement — whatever order the
/// frame then draws scenes, readers and the source in. Snapshots are kept
/// in the renderer's texture store (`Registry`, D22), freed with it, and
/// taken only from what that renderer drew: a source drawn by another
/// window's renderer is not read (that transport is D15's, and its
/// placement D21's).
pub(super) struct Snapshot {
    /// The source, by its texture: what its readers name.
    pub(super) source: TextureCache,
    /// The published version's textures (one per part or tile), immutable:
    /// read until a boundary publishes another, and shared, tile by tile,
    /// with the versions after it that a change did not damage there (D23).
    pub(super) published: Vec<TextureCache>,
    /// Level zero and native-storage mip levels of the immutable published
    /// content version. Placement-only changes retain this exact object.
    pub(super) pixels: Option<std::sync::Arc<crate::snapshot::Pixels>>,
    /// Textures no published version holds, which the next boundary records
    /// into before it allocates any; what it leaves is let go of.
    pub(super) spares: Vec<TextureCache>,
    /// What the published version was taken from, element by element: what
    /// the next one's damage is found against (`Elements`).
    pub(super) elements: Option<Elements>,
    /// Whether a source too large to take was logged.
    pub(super) refused: bool,
    /// What the published texture holds; `None` before anything was taken
    /// and once the source is closed (a transparent backdrop).
    pub(super) holds: Option<Held>,
    /// The latest frame a reader asked for it in (`demand_snapshot`): taken
    /// at a boundary only while read.
    pub(super) wanted: u64,
    /// The boundary that last attempted this source, including unavailable sources.
    pub(super) attempted_frame: Option<u64>,
    /// Whether a layer drew the source when it was last taken: gone, it is a
    /// closed source, which reads nothing, not the texture it left (D11).
    pub(super) was_layer: bool,
    /// The comparisons decided (D12), by the boundary frame whose snapshot
    /// was compared with the one published before it: whether anything of
    /// it changed (`TextureRenderer::compare_textures`, exact). A result is
    /// a fact about that boundary's snapshot only.
    pub(super) results: Vec<(u64, bool)>,
    /// The source's inputs (`snapshot_inputs`) at the last boundary, and the
    /// earliest boundary since which they have stayed the same.
    pub(super) inputs: Option<u64>,
    pub(super) steady_since: u64,
    /// The immutable projected pixel publication. Incremented only when its
    /// exact pixels or source-space content metadata change (D21 Q5).
    pub(super) content_version: u64,
    /// The placement record accompanying `content_version`. A placement-only
    /// move increments this without recording or comparing pixels.
    pub(super) placement_version: u64,
}

impl Snapshot {
    /// Nothing taken yet, asked for in `frame`.
    pub(super) fn new(source: &TextureCache, frame: u64) -> Self {
        Self {
            source: source.clone(),
            published: Vec::new(),
            pixels: None,
            spares: Vec::new(),
            elements: None,
            refused: false,
            holds: None,
            wanted: frame,
            attempted_frame: None,
            was_layer: false,
            results: Vec::new(),
            inputs: None,
            steady_since: frame,
            content_version: 0,
            placement_version: 0,
        }
    }
}

/// What a published snapshot holds (`Snapshot`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Held {
    /// The extent it covers in the source's layout space (a texture no layer
    /// draws: its logical pixels), its texels per pixel, and its parts (one
    /// when it fits a texture).
    pub(crate) extent: Rectangle,
    /// S(0, 0), the source widget's authored layout origin, expressed in
    /// the stored snapshot coordinates used by `extent` and `parts`.
    pub(crate) layout_origin: Point,
    pub(crate) scale: f32,
    /// Physical pixels per logical pixel of the completed source window.
    /// Independent of the snapshot's texel density (`scale`).
    pub(crate) window_scale: f32,
    pub(crate) parts: Vec<Part>,
    /// From its space (the source's layout space) to the window's logical
    /// pixels, where the frame it was taken from drew the source: logical,
    /// so that a scale change since leaves it where it lay.
    pub(crate) to_root: Homography,
    /// The source as it was taken (`Taken::stamp`).
    pub(crate) stamp: u64,
    /// Exact structured content evidence. Hashes may index caches, but never
    /// prove an unchanged publication (D12/D21 Q5).
    pub(super) content: SnapshotContent,
    /// Whether the store knows where it lies, for glass to read it
    /// (`place_for_glass`).
    pub(crate) placed: bool,
    /// The boundary that produced this placement record. Idle boundaries do
    /// not change it.
    pub(crate) source_frame: u64,
}

/// Exact source state whose equality permits reusing published pixels.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum SnapshotContent {
    Layer(Box<LayerSnapshotContent>),
    Texture {
        id: TextureCacheId,
        generation: u64,
        records: u64,
        size: Size<u32>,
    },
    /// The exact projected plane structure rendered into a context snapshot,
    /// expressed relative to the snapshot extent so a pure placement move
    /// changes Vp without invalidating unchanged pixels.
    Context(Box<ContextSnapshotContent>),
}

#[derive(Debug, Clone)]
pub(super) struct ContextSnapshotContent {
    pub(super) pieces: Vec<(Vec<ContextPlane>, ClipPolygon)>,
    /// Cache handles share mutable counters. Capture those counters now,
    /// rather than reading the prior evidence's handles after a rerecord.
    pub(super) caches: Vec<ContextCacheVersion>,
    /// Complex deferred sampling must use the existing native comparison
    /// until all of its non-cache inputs have structural equality here.
    pub(super) reusable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ContextCacheVersion {
    pub(super) id: TextureCacheId,
    pub(super) generation: u64,
    pub(super) records: u64,
    pub(super) invalidated: bool,
}

impl ContextCacheVersion {
    pub(super) fn capture(cache: &TextureCache) -> Self {
        Self {
            id: cache.id(),
            generation: cache.generation(),
            records: cache.record_count(),
            invalidated: cache.is_invalidated(),
        }
    }
}

pub(super) fn context_picture_cache_versions(
    picture: &crate::glass_graph::GlassPicture,
    caches: &mut Vec<ContextCacheVersion>,
) {
    caches.extend(
        picture
            .parts
            .iter()
            .map(|part| ContextCacheVersion::capture(&part.cache)),
    );
    caches.extend(picture.post.iter().map(ContextCacheVersion::capture));
}

pub(super) fn context_plane_cache_versions(
    plane: &ContextPlane,
    caches: &mut Vec<ContextCacheVersion>,
) -> bool {
    caches.push(ContextCacheVersion::capture(&plane.cache));
    let mut reusable = plane.snapshot.is_none() && plane.sample_read.is_none();
    if let Some(glass) = &plane.glass {
        match &glass.backdrop {
            crate::glass_graph::GlassBackdrop::Named(named) => {
                caches.push(ContextCacheVersion::capture(&named.cache));
            }
            crate::glass_graph::GlassBackdrop::Prepared(published)
            | crate::glass_graph::GlassBackdrop::NamedPrepared(published) => {
                context_picture_cache_versions(&published.picture, caches);
            }
            crate::glass_graph::GlassBackdrop::Root
            | crate::glass_graph::GlassBackdrop::NamedTransparent => {}
        }
        reusable &= context_plane_cache_versions(&glass.reader, caches);
        caches.push(ContextCacheVersion::capture(&glass.source));
        if let Some(picture) = &glass.picture {
            caches.push(ContextCacheVersion::capture(picture));
        }
        if let Some(filtered) = &glass.filtered {
            context_picture_cache_versions(filtered, caches);
        }
        reusable &= glass.post_filter.is_none();
    }
    reusable
}

impl PartialEq for ContextSnapshotContent {
    fn eq(&self, other: &Self) -> bool {
        if self.pieces.len() != other.pieces.len()
            || self.caches != other.caches
            || self.reusable != other.reusable
        {
            return false;
        }
        let mut families = (
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
        );
        let mut blocks = (
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
        );
        self.pieces
            .iter()
            .zip(&other.pieces)
            .all(|((a, ac), (b, bc))| {
                ac == bc
                    && a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(a, b)| context_plane_content_eq(a, b, &mut families, &mut blocks))
            })
    }
}

pub(super) fn equivalent_label(
    a: u64,
    b: u64,
    labels: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
) -> bool {
    if a == 0 || b == 0 {
        return a == b;
    }
    match (labels.0.get(&a), labels.1.get(&b)) {
        (Some(mapped), Some(back)) => *mapped == b && *back == a,
        (None, None) => {
            let _ = labels.0.insert(a, b);
            let _ = labels.1.insert(b, a);
            true
        }
        _ => false,
    }
}

pub(super) fn cache_content_eq(a: &TextureCache, b: &TextureCache) -> bool {
    a.id() == b.id()
        && a.generation() == b.generation()
        && a.record_count() == b.record_count()
        && a.is_invalidated() == b.is_invalidated()
}

pub(super) fn glass_picture_content_eq(
    a: &crate::glass_graph::GlassPicture,
    b: &crate::glass_graph::GlassPicture,
) -> bool {
    a.region == b.region
        && a.parts.len() == b.parts.len()
        && a.parts.iter().zip(&b.parts).all(|(a, b)| {
            cache_content_eq(&a.cache, &b.cache)
                && a.to_device == b.to_device
                && a.size == b.size
                && a.storage == b.storage
                && a.owned == b.owned
        })
}

pub(super) fn glass_backdrop_content_eq(
    a: &crate::glass_graph::GlassBackdrop,
    b: &crate::glass_graph::GlassBackdrop,
) -> bool {
    match (a, b) {
        (crate::glass_graph::GlassBackdrop::Root, crate::glass_graph::GlassBackdrop::Root)
        | (
            crate::glass_graph::GlassBackdrop::NamedTransparent,
            crate::glass_graph::GlassBackdrop::NamedTransparent,
        ) => true,
        (
            crate::glass_graph::GlassBackdrop::Named(a),
            crate::glass_graph::GlassBackdrop::Named(b),
        ) => a == b && cache_content_eq(&a.cache, &b.cache),
        (
            crate::glass_graph::GlassBackdrop::Prepared(a),
            crate::glass_graph::GlassBackdrop::Prepared(b),
        )
        | (
            crate::glass_graph::GlassBackdrop::NamedPrepared(a),
            crate::glass_graph::GlassBackdrop::NamedPrepared(b),
        ) => a == b && glass_picture_content_eq(&a.picture, &b.picture),
        _ => false,
    }
}

pub(super) fn context_glass_content_eq(
    a: &crate::glass_graph::GlassPlane,
    b: &crate::glass_graph::GlassPlane,
    families: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
    blocks: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
) -> bool {
    a.identity == b.identity
        && a.root == b.root
        && glass_backdrop_content_eq(&a.backdrop, &b.backdrop)
        && context_plane_content_eq(&a.reader, &b.reader, families, blocks)
        && cache_content_eq(&a.source, &b.source)
        && match (&a.picture, &b.picture) {
            (Some(a), Some(b)) => cache_content_eq(a, b),
            (None, None) => true,
            _ => false,
        }
        && a.picture_version == b.picture_version
        // `publication` is an output side channel, not a pixel input.
        && a.frost == b.frost
        && a.mirror == b.mirror
        && match (&a.filtered, &b.filtered) {
            (Some(a), Some(b)) => glass_picture_content_eq(a, b),
            (None, None) => true,
            _ => false,
        }
}

pub(super) fn context_plane_content_eq(
    a: &ContextPlane,
    b: &ContextPlane,
    families: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
    blocks: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
) -> bool {
    cache_content_eq(&a.cache, &b.cache)
        && a.bounds == b.bounds
        && a.content == b.content
        && a.transform == b.transform
        && a.backface == b.backface
        && a.opacity.to_bits() == b.opacity.to_bits()
        && a.corners == b.corners
        && a.filter == b.filter
        && a.clip == b.clip
        && a.shape == b.shape
        && a.window == b.window
        && equivalent_label(a.sample_family, b.sample_family, families)
        && a.sample_owned == b.sample_owned
        && a.sample_grid == b.sample_grid
        && a.sample_only == b.sample_only
        && a.warp == b.warp
        && a.piece == b.piece
        && a.hit == b.hit
        && a.support == b.support
        && a.nested_order == b.nested_order
        && equivalent_label(u64::from(a.block), u64::from(b.block), blocks)
        && a.op == b.op
        && match (&a.glass, &b.glass) {
            (Some(a), Some(b)) => context_glass_content_eq(a, b, families, blocks),
            (None, None) => true,
            _ => false,
        }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct LayerSnapshotContent {
    pub(super) identity: u64,
    pub(super) picture: Option<Picture>,
    pub(super) own: (TextureCacheId, u64, u64, bool),
    pub(super) tiles: Vec<(TileKey, u64, bool)>,
    pub(super) strategy: Strategy,
    pub(super) content_version: u64,
    pub(super) list_version: u64,
    pub(super) members: Vec<(Option<Rectangle>, LayerSnapshotContent)>,
}

pub(super) type SurfaceBackdropEvidence = (u64, Option<(TextureCacheId, u64, u64, Rectangle)>);

/// Exact inputs of an intentional pre-composite P store. The version
/// hash remains a quick invalidation hint, never the equality witness.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct SurfaceEvidence {
    pub(super) content: LayerSnapshotContent,
    pub(super) placement: Option<Homography>,
    pub(super) backdrops: Vec<SurfaceBackdropEvidence>,
}

pub(super) fn surface_evidence(
    node: &Rc<Node>,
    keeps: bool,
    include_backdrop: bool,
    placement: Option<Homography>,
) -> SurfaceEvidence {
    fn collect(
        node: &Rc<Node>,
        root: bool,
        keeps: bool,
        include_backdrop: bool,
        backdrops: &mut Vec<SurfaceBackdropEvidence>,
    ) -> LayerSnapshotContent {
        let mut picture = node.picture.get();
        if root && let Some(picture) = &mut picture {
            // These operations happen after P. Child operations remain
            // untouched because they are actually recorded into P.
            picture.composite = Composite::new(FilterQuality::Bilinear);
            picture.children = Matrix3d::IDENTITY;
            let backdrop = include_backdrop
                .then(|| picture.effects.backdrop.clone())
                .flatten();
            picture.effects = crate::node::picture::VisualEffects {
                backdrop,
                ..crate::node::picture::VisualEffects::default()
            };
        }
        if !root || include_backdrop {
            backdrops.push((node.id.raw(), None));
        }
        let members = if root && keeps {
            Vec::new()
        } else {
            node.members
                .borrow()
                .iter()
                .map(|member| {
                    let attachment = member.attachment.get();
                    let mut held = collect(member, false, false, true, backdrops);
                    if let Some(picture) = &mut held.picture {
                        let at = matrix_of(attachment.relative);
                        picture.composite.transform =
                            Transform::from(at * picture.composite.transform.to_matrix());
                        picture.children = at * picture.children;
                    }
                    (attachment.clip, held)
                })
                .collect()
        };
        let own = node.own.borrow();
        LayerSnapshotContent {
            identity: node.id.raw(),
            picture,
            own: (
                own.id(),
                own.generation(),
                own.record_count(),
                own.is_invalidated(),
            ),
            tiles: tile_generations(node, None),
            strategy: node.lifecycle_state.strategy.get(),
            content_version: node.damage_state.content_version.get(),
            list_version: node.lifecycle_state.list_version.get(),
            members,
        }
    }
    let mut backdrops = Vec::new();
    let content = collect(node, true, keeps, include_backdrop, &mut backdrops);
    SurfaceEvidence {
        content,
        placement: reads_placed(node).then_some(placement).flatten(),
        backdrops,
    }
}

/// Asks for `source`'s snapshot on `renderer` (D19): the next boundaries
/// take it while it is asked for, by every reader alike. The published
/// snapshot, if there is one: its textures, and what they hold.
pub(super) fn demand_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Option<(
    Vec<TextureCache>,
    SourceHeld,
    SnapshotVersion,
    std::sync::Arc<crate::snapshot::Pixels>,
)> {
    let frame = renderer.frame();
    let registry = registry_of(renderer);
    let mut registry = lock(&registry);
    let generation = u64::try_from(registry.id)
        .expect("snapshot store identity does not fit a publication generation");
    let snapshot = registry
        .snapshots
        .entry(source.id())
        .or_insert_with(|| Snapshot::new(source, frame));
    snapshot.wanted = snapshot.wanted.max(frame);
    let held = SourceHeld::from(snapshot.holds.as_ref()?);
    let textures = snapshot.published.clone();
    let pixels = snapshot.pixels.clone()?;
    let version = SnapshotVersion {
        generation,
        content: snapshot.content_version,
        placement: snapshot.placement_version,
    };
    drop(registry);
    // A texture freed meanwhile holds nothing: the next boundary takes the
    // source again.
    textures
        .iter()
        .all(|texture| renderer.holds(texture))
        .then_some((textures, held, version, pixels))
}

/// The published snapshot `node`'s read names, without asking for it.
pub(super) fn published_snapshot(node: &Node) -> Option<(Vec<TextureCache>, Held)> {
    let (store, source) = node
        .glass_state
        .backdrop_history
        .borrow()
        .as_ref()
        .map(|reader| (reader.store.clone(), reader.source))?;
    let registry = store.upgrade()?;
    let registry = lock(&registry);
    let snapshot = registry.snapshots.get(&source)?;
    Some((snapshot.published.clone(), snapshot.holds.clone()?))
}

/// Notes `node` as a snapshot reader of `source` and asks for the snapshot:
/// on its draw, and on its update (`demand_backdrop`), so that a boundary
/// before its first draw takes it.
pub(super) fn note_reader<R: SnapshotRenderer>(node: &Node, source: &TextureCache, renderer: &R) {
    let store = std::sync::Arc::downgrade(&renderer.snapshots().registry);
    node.lifecycle_state.drawn_by.set(renderer.frames_of());
    let feedback = is_feedback(node, source.id());
    let mut reader = node.glass_state.backdrop_history.borrow_mut();
    match reader.as_mut() {
        Some(reader)
            if reader.source == source.id() && std::sync::Weak::ptr_eq(&reader.store, &store) =>
        {
            reader.feedback = feedback;
        }
        _ => {
            *reader = Some(Reader {
                store,
                source: source.id(),
                feedback,
            });
        }
    }
    drop(reader);
    let _ = demand_snapshot(renderer, source);
}

/// On a layer's update (before the frame's boundary): a layer reading a
/// named source as a snapshot asks for it now, so the boundary takes it for
/// the reader's first frame when the source was drawn before (D19, the
/// first-read contract).
pub(crate) fn demand_backdrop<R: SnapshotRenderer>(node: &Node, renderer: &R) {
    node.lifecycle_state.drawn_by.set(renderer.frames_of());
    let picture = node.picture.get();
    let named_backdrop = picture
        .as_ref()
        .and_then(|picture| picture.effects.backdrop.as_ref())
        .and_then(|(_, backdrop)| Some((backdrop, backdrop.source()?)));
    let Some((backdrop, named)) = named_backdrop else {
        // A cached widget can outlive its named backdrop. Release the tree's
        // lease and imported textures as soon as the new picture drops it.
        *node.glass_state.source_read.borrow_mut() = ReadInstance::default();
        return;
    };
    note_reader(node, named, renderer);
    let read = SourceRead::configured(
        named.clone(),
        backdrop.publisher(),
        backdrop.mapping().unwrap_or_default(),
    );
    let _ = read.register_interest(renderer, &mut node.glass_state.source_read.borrow_mut());
}

/// Whether `node`, on this frame's update, is a source some reader of this
/// renderer reads as a snapshot (D19) and changed: its first picture, a
/// picture or version other than the frame before's, or its texture to be
/// recorded again. Its readers adopt the change at the next frame's
/// boundary, so that frame is asked for: an idle reader, or one updated
/// before the source, cannot see the change itself.
pub(crate) fn read_late_changed<R: SnapshotRenderer>(node: &Node, renderer: &R) -> bool {
    let id = node.own.borrow().id();
    let frame = renderer.frame();
    let registry = registry_of(renderer);
    let read = lock(&registry)
        .snapshots
        .get(&id)
        .is_some_and(|snapshot| snapshot.wanted.saturating_add(1) >= frame);
    if !read {
        return false;
    }
    let changed = node.before.borrow().as_ref().is_some_and(|before| {
        before.frame == frame
            && (before.picture.is_none() || before.version != node.damage_state.version.get())
    });
    changed || node.own.borrow().is_invalidated()
}

/// The rectangle a pane's backdrop is captured over in its layout space,
/// and its size in texels: its border box with `Mirror`; with
/// `Surrounding`, everything the filter reads to draw the box — its
/// *input* region (`FilterList::input_for`), not where it draws: a shadow
/// cast to the right reads what lies to the box's left (review r1
/// finding 5). Every capture of a backdrop (`prepare_backdrop`, its stamp,
/// feedback, the 3D planes') goes through this.
pub(super) fn backdrop_rect(
    picture: &Picture,
    list: &iced_animate::filter::FilterList,
    backdrop: &crate::effect::Backdrop,
) -> (Rectangle, Size<u32>) {
    let scale = picture.geometry.texture_scale;
    let content = picture.content;
    let rect = if backdrop.edge() == crate::effect::BackdropEdge::Mirror {
        content
    } else {
        // Out to whole blocks of the coarsest reduction in the pane's
        // lattice, where the filter's reductions are anchored
        // (`FilterJob::with_anchor`): every reduced sample the box reads is
        // then formed from recorded texels.
        let input = list.input_for(content, scale);
        #[allow(clippy::cast_precision_loss)] // a power of two
        let block = reduction_block(list, scale) as f64;
        let (s, x0, y0) = (f64::from(scale), f64::from(input.x), f64::from(input.y));
        let (x1, y1) = (x0 + f64::from(input.width), y0 + f64::from(input.height));
        let low = |v: f64| (v * s / block).floor() * block / s;
        let high = |v: f64| (v * s / block).ceil() * block / s;
        #[allow(clippy::cast_possible_truncation)] // layout coordinates
        Rectangle {
            x: low(x0) as f32,
            y: low(y0) as f32,
            width: (high(x1) - low(x0)) as f32,
            height: (high(y1) - low(y0)) as f32,
        }
    };
    // Whole texels over all of it, a part of a texel included: the pane's
    // box is cut exactly from them where it ends inside one (D28).
    let texels = |v: f32| (v * scale).ceil() as i64;
    let size = Size::new(
        u32::try_from(texels(rect.width).max(1)).unwrap_or(u32::MAX),
        u32::try_from(texels(rect.height).max(1)).unwrap_or(u32::MAX),
    );
    (rect, size)
}

/// The coarsest reduction of `list` at `scale`, in texels: `2^halvings` of
/// its most reduced blur (`FrostPlan::block`'s rule); 1 when nothing halves.
pub(super) fn reduction_block(list: &iced_animate::filter::FilterList, scale: f32) -> u64 {
    let mut block = 1_u64;
    for pass in list.plan(scale).passes() {
        let axes = match pass {
            iced_animate::filter::chain::Pass::Blur(blur) => [blur.x(), blur.y()],
            iced_animate::filter::chain::Pass::Shadow(shadow) => [shadow.x(), shadow.y()],
            iced_animate::filter::chain::Pass::Matrix(_) => continue,
        };
        for axis in axes {
            block = block.max(axis.downscale());
        }
    }
    block
}

/// The texels of gutter around each part of a snapshot taken in parts:
/// room for a reader's bilinear footprint across a part's edge, so the
/// parts meet without a seam (`Composite::owned`).
pub(crate) const SNAPSHOT_GUTTER: u32 = 2;

/// The smallest owned side, in texels, of a part of a snapshot taken in parts.
/// The complete allocation may add [`SNAPSHOT_GUTTER`] on both edges, so the
/// backend must fit that halo even when a test supplies a small simulated cap.
pub(super) const SNAPSHOT_MIN_OWNED: u32 = 1;

/// One texture of a snapshot: recorded over `rect` (in the snapshot's
/// space) at `size` texels; when the snapshot is in parts, owning `own`
/// (`[x0, y0, x1, y1]`, half-open) of it, the rest its gutter. `grid` is
/// its first texel in the snapshot's texel grid (`(0, 0)` at the extent's
/// corner; negative into the gutter): every part is recorded in that one
/// grid (`TextureRenderer::record_in_grid`), so each holds exactly the
/// texels the snapshot in one texture would (D28).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Part {
    pub(crate) rect: Rectangle,
    pub(crate) size: Size<u32>,
    pub(crate) own: Option<[f32; 4]>,
    pub(crate) grid: (i32, i32),
}

/// The parts a snapshot of `extent` at `scale` texels per pixel, `size`
/// texels, is taken in: the whole when it fits one texture; else squares of
/// the largest side (a power of two, at most 4 096) that fits with its
/// gutter, on the extent's texel grid from its corner. `None` when not even
/// the smallest part fits.
pub(super) fn snapshot_parts<R: SnapshotRenderer>(
    renderer: &R,
    extent: Rectangle,
    scale: f32,
    size: Size<u32>,
    tiles: Option<u32>,
) -> Vec<Part> {
    if tiles.is_none() && renderer.fits(size) {
        return vec![Part {
            rect: extent,
            size,
            own: None,
            grid: (0, 0),
        }];
    }
    let gutter = SNAPSHOT_GUTTER;
    let side = bounded_snapshot_side(tiles.unwrap_or(4096), |size| renderer.fits(size));
    let texel = |texels: i64| (texels as f64 / f64::from(scale)) as f32;
    let at = |origin: f32, texels: u32| {
        (f64::from(origin) + f64::from(texels) / f64::from(scale)) as f32
    };
    let mut parts = Vec::new();
    let mut y = 0;
    while y < size.height {
        let height = side.min(size.height - y);
        let mut x = 0;
        while x < size.width {
            let width = side.min(size.width - x);
            let own = [
                at(extent.x, x),
                at(extent.y, y),
                at(extent.x, x + width),
                at(extent.y, y + height),
            ];
            let g = i64::from(gutter);
            parts.push(Part {
                rect: Rectangle {
                    x: own[0] - texel(g),
                    y: own[1] - texel(g),
                    width: texel(i64::from(width) + 2 * g),
                    height: texel(i64::from(height) + 2 * g),
                },
                size: Size::new(width + 2 * gutter, height + 2 * gutter),
                own: Some(own),
                // At most 2^24 texels a side (`fits`), less the gutter.
                #[allow(clippy::cast_possible_wrap)]
                grid: (x as i32 - gutter as i32, y as i32 - gutter as i32),
            });
            x += side;
        }
        y += side;
    }
    parts
}

/// Select an owned side whose complete allocation, including both gutters,
/// fits the backend. A device which cannot fit one owned texel plus its halo
/// is invalid for snapshot storage and must fail explicitly; it must not turn
/// into an uncacheable/transparent source. The closure is kept generic so the
/// arithmetic can be checked without constructing a renderer.
pub(super) fn bounded_snapshot_side(requested: u32, fits: impl Fn(Size<u32>) -> bool) -> u32 {
    let halo = 2 * SNAPSHOT_GUTTER;
    let minimum = SNAPSHOT_MIN_OWNED
        .checked_add(halo)
        .expect("snapshot gutter arithmetic overflow");
    assert!(
        fits(Size::new(minimum, minimum)),
        "invalid snapshot texture limit: one owned texel plus its {halo}-texel halo does not fit"
    );

    let mut side = requested.clamp(SNAPSHOT_MIN_OWNED, 4096);
    while !fits(Size::new(
        side.checked_add(halo)
            .expect("snapshot allocation side overflow"),
        side.checked_add(halo)
            .expect("snapshot allocation side overflow"),
    )) {
        // `minimum` above guarantees that the side reaches one without an
        // uncacheable fallback; this guard keeps the loop total if the
        // backend's predicate ever changes while this function runs.
        assert!(side > SNAPSHOT_MIN_OWNED, "snapshot side cannot be reduced");
        side = (side / 2).max(SNAPSHOT_MIN_OWNED);
    }
    side
}

/// The side, in texels, of the tiles a layer's snapshot past one texture is
/// taken in (D23), gutter excluded. Measured (`tests/snapshot_tiles.rs`
/// `measure_snapshot_tiles`, 2 048² source, 64 members, tiny-skia): with
/// one member changing, copy-on-write tiles of 256 / 512 / 1 024 took 67 /
/// 91 / 192 ms a boundary; with 16 changing 200 / 194 / 328 ms; with all
/// of them about 600 ms each, as a full copy in any tiles. 512 is the
/// steadiest.
pub(super) const SNAPSHOT_TILE: u32 = 512;

/// How a layer's snapshot is laid out: whole when it fits one texture, else
/// partitioned into 512-texel COW tiles unless an explicit diagnostic tiling
/// mode overrides it.
pub(super) fn snapshot_layout(fits: bool) -> (Option<u32>, bool) {
    use crate::diagnostics::SnapshotTiling;
    match crate::diagnostics::settings().snapshot_tiling {
        SnapshotTiling::Auto if fits => (None, false),
        SnapshotTiling::Auto => (Some(SNAPSHOT_TILE), true),
        SnapshotTiling::Whole => (None, false),
        SnapshotTiling::Tiles { side, reuse } => (Some(side), reuse),
    }
}

/// What a layer's snapshot was taken from, element by element, in the
/// snapshot's space (D23): what tells which of its tiles a change since
/// damaged. Each element is the footprint it may cover (`footprint`: its
/// extent grown by its reach and by every filter's extent, carried as
/// `render_source` draws it, cut by its clip) and what it draws from.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Elements {
    /// The source's own picture and the space its members are carried in:
    /// changed, every tile is damaged.
    pub(super) picture: Evidence<(Option<Picture>, Strategy)>,
    /// Its own plane: what it draws from, and where.
    pub(super) plane: Evidence<PlaneContent>,
    pub(super) plane_rect: Rectangle,
    /// Each member by identity, in paint order: its footprint and what its
    /// subtree draws from.
    pub(super) members: Vec<(u64, Damage, Evidence<LayerSnapshotContent>)>,
    /// Each member's own texture, in the same order: what the snapshot's
    /// membership is checked by (`testing::snapshot_members`, D26).
    pub(super) member_textures: Vec<TextureCacheId>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Evidence<T> {
    Exact(T),
    AlwaysChanged(u64),
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct PlaneContent {
    pub(super) id: TextureCacheId,
    pub(super) generation: u64,
    pub(super) records: u64,
    pub(super) invalidated: bool,
    pub(super) tiles: Vec<(TileKey, u64, bool)>,
}

thread_local! {
    /// Stamps that never repeat: an element whose drawing cannot be told
    /// from what it draws from (`element_stamp`) counts as changed at every
    /// boundary.
    static NEVER_SAME: Cell<u64> = const { Cell::new(0) };
}

pub(super) fn never_same() -> u64 {
    NEVER_SAME.with(|next| {
        let stamp = next.get();
        next.set(
            stamp
                .checked_add(1)
                .unwrap_or_else(|| panic!("snapshot change identity space exhausted")),
        );
        stamp
    })
}

pub(super) fn unstable_snapshot_subtree(node: &Rc<Node>) -> bool {
    node.lifecycle_state.strategy.get() == Strategy::Live
        || node
            .picture
            .get()
            .is_some_and(|picture| picture.effects.backdrop.is_some())
        || node.members.borrow().iter().any(unstable_snapshot_subtree)
}

pub(super) fn element_evidence(node: &Rc<Node>, map: Matrix3d) -> Evidence<LayerSnapshotContent> {
    if unstable_snapshot_subtree(node) {
        Evidence::AlwaysChanged(never_same())
    } else {
        Evidence::Exact(layer_snapshot_content(node, map))
    }
}

/// `node`'s elements as `render_source` draws them under `map` (its own
/// layout space: the snapshot's).
pub(super) fn elements_of(node: &Rc<Node>, picture: &Picture, map: Matrix3d) -> Elements {
    let normalised = layer_snapshot_content(node, map);
    let picture_evidence = if picture.effects.backdrop.is_some() {
        Evidence::AlwaysChanged(never_same())
    } else {
        Evidence::Exact((
            normalised.picture.clone(),
            node.lifecycle_state.strategy.get(),
        ))
    };
    // The own plane draws what its texture holds: its records and tiles. A
    // version or generation moved by a member (an invalidation passed up)
    // changes neither; a texture waiting to be recorded again counts as
    // changed, as does a plane drawn live.
    let own = node.own.borrow().clone();
    let plane = if node.lifecycle_state.strategy.get() == Strategy::Live || own.is_invalidated() {
        Evidence::AlwaysChanged(never_same())
    } else {
        Evidence::Exact(PlaneContent {
            id: own.id(),
            generation: own.generation(),
            records: own.record_count(),
            invalidated: false,
            tiles: tile_generations(node, None),
        })
    };
    let to_own = map * picture.composite.transform.to_matrix();
    let plane_rect = ClipPolygon::mapped_rect(
        to_own.flatten(),
        picture.geometry.cache_bounds.expand(node.reach()),
    )
    .map_or(picture.geometry.cache_bounds, |shown| shown.bounds());
    let carried = map * picture.children;
    let members = node
        .members
        .borrow()
        .iter()
        .map(|member| {
            let attachment = member.attachment.get();
            let to_member = carried * then(picture.perspective, matrix_of(attachment.relative));
            (
                member.id.raw(),
                clipped(footprint(member, to_member), attachment.clip, carried),
                element_evidence(member, to_member),
            )
        })
        .collect();
    let member_textures = node
        .members
        .borrow()
        .iter()
        .map(|member| member.own.borrow().id())
        .collect();
    Elements {
        picture: picture_evidence,
        plane,
        plane_rect,
        members,
        member_textures,
    }
}

/// What changed between the elements a version was taken from and those
/// of now, in the snapshot's space: a member that joins, its footprint; one
/// that leaves, its old one; one that moved, grew, shrank or changed what it
/// draws from, both; the own plane likewise. Everything when the source's
/// own picture changed or its members were drawn in another order.
pub(super) fn damage_between(before: &Elements, now: &Elements) -> Damage {
    if before.picture != now.picture {
        return Damage::Whole;
    }
    let mut damage = Damage::None;
    if before.plane != now.plane || before.plane_rect != now.plane_rect {
        damage.add(&Damage::Regions(vec![before.plane_rect, now.plane_rect]));
    }
    let find = |members: &[(u64, Damage, Evidence<LayerSnapshotContent>)], key: u64| {
        members.iter().position(|(other, _, _)| *other == key)
    };
    let kept_before: Vec<u64> = before
        .members
        .iter()
        .map(|(key, _, _)| *key)
        .filter(|key| find(&now.members, *key).is_some())
        .collect();
    let kept_now: Vec<u64> = now
        .members
        .iter()
        .map(|(key, _, _)| *key)
        .filter(|key| find(&before.members, *key).is_some())
        .collect();
    if kept_before != kept_now {
        return Damage::Whole;
    }
    for (key, footprint, stamp) in &now.members {
        match find(&before.members, *key).map(|at| &before.members[at]) {
            None => damage.add(footprint),
            Some((_, old, old_stamp)) => {
                if old != footprint || old_stamp != stamp {
                    damage.add(old);
                    damage.add(footprint);
                }
            }
        }
    }
    for (key, old, _) in &before.members {
        if find(&now.members, *key).is_none() {
            damage.add(old);
        }
    }
    damage
}

/// Whether `damage` reaches `part` (its gutter included), with two texels
/// of margin for what drawing at a fractional place spreads.
pub(super) fn damages(damage: &Damage, part: &Part, scale: f32) -> bool {
    match damage {
        Damage::None => false,
        Damage::Whole => true,
        Damage::Regions(regions) => {
            let margin = 2.0 / scale.max(f32::MIN_POSITIVE);
            let rect = part.rect.expand(margin);
            regions.iter().any(|region| {
                region.x < rect.x + rect.width
                    && rect.x < region.x + region.width
                    && region.y < rect.y + rect.height
                    && rect.y < region.y + region.height
            })
        }
    }
}

/// The version a boundary takes a snapshot against: what it holds, its
/// textures, and what it was taken from.
#[derive(Debug)]
pub(super) struct Previous {
    pub(super) holds: Option<Held>,
    pub(super) published: Vec<TextureCache>,
    pub(super) elements: Option<Elements>,
}

/// What a boundary did with a snapshot's source (`take_snapshot`).
pub(super) enum Taken {
    /// Closed (a layer that was drawn and is gone) or drawn by no frame:
    /// nothing to read.
    Nothing,
    /// Too large for even the smallest part: nothing to read, logged.
    Refused,
    /// The source as published, taken alike: the published parts stand.
    Unchanged(Held),
    /// Taken anew: each part either kept from the published version (no
    /// change damaged it) or recorded into a texture no published version
    /// holds; whether every part was recorded, what it was taken from (a
    /// layer's), and how many parts were kept.
    Anew {
        held: Held,
        textures: Vec<TextureCache>,
        cacheable: bool,
        elements: Option<Box<Elements>>,
        reused: u64,
    },
}

/// Takes `source` as the frame before `frame` completed it (D19), unless
/// it is the same as `holds`, into `targets` (grown to its parts), never
/// into the textures being read. A layer is drawn as a backdrop root is
/// behind its panes (`render_source`: its own plane without its own
/// effects, then its members) in its own layout space, over its extent
/// grown by its members' overflow (`overflowing`), at its texture scale,
/// with the pictures its textures were recorded for (`as_last_drawn`); a
/// pane inside it, drawn inside the capture, keeps the backdrop it was last
/// drawn with (`prepare_backdrop`). A texture no layer draws is copied
/// texel for texel. Also whether a layer drew it.
pub(super) fn take_snapshot<R: SnapshotRenderer>(
    renderer: &mut R,
    frame: u64,
    source: &TextureCache,
    was_layer: bool,
    previous: &Previous,
    spares: &mut Vec<TextureCache>,
    restored: bool,
) -> (Taken, bool) {
    let holds = previous.holds.as_ref();
    let store = renderer.frames_of();
    let dormant = lock(&registry_of(renderer))
        .dormant_sources
        .remove(&source.id());
    // A 3D context's root (noted in `RUNTIMES`, not as a layer): its planes,
    // when this renderer drew it.
    let context = context_entry(store, source.id()).and_then(|context| context.node.upgrade());
    if let Some(node) = context
        && let Some(taken) = take_context(renderer, &node, holds, spares)
    {
        return (taken, true);
    }
    let entry = layer_entry(store, source.id());
    // A source only another renderer (another window's) drew lies in that
    // window's pixels: never taken as this one's (D21 review Q10). Until
    // D15 carries it, it reads nothing, reported once.
    if entry.is_none() && drawn_elsewhere(store, source.id()) {
        note_foreign(renderer.snapshots(), source.id());
        return (Taken::Nothing, true);
    }
    match entry {
        // A layer's texture whose layer is gone is a closed source (D11):
        // nothing, not the texture it left. Its noting is kept while read.
        // Its widget state having left the tree since the last boundary,
        // it is still here (`CLOSING`, D31): taken as last drawn, it is
        // gone from the next boundary on.
        Some(entry) => match entry.node.upgrade() {
            Some(node) => {
                let dormant = dormant.filter(|_| previous.holds.is_none());
                let previous = dormant.as_ref().unwrap_or(previous);
                let outcome = if restored {
                    take_layer(renderer, &node, &entry, previous, spares)
                } else {
                    as_last_drawn(&node, frame, || {
                        take_layer(renderer, &node, &entry, previous, spares)
                    })
                };
                // A new reader lifetime gets a new version, even when it can use
                // exactly the native source parts the previous lifetime completed.
                let outcome = match (outcome, dormant) {
                    (Taken::Unchanged(held), Some(prior)) => Taken::Anew {
                        held,
                        reused: prior.published.len() as u64,
                        textures: prior.published,
                        cacheable: true,
                        elements: prior.elements.map(Box::new),
                    },
                    (outcome, _) => outcome,
                };
                (outcome, true)
            }
            None => (Taken::Nothing, true),
        },
        None if was_layer => (Taken::Nothing, true),
        None => (take_texture(renderer, source, holds, spares), false),
    }
}

/// Reuse only completed source evidence. Physical viewport tile eviction
/// does not alter an immutable source already published in full. Pending
/// invalidation likewise describes future raster work, not completed pixels.
/// Every replaced tile generation calls [`Node::changed`]; `content_version` and
/// the own texture's record count therefore remain mandatory exact witnesses.
/// This directional predicate does not change equality used by other caches.
pub(super) fn same_completed_snapshot(before: &SnapshotContent, now: &SnapshotContent) -> bool {
    if before == now {
        return true;
    }
    match (before, now) {
        (SnapshotContent::Layer(before), SnapshotContent::Layer(now)) => {
            same_completed_layer(before, now)
        }
        _ => false,
    }
}

pub(super) fn same_completed_layer(
    before: &LayerSnapshotContent,
    now: &LayerSnapshotContent,
) -> bool {
    let own = if before.strategy == Strategy::Tiled && now.strategy == Strategy::Tiled {
        before.own.0 == now.own.0
            && before.own.2 == now.own.2
            && now.tiles.iter().all(|(key, generation, _)| {
                before
                    .tiles
                    .binary_search_by_key(key, |(key, _, _)| *key)
                    .is_ok_and(|index| before.tiles[index].1 == *generation)
            })
    } else {
        before.own == now.own && before.tiles == now.tiles
    };
    own && before.identity == now.identity
        && before.picture == now.picture
        && before.strategy == now.strategy
        && before.content_version == now.content_version
        && before.list_version == now.list_version
        && before.members.len() == now.members.len()
        && before
            .members
            .iter()
            .zip(&now.members)
            .all(|((old_clip, old), (clip, member))| {
                old_clip == clip && same_completed_layer(old, member)
            })
}

/// An idle source may lose viewport tiles or move without replacing its
/// completed pixels. Use the same source-local evidence as a returning reader.
pub(super) fn dormant_source_matches(node: &Rc<Node>, previous: &Previous) -> bool {
    let Some(held) = &previous.holds else {
        return false;
    };
    let SnapshotContent::Layer(before) = &held.content else {
        return false;
    };
    if node.lifecycle_state.strategy.get() != Strategy::Tiled {
        return false;
    }
    let Some(picture) = node.picture.get() else {
        return false;
    };
    let Some(own) = picture.composite.transform.flatten().inverse() else {
        return false;
    };
    held.extent == overflowing(node, &picture)
        && held.scale.to_bits() == picture.geometry.texture_scale.to_bits()
        && same_completed_layer(
            before,
            &layer_snapshot_content(node, matrix_of_homography(own)),
        )
}

/// Whether two snapshots hold the same projected content. Placement is a
/// separate Q5 record: moving unchanged pixels must not record, compare or
/// copy them again.
pub(super) fn content_alike(a: &Held, b: &Held) -> bool {
    a.extent == b.extent
        && a.scale.to_bits() == b.scale.to_bits()
        && a.parts == b.parts
        && same_completed_snapshot(&a.content, &b.content)
}

pub(super) fn placement_alike(a: &Held, b: &Held) -> bool {
    a.to_root == b.to_root
        && a.layout_origin == b.layout_origin
        && a.window_scale.to_bits() == b.window_scale.to_bits()
}

/// The source subtree exactly as `render_source` places it in the snapshot's
/// source space. Absolute placement of the source root is cancelled by
/// `map`; placement of members inside it remains part of the pixels.
pub(super) fn layer_snapshot_content(node: &Rc<Node>, map: Matrix3d) -> LayerSnapshotContent {
    let mut picture = node.picture.get();
    let members = if let Some(picture) = picture.as_mut() {
        let own = picture.composite.transform.to_matrix();
        picture.composite.opacity = 1.0;
        picture.composite.transform = Transform::from(map * own);
        let carried = map * picture.children;
        picture.children = carried;
        node.members
            .borrow()
            .iter()
            .map(|member| {
                let attachment = member.attachment.get();
                let to_member = carried * then(picture.perspective, matrix_of(attachment.relative));
                (attachment.clip, layer_snapshot_content(member, to_member))
            })
            .collect()
    } else {
        Vec::new()
    };
    let own = node.own.borrow().clone();
    LayerSnapshotContent {
        identity: node.id.raw(),
        picture,
        own: (
            own.id(),
            own.generation(),
            own.record_count(),
            own.is_invalidated(),
        ),
        tiles: tile_generations(node, None),
        strategy: node.lifecycle_state.strategy.get(),
        content_version: node.damage_state.content_version.get(),
        list_version: node.lifecycle_state.list_version.get(),
        members,
    }
}

pub(super) fn snapshot_damage(
    previous: &Previous,
    elements: &Elements,
    extent: Rectangle,
    scale: f32,
) -> Damage {
    match (previous.holds.as_ref(), &previous.elements) {
        (Some(holds), Some(before))
            if holds.scale.to_bits() == scale.to_bits()
                && holds.extent.x.to_bits() == extent.x.to_bits()
                && holds.extent.y.to_bits() == extent.y.to_bits() =>
        {
            damage_between(before, elements)
        }
        _ => Damage::Whole,
    }
}

pub(super) fn layer_snapshot_stamp(node: &Rc<Node>, picture: &Picture) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    node.total_version().hash(&mut hasher);
    total_records(node).hash(&mut hasher);
    hash_picture(picture, &mut hasher);
    hasher.finish()
}

pub(super) fn trace_culling_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    node: &Node,
    entry: &TiledSource,
    prior: bool,
) {
    let trace_tiles = std::env::var_os("LUMINATE_TRACE_CULLING_TILES").is_some()
        && node.picture.get().is_some_and(|picture| {
            picture.content.height >= 1000.0 && picture.content.width <= 64.0
        });
    if trace_tiles {
        eprintln!(
            "culling capture store={} frame={} source={:?} noted_frame={} strategy={:?} picture={:?} to_root={:?} version={} tiles={:?} prior={}",
            renderer.frames_of(),
            renderer.frame(),
            node.own.borrow().id(),
            entry.frame,
            node.lifecycle_state.strategy.get(),
            node.picture.get().map(|picture| (
                picture.content,
                picture.layout_origin,
                picture.composite.transform
            )),
            to_root(renderer, entry),
            node.tile_state.version.get(),
            node.tile_state
                .tiles
                .borrow()
                .iter()
                .map(|(key, entry)| (
                    *key,
                    entry.generation,
                    entry.version,
                    renderer.holds(&entry.cache)
                ))
                .collect::<Vec<_>>(),
            prior,
        );
    }
}

pub(super) fn take_layer<R: SnapshotRenderer>(
    renderer: &mut R,
    node: &Rc<Node>,
    entry: &TiledSource,
    previous: &Previous,
    spares: &mut Vec<TextureCache>,
) -> Taken {
    trace_culling_snapshot(renderer, node, entry, previous.holds.is_some());
    let holds = previous.holds.as_ref();
    if let Some(taken) = take_context(renderer, node, holds, spares) {
        return taken;
    }
    let Some(picture) = node.picture.get() else {
        return Taken::Nothing;
    };
    let extent = overflowing(node, &picture);
    let scale = picture.geometry.texture_scale;
    let texels = |v: f32| {
        u32::try_from((v * scale).round() as i64)
            .unwrap_or(u32::MAX)
            .max(1)
    };
    let size = Size::new(texels(extent.width), texels(extent.height));
    // Where the frame drew it: its layout space to the window's logical
    // pixels.
    let Some(to_root) = to_root(renderer, entry) else {
        return Taken::Nothing;
    };
    let Some(own) = picture.composite.transform.flatten().inverse() else {
        return Taken::Nothing;
    };
    let stamp = layer_snapshot_stamp(node, &picture);
    let map = matrix_of_homography(own);
    let content = SnapshotContent::Layer(Box::new(layer_snapshot_content(node, map)));
    // P records alone do not identify a backdrop subtree's completed pixels:
    // its immutable selected B can change while every P allocation is kept.
    // Such subtrees already use AlwaysChanged element evidence below. Do not
    // bypass that capture with a weaker content-only shortcut; the resulting
    // native comparison still establishes the feedback fixed point.
    let content_is_complete = !unstable_snapshot_subtree(node);
    let same_content = content_is_complete
        && holds.is_some_and(|holds| {
            holds.extent == extent
                && holds.scale.to_bits() == scale.to_bits()
                && same_completed_snapshot(&holds.content, &content)
        });
    let setting = crate::diagnostics::settings().snapshot_tiling;

    // Placement and an unchanged source do not constitute evidence for a
    // storage switch. Keep the exact published partition under Auto; an
    // explicit diagnostic layout remains able to force a byte-for-byte
    // transition without changing the authored source.
    if setting == crate::diagnostics::SnapshotTiling::Auto
        && let Some(holds) = holds
        && same_content
    {
        return Taken::Unchanged(Held {
            extent,
            layout_origin: picture.layout_origin,
            window_scale: renderer.snapshots().completed_window_scale(),
            scale,
            parts: holds.parts.clone(),
            to_root,
            stamp,
            content,
            placed: false,
            source_frame: 0,
        });
    }
    let elements = elements_of(node, &picture, map);
    let damage = snapshot_damage(previous, &elements, extent, scale);
    let fits = renderer.fits(size);
    let (tiles, reuse) = snapshot_layout(fits);
    let parts = snapshot_parts(renderer, extent, scale, size, tiles);
    let held = Held {
        extent,
        layout_origin: picture.layout_origin,
        window_scale: renderer.snapshots().completed_window_scale(),
        scale,
        parts,
        to_root,
        stamp,
        content,
        placed: false,
        source_frame: 0,
    };
    if content_is_complete && holds.is_some_and(|holds| content_alike(holds, &held)) {
        return Taken::Unchanged(held);
    }
    // Copy-on-write (D23): a part of the published version on the same
    // texel grid that no change since damaged is kept, shared with it.
    let kept = |part: &Part| {
        if !reuse || damages(&damage, part, scale) {
            return None;
        }
        let at = holds?.parts.iter().position(|old| old == part)?;
        previous.published.get(at).cloned()
    };
    let (textures, cacheable, reused) = take_parts(renderer, &held, spares, kept, |r, viewport| {
        render_source(node, r, map, viewport, Some(&elements));
    });
    Taken::Anew {
        held,
        textures,
        cacheable,
        elements: Some(Box::new(elements)),
        reused,
    }
}

/// The exact context inputs in the same source-local coordinates in which
/// `take_context` records them. Absolute translation is placement state;
/// removing the snapshot extent's origin lets a pure move reuse identical
/// projected pixels, while every transform, clip, sample owner and cache
/// generation that can change a byte remains structural evidence.
pub(super) fn context_snapshot_content(
    pieces: &[(Vec<ContextPlane>, ClipPolygon)],
    extent: Rectangle,
) -> Option<ContextSnapshotContent> {
    let affine =
        iced_animate::transform::Affine::with_translation(Vector::new(-extent.x, -extent.y));
    let matrix = Matrix3d::with_translation(-extent.x, -extent.y, 0.0);
    let pieces = pieces
        .iter()
        .map(|(planes, shown)| {
            let shown = shown.map_affine(affine)?;
            let planes = planes
                .iter()
                .map(|plane| {
                    let mut plane = plane.clone();
                    plane.carry(matrix);
                    plane.clip = match &plane.clip {
                        Some(clip) => Some(clip.map_affine(affine)?),
                        None => None,
                    };
                    Some(plane)
                })
                .collect::<Option<Vec<_>>>()?;
            Some((planes, shown))
        })
        .collect::<Option<Vec<_>>>()?;
    let mut caches = Vec::new();
    let mut reusable = true;
    for (planes, _) in &pieces {
        for plane in planes {
            reusable &= context_plane_cache_versions(plane, &mut caches);
        }
    }
    Some(ContextSnapshotContent {
        pieces,
        caches,
        reusable,
    })
}

/// A 3D context's root, taken as glass reads one (`flatten_context_for_glass`):
/// its planes as last drawn, projected, over the device pixels they cover,
/// one texel per device pixel. A context has no flat layout space of its
/// own: its snapshot lies in the space its planes were projected into (the
/// root's logical pixels), placed from there to device pixels. `None` when
/// `node` established no context.
#[allow(clippy::too_many_lines)] // one context taken, top to bottom
pub(super) fn take_context<R: SnapshotRenderer>(
    renderer: &mut R,
    node: &Rc<Node>,
    holds: Option<&Held>,
    spares: &mut Vec<TextureCache>,
) -> Option<Taken> {
    use iced_animate::transform::Affine;
    use std::hash::{Hash, Hasher};
    let own = node.own.borrow().id();
    let root = context_entry(renderer.frames_of(), own)
        .is_some_and(|context| context.node.strong_count() > 0);
    if !root || node.context_state.context.borrow().is_none() {
        return None;
    }
    let Some(layout_origin) = node.picture.get().map(|picture| picture.layout_origin) else {
        return Some(Taken::Nothing);
    };
    // The source is the last completed context, not a rerender at a scale
    // the reader happened to adopt before this boundary. Prefer its direct
    // window part; a context drawn only into recordings uses its last part's
    // target scale. Every part's map still resolves independently below.
    let device = {
        let parts = node.context_state.parts.borrow();
        parts
            .iter()
            .rev()
            .find(|part| part.space.is_none())
            .or_else(|| parts.last())
            .map_or(renderer.scale_factor(), |part| part.scale)
    };
    if !device.is_finite() || device <= 0.0 {
        return Some(Taken::Nothing);
    }
    let current = Affine::with_scale(device, device) * Affine::from(renderer.transformation());
    let Some(back) = current.inverse() else {
        return Some(Taken::Nothing);
    };
    let pieces = context_pieces(node, renderer, back);
    let Some(shown) = pieces
        .iter()
        .map(|(_, shown)| shown.bounds())
        .reduce(|a, b| a.union(&b))
    else {
        return Some(Taken::Nothing);
    };
    // On the device's pixel grid.
    let (x0, y0) = ((shown.x * device).floor(), (shown.y * device).floor());
    let (x1, y1) = (
        ((shown.x + shown.width) * device).ceil(),
        ((shown.y + shown.height) * device).ceil(),
    );
    let projected = Rectangle {
        x: x0 / device,
        y: y0 / device,
        width: (x1 - x0).max(1.0) / device,
        height: (y1 - y0).max(1.0) / device,
    };
    // Context snapshots retain pixels normalized to the projected extent's
    // corner. Public S_ctx is instead the parent's flattened plane relative
    // to the context root's authored layout box (D21 Q4). Express that box
    // origin in this normalized storage: b - projected.min. A pure move
    // shifts both by the same amount, keeps this offset and Vc stable, and
    // changes only the `to_root` placement below. Negative overflow before
    // the box therefore never becomes S_ctx(0, 0).
    let extent = Rectangle::new(Point::ORIGIN, projected.size());
    let size = Size::new((x1 - x0).max(1.0) as u32, (y1 - y0).max(1.0) as u32);
    let parts = snapshot_parts(renderer, extent, device, size, None);
    let Some(content) = context_snapshot_content(&pieces, projected) else {
        return Some(Taken::Refused);
    };
    let structurally_reusable = content.reusable;
    let stamp = {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for (planes, shown) in &pieces {
            hash_clip_polygon(shown, &mut hasher);
            for plane in planes {
                hash_context_plane(plane, &mut hasher);
                (
                    plane.cache.id(),
                    plane.cache.record_count(),
                    plane.cache.generation(),
                )
                    .hash(&mut hasher);
            }
        }
        hasher.finish()
    };
    let held = Held {
        extent,
        layout_origin: Point::new(layout_origin.x - projected.x, layout_origin.y - projected.y),
        window_scale: renderer.snapshots().completed_window_scale(),
        scale: device,
        parts,
        // Source-local projected pixels to the window's logical pixels.
        to_root: Homography::from(
            Affine::from(renderer.transformation())
                * Affine::with_translation(Vector::new(projected.x, projected.y)),
        ),
        stamp,
        content: SnapshotContent::Context(Box::new(content)),
        placed: false,
        source_frame: 0,
    };
    if structurally_reusable && holds.is_some_and(|holds| content_alike(holds, &held)) {
        return Some(Taken::Unchanged(held));
    }
    let targets: Vec<TextureCache> = held.parts.iter().map(|_| spare(spares)).collect();
    let mut cacheable = true;
    for (target, part) in targets.iter().zip(&held.parts) {
        // Each plane carried into the snapshot's texel grid and cut to the
        // region its piece shows, as glass draws them: every part in the
        // one grid, from the extent's corner, placed in it by whole texels
        // (`record_in_grid`, D28).
        let shift = Matrix3d::with_translation(-projected.x, -projected.y, 0.0);
        let to_texture = Affine::with_translation(Vector::new(-projected.x, -projected.y));
        let region = part.rect;
        let drawn: Vec<Vec<ContextPlane>> = pieces
            .iter()
            .map(|(planes, shown)| {
                planes
                    .iter()
                    .filter_map(|plane| {
                        let clip = match &plane.clip {
                            Some(clip) => clip.intersect(shown)?,
                            None => shown.clone(),
                        };
                        let mut plane = plane.clone();
                        plane.carry(shift);
                        plane.clip = Some(clip.map_affine(to_texture)?);
                        Some(plane)
                    })
                    .collect()
            })
            .collect();
        target.invalidate();
        let record = renderer.record_in_grid(target, part.size, device, part.grid, |r| {
            with_capturing(|| {
                crate::record::without_placing(|| {
                    for planes in &drawn {
                        r.draw_context(planes, region);
                    }
                });
            });
        });
        lock(&registry_of(renderer)).records += 1;
        cacheable &= !matches!(record, Record::Uncacheable);
    }
    Some(Taken::Anew {
        held,
        textures: targets,
        cacheable,
        elements: None,
        reused: 0,
    })
}

pub(super) fn take_texture<R: SnapshotRenderer>(
    renderer: &mut R,
    source: &TextureCache,
    holds: Option<&Held>,
    spares: &mut Vec<TextureCache>,
) -> Taken {
    use iced_animate::transform::Affine;
    use std::hash::{Hash, Hasher};
    let Some((size, scale)) = renderer.recorded_of(source) else {
        return Taken::Nothing;
    };
    let Some(placement) = renderer.placement_of(source.id()) else {
        return Taken::Nothing;
    };
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    let extent = Rectangle::new(
        Point::ORIGIN,
        Size::new(
            size.width.max(1) as f32 / scale,
            size.height.max(1) as f32 / scale,
        ),
    );
    // The store places a texture in the window's logical pixels, from its
    // normalised coordinates; the snapshot lies in its logical pixels.
    let to_root =
        placement * Homography::from(Affine::with_scale(1.0 / extent.width, 1.0 / extent.height));
    let stamp = {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (source.id(), source.record_count()).hash(&mut hasher);
        hasher.finish()
    };
    let held = Held {
        extent,
        layout_origin: Point::ORIGIN,
        window_scale: renderer.snapshots().completed_window_scale(),
        scale,
        parts: vec![Part {
            rect: extent,
            size,
            own: None,
            grid: (0, 0),
        }],
        to_root,
        stamp,
        content: SnapshotContent::Texture {
            id: source.id(),
            generation: source.generation(),
            records: source.record_count(),
            size,
        },
        placed: false,
        source_frame: 0,
    };
    if holds.is_some_and(|holds| content_alike(holds, &held)) {
        return Taken::Unchanged(held);
    }
    // The renderer's own tier, resolved (D54): an automatic `Snap` reads
    // bilinearly.
    let quality = renderer.read_quality();
    let (textures, cacheable, _) = take_parts(
        renderer,
        &held,
        spares,
        |_| None,
        |r, viewport| {
            r.draw_cached_in_viewport(source, extent, extent, viewport, Composite::new(quality));
        },
    );
    Taken::Anew {
        held,
        textures,
        cacheable,
        elements: None,
        reused: 0,
    }
}

/// A texture to record a snapshot part into: a spare that nothing else
/// holds — a reader or a transfer still holding a texture of a replaced
/// version keeps it as it was until it lets go (D23) — else a new one.
pub(super) fn spare(spares: &mut Vec<TextureCache>) -> TextureCache {
    while let Some(texture) = spares.pop() {
        if texture.is_sole_handle() {
            return texture;
        }
    }
    TextureCache::new()
}

/// See `testing::hold_snapshot`.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn hold_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Vec<TextureCache> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    registry
        .snapshots
        .get(&source.id())
        .filter(|snapshot| snapshot.holds.is_some())
        .map(|snapshot| snapshot.published.clone())
        .unwrap_or_default()
}

/// Retains the exact published native snapshot pixels, including lazily
/// built mip levels. Diagnostics use this to prove that a publication held
/// across later boundaries cannot be backed by a recycled source texture.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn hold_snapshot_state<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Option<(std::sync::Arc<crate::snapshot::Pixels>, SourceHeld)> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    let snapshot = registry.snapshots.get(&source.id())?;
    Some((
        snapshot.pixels.clone()?,
        SourceHeld::from(snapshot.holds.as_ref()?),
    ))
}

/// The own textures of the members `source`'s published snapshot on
/// `renderer` was taken with, in paint order (`testing::snapshot_members`,
/// D26); `None` when none is published or it was not taken from a layer's
/// members (a texture, a 3D context).
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn snapshot_members<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Option<Vec<TextureCacheId>> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    registry
        .snapshots
        .get(&source.id())
        .filter(|snapshot| snapshot.holds.is_some())
        .and_then(|snapshot| snapshot.elements.as_ref())
        .map(|elements| elements.member_textures.clone())
}

/// Records each of `held`'s parts with `draw` (in the snapshot's space, cut
/// to the part) — inside a capture, placing nothing it composites
/// (`record::without_placing`) — unless `kept` names a texture of the
/// published version that already holds it (D23), which is then shared, as
/// long as the store still holds it. A part recorded goes into a spare (a
/// texture no published version holds), else a new texture: never into one
/// being read. Also whether every part was recorded, and how many were
/// kept.
pub(super) fn take_parts<R: SnapshotRenderer>(
    renderer: &mut R,
    held: &Held,
    spares: &mut Vec<TextureCache>,
    kept: impl Fn(&Part) -> Option<TextureCache>,
    mut draw: impl FnMut(&mut R, Rectangle),
) -> (Vec<TextureCache>, bool, u64) {
    let mut textures = Vec::with_capacity(held.parts.len());
    let mut cacheable = true;
    let mut reused = 0;
    for part in &held.parts {
        if let Some(texture) = kept(part).filter(|texture| renderer.holds(texture)) {
            textures.push(texture);
            reused += 1;
            continue;
        }
        let target = spare(spares);
        target.invalidate();
        // Every part in the snapshot's one texel grid, from the extent's
        // corner, as the snapshot in one texture is recorded (D28): the
        // same translation for all, and the part's place in the grid by
        // whole texels, so no part computes a position another would not.
        let origin = Vector::new(-held.extent.x, -held.extent.y);
        let record = renderer.record_in_grid(&target, part.size, held.scale, part.grid, |r| {
            r.with_translation(origin, |r| {
                with_capturing(|| {
                    crate::record::without_placing(|| draw(r, part.rect));
                });
            });
        });
        lock(&registry_of(renderer)).records += 1;
        cacheable &= !matches!(record, Record::Uncacheable);
        textures.push(target);
    }
    (textures, cacheable, reused)
}

/// Notes where a snapshot in one texture lies, as a composite of it would,
/// so a pane of glass reads it (`draw_frosted`) — placed as `flatten_for_glass`
/// places a flattened picture. Only outside any recording (a boundary
/// before anything is drawn): whether it was noted.
pub(super) fn place_for_glass<R: SnapshotRenderer>(
    renderer: &mut R,
    texture: &TextureCache,
    held: &Held,
) -> bool {
    use iced_animate::transform::Affine;
    let [part] = held.parts.as_slice() else {
        return false;
    };
    if part.own.is_some() || renderer.recording().is_some() {
        return false;
    }
    // The store's placements are in the window's logical pixels, as the
    // snapshot's is: carried back through the current transformation.
    let Some(back) = Affine::from(renderer.transformation()).inverse() else {
        return false;
    };
    let placed = Transform::from(matrix_of_homography(Homography::from(back) * held.to_root));
    renderer.note_placed(texture, part.rect, placed);
    renderer.placement_of(texture.id()).is_some()
}

thread_local! {
    /// The next comparison tag (D12): unique on the thread, so a store's
    /// results (`TextureRenderer::take_changes`) name its own comparisons.
    static NEXT_COMPARISON: Cell<u64> = const { Cell::new(0) };
}

/// The frame boundary (D8, D11, D19): before anything of a frame is drawn,
/// once per frame of a renderer, every snapshot some reader asked for in the
/// frame before or in this frame's update is taken from its source as the
/// frame before completed it, into the textures not being read — every
/// capture sees the snapshots published at the last boundary, readers inside
/// a captured source included — and all are published together, so a cycle
/// (A reads B, B reads A) reads one boundary's snapshots throughout. Each new
/// snapshot is compared with the one it replaces, exactly (D12); one known
/// to be the same keeps the published texture. Snapshots no reader asked for
/// are let go of.
#[allow(clippy::too_many_lines)] // one boundary, read top to bottom
pub(crate) fn publish_feedback<R: SnapshotRenderer>(renderer: &mut R) {
    let frame = renderer.frame();
    let store = renderer.frames_of();
    // Prune UI-thread runtime entries of any store dropped on another thread.
    prune_runtimes();
    let shared = registry_of(renderer);
    if lock(&shared).published.replace(frame) == Some(frame) {
        return;
    }
    ensure_runtime(renderer.snapshots());
    take_decided(renderer, &shared);
    // A foreign reader can be the first reader of an otherwise idle source.
    // Turn every coalesced domain demand into this store's ordinary snapshot
    // request before choosing the boundary's keys; no live texture is
    // exported and no partial publication becomes eligible.
    let demands = renderer.demanded_source_publications();
    for demand in &demands {
        let _ = demand_snapshot(renderer, &demand.source);
    }
    let demanded: std::collections::HashMap<_, _> = demands
        .into_iter()
        .map(|demand| {
            (
                demand.source.id(),
                (demand.uses_placement, demand.requires_transfer),
            )
        })
        .collect();
    let keys: Vec<TextureCacheId> = {
        let mut registry = lock(&shared);
        let Registry {
            snapshots,
            dormant_sources,
            retired_version,
            ..
        } = &mut *registry;
        snapshots.retain(|_, snapshot| {
            let wanted = snapshot.wanted.saturating_add(1) >= frame;
            if !wanted {
                if snapshot.holds.as_ref().is_some_and(|held| {
                    matches!(&held.content, SnapshotContent::Layer(layer) if layer.strategy == Strategy::Tiled)
                }) {
                    dormant_sources.insert(snapshot.source.id(), Previous {
                        holds: snapshot.holds.take(),
                        published: std::mem::take(&mut snapshot.published),
                        elements: snapshot.elements.take(),
                    });
                }
                *retired_version = (*retired_version)
                    .max(snapshot.content_version)
                    .max(snapshot.placement_version);
            }
            wanted
        });
        dormant_sources.retain(|id, previous| {
            layer_entry(store, *id)
                .and_then(|entry| entry.node.upgrade())
                .is_some_and(|node| {
                    as_last_drawn(&node, frame, || dormant_source_matches(&node, previous))
                })
        });
        registry.snapshots.keys().copied().collect()
    };
    // Gone layers' notings stand for their closure while some live
    // renderer of the thread reads them.
    let read: std::collections::HashSet<TextureCacheId> = RUNTIMES.with(|runtimes| {
        runtimes
            .borrow()
            .values()
            .filter_map(|runtime| runtime.registry.upgrade())
            .flat_map(|registry| {
                lock(&registry)
                    .snapshots
                    .keys()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect()
    });
    RUNTIMES.with(|runtimes| {
        for runtime in runtimes.borrow_mut().values_mut() {
            runtime
                .layers
                .retain(|id, entry| entry.node.strong_count() > 0 || read.contains(id));
        }
    });
    let taken = capture_feedback(renderer, &shared, &keys, frame, false);
    adopt_feedback(renderer, &shared, taken, frame);
    // Publish only complete payloads after the boundary adopted all parts.
    // A never-published source (version zero) is not an unavailable payload;
    // a source that closed after publication has a newer version with no
    // held picture and is published explicitly as closed.
    let completed: Vec<_> = {
        let registry = lock(&shared);
        let generation = u64::try_from(registry.id)
            .expect("snapshot store identity does not fit a publication generation");
        registry
            .snapshots
            .iter()
            .filter_map(|(&source, snapshot)| {
                if snapshot.content_version == 0 {
                    return None;
                }
                let (uses_placement, requires_transfer) = *demanded.get(&source)?;
                Some((
                    source,
                    SnapshotVersion {
                        generation,
                        content: snapshot.content_version,
                        placement: if uses_placement {
                            snapshot.placement_version
                        } else {
                            0
                        },
                    },
                    snapshot.holds.as_ref().map(SourceHeld::from),
                    snapshot.published.clone(),
                    requires_transfer,
                ))
            })
            .collect()
    };
    for (source, version, held, textures, requires_transfer) in completed {
        if held
            .as_ref()
            .is_some_and(|held| held.parts.len() != textures.len())
        {
            continue;
        }
        let transfer = crate::TransferSnapshot {
            source,
            version,
            held,
            images: std::sync::Arc::from([]),
        };
        // Same-store readers select the immutable textures from this store
        // and need only coherent Held/Vc/Vp metadata. Publish that local
        // payload first; staging host bytes is exclusively foreign-reader
        // work and must not be charged to ordinary local named glass.
        let _ = renderer.publish_source_transfer(transfer.clone());
        if !requires_transfer || !renderer.source_transfer_needed(source, version) {
            continue;
        }
        // A missing backend image makes the entire transfer incomplete. The
        // prior complete version remains selected. GPU implementations stage
        // the complete set asynchronously and publish only from completion.
        crate::diagnostics::add(|local| &local.transport_exports, 1);
        let _ = renderer.complete_source_transfer(transfer, &textures);
    }
    // Adoption/export above is the boundary state readers in this frame
    // select. Freezing earlier (when the previous frame was presented)
    // would add a frame of latency and make first-use timing observable.
    renderer.freeze_source_publication_boundary();
    // Every source that left the tree before this boundary has been taken
    // as the frame before completed it: the next boundary finds it closed
    // (D31).
    release_closing(store);
}

pub(super) type TakenSnapshot = (TextureCacheId, Taken, bool, Option<u64>);

pub(super) fn capture_feedback<R: SnapshotRenderer>(
    renderer: &mut R,
    shared: &Shared,
    keys: &[TextureCacheId],
    frame: u64,
    restore_prior: bool,
) -> Vec<TakenSnapshot> {
    let mut taken = Vec::new();
    let started = std::time::Instant::now();
    let mut anew = false;
    for &key in keys {
        let Some((source, was_layer, previous, mut spares)) =
            lock(shared).snapshots.get_mut(&key).map(|snapshot| {
                snapshot.attempted_frame = Some(frame);
                (
                    snapshot.source.clone(),
                    snapshot.was_layer,
                    Previous {
                        holds: snapshot.holds.clone(),
                        published: snapshot.published.clone(),
                        elements: snapshot.elements.clone(),
                    },
                    // What this boundary does not record into is let go of.
                    std::mem::take(&mut snapshot.spares),
                )
            })
        else {
            continue;
        };
        let (outcome, layer, inputs) = if restore_prior {
            let Some(node) = prior_completed_layer(renderer.frames_of(), source.id(), frame) else {
                continue;
            };
            as_last_drawn(&node, frame, || {
                let (outcome, layer) = take_snapshot(
                    renderer,
                    frame,
                    &source,
                    was_layer,
                    &previous,
                    &mut spares,
                    true,
                );
                let inputs = snapshot_inputs(&source, renderer.frames_of());
                (outcome, layer, inputs)
            })
        } else {
            let (outcome, layer) = take_snapshot(
                renderer,
                frame,
                &source,
                was_layer,
                &previous,
                &mut spares,
                false,
            );
            let inputs = snapshot_inputs(&source, renderer.frames_of());
            (outcome, layer, inputs)
        };
        anew |= matches!(outcome, Taken::Anew { .. });
        drop(spares);
        taken.push((key, outcome, layer, inputs));
    }
    if anew {
        let mut registry = lock(shared);
        if registry.captured_frame != Some(frame) {
            registry.boundaries += 1;
            registry.captured_frame = Some(frame);
        }
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        registry.nanos = registry.nanos.saturating_add(nanos);
    }
    taken
}

pub(super) fn adopt_feedback<R: SnapshotRenderer>(
    renderer: &mut R,
    shared: &Shared,
    taken: Vec<TakenSnapshot>,
    frame: u64,
) {
    for (key, outcome, layer, inputs) in taken {
        // The comparison with the published snapshot, made before anything
        // is published.
        let same = match &outcome {
            Taken::Anew {
                held,
                textures,
                cacheable: true,
                ..
            } => {
                let published = {
                    let registry = lock(shared);
                    registry.snapshots.get(&key).and_then(|snapshot| {
                        let alike = snapshot.holds.as_ref().is_some_and(|holds| {
                            holds.extent == held.extent
                                && holds.scale.to_bits() == held.scale.to_bits()
                                && holds.parts == held.parts
                        });
                        alike.then(|| snapshot.published.clone())
                    })
                };
                match published {
                    Some(published) if !crate::diagnostics::settings().feedback_never_same => {
                        compare_parts(renderer, shared, key, frame, textures, &published)
                    }
                    _ => Some(false),
                }
            }
            _ => None,
        };
        if let Taken::Anew { reused, .. } = &outcome {
            lock(shared).reused += reused;
        }
        let published = {
            let mut registry = lock(shared);
            let retired_version = registry.retired_version;
            registry.snapshots.get_mut(&key).is_some_and(|snapshot| {
                adopt(
                    snapshot,
                    outcome,
                    same,
                    layer,
                    inputs,
                    frame,
                    retired_version,
                )
            })
        };
        if !published {
            continue;
        }
        // Content published or its placement changed: where the immutable
        // pixels lie for same-renderer glass.
        let (texture, held) = {
            let registry = lock(shared);
            let snapshot = &registry.snapshots[&key];
            (snapshot.published.first().cloned(), snapshot.holds.clone())
        };
        if let (Some(texture), Some(held)) = (texture, held) {
            let placed = place_for_glass(renderer, &texture, &held);
            if let Some(holds) = lock(shared)
                .snapshots
                .get_mut(&key)
                .and_then(|snapshot| snapshot.holds.as_mut())
            {
                holds.placed = placed;
            }
        }
    }
}

/// Only an explicit begin permits the later pre-draw local admission phase.
pub(crate) fn begin_local_read_phase<R: SnapshotRenderer>(renderer: &R) {
    lock(&registry_of(renderer)).late_record_epoch = Some(crate::record::next_epoch());
}

/// A late first demand is admitted only at the first reset after begin, and
/// only for a layer whose completed records still predate this frame.
pub(super) fn prior_completed_layer(
    store: usize,
    source: TextureCacheId,
    frame: u64,
) -> Option<Rc<Node>> {
    fn prior(node: &Rc<Node>, store: usize, frame: u64) -> bool {
        if layer_entry(store, node.own.borrow().id()).is_some_and(|entry| entry.frame >= frame)
            || node
                .context_state
                .parts
                .borrow()
                .iter()
                .any(|part| part.frame >= frame)
        {
            return false;
        }
        let members = node
            .members_drawn
            .borrow()
            .clone()
            .unwrap_or_else(|| node.members.borrow().clone());
        members.iter().all(|member| prior(member, store, frame))
    }
    let entry = layer_entry(store, source)?;
    if entry.frame >= frame {
        return None;
    }
    let node = entry.node.upgrade()?;
    // A dual layer/context registration must name the same retained owner;
    // the outer restoration then also covers take_snapshot's context branch.
    let same_context_owner = context_entry(store, source).is_none_or(|context| {
        context
            .node
            .upgrade()
            .is_some_and(|context| Rc::ptr_eq(&context, &node))
    });
    if !same_context_owner {
        return None;
    }
    prior(&node, store, frame).then_some(node)
}

pub(crate) fn publish_late_local_reads<R: SnapshotRenderer>(renderer: &mut R) {
    let frame = renderer.frame();
    let store = renderer.frames_of();
    let shared = registry_of(renderer);
    if lock(&shared).published != Some(frame) {
        return;
    }
    let demands = renderer.demanded_source_publications();
    let mut keys = Vec::new();
    let mut captured = Vec::new();
    let mut prior_records = false;
    for demand in demands {
        let source = demand.source;
        let key = source.id();
        let Some(frozen) = renderer.late_local_source_version(key) else {
            continue;
        };
        if lock(&shared)
            .snapshots
            .get(&key)
            .is_some_and(|snapshot| snapshot.attempted_frame == Some(frame))
        {
            // Replacing the entire UI can release its last lease before
            // begin_frame. The store still captured the preceding frame,
            // even though no reader requested its metadata at the boundary.
            if frozen.content == 0 {
                captured.push(key);
            }
            continue;
        }
        let Some(_) = prior_completed_layer(store, key, frame) else {
            continue;
        };
        if !prior_records {
            let Some(epoch) = lock(&shared).late_record_epoch else {
                continue;
            };
            if !renderer.records_precede(epoch) {
                continue;
            }
            prior_records = true;
        }
        let _ = demand_snapshot(renderer, &source);
        {
            let registry = lock(&shared);
            let Some(snapshot) = registry.snapshots.get(&key) else {
                continue;
            };
            if snapshot.content_version != 0 || snapshot.holds.is_some() {
                continue;
            }
        }
        keys.push(key);
    }
    let taken = capture_feedback(renderer, &shared, &keys, frame, true);
    adopt_feedback(renderer, &shared, taken, frame);
    let transfers: Vec<_> = {
        let registry = lock(&shared);
        let generation = u64::try_from(registry.id).expect("snapshot store identity fits u64");
        keys.into_iter()
            .chain(captured)
            .filter_map(|source| {
                let snapshot = registry.snapshots.get(&source)?;
                Some(crate::TransferSnapshot {
                    source,
                    version: SnapshotVersion {
                        generation,
                        content: snapshot.content_version,
                        placement: snapshot.placement_version,
                    },
                    held: Some(SourceHeld::from(snapshot.holds.as_ref()?)),
                    images: std::sync::Arc::from([]),
                })
            })
            .collect()
    };
    for transfer in transfers {
        let _ = renderer.publish_late_local_source(transfer);
    }
}

/// Adopts what a boundary took of a snapshot's source (`take_snapshot`) and
/// whether it is known the same as the published one (`same`): whether a
/// new version was published (to place for glass). A version once
/// published is never written: a new one replaces it, sharing the textures
/// it kept of it, and the replaced version's other textures become spares
/// for the next boundary to record into (D23).
pub(super) fn replace_snapshot_pixels(
    snapshot: &mut Snapshot,
    prior: Option<&std::sync::Arc<crate::snapshot::Pixels>>,
) {
    let held = SourceHeld::from(
        snapshot
            .holds
            .as_ref()
            .expect("published snapshot pixels need held grid metadata"),
    );
    snapshot.pixels = Some(std::sync::Arc::new(crate::snapshot::Pixels::successor(
        snapshot.content_version,
        snapshot.published.clone(),
        &held,
        prior,
    )));
}

pub(super) fn bump_snapshot_version(version: &mut u64, kind: &str) {
    *version = version
        .checked_add(1)
        .unwrap_or_else(|| panic!("snapshot {kind} version space exhausted"));
}

pub(super) fn adopt_snapshot_placement(
    held: &mut Held,
    before: Option<&Held>,
    version: &mut u64,
    frame: u64,
) -> bool {
    let changed = before.is_some_and(|before| !placement_alike(before, held));
    if changed {
        held.placed = false;
        held.source_frame = frame;
        bump_snapshot_version(version, "placement");
    } else if let Some(before) = before {
        held.placed = before.placed;
        held.source_frame = before.source_frame;
    }
    changed
}

pub(super) fn unpublished_textures(
    textures: &[TextureCache],
    of: Vec<TextureCache>,
) -> Vec<TextureCache> {
    of.into_iter()
        .filter(|texture| textures.iter().all(|other| other.id() != texture.id()))
        .collect()
}

pub(super) fn note_snapshot_refusal(snapshot: &mut Snapshot, refused: bool) {
    if refused && !snapshot.refused {
        log::error!(
            "{}: the snapshot of this source does not fit even the smallest \
             part a texture holds; its readers read nothing",
            snapshot.source.id()
        );
    }
    snapshot.refused = refused;
}

pub(super) fn adopt(
    snapshot: &mut Snapshot,
    outcome: Taken,
    same: Option<bool>,
    layer: bool,
    inputs: Option<u64>,
    frame: u64,
    retired_version: u64,
) -> bool {
    let before = snapshot.holds.clone();
    snapshot.was_layer = layer;
    if snapshot.inputs != inputs {
        snapshot.steady_since = frame;
    }
    snapshot.inputs = inputs;
    let refused = matches!(outcome, Taken::Refused);
    note_snapshot_refusal(snapshot, refused);
    match outcome {
        Taken::Nothing | Taken::Refused => {
            let changed = before.is_some() || !snapshot.published.is_empty();
            snapshot.holds = None;
            snapshot.published.clear();
            snapshot.pixels = None;
            snapshot.elements = None;
            snapshot.results.clear();
            snapshot.inputs = None;
            if changed {
                bump_snapshot_version(&mut snapshot.content_version, "content");
                bump_snapshot_version(&mut snapshot.placement_version, "placement");
            }
            false
        }
        Taken::Unchanged(mut held) => {
            let placement_changed = adopt_snapshot_placement(
                &mut held,
                before.as_ref(),
                &mut snapshot.placement_version,
                frame,
            );
            snapshot.holds = Some(held);
            note_result(snapshot, frame, false);
            placement_changed
        }
        Taken::Anew {
            mut held,
            textures,
            cacheable,
            elements,
            ..
        } => {
            let elements = elements.map(|elements| *elements);
            if !cacheable {
                let changed = before.is_some() || !snapshot.published.is_empty();
                snapshot.spares = unpublished_textures(&snapshot.published, textures);
                snapshot.holds = None;
                snapshot.pixels = None;
                snapshot.elements = None;
                if changed {
                    bump_snapshot_version(&mut snapshot.content_version, "content");
                    bump_snapshot_version(&mut snapshot.placement_version, "placement");
                }
                return false;
            }
            if let Some(same) = same {
                note_result(snapshot, frame, !same);
            }
            // Known the same, taken alike: the published textures stand, so
            // nothing drawn from them changes, and the new ones are spares.
            // Not known (the GPU answers later): the new version is
            // published, equal or not.
            if same == Some(true) {
                let placement_changed = adopt_snapshot_placement(
                    &mut held,
                    before.as_ref(),
                    &mut snapshot.placement_version,
                    frame,
                );
                snapshot.holds = Some(held);
                snapshot.spares = unpublished_textures(&snapshot.published, textures);
                snapshot.elements = elements;
                return placement_changed;
            }
            held.placed = false;
            held.source_frame = frame;
            // A reader may retain the prior content-version owner beyond
            // this boundary. Its level-zero handles are then immutable:
            // do not turn replaced targets into recording spares while the
            // old Arc exists. Clean tiles shared into the successor remain
            // in `published` and are excluded by `not_in` below.
            let old_pixels = snapshot.pixels.take();
            let old_is_retained = old_pixels
                .as_ref()
                .is_some_and(|pixels| std::sync::Arc::strong_count(pixels) > 1);
            let replaced = std::mem::replace(&mut snapshot.published, textures);
            snapshot.spares = if old_is_retained {
                Vec::new()
            } else {
                unpublished_textures(&snapshot.published, replaced)
            };
            snapshot.holds = Some(held);
            snapshot.elements = elements;
            if snapshot.content_version == 0 {
                snapshot.content_version = retired_version;
                snapshot.placement_version = retired_version;
            }
            bump_snapshot_version(&mut snapshot.content_version, "content");
            bump_snapshot_version(&mut snapshot.placement_version, "placement");
            replace_snapshot_pixels(snapshot, old_pixels.as_ref());
            true
        }
    }
}

/// A snapshot's new parts (`targets`, taken at boundary `frame`) against the
/// published ones, which are the complete state the next frame reads: every
/// texel's values, alpha included, their sizes, scales and formats (D12),
/// exact, no hash. `Some(true)`: the same; `Some(false)`: not; `None`: left
/// on the GPU, the answer to come under tags (`take_decided`).
pub(super) fn compare_parts<R: SnapshotRenderer>(
    renderer: &mut R,
    shared: &Shared,
    key: TextureCacheId,
    frame: u64,
    targets: &[TextureCache],
    published: &[TextureCache],
) -> Option<bool> {
    if targets.len() != published.len() {
        return Some(false);
    }
    let mut left = 0;
    let mut changed = false;
    for (target, published) in targets.iter().zip(published) {
        // A tile kept from the published version (D23) is that version's.
        if target.id() == published.id() {
            continue;
        }
        let tag = NEXT_COMPARISON.with(|next| {
            let tag = next.get();
            next.set(tag.wrapping_add(1));
            tag
        });
        if let Some(differs) = renderer.compare_textures(target, published, tag) {
            changed |= differs;
        } else {
            left += 1;
            let _ = lock(shared).comparisons.insert(tag, (key, frame));
        }
    }
    if left == 0 {
        return Some(!changed);
    }
    let _ = lock(shared).deciding.insert((key, frame), (left, changed));
    None
}

/// Hands the comparisons the GPU has decided since the last boundary (D12)
/// to the snapshots that asked for them, by tag: a boundary's result once
/// all its parts are back.
pub(super) fn take_decided<R: SnapshotRenderer>(renderer: &mut R, shared: &Shared) {
    let decided = renderer.take_changes();
    if decided.is_empty() {
        return;
    }
    let mut guard = lock(shared);
    let registry = &mut *guard;
    for (tag, changed) in decided {
        let Some((key, boundary)) = registry.comparisons.remove(&tag) else {
            continue;
        };
        let Some(entry) = registry.deciding.get_mut(&(key, boundary)) else {
            continue;
        };
        entry.0 = entry.0.saturating_sub(1);
        entry.1 |= changed;
        let (left, changed) = *entry;
        if left > 0 {
            continue;
        }
        let _ = registry.deciding.remove(&(key, boundary));
        if let Some(snapshot) = registry.snapshots.get_mut(&key) {
            note_result(snapshot, boundary, changed);
        }
    }
    let snapshots = &registry.snapshots;
    registry
        .comparisons
        .retain(|_, (key, _)| snapshots.contains_key(key));
    registry
        .deciding
        .retain(|(key, _), _| snapshots.contains_key(key));
}

/// Keeps a decided comparison: the newest few, by boundary frame.
pub(super) fn note_result(snapshot: &mut Snapshot, boundary: u64, changed: bool) {
    snapshot.results.retain(|(frame, _)| *frame != boundary);
    snapshot.results.push((boundary, changed));
    snapshot.results.sort_unstable_by_key(|(frame, _)| *frame);
    let excess = snapshot.results.len().saturating_sub(8);
    let _ = snapshot.results.drain(..excess);
}

/// What a snapshot's source draws from (D12): every layer of the source by
/// version, own texture records, tiles and picture, its backdrops that are
/// not snapshot reads by their stamps, and where it was drawn; a texture no
/// layer draws, by its record and placement. `None` once the source is gone.
/// A change here is an input change: a snapshot is no fixed point until one
/// taken wholly after it compares unchanged.
pub(super) fn snapshot_inputs(source: &TextureCache, store: usize) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    fn walk(root: &Rc<Node>, hasher: &mut std::collections::hash_map::DefaultHasher) {
        let mut stack = vec![Rc::clone(root)];
        while let Some(node) = stack.pop() {
            node.damage_state.version.get().hash(hasher);
            let own = node.own.borrow().clone();
            (own.id(), own.record_count()).hash(hasher);
            tile_generations(&node, None).hash(hasher);
            let picture = node.picture.get();
            hash_opt_picture(picture.as_ref(), hasher);
            if let Some(picture) = &picture
                && let Some((_, backdrop)) = &picture.effects.backdrop
            {
                let fed = backdrop.source().is_some();
                if !fed {
                    backdrop_stamp(&node).hash(hasher);
                }
            }
            let members = node.members.borrow();
            stack.extend(members.iter().rev().cloned());
        }
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    match layer_entry(store, source.id()) {
        Some(entry) => {
            hash_entry_placement(entry.to_device, entry.space, &mut hasher);
            walk(&entry.node.upgrade()?, &mut hasher);
        }
        None => (source.id(), source.record_count()).hash(&mut hasher),
    }
    Some(hasher.finish())
}

/// Whether anything of a snapshot's source is to be recorded again before
/// the next draw: a texture invalidated, which the inputs at the last
/// boundary cannot show yet.
pub(super) fn inputs_pending(source: &TextureCache, store: usize) -> bool {
    fn walk(node: &Rc<Node>) -> bool {
        node.own.borrow().is_invalidated() || node.members.borrow().iter().any(walk)
    }
    match layer_entry(store, source.id()).and_then(|entry| entry.node.upgrade()) {
        Some(node) => walk(&node),
        None => source.is_invalidated(),
    }
}

impl Node {
    /// Whether a snapshot read (D8, D11, D19) needs another frame, asked
    /// once per frame (on `RedrawRequested`). Nothing taken yet: one more
    /// while a layer draws the source (the next boundary takes it). Else it
    /// stops only at an established fixed point of the source's snapshot
    /// (D12): the newest decided comparison found a snapshot equal to the
    /// one before it, every input of the source stayed the same from the
    /// frame before that snapshot's predecessor until now, and nothing of
    /// the source is waiting to be recorded. A result about an older
    /// snapshot says nothing of inputs that came after it, and a result not
    /// yet back from the GPU keeps the read running. For feedback, a frame
    /// not asked for by the feedback may have changed the source: one more
    /// is asked. Feedback that never reaches a fixed point (oscillating, or
    /// always changing) runs on.
    pub(crate) fn feedback_redraw(&self, frame: u64) -> bool {
        let Some((store, key, feedback)) = self
            .glass_state
            .backdrop_history
            .borrow()
            .as_ref()
            .map(|reader| (reader.store.clone(), reader.source, reader.feedback))
        else {
            return false;
        };
        // The renderer is gone: nothing left to read.
        let Some(shared) = store.upgrade() else {
            return false;
        };
        let store_id = shared_id(&shared);
        let (requested, state) = {
            let registry = lock(&shared);
            // Whether this frame was asked for by a snapshot read of this
            // renderer — any, not only this one: two feedback reads each
            // taking the frame the other asked for as unasked would ask in
            // turn for ever (the cross-scene cycle that never settled).
            let requested = registry.asked.is_some_and(|(latest, previous)| {
                frame
                    .checked_sub(1)
                    .is_some_and(|before| latest == before || previous == before)
            });
            let state = registry.snapshots.get(&key).map(|snapshot| {
                (
                    snapshot.holds.is_some(),
                    snapshot.results.last().copied(),
                    snapshot.inputs,
                    snapshot.steady_since,
                    snapshot.source.clone(),
                )
            });
            (requested, state)
        };
        let ask = match state {
            None => false,
            Some((false, _, _, _, source)) => layer_entry(store_id, source.id())
                .is_some_and(|entry| entry.node.strong_count() > 0),
            Some((true, last, inputs, steady_since, source)) => {
                let now = snapshot_inputs(&source, store_id);
                let pending = inputs_pending(&source, store_id);
                let fixed = last.is_some_and(|(boundary, changed)| {
                    !changed && steady_since.saturating_add(1) <= boundary
                }) && inputs == now
                    && !pending;
                // Its widget state left the tree (D31): the next boundary
                // takes it as last drawn, and the one after publishes its
                // absence, which this asks for.
                let closing = is_closing(store_id, source.id());
                // The source is gone: nothing left to run.
                now.is_some() && (closing || (feedback && !requested) || !fixed)
            }
        };
        if ask {
            let mut registry = lock(&shared);
            let entry = registry.asked.get_or_insert((frame, frame));
            if entry.0 != frame {
                *entry = (frame, entry.0);
            }
        }
        ask
    }
}

#[cfg(test)]
mod snapshot_part_tests {
    use super::*;

    #[test]
    fn complete_snapshot_allocation_bounds_requested_side() {
        let under_64 = |size: Size<u32>| size.width <= 64 && size.height <= 64;
        assert_eq!(bounded_snapshot_side(32, under_64), 32);
        assert_eq!(bounded_snapshot_side(128, under_64), 32);
        assert_eq!(bounded_snapshot_side(0, under_64), 1);

        let under_1_120 = |size: Size<u32>| size.width <= 1_120 && size.height <= 1_120;
        assert_eq!(bounded_snapshot_side(1_024, under_1_120), 1_024);
    }

    #[test]
    fn one_owned_texel_is_the_explicit_smallest_valid_snapshot() {
        let under_five = |size: Size<u32>| size.width <= 5 && size.height <= 5;
        assert_eq!(bounded_snapshot_side(1, under_five), 1);

        let below_one_plus_halo = |size: Size<u32>| size.width <= 4 && size.height <= 4;
        assert!(
            std::panic::catch_unwind(|| {
                bounded_snapshot_side(32, below_one_plus_halo);
            })
            .is_err()
        );
    }
}
