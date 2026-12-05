//! Phase 4 of the D71 redesign: glass on the new model (D81, D94/D108,
//! D95, D109, D113; design v4 §7).
//!
//! - **One backdrop per glass plane and exclusion set.** `B(X, S)` is the
//!   run operator over X's reader lattice, restricted per point to what lies
//!   behind X there (painting order between blocks, depth inside one, ties
//!   by painting order), inside X's backdrop-root scope (never X's own
//!   pieces), with every glass plane in `S` omitted as an element, picture
//!   included (D113). A glass Y ∉ S met behind X is drawn with the replace
//!   rule from `F(Y, S ∪ {Y})`. `F(X, S)` is one filter run over the one
//!   coherent `B(X, S)`: the reader lattice and the filter's reach are kept
//!   across visibility regions (D95, D109 "filtering").
//! - **The replace rule** (D94, D108): `S ← χ·o·over(p, f) + (1 − χ·o)·S`,
//!   the generic element `S ← χ·s + (1 − χ·k)·S` with `s = o·C`, `k = o`;
//!   an ordinary plane is `s` its premultiplied sample, `k` its alpha.
//! - **Exclusion is path-local** (D109): the key of a nested backdrop grows
//!   by the glass met, so the graph over `(glass, S)` is acyclic by
//!   construction; no painting order or nesting limit cuts a cycle.
//! - **Caching** by `(X, S ∩ Reach(X), versions)`: `Reach(X)` is the set of
//!   glass planes that can contribute to `B(X, ·)` within its reach,
//!   directly or through nested backdrops, computed exactly from the
//!   spatial dependencies. Excluding a glass that cannot contribute changes
//!   nothing, so acyclic scenes need one backdrop per glass plane.
//! - **Spatially resolved** (D95): the dependencies are per lattice tile
//!   (`TILE` texels): a tile of `B(X, S)` reads `F(Y, ·)` only for the
//!   glass behind X inside it. Evaluation follows the plan's topological
//!   order; each `B` is filled tile by tile into one coherent picture.
//!
//! The semantic engine (keys, reach, plan, cache, counters) is generic over
//! [`GlassScene`] and [`GlassEvaluator`]. [`lattice`] is a CPU evaluator
//! over one device lattice, point-sampled per texel, which the tests check
//! against an independent recursive reference. The renderer's 3D contexts
//! and runs plug in through the same two traits once D71-CORE's run
//! evaluator and D71-3D's contexts carry glass elements (build round
//! GLASS, assumptions.md): today's renderer keeps its glass paths.

// Wired into the renderer when the D71 runs carry glass (see above); until
// then only the tests and `lattice` use it.
#![cfg_attr(not(test), allow(dead_code))]

#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
pub(crate) mod lattice;
#[cfg(feature = "tiny-skia")]
pub(crate) mod soft;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use iced_animate::transform::Affine;

use crate::record::TextureRenderer;
use crate::runs::Run;

/// Exact root content identity at one deferred run boundary. GPU prefixes
/// have a checked unique serial; software prefixes retain their complete
/// stored bytes. The digest used for diagnostics is never equality.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum RootVersion {
    Serial(u64),
    AuthoredScope(crate::TextureCacheId, Box<Self>),
    AuthoredHistory {
        scope: crate::TextureCacheId,
        actual: Box<Self>,
        scoped: Box<Self>,
        opening: Box<Self>,
    },
    #[cfg(feature = "tiny-skia")]
    Pixels {
        width: u32,
        height: u32,
        /// Global device-lattice coordinate of stored texel `(0, 0)`.
        /// Equal bytes at another grid are a different root function.
        grid: (i32, i32),
        rgba: Arc<[u8]>,
    },
}

impl From<u64> for RootVersion {
    fn from(version: u64) -> Self {
        Self::Serial(version)
    }
}

impl RootVersion {
    pub(crate) fn in_scope(self, scope: Option<crate::TextureCacheId>) -> Self {
        match scope {
            Some(scope) => Self::AuthoredScope(scope, Box::new(self)),
            None => self,
        }
    }

    #[cfg(feature = "tiny-skia")]
    pub(crate) fn pixels(size: iced_core::Size<u32>, grid: (i32, i32), rgba: Arc<[u8]>) -> Self {
        Self::Pixels {
            width: size.width,
            height: size.height,
            grid,
            rgba,
        }
    }
}

/// Records the exact sequence handed to `Hash` as length-delimited bytes,
/// while retaining the ordinary digest for diagnostics/public counters.
/// Cache equality compares these bytes, never `finish()`.
#[derive(Default)]
struct ExactHasher {
    exact: Vec<u8>,
    digest: std::collections::hash_map::DefaultHasher,
}

impl Hasher for ExactHasher {
    fn finish(&self) -> u64 {
        self.digest.finish()
    }

    fn write(&mut self, bytes: &[u8]) {
        self.exact
            .extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        self.exact.extend_from_slice(bytes);
        self.digest.write(bytes);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExactVersion {
    root: Option<RootVersion>,
    common: Arc<[u8]>,
    local: Arc<[u8]>,
    // Keep recently used radii independently for source-wide standalone blur.
    standalone_blur_radius: Option<u32>,
}

impl ExactVersion {
    fn new(root: Option<RootVersion>, common: Arc<[u8]>, local: Vec<u8>) -> Self {
        Self {
            root,
            common,
            local: Arc::from(local),
            standalone_blur_radius: None,
        }
    }

    #[cfg(test)]
    fn fixture(version: u64) -> Self {
        Self::new(None, Arc::<[u8]>::from([]), version.to_le_bytes().to_vec())
    }
}

fn hash_f32(value: f32, state: &mut impl Hasher) {
    value.to_bits().hash(state);
}

fn hash_rectangle(rect: iced_core::Rectangle, state: &mut impl Hasher) {
    for value in [rect.x, rect.y, rect.width, rect.height] {
        hash_f32(value, state);
    }
}

fn hash_optional_rectangle(rect: Option<iced_core::Rectangle>, state: &mut impl Hasher) {
    rect.is_some().hash(state);
    if let Some(rect) = rect {
        hash_rectangle(rect, state);
    }
}

fn hash_matrix(matrix: iced_animate::transform::Matrix3d, state: &mut impl Hasher) {
    for component in matrix.to_array() {
        hash_f32(component, state);
    }
}

fn hash_clip(clip: Option<&crate::clip::ClipPolygon>, state: &mut impl Hasher) {
    clip.is_some().hash(state);
    if let Some(clip) = clip {
        clip.points().len().hash(state);
        for point in clip.points() {
            hash_f32(point.x, state);
            hash_f32(point.y, state);
        }
    }
}

fn hash_quality(quality: crate::FilterQuality, state: &mut impl Hasher) {
    let value = match quality {
        crate::FilterQuality::CatmullRom => 0_u8,
        crate::FilterQuality::Bilinear => 1,
        crate::FilterQuality::Snap => 2,
    };
    value.hash(state);
}

fn hash_owned(owned: Option<[f32; 4]>, state: &mut impl Hasher) {
    owned.is_some().hash(state);
    if let Some(owned) = owned {
        for value in owned {
            hash_f32(value, state);
        }
    }
}

fn hash_points(points: Option<&[iced_core::Point]>, state: &mut impl Hasher) {
    points.is_some().hash(state);
    if let Some(points) = points {
        points.len().hash(state);
        for point in points {
            hash_f32(point.x, state);
            hash_f32(point.y, state);
        }
    }
}

fn hash_sample_warp(warp: Option<crate::warp::SampleWarp>, state: &mut impl Hasher) {
    warp.is_some().hash(state);
    let Some(warp) = warp else {
        return;
    };
    match warp.warp {
        crate::warp::Warp::None => 0_u8.hash(state),
        crate::warp::Warp::Genie(genie) => {
            1_u8.hash(state);
            hash_f32(genie.progress(), state);
            let shape = genie.shape();
            let anchor = match shape.anchor {
                crate::warp::Corner::TopLeft => 0_u8,
                crate::warp::Corner::TopRight => 1,
                crate::warp::Corner::BottomLeft => 2,
                crate::warp::Corner::BottomRight => 3,
            };
            anchor.hash(state);
            for value in [
                shape.target_width,
                shape.stretch_power,
                shape.curve_in,
                shape.curve_out,
            ] {
                hash_f32(value, state);
            }
        }
    }
    hash_rectangle(warp.content, state);
    for corner in [
        warp.corners.top_left,
        warp.corners.top_right,
        warp.corners.bottom_right,
        warp.corners.bottom_left,
    ] {
        hash_f32(corner, state);
    }
    warp.reader.is_some().hash(state);
    if let Some(reader) = warp.reader {
        hash_rectangle(reader.bounds, state);
        for corner in [
            reader.corners.top_left,
            reader.corners.top_right,
            reader.corners.bottom_right,
            reader.corners.bottom_left,
        ] {
            hash_f32(corner, state);
        }
    }
}

/// Hashes only one plane's semantic geometry. Cache handles and resolved
/// glass pictures are deliberately excluded: deferred backends may freeze
/// either into a fresh allocation without changing the scene.
fn hash_plane_geometry(plane: &crate::ContextPlane, state: &mut impl Hasher) {
    hash_rectangle(plane.bounds, state);
    hash_rectangle(plane.content, state);
    hash_matrix(plane.transform, state);
    plane.backface.hash(state);
    hash_f32(plane.opacity, state);
    for corner in [
        plane.corners.top_left,
        plane.corners.top_right,
        plane.corners.bottom_right,
        plane.corners.bottom_left,
    ] {
        hash_f32(corner, state);
    }
    hash_quality(plane.filter, state);
    hash_clip(plane.clip.as_ref(), state);
    hash_optional_rectangle(plane.shape, state);
    plane.window.is_some().hash(state);
    if let Some((window, scale)) = plane.window {
        hash_rectangle(window, state);
        hash_f32(scale, state);
    }
    plane.sample_grid.is_some().hash(state);
    if let Some(grid) = plane.sample_grid {
        hash_f32(grid.origin.x, state);
        hash_f32(grid.origin.y, state);
        hash_f32(grid.scale, state);
        grid.offset.hash(state);
        grid.frame.is_some().hash(state);
        if let Some(frame) = grid.frame {
            hash_f32(frame.origin.x, state);
            hash_f32(frame.origin.y, state);
            hash_matrix(frame.transform, state);
        }
    }
    (plane.sample_family != 0).hash(state);
    hash_owned(plane.sample_owned, state);
    plane.sample_only.hash(state);
    hash_sample_warp(plane.warp, state);
    hash_points(plane.piece.as_deref(), state);
    hash_optional_rectangle(plane.hit, state);
    plane.support.is_some().hash(state);
    if let Some(support) = plane.support {
        hash_matrix(support, state);
    }
    plane.nested_order.len().hash(state);
    for (scope, map) in &plane.nested_order {
        scope.hash(state);
        hash_matrix(*map, state);
    }
    plane.block.hash(state);
    match plane.op {
        crate::runs::RunOp::Over => 0_u8.hash(state),
        crate::runs::RunOp::Replace { opacity } => {
            1_u8.hash(state);
            hash_f32(opacity, state);
        }
    }
}

fn hash_named_source(named: &crate::node::NamedGlassSource, state: &mut impl Hasher) {
    named.source.hash(state);
    named.space.hash(state);
    named.size.width.hash(state);
    named.size.height.hash(state);
    hash_f32(named.source_scale, state);
    hash_matrix(named.to_target, state);
    hash_quality(named.filter, state);
    hash_f32(named.filter_scale, state);
    named.lattice_shift.hash(state);
    named.window.is_some().hash(state);
    if let Some(window) = named.window {
        for value in window {
            hash_f32(value, state);
        }
    }
    (named.sample_family != 0).hash(state);
    hash_owned(named.sample_owned, state);
    hash_optional_rectangle(named.source_clip, state);
    hash_clip(named.destination_clip.as_ref(), state);
    named.epoch.hash(state);
    named.placement_epoch.hash(state);
}

fn hash_sample_family(id: u64, families: &mut Vec<u64>, state: &mut impl Hasher) {
    let canonical = if id == 0 {
        0
    } else if let Some(index) = families.iter().position(|family| *family == id) {
        index + 1
    } else {
        families.push(id);
        families.len()
    };
    canonical.hash(state);
}

/// The side of a lattice tile, in texels (design §6: 16 px tiles).
pub(crate) const TILE: i32 = 16;

/// An explicit failure to resolve a production glass run. No caller may
/// reinterpret one as ordinary source-over (D108) or as a transparent pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResolveError {
    /// The backend-specific root-surface/graph evaluator is not connected.
    Unsupported {
        backend: crate::Backend,
    },
    /// Two dense scene entries claimed one plane identity.
    DuplicateIdentity {
        identity: crate::TextureCacheId,
    },
    /// A piece of a glass plane is absent from the run it names.
    MissingPiece {
        identity: crate::TextureCacheId,
        element: usize,
    },
    /// One tile names a behind-plane outside the scene's dense identity map.
    InvalidDependency {
        glass: usize,
        behind: usize,
    },
    /// A prepared plane omitted one or more of its run pieces (or named a
    /// plane which has no run piece at all).
    IncompletePlane {
        identity: crate::TextureCacheId,
        element: usize,
    },
    /// A dense scene entry names no piece of its plane.
    EmptyPlane {
        identity: crate::TextureCacheId,
    },
    /// Reader tiles must be nonempty subsets of one globally anchored
    /// `TILE` cell, and occur only once per plane.
    InvalidTile {
        glass: usize,
        tile: Tile,
    },
    DuplicateTile {
        glass: usize,
        tile: Tile,
    },
    /// Every glass needs a nonempty output footprint.
    EmptyReaderRegion {
        identity: crate::TextureCacheId,
    },
    /// The run's checked Reader storage and planning cost exceed its budget.
    ReaderBudget {
        identity: crate::TextureCacheId,
    },
    /// Prepared tiles must cover every declared filter input window exactly:
    /// neither a gap nor an overlap may silently alter filter input.
    NonCoherentTiles {
        glass: usize,
        expected: u64,
        actual: usize,
    },
    /// A glass payload named a different root from the run's retained
    /// destination surface.
    WrongRoot {
        identity: crate::TextureCacheId,
        named: crate::TextureCacheId,
        run: crate::TextureCacheId,
    },
    /// The backend must return exactly one top-level filtered picture for
    /// every dense plane in the prepared scene, in that order.
    PictureCount {
        expected: usize,
        actual: usize,
    },
    /// Exact CPU coverage could not decide a backdrop texel.
    Decision(crate::coverage::run::DecisionError),
    /// A plan dependency was not evaluated before the node that reads it.
    MissingNested {
        glass: usize,
        px: i32,
        py: i32,
    },
    /// The coherent reader picture's extent and byte storage disagree.
    InvalidPicture {
        region: Tile,
        bytes: usize,
    },
    /// The exact coherent reader picture could not be allocated.
    Allocation {
        region: Tile,
        bytes: usize,
    },
    /// The pane's frost does not resolve to a filter operation.
    InvalidFilter,
    /// A grouped glass role did not carry a finite authored opacity in the
    /// documented `0..=1` range.
    InvalidOpacity {
        element: usize,
    },
    /// Split pieces naming one logical glass identity disagreed about the
    /// operation's painting block, support plane, or authored opacity.
    InvalidGroup {
        element: usize,
    },
}

impl std::fmt::Display for ResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported { backend } => {
                write!(
                    f,
                    "{backend:?} does not yet evaluate exclusion-keyed glass runs"
                )
            }
            Self::DuplicateIdentity { identity } => {
                write!(
                    f,
                    "glass plane {identity} occurs twice in the prepared scene"
                )
            }
            Self::MissingPiece { identity, element } => {
                write!(
                    f,
                    "glass plane {identity} names missing run element {element}"
                )
            }
            Self::InvalidDependency { glass, behind } => {
                write!(
                    f,
                    "glass plane {glass} has out-of-range dependency {behind}"
                )
            }
            Self::IncompletePlane { identity, element } => {
                write!(
                    f,
                    "glass plane {identity} omits run element {element} from its prepared pieces"
                )
            }
            Self::EmptyPlane { identity } => {
                write!(f, "prepared glass plane {identity} has no run pieces")
            }
            Self::InvalidTile { glass, tile } => {
                write!(f, "glass plane {glass} has invalid reader tile {tile:?}")
            }
            Self::DuplicateTile { glass, tile } => {
                write!(f, "glass plane {glass} repeats reader tile {tile:?}")
            }
            Self::EmptyReaderRegion { identity } => {
                write!(f, "glass plane {identity} has no reader-lattice tiles")
            }
            Self::ReaderBudget { identity } => {
                write!(f, "glass plane {identity} exceeds the run's reader budget")
            }
            Self::NonCoherentTiles {
                glass,
                expected,
                actual,
            } => write!(
                f,
                "glass plane {glass} has {actual} reader tiles, not the coherent grid's {expected}"
            ),
            Self::WrongRoot {
                identity,
                named,
                run,
            } => write!(
                f,
                "glass plane {identity} names root {named}, but its run writes root {run}"
            ),
            Self::PictureCount { expected, actual } => write!(
                f,
                "glass plan returned {actual} pictures for {expected} prepared planes"
            ),
            Self::Decision(error) => write!(f, "exact glass backdrop evaluation failed: {error:?}"),
            Self::MissingNested { glass, px, py } => write!(
                f,
                "glass dependency {glass} is missing at reader texel ({px}, {py})"
            ),
            Self::InvalidPicture { region, bytes } => write!(
                f,
                "glass reader picture {region:?} has an invalid {bytes}-byte store"
            ),
            Self::Allocation { region, bytes } => write!(
                f,
                "could not allocate {bytes} bytes for glass reader picture {region:?}"
            ),
            Self::InvalidFilter => write!(f, "glass frost does not resolve to a filter"),
            Self::InvalidOpacity { element } => {
                write!(f, "glass run element {element} has an invalid opacity")
            }
            Self::InvalidGroup { element } => {
                write!(
                    f,
                    "glass run element {element} disagrees with its logical group"
                )
            }
        }
    }
}

impl std::error::Error for ResolveError {}

/// One selected named-source cache as a canonical sampling plane. A tiled
/// cache is a window of the larger source grid: its `bounds` locate the
/// cache texels in that grid, `window` retains the whole grid, and its map
/// carries the whole grid through the retained D21 placement.
pub(crate) fn named_source_plane(
    named: &crate::node::NamedGlassSource,
) -> Result<crate::ContextPlane, ResolveError> {
    use iced_animate::transform::Matrix3d;
    use iced_core::{Point, Rectangle, Size};

    let unit = Rectangle::with_size(Size::new(1.0, 1.0));
    let Some([offset_x, offset_y, grid_width, grid_height]) = named.window else {
        let content = named.source_clip.unwrap_or(unit);
        let mut plane =
            crate::ContextPlane::new(named.cache.clone(), unit, content, named.to_target);
        plane.filter = named.filter;
        plane.sample_family = named.sample_family;
        plane.sample_owned = named.sample_owned;
        plane.sample_read = named.sample_read;
        plane.snapshot.clone_from(&named.snapshot);
        return Ok(plane);
    };
    if !(named.source_scale.is_finite()
        && named.source_scale > 0.0
        && [offset_x, offset_y, grid_width, grid_height]
            .iter()
            .all(|value| value.is_finite())
        && grid_width > 0.0
        && grid_height > 0.0
        && named.size.width > 0
        && named.size.height > 0)
    {
        return Err(ResolveError::InvalidFilter);
    }
    let whole = Rectangle::with_size(Size::new(
        grid_width / named.source_scale,
        grid_height / named.source_scale,
    ));
    let bounds = Rectangle::new(
        Point::new(offset_x / named.source_scale, offset_y / named.source_scale),
        Size::new(
            named.size.width as f32 / named.source_scale,
            named.size.height as f32 / named.source_scale,
        ),
    );
    if !crate::geometry::is_finite(whole) || !crate::geometry::is_finite(bounds) {
        return Err(ResolveError::InvalidFilter);
    }
    // Convert the unit-box placement to source layout units. Divide each
    // column directly so a 1:1 placement stays exactly 1:1 for widths
    // such as 94. A rounded reciprocal can select the minification
    // kernel at unit scale.
    let mut placement = named.to_target.to_array();
    for component in &mut placement[..4] {
        *component /= whole.width;
    }
    for component in &mut placement[4..8] {
        *component /= whole.height;
    }
    let content = named.source_clip.unwrap_or(whole);
    let mut plane = crate::ContextPlane::new(
        named.cache.clone(),
        bounds,
        content,
        Matrix3d::new(placement),
    );
    plane.filter = named.filter;
    plane.window = Some((whole, named.source_scale));
    plane.sample_family = named.sample_family;
    plane.sample_owned = named.sample_owned;
    plane.sample_read = named.sample_read;
    plane.snapshot.clone_from(&named.snapshot);
    Ok(plane)
}

/// Clip each filter input branch before joining it to the coherent B picture.
/// F has its own output region, so a shadow-only reader need not retain
/// the empty span from the source to that reader.
fn input_windows(pane: Tile, plan: &crate::effect::FrostPlan, sources: &[Tile]) -> Vec<Tile> {
    // Plan returns nonoverlapping windows in the absolute reader lattice.
    plan.inputs(pane.texels())
        .into_iter()
        .filter_map(|input| {
            sources
                .iter()
                .filter_map(|source| {
                    let x0 = input.x0.max(i64::from(source.x0));
                    let y0 = input.y0.max(i64::from(source.y0));
                    let x1 = input.x1.min(i64::from(source.x1));
                    let y1 = input.y1.min(i64::from(source.y1));
                    (x0 < x1 && y0 < y1)
                        .then(|| Tile::new(x0 as i32, y0 as i32, x1 as i32, y1 as i32))
                })
                .reduce(Tile::union)
        })
        .collect()
}

/// Choose contiguous storage for small gaps and stream widely separated
/// windows. Both representations use the same absolute texel coordinates.
pub(crate) fn storage_windows(
    pane: Tile,
    plan: &crate::effect::FrostPlan,
    sources: &[Tile],
) -> Vec<Tile> {
    let windows = input_windows(pane, plan, sources);
    let Some(region) = windows.iter().copied().reduce(Tile::union) else {
        return vec![pane];
    };
    let retained = windows
        .iter()
        .try_fold(0_u64, |n, r| n.checked_add(r.rgba8_bytes()?));
    if region
        .rgba8_bytes()
        .zip(retained)
        .is_some_and(|(bytes, retained)| bytes.saturating_sub(retained) <= 16 * 1024)
    {
        vec![region]
    } else {
        windows
    }
}

fn input_region(pane: Tile, plan: &crate::effect::FrostPlan, sources: &[Tile]) -> Tile {
    input_windows(pane, plan, sources)
        .into_iter()
        .reduce(Tile::union)
        .unwrap_or(pane)
}

/// The selected source placement maps its whole normalized grid, including
/// when the storage window is only one part of that grid.
fn named_input_region(
    pane: Tile,
    glass: &crate::runs::GlassPlane,
    plan: &crate::effect::FrostPlan,
    to_device: Affine,
) -> Result<Tile, ResolveError> {
    if glass.mirror || plan.reach() == 0 {
        return Ok(pane);
    }
    let crate::runs::GlassBackdrop::Named(named) = &glass.backdrop else {
        return Err(ResolveError::InvalidFilter);
    };
    let source = named_source_plane(named)?;
    let sources = crate::context::exact_elements(&[source], to_device);
    Ok(sources.first().map_or(pane, |source| {
        let [x0, y0, x1, y1] = source.footprint.bbox;
        input_region(pane, plan, &[Tile::new(x0, y0, x1, y1)])
    }))
}

/// Each split reader piece's device footprint, or its required named input.
/// Tiled named inputs use this to choose the selected cache window whose
/// recorded gutter covers a coherent B texel; overlaps are the same global
/// source texels and are resolved as replacement, never alpha-over twice.
pub(crate) fn reader_piece_regions(
    run: &Run,
    pieces: &[usize],
    to_device: Affine,
    plan: Option<&crate::effect::FrostPlan>,
) -> Result<Vec<(usize, Tile)>, ResolveError> {
    // The bounding box of a footprint does not depend on depth or the
    // other planes in the run. Certify only the requested Readers here.
    let (indices, readers): (Vec<_>, Vec<_>) = pieces
        .iter()
        .filter_map(|&index| {
            let element = run.elements.get(index)?;
            let mut reader = element
                .plane
                .glass
                .as_ref()
                .map_or_else(|| element.plane.clone(), |glass| (*glass.reader).clone());
            reader.glass = None;
            Some((index, reader))
        })
        .unzip();
    let exact = crate::context::exact_elements(&readers, to_device);
    if std::env::var_os("LUMINATE_TRACE_FEEDBACK_SOURCE").is_some() {
        eprintln!(
            "feedback reader regions pieces={pieces:?} exact_planes={:?}",
            exact
                .iter()
                .map(|element| indices[element.plane])
                .collect::<Vec<_>>()
        );
    }
    // Picture-only pieces carry empty boxed Readers and contribute no region.
    let out = exact
        .into_iter()
        .filter(|element| nonempty_reader_box(element.footprint.bbox))
        .map(|element| {
            let [x0, y0, x1, y1] = element.footprint.bbox;
            let region = Tile::new(x0, y0, x1, y1);
            let index = indices[element.plane];
            let region = if let Some(plan) = plan {
                let glass = run.elements[index]
                    .plane
                    .glass
                    .as_ref()
                    .ok_or(ResolveError::InvalidFilter)?;
                named_input_region(region, glass, plan, to_device)?
            } else {
                region
            };
            Ok::<_, ResolveError>((index, region))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if out.is_empty() {
        let identity = pieces
            .first()
            .and_then(|&piece| run.elements.get(piece))
            .and_then(|element| element.plane.glass.as_ref())
            .map(|glass| glass.identity);
        return match identity {
            Some(identity) => Err(ResolveError::EmptyReaderRegion { identity }),
            None => Err(ResolveError::InvalidPicture {
                region: Tile::new(0, 0, 0, 0),
                bytes: 0,
            }),
        };
    }
    Ok(out)
}

fn nonempty_reader_box([x0, y0, x1, y1]: [i32; 4]) -> bool {
    x0 < x1 && y0 < y1
}

/// The ungrown device-lattice box of one logical glass reader. Filtering
/// may allocate a larger picture for its reach, but Mirror is defined at
/// the authored pane box, not at that allocation's edges.
pub(crate) fn reader_region(
    run: &Run,
    pieces: &[usize],
    to_device: Affine,
) -> Result<Tile, ResolveError> {
    let mut regions = reader_piece_regions(run, pieces, to_device, None)?.into_iter();
    let (_, first) = regions.next().ok_or(ResolveError::InvalidPicture {
        region: Tile::new(0, 0, 0, 0),
        bytes: 0,
    })?;
    Ok(regions.fold(first, |whole, (_, part)| whole.union(part)))
}

/// The origin and semantic role of one synthetic coverage plane. Reader and
/// picture roles of a logical glass operation share `painting` and `group`;
/// they are never ordered by accidental vector adjacency.
#[derive(Debug, Clone)]
pub(crate) struct GroupPlane {
    pub(crate) original: usize,
    pub(crate) painting: usize,
    pub(crate) group: Option<crate::coverage::run::Group>,
    /// Ordered G storage window for a `FilteredGroup` Picture role.
    pub(crate) post: Option<usize>,
}

/// Backend-independent expansion of a run into exact ordinary and grouped
/// coverage roles. Backends map exact elements back through `planes[e.plane]`
/// to obtain the canonical ordinary/P/F sample without rebuilding geometry.
#[derive(Debug, Clone)]
pub(crate) struct PreparedGroups {
    pub(crate) planes: Vec<crate::ContextPlane>,
    pub(crate) roles: Vec<GroupPlane>,
}

/// Expands each glass element into its independent reader and picture
/// footprints at one explicit logical painting rank. A standalone Frosted
/// pane has only Reader; a grouped backdrop with `picture` has Reader and
/// Picture. The exact evaluator folds all present roles of one identity once.
#[allow(
    clippy::too_many_lines,
    reason = "expand related Reader and Picture geometry in one run pass"
)]
pub(crate) fn prepare_group_planes(run: &Run) -> Result<PreparedGroups, ResolveError> {
    use crate::coverage::{
        q32,
        run::{GroupMode, GroupRole},
    };

    let mut identities = Vec::new();
    let mut specifications: Vec<(
        usize,
        u32,
        Option<iced_animate::transform::Matrix3d>,
        crate::coverage::Q,
    )> = Vec::new();
    // D83 families identify storage windows of one semantic sample. Reader
    // and Picture/G can originate from the same surface planes, but they are
    // independent group operands with different mask geometry. Giving every
    // logical Reader one fresh family keeps its split windows coherent while
    // preventing a later Picture/G Stage-S draw from overwriting its atlas
    // sample and mask as though it were another storage candidate.
    let mut reader_families = Vec::new();
    let mut planes = Vec::new();
    let mut roles = Vec::new();
    for (original, element) in run.elements.iter().enumerate() {
        let Some(glass) = &element.plane.glass else {
            let mut plane = element.plane.clone();
            plane.block = element.block;
            planes.push(plane);
            roles.push(GroupPlane {
                original,
                painting: original,
                group: None,
                post: None,
            });
            continue;
        };
        let crate::runs::RunOp::Replace { opacity } = element.plane.op else {
            return Err(ResolveError::InvalidOpacity { element: original });
        };
        let zero = crate::coverage::Q::from_integer(0.into());
        let one = crate::coverage::Q::from_integer(1.into());
        let opacity = q32(opacity)
            .filter(|opacity| opacity >= &zero && opacity <= &one)
            .ok_or(ResolveError::InvalidOpacity { element: original })?;
        let dense = if let Some(dense) = identities
            .iter()
            .position(|identity| *identity == glass.identity)
        {
            let (_, block, support, authored) = &specifications[dense];
            if *block != element.block
                || *support != element.plane.support
                || authored != &opacity
                || glass.reader.support != element.plane.support
            {
                return Err(ResolveError::InvalidGroup { element: original });
            }
            dense
        } else {
            if glass.reader.support != element.plane.support {
                return Err(ResolveError::InvalidGroup { element: original });
            }
            identities.push(glass.identity);
            reader_families.push(crate::sampling::fresh_family());
            specifications.push((
                original,
                element.block,
                element.plane.support,
                opacity.clone(),
            ));
            identities.len() - 1
        };
        let painting = specifications[dense].0;
        let mode = if glass.post_filter.is_some() {
            if matches!(
                &glass.backdrop,
                crate::runs::GlassBackdrop::Named(_)
                    | crate::runs::GlassBackdrop::NamedPrepared(_)
                    | crate::runs::GlassBackdrop::NamedTransparent
            ) {
                GroupMode::NamedFilteredGroup
            } else {
                GroupMode::FilteredGroup
            }
        } else if matches!(
            &glass.backdrop,
            crate::runs::GlassBackdrop::Named(_)
                | crate::runs::GlassBackdrop::NamedPrepared(_)
                | crate::runs::GlassBackdrop::NamedTransparent
        ) {
            GroupMode::NamedBackdropPicture
        } else {
            GroupMode::BackdropPicture
        };
        // A multipart named source contributes one graph piece per retained
        // storage window so B can centre-select its canonical owner. Those
        // secondary pieces are data only: emitting their identical Reader
        // geometry would fold the resolved pane once per window. Their
        // boxed reader remains available to `reader_piece_regions` and the
        // dependency graph below.
        if element.plane.sample_only && glass.picture.is_none() {
            continue;
        }
        let mut reader = if glass.picture.is_none() {
            // The payload reader is deliberately pre-warp graph geometry;
            // the enclosing outer piece is the final Reader role and may
            // carry a live warp/conservative output support.
            element.plane.clone()
        } else {
            (*glass.reader).clone()
        };
        // P pieces carry an explicit empty Reader solely so the grouped
        // evaluator sees one logical operation. They are not storage
        // candidates: admitting an empty, unwarped reader into the real
        // Reader family would let its unit mask overwrite the warped mask
        // in Stage S. Genuine Reader pieces (including split windows) keep
        // the shared logical Reader family.
        let samples_reader =
            glass.picture.is_none() || (reader.bounds.width > 0.0 && reader.bounds.height > 0.0);
        reader.sample_family = if samples_reader {
            reader_families[dense]
        } else {
            0
        };
        reader.block = element.block;
        reader.glass = None;
        reader.op = crate::runs::RunOp::Over;
        reader.opacity = 1.0;
        planes.push(reader);
        roles.push(GroupPlane {
            original,
            painting,
            group: Some(crate::coverage::run::Group {
                identity: dense,
                role: GroupRole::Reader,
                mode,
                opacity: opacity.clone(),
            }),
            post: None,
        });
        if let Some(filter) = &glass.post_filter {
            // Every physical P piece carries the shared plan, but G is one
            // logical output set and is emitted only at its semantic rank.
            if painting == original {
                for (post, output) in filter.output_planes.iter().enumerate() {
                    let mut plane = output.clone();
                    plane.block = element.block;
                    plane.glass = None;
                    plane.op = crate::runs::RunOp::Over;
                    plane.opacity = 1.0;
                    planes.push(plane);
                    roles.push(GroupPlane {
                        original,
                        painting,
                        group: Some(crate::coverage::run::Group {
                            identity: dense,
                            role: GroupRole::Picture,
                            mode,
                            opacity: opacity.clone(),
                        }),
                        post: Some(post),
                    });
                }
            }
        } else if let Some(picture) = &glass.picture {
            let mut plane = element.plane.clone();
            plane.cache.clone_from(picture);
            plane.block = element.block;
            plane.glass = None;
            plane.op = crate::runs::RunOp::Over;
            plane.opacity = 1.0;
            planes.push(plane);
            roles.push(GroupPlane {
                original,
                painting,
                group: Some(crate::coverage::run::Group {
                    identity: dense,
                    role: GroupRole::Picture,
                    mode,
                    opacity,
                }),
                post: None,
            });
        }
    }
    Ok(PreparedGroups { planes, roles })
}

#[cfg(feature = "tiny-skia")]
impl From<soft::Error> for ResolveError {
    fn from(error: soft::Error) -> Self {
        match error {
            soft::Error::Decision(error) => Self::Decision(error),
            soft::Error::MissingNested { glass, px, py } => Self::MissingNested { glass, px, py },
            soft::Error::InvalidPicture { region, bytes } => Self::InvalidPicture { region, bytes },
            soft::Error::Allocation { region, bytes } => Self::Allocation { region, bytes },
            soft::Error::InvalidFilter => Self::InvalidFilter,
        }
    }
}

impl ResolveError {
    /// The backend's default for the doc-hidden renderer hook. Kept as a
    /// constructor so third-party renderers never need to name an enum
    /// variant added later.
    pub(crate) fn unsupported(backend: crate::Backend) -> Self {
        Self::Unsupported { backend }
    }
}

/// One reader-lattice tile of a prepared production scene. `behind` holds
/// dense indices into [`RunScene::glasses`], exact for this whole tile; an
/// evaluator still decides the behind relation per partition region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunTile {
    pub(crate) tile: Tile,
    pub(crate) behind: Vec<usize>,
}

/// Maximum RGBA8 storage for eagerly retaining a complete named derivative.
pub(crate) const NAMED_F_BYTE_LIMIT: u64 = 16 * 1024 * 1024;

/// Limit the combined logical RGBA8 area and tile metadata in one run.
/// This leaves room for an 8K Reader with its filter reach and tile metadata
/// even when its backing textures have to be partitioned by the backend.
const READER_BUDGET_BYTES: u64 = 512 * 1024 * 1024;

#[cfg(test)]
std::thread_local! {
    pub(crate) static TEST_READER_BUDGET: std::cell::Cell<u64> =
        const { std::cell::Cell::new(READER_BUDGET_BYTES) };
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ReaderBudget {
    bytes: u64,
}

impl ReaderBudget {
    #[cfg(feature = "wgpu")]
    pub(crate) fn snapshot_area(
        &mut self,
        region: Tile,
        identity: crate::TextureCacheId,
    ) -> Result<(), ResolveError> {
        // Each RGBA8 result has a same-size RGBA32Float AREA-class texture.
        self.charge(
            region.rgba8_bytes().and_then(|bytes| bytes.checked_mul(5)),
            identity,
        )
    }

    fn charge(
        &mut self,
        bytes: Option<u64>,
        identity: crate::TextureCacheId,
    ) -> Result<(), ResolveError> {
        #[cfg(test)]
        let limit = TEST_READER_BUDGET.get();
        #[cfg(not(test))]
        let limit = READER_BUDGET_BYTES;
        self.bytes = bytes
            .and_then(|bytes| self.bytes.checked_add(bytes))
            .filter(|&total| total <= limit)
            .ok_or(ResolveError::ReaderBudget { identity })?;
        Ok(())
    }

    fn tiles(
        &mut self,
        regions: &[Tile],
        identity: crate::TextureCacheId,
    ) -> Result<Vec<RunTile>, ResolveError> {
        let count = regions
            .iter()
            .try_fold(0_u64, |n, r| n.checked_add(r.grid_count()))
            .ok_or(ResolveError::ReaderBudget { identity })?;
        if count == 0 {
            return Err(ResolveError::EmptyReaderRegion { identity });
        }
        let tile_metadata = (size_of::<RunTile>() + size_of::<(Tile, Vec<usize>)>()) as u64;
        let cost = regions
            .iter()
            .try_fold(0_u64, |n, r| n.checked_add(r.rgba8_bytes()?))
            .zip(count.checked_mul(tile_metadata))
            .and_then(|(image, tiles)| image.checked_add(tiles));
        self.charge(cost, identity)?;
        let count = usize::try_from(count).map_err(|_| ResolveError::ReaderBudget { identity })?;
        let mut tiles = Vec::new();
        tiles
            .try_reserve_exact(count)
            .map_err(|_| ResolveError::ReaderBudget { identity })?;
        Ok(tiles)
    }
}

/// One stable glass plane in a prepared production run. Every split piece,
/// surface tile, level, and filter chunk of the plane is listed in `pieces`
/// under this one identity (D109).
#[derive(Debug, Clone)]
pub(crate) struct RunGlass {
    pub(crate) identity: crate::TextureCacheId,
    /// Painting-order indices in `Run::elements` belonging to this plane.
    pub(crate) pieces: Vec<usize>,
    /// Its clipped filter input region,
    /// partitioned on the reader lattice's 16-texel grid.
    pub(crate) tiles: Vec<RunTile>,
    /// Additional RGBA8 storage when F is larger than its clipped B input.
    output_extra_bytes: u64,
    /// Disjoint B input windows on the common reader lattice.
    pub(crate) inputs: Vec<Tile>,
    /// Plane geometry/place, named source/root content and filter inputs
    /// condensed by the backend preparer. The graph hashes the effective
    /// exclusion members' versions separately for each plan node.
    pub(crate) version: u64,
    /// The same semantic inputs in an exact structural form. Persistent
    /// cache hits compare this value; `version` is only its compact digest.
    exact_version: ExactVersion,
}

/// Exact spatial dependency data prepared from one run by a backend/context
/// implementation. Identities are dense only inside this value; public cache
/// identity remains `TextureCacheId` and is never inferred from an index.
#[derive(Debug, Clone, Default)]
pub(crate) struct RunScene {
    pub(crate) glasses: Vec<RunGlass>,
    /// Incidental pane ownership, indexed like glasses. Not a semantic
    /// version/key: dropping a pane releases its cached F while immutable
    /// published/captured copies keep their own resource ownership.
    publications: Vec<Option<crate::runs::WeakGlassPublication>>,
}

impl RunScene {
    /// Validates backend-prepared data against `run`. Dependencies are sorted
    /// and deduplicated here so graph construction is traversal-order neutral.
    #[allow(
        clippy::too_many_lines,
        reason = "validate the complete graph input before planning"
    )]
    pub(crate) fn new(run: &Run, mut glasses: Vec<RunGlass>) -> Result<Self, ResolveError> {
        let count = glasses.len();
        let mut identities = std::collections::HashSet::new();
        let mut claimed = vec![false; run.elements.len()];
        for (glass, prepared) in glasses.iter_mut().enumerate() {
            if !identities.insert(prepared.identity) {
                return Err(ResolveError::DuplicateIdentity {
                    identity: prepared.identity,
                });
            }
            prepared.pieces.sort_unstable();
            prepared.pieces.dedup();
            if prepared.pieces.is_empty() {
                return Err(ResolveError::EmptyPlane {
                    identity: prepared.identity,
                });
            }
            for &element in &prepared.pieces {
                let Some(piece) = run.elements.get(element) else {
                    return Err(ResolveError::MissingPiece {
                        identity: prepared.identity,
                        element,
                    });
                };
                let Some(payload) = piece.plane.glass.as_ref() else {
                    return Err(ResolveError::MissingPiece {
                        identity: prepared.identity,
                        element,
                    });
                };
                if payload.identity != prepared.identity {
                    return Err(ResolveError::MissingPiece {
                        identity: prepared.identity,
                        element,
                    });
                }
                if payload.root != run.root.id() {
                    return Err(ResolveError::WrongRoot {
                        identity: prepared.identity,
                        named: payload.root,
                        run: run.root.id(),
                    });
                }
                claimed[element] = true;
            }
            prepared
                .tiles
                .sort_unstable_by_key(|prepared| prepared.tile);
            if prepared.tiles.is_empty() {
                return Err(ResolveError::EmptyReaderRegion {
                    identity: prepared.identity,
                });
            }
            for tile_index in 0..prepared.tiles.len() {
                let (before, after) = prepared.tiles.split_at_mut(tile_index);
                let tile = &mut after[0];
                if tile.tile.x0 >= tile.tile.x1
                    || tile.tile.y0 >= tile.tile.y1
                    || tile.tile.x0.div_euclid(TILE) != (tile.tile.x1 - 1).div_euclid(TILE)
                    || tile.tile.y0.div_euclid(TILE) != (tile.tile.y1 - 1).div_euclid(TILE)
                {
                    return Err(ResolveError::InvalidTile {
                        glass,
                        tile: tile.tile,
                    });
                }
                if before
                    .last()
                    .is_some_and(|previous| previous.tile == tile.tile)
                {
                    return Err(ResolveError::DuplicateTile {
                        glass,
                        tile: tile.tile,
                    });
                }
                tile.behind.sort_unstable();
                tile.behind.dedup();
                if let Some(&behind) = tile
                    .behind
                    .iter()
                    .find(|&&behind| behind >= count || behind == glass)
                {
                    return Err(ResolveError::InvalidDependency { glass, behind });
                }
            }
            let bounds = prepared.tiles.iter().fold(
                Tile::new(i32::MAX, i32::MAX, i32::MIN, i32::MIN),
                |bounds, tile| {
                    Tile::new(
                        bounds.x0.min(tile.tile.x0),
                        bounds.y0.min(tile.tile.y0),
                        bounds.x1.max(tile.tile.x1),
                        bounds.y1.max(tile.tile.y1),
                    )
                },
            );
            let inputs = if prepared.inputs.is_empty() {
                std::slice::from_ref(&bounds)
            } else {
                &prepared.inputs
            };
            let expected = inputs.iter().map(|input| input.grid_count()).sum();
            let actual = prepared.tiles.len();
            // Duplicates were rejected above. Each input is a disjoint rectangle.
            if actual as u64 != expected
                || prepared.tiles.iter().any(|prepared| {
                    let tile = prepared.tile;
                    !inputs.iter().any(|input| {
                        tile == input.cut_cell(Tile::cell_start(tile.x0), Tile::cell_start(tile.y0))
                    })
                })
            {
                return Err(ResolveError::NonCoherentTiles {
                    glass,
                    expected,
                    actual,
                });
            }
        }
        for (element, piece) in run.elements.iter().enumerate() {
            if let Some(glass) = &piece.plane.glass
                && !claimed[element]
            {
                return Err(ResolveError::IncompletePlane {
                    identity: glass.identity,
                    element,
                });
            }
        }
        let publications = glasses
            .iter()
            .map(|glass| {
                run.elements[glass.pieces[0]]
                    .plane
                    .glass
                    .as_ref()
                    .and_then(|payload| payload.publication.as_ref())
                    .map(crate::runs::GlassPublication::downgrade)
            })
            .collect();
        Ok(Self {
            glasses,
            publications,
        })
    }
}

/// Prepares the backend-independent D109 geometry of one production run.
///
/// `root_version` is the backend's exact version of the destination prefix
/// and initial target content at this run boundary (CPU hashes the captured
/// bytes; GPU versions its retained prefix). `source_scale` resolves each
/// named source's texels per logical pixel. Both are semantic inputs: neither
/// may be replaced by a transparent prefix, guessed scale, or device cap.
#[allow(
    clippy::too_many_lines,
    reason = "build each glass footprint, dependency set and exact version together"
)]
pub(crate) fn prepare_run_scene(
    run: &Run,
    to_device: Affine,
    prefix: Tile,
    root_version: impl Into<RootVersion>,
    source_scale: impl Fn(crate::TextureCacheId) -> Option<f32>,
) -> Result<RunScene, ResolveError> {
    use crate::coverage::run::{ElementOp, RunElement as ExactElement, behind_elements};

    // Dependency geometry uses the same synthetic Reader/Picture roles as
    // the final exact fold. Only a Reader role creates a graph edge (P-only
    // coverage is an ordinary picture contribution and needs no nested F).
    let grouped = prepare_group_planes(run)?;
    let exact = crate::context::exact_elements(&grouped.planes, to_device);
    // The root input includes both the captured destination and run planes
    // that can draw beyond that destination's storage window.
    let root_sources: Vec<_> = std::iter::once(prefix)
        .chain(exact.iter().map(|element| {
            let [x0, y0, x1, y1] = element.footprint.bbox;
            Tile::new(x0, y0, x1, y1)
        }))
        .collect();
    // Reader roles can be appended after every Picture, but equal-depth
    // dependencies follow the group's original painting position.
    let mut painting_order: Vec<_> = (0..exact.len()).collect();
    painting_order
        .sort_unstable_by_key(|&index| (grouped.roles[exact[index].plane].painting, index));
    let mut identities = Vec::new();
    let mut all_pieces: Vec<Vec<usize>> = Vec::new();
    for (index, element) in run.elements.iter().enumerate() {
        let Some(glass) = &element.plane.glass else {
            continue;
        };
        let dense = identities
            .iter()
            .position(|identity| *identity == glass.identity)
            .unwrap_or_else(|| {
                identities.push(glass.identity);
                all_pieces.push(Vec::new());
                identities.len() - 1
            });
        all_pieces[dense].push(index);
    }
    // A group's picture can overflow its backdrop pane. B(X, S), its
    // filter reach and its partition marker are defined by X's reader, not
    // by the picture/output plane. Standalone frosted panes carry the same
    // geometry in both roles; grouped backdrops deliberately do not.
    let mut reader_planes: Vec<_> = run
        .elements
        .iter()
        .map(|element| {
            element
                .plane
                .glass
                .as_ref()
                .map_or_else(|| element.plane.clone(), |glass| (*glass.reader).clone())
        })
        .collect();
    for (plane, element) in reader_planes.iter_mut().zip(&run.elements) {
        plane.block = element.block;
        // The reader is a geometry role of the enclosing logical glass
        // group, never a recursively nested glass element of its own.
        plane.glass = None;
    }
    let reader_exact = crate::context::exact_elements(&reader_planes, to_device);
    if std::env::var_os("LUMINATE_TRACE_FEEDBACK_SOURCE").is_some() {
        let readers: Vec<_> = run
            .elements
            .iter()
            .enumerate()
            .filter_map(|(index, element)| {
                let glass = element.plane.glass.as_ref()?;
                Some((
                    index,
                    glass.identity,
                    glass.picture.is_some(),
                    glass.reader.sample_only,
                    glass.reader.bounds,
                    glass.reader.content,
                ))
            })
            .collect();
        let exact: Vec<_> = reader_exact.iter().map(|element| element.plane).collect();
        eprintln!("feedback reader scene candidates={readers:?} exact_planes={exact:?}");
    }

    let root_version = root_version.into();
    let mut root_digest = std::collections::hash_map::DefaultHasher::new();
    root_version.hash(&mut root_digest);
    let mut common = ExactHasher::default();
    root_digest.finish().hash(&mut common);
    run.root.id().hash(&mut common);
    // Logical geometry and integer tile extents do not identify a
    // device footprint after the outer map changes.
    let device_map = to_device.to_array().map(f32::to_bits);
    device_map.hash(&mut common);
    let mut sample_families = Vec::new();
    for element in &run.elements {
        hash_plane_geometry(&element.plane, &mut common);
        hash_sample_family(
            element.plane.sample_family,
            &mut sample_families,
            &mut common,
        );
        if let Some(glass) = &element.plane.glass {
            hash_plane_geometry(&glass.reader, &mut common);
            hash_sample_family(
                glass.reader.sample_family,
                &mut sample_families,
                &mut common,
            );
            glass.identity.hash(&mut common);
            crate::effect::hash_frost(&glass.frost, &mut common);
            glass.post_filter.is_some().hash(&mut common);
            if let Some(filter) = &glass.post_filter {
                crate::effect::hash_filter_list(&filter.filter, &mut common);
                hash_rectangle(filter.source_bounds, &mut common);
                hash_rectangle(filter.output_bounds, &mut common);
                hash_rectangle(filter.output_content, &mut common);
                hash_matrix(filter.local_to_run, &mut common);
                hash_plane_geometry(&filter.local_reader, &mut common);
                filter.local_pictures.len().hash(&mut common);
                for plane in &filter.local_pictures {
                    hash_plane_geometry(plane, &mut common);
                }
                filter.output_planes.len().hash(&mut common);
                for plane in &filter.output_planes {
                    hash_plane_geometry(plane, &mut common);
                }
                filter.parts.len().hash(&mut common);
                for part in &filter.parts {
                    part.job.offset().hash(&mut common);
                    part.job.anchor().hash(&mut common);
                    part.job.size().width.hash(&mut common);
                    part.job.size().height.hash(&mut common);
                    hash_f32(part.job.scale(), &mut common);
                    hash_rectangle(part.source_bounds, &mut common);
                    part.streamed.hash(&mut common);
                    hash_plane_geometry(&part.output, &mut common);
                }
            }
            glass.mirror.hash(&mut common);
            match &glass.backdrop {
                crate::runs::GlassBackdrop::Named(named) => {
                    0_u8.hash(&mut common);
                    hash_named_source(named, &mut common);
                    hash_sample_family(named.sample_family, &mut sample_families, &mut common);
                }
                crate::runs::GlassBackdrop::Prepared(published) => {
                    1_u8.hash(&mut common);
                    published.semantic_version.hash(&mut common);
                    for v in published.reader_to_device.0 {
                        v.to_bits().hash(&mut common);
                    }
                }
                crate::runs::GlassBackdrop::NamedPrepared(published) => {
                    4_u8.hash(&mut common);
                    published.semantic_version.hash(&mut common);
                    for v in published.reader_to_device.0 {
                        v.to_bits().hash(&mut common);
                    }
                }
                crate::runs::GlassBackdrop::NamedTransparent => 5_u8.hash(&mut common),
                crate::runs::GlassBackdrop::Root => 3_u8.hash(&mut common),
            }
            if let Some(picture) = &glass.picture {
                // The backend may freeze P into a fresh allocation for each
                // deferred run. Its stable semantic version, never that
                // allocation identity, is what can change root B.
                let _ = picture;
                glass.picture_version.hash(&mut common);
            }
        } else {
            element.plane.source_evidence.hash(&mut common);
        }
    }
    let common_version = common.finish();
    let common_exact: Arc<[u8]> = Arc::from(common.exact);

    let mut glasses = Vec::with_capacity(identities.len());
    let mut budget = ReaderBudget::default();
    for (dense, (&identity, pieces)) in identities.iter().zip(&all_pieces).enumerate() {
        let first = pieces[0];
        let payload = run.elements[first]
            .plane
            .glass
            .as_ref()
            .expect("a collected glass payload");
        let scale = match &payload.backdrop {
            crate::runs::GlassBackdrop::Named(named) => named.filter_scale,
            crate::runs::GlassBackdrop::Root => {
                source_scale(payload.source.id()).ok_or(ResolveError::InvalidFilter)?
            }
            // F was already filtered in the exact reader lattice captured
            // with this publication. No Frost plan is run again.
            crate::runs::GlassBackdrop::Prepared(_)
            | crate::runs::GlassBackdrop::NamedPrepared(_)
            | crate::runs::GlassBackdrop::NamedTransparent => 1.0,
        };
        let plan = if matches!(
            payload.backdrop,
            crate::runs::GlassBackdrop::Prepared(_)
                | crate::runs::GlassBackdrop::NamedPrepared(_)
                | crate::runs::GlassBackdrop::NamedTransparent
        ) {
            None
        } else {
            Some(
                crate::effect::FrostPlan::resolve(&payload.frost, scale)
                    .ok_or(ResolveError::InvalidFilter)?,
            )
        };
        let piece_elements: Vec<_> = reader_exact
            .iter()
            .filter(|element| {
                pieces.contains(&element.plane) && nonempty_reader_box(element.footprint.bbox)
            })
            .collect();
        let Some(pane) = piece_elements.first() else {
            if std::env::var_os("LUMINATE_TRACE_FEEDBACK_SOURCE").is_some() {
                eprintln!(
                    "empty reader root={:?} identity={identity:?} pieces={pieces:?} run_clip={:?} device_clip={:?} to_device={to_device:?}",
                    run.root.id(),
                    run.clip,
                    to_device.bounds_of(run.clip),
                );
                for &piece in pieces {
                    let plane = &run.elements[piece].plane;
                    let glass = plane.glass.as_ref().expect("collected glass payload");
                    let reader = &glass.reader;
                    eprintln!(
                        "empty reader piece={piece} picture={:?} post_filter={} outer_sample_only={} reader_sample_only={} bounds={:?} content={:?} shape={:?} transform={:?} support={:?} clip={:?} warp={:?}",
                        glass.picture.as_ref().map(crate::TextureCache::id),
                        glass.post_filter.is_some(),
                        plane.sample_only,
                        reader.sample_only,
                        reader.bounds,
                        reader.content,
                        reader.shape,
                        reader.transform,
                        reader.support,
                        reader.clip,
                        reader.warp,
                    );
                }
                for (index, role) in grouped.roles.iter().enumerate() {
                    if !pieces.contains(&role.original) {
                        continue;
                    }
                    let plane = &grouped.planes[index];
                    let footprints: Vec<_> = exact
                        .iter()
                        .filter(|element| element.plane == index)
                        .map(|element| &element.footprint)
                        .collect();
                    eprintln!(
                        "empty reader final role_index={index} role={role:?} sample_only={} bounds={:?} content={:?} shape={:?} transform={:?} support={:?} clip={:?} warp={:?} exact_footprints={footprints:?}",
                        plane.sample_only,
                        plane.bounds,
                        plane.content,
                        plane.shape,
                        plane.transform,
                        plane.support,
                        plane.clip,
                        plane.warp,
                    );
                }
            }
            return Err(ResolveError::EmptyReaderRegion { identity });
        };
        let [x0, y0, x1, y1] = pane.footprint.bbox;
        let mut output = Tile::new(x0, y0, x1, y1);
        let mut piece_inputs = Vec::with_capacity(piece_elements.len());
        for element in &piece_elements {
            let [x0, y0, x1, y1] = element.footprint.bbox;
            let tile = Tile::new(x0, y0, x1, y1);
            output = output.union(tile);
            let glass = run.elements[element.plane]
                .plane
                .glass
                .as_ref()
                .expect("collected reader");
            let part = match &plan {
                Some(plan) if matches!(glass.backdrop, crate::runs::GlassBackdrop::Named(_)) => {
                    named_input_region(tile, glass, plan, to_device)?
                }
                _ => tile,
            };
            piece_inputs.push(part);
        }
        let inputs = match &plan {
            Some(plan) if !payload.mirror => {
                let sources = if matches!(payload.backdrop, crate::runs::GlassBackdrop::Root) {
                    &root_sources
                } else {
                    &piece_inputs
                };
                storage_windows(output, plan, sources)
            }
            _ => vec![output],
        };
        let region = inputs
            .iter()
            .copied()
            .reduce(Tile::union)
            .expect("reader inputs");
        let bounds = [region.x0, region.y0, region.x1, region.y1];
        let retained = inputs
            .iter()
            .try_fold(0_u64, |n, r| n.checked_add(r.rgba8_bytes()?))
            .ok_or(ResolveError::ReaderBudget { identity })?;
        let output_extra_bytes = output
            .rgba8_bytes()
            .ok_or(ResolveError::ReaderBudget { identity })?
            .saturating_sub(retained);
        budget.charge(Some(output_extra_bytes), identity)?;
        let mut tiles = budget.tiles(&inputs, identity)?;

        // A named source is already one selected immutable D19/D20 picture.
        // It is sampled into X's reader lattice over transparent; unrelated
        // root/run elements can neither contribute nor form dependencies.
        if matches!(
            payload.backdrop,
            crate::runs::GlassBackdrop::Named(_)
                | crate::runs::GlassBackdrop::NamedPrepared(_)
                | crate::runs::GlassBackdrop::NamedTransparent
                | crate::runs::GlassBackdrop::Prepared(_)
        ) {
            tiles.extend(
                inputs
                    .iter()
                    .copied()
                    .flat_map(Tile::grid)
                    .map(|tile| RunTile {
                        tile,
                        behind: Vec::new(),
                    }),
            );
            // Selected-source F is independent of the target prefix and of
            // unrelated run elements. Keep only this plane's exact geometry,
            // operation, filter, selected cache/version and resolved map.
            let mut version = ExactHasher::default();
            identity.hash(&mut version);
            device_map.hash(&mut version);
            for &piece in pieces {
                let element = &run.elements[piece];
                if let Some(glass) = &element.plane.glass {
                    hash_plane_geometry(&glass.reader, &mut version);
                    crate::effect::hash_frost(&glass.frost, &mut version);
                    glass.mirror.hash(&mut version);
                    match &glass.backdrop {
                        crate::runs::GlassBackdrop::Named(named) => {
                            0_u8.hash(&mut version);
                            hash_named_source(named, &mut version);
                        }
                        crate::runs::GlassBackdrop::Prepared(published) => {
                            1_u8.hash(&mut version);
                            published.semantic_version.hash(&mut version);
                            for v in published.reader_to_device.0 {
                                v.to_bits().hash(&mut version);
                            }
                        }
                        crate::runs::GlassBackdrop::NamedPrepared(published) => {
                            4_u8.hash(&mut version);
                            published.semantic_version.hash(&mut version);
                            for v in published.reader_to_device.0 {
                                v.to_bits().hash(&mut version);
                            }
                        }
                        crate::runs::GlassBackdrop::NamedTransparent => {
                            5_u8.hash(&mut version);
                        }
                        crate::runs::GlassBackdrop::Root => 3_u8.hash(&mut version),
                    }
                }
            }
            let digest = version.finish();
            // Keep recently used standalone blur radii under the normal age
            // policy. Large or partitioned inputs use a single current slot.
            let standalone_blur_radius = (pieces.len() == 1
                && output.rgba8_bytes().is_some_and(|bytes| bytes <= NAMED_F_BYTE_LIMIT)
                && matches!(&payload.backdrop, crate::runs::GlassBackdrop::Named(named) if named.snapshot.is_some())
                && payload.picture.is_none()
                && payload.publication.is_none()
                && payload.post_filter.is_none()
                && payload.frost.filter.filters().is_empty()
                && payload.frost.radius > 0.0)
                .then_some(payload.frost.radius.to_bits());
            glasses.push(RunGlass {
                identity,
                pieces: pieces.clone(),
                tiles,
                inputs,
                output_extra_bytes,
                version: digest,
                exact_version: ExactVersion {
                    standalone_blur_radius,
                    ..ExactVersion::new(None, Arc::<[u8]>::from([]), version.exact)
                },
            });
            continue;
        }

        let marker = crate::coverage::geometry::reader_marker(bounds, &pane.footprint)
            .map_err(|_| ResolveError::InvalidPicture { region, bytes: 0 })?
            .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;

        // Replace every piece of X with one partition-only marker at X's
        // exact support, block and paint position. Other glass stays as
        // geometry candidates; Plan later applies path-local exclusion.
        let mut elements = Vec::with_capacity(exact.len() + 1);
        let mut originals = Vec::with_capacity(elements.capacity());
        let mut marker_index = None;
        for &at in &painting_order {
            let element = &exact[at];
            let role = &grouped.roles[element.plane];
            if marker_index.is_none() && role.painting >= first {
                marker_index = Some(elements.len());
                elements.push(ExactElement {
                    footprint: &marker,
                    block: run.elements[first].block,
                    op: ElementOp::Over,
                });
                originals.push(None);
            }
            if role
                .group
                .as_ref()
                .is_some_and(|group| group.identity == dense)
            {
                continue;
            }
            elements.push(ExactElement {
                footprint: &element.footprint,
                block: element.block,
                op: ElementOp::Over,
            });
            originals.push(Some(at));
        }
        let marker_index = marker_index.unwrap_or_else(|| {
            let index = elements.len();
            elements.push(ExactElement {
                footprint: &marker,
                block: run.elements[first].block,
                op: ElementOp::Over,
            });
            originals.push(None);
            index
        });

        for tile in inputs.iter().copied().flat_map(Tile::grid) {
            let candidates = behind_elements(
                &elements,
                marker_index,
                [tile.x0, tile.y0, tile.x1, tile.y1],
            )
            .map_err(ResolveError::Decision)?;
            let mut behind = Vec::new();
            for &candidate in &candidates {
                let Some(exact_index) = originals[candidate] else {
                    continue;
                };
                let role = &grouped.roles[exact[exact_index].plane];
                let Some(group) = &role.group else {
                    continue;
                };
                if group.role == crate::coverage::run::GroupRole::Reader && group.identity != dense
                {
                    behind.push(group.identity);
                }
            }
            behind.sort_unstable();
            behind.dedup();
            budget.charge(
                (behind.capacity() as u64)
                    .checked_add(behind.len() as u64)
                    .and_then(|entries| entries.checked_mul(size_of::<usize>() as u64)),
                identity,
            )?;
            tiles.push(RunTile { tile, behind });
        }
        let mut version = ExactHasher::default();
        common_version.hash(&mut version);
        identity.hash(&mut version);
        // Equal integer reach does not prove equal resolved filter sampling.
        hash_f32(scale, &mut version);
        let digest = version.finish();
        glasses.push(RunGlass {
            identity,
            pieces: pieces.clone(),
            tiles,
            inputs,
            output_extra_bytes,
            version: digest,
            exact_version: ExactVersion::new(
                Some(root_version.clone()),
                Arc::clone(&common_exact),
                version.exact,
            ),
        });
    }
    RunScene::new(run, glasses)
}

/// Resolves every glass element of `run` through D109's graph, mutating its
/// payloads to their exclusion-keyed top-level filtered pictures before the
/// ordinary run evaluator sees it. A run without glass is unchanged.
///
/// The generic planner/cache lives here; each backend evaluates its root
/// surface and exact behind-marker plan through `TextureRenderer`'s hidden
/// hook. Until that hook is connected, glass is an explicit error and the
/// run is dropped by the flush caller—never silently drawn with `over`.
#[allow(
    clippy::too_many_lines,
    reason = "resolve and publish one complete run in order"
)]
pub(crate) fn resolve_run<R: TextureRenderer>(
    renderer: &mut R,
    run: &mut Run,
    to_device: Affine,
) -> Result<Stats, ResolveError> {
    if run
        .elements
        .iter()
        .all(|element| element.plane.glass.is_none())
    {
        return Ok(Stats::default());
    }

    let scene = renderer.prepare_glass_scene(run, to_device)?;
    let reach = reach(&scene);
    let plan = Plan::build_run(&scene, &reach)?;
    #[cfg(debug_assertions)]
    let replay_publications: Vec<_> = scene
        .glasses
        .iter()
        .filter_map(|glass| {
            let payload = run.elements[glass.pieces[0]].plane.glass.as_ref()?;
            if !matches!(
                payload.backdrop,
                crate::runs::GlassBackdrop::Prepared(_)
                    | crate::runs::GlassBackdrop::NamedPrepared(_)
            ) {
                return None;
            }
            let publication = payload.publication.clone()?;
            let before = publication.snapshot();
            Some((publication, before))
        })
        .collect();
    let pictures = renderer.evaluate_glass_plan(run, &scene, &plan, to_device)?;
    if pictures.len() != scene.glasses.len() {
        return Err(ResolveError::PictureCount {
            expected: scene.glasses.len(),
            actual: pictures.len(),
        });
    }

    // Publication is a commit point: no retained/capturing reader may see a
    // new token unless every graph root was evaluated successfully and the
    // backend returned the complete picture set.
    let publications: Vec<_> = scene
        .glasses
        .iter()
        .zip(&pictures)
        .filter_map(|(prepared, picture)| {
            let payload = run.elements[prepared.pieces[0]]
                .plane
                .glass
                .as_ref()
                .expect("validated glass piece");
            // A capture replays an immutable previous-frame token into a
            // different target lattice. Its cropped/rebased output is not a
            // new live-pane publication: later capture windows must continue
            // to read the original complete token.
            if matches!(
                payload.backdrop,
                crate::runs::GlassBackdrop::Prepared(_)
                    | crate::runs::GlassBackdrop::NamedPrepared(_)
            ) {
                return None;
            }
            let publication = payload.publication.clone()?;
            let (source_epoch, placement_epoch) = match &payload.backdrop {
                crate::runs::GlassBackdrop::Named(named) => (named.epoch, named.placement_epoch),
                crate::runs::GlassBackdrop::Prepared(published)
                | crate::runs::GlassBackdrop::NamedPrepared(published) => {
                    (published.source_epoch, published.placement_epoch)
                }
                crate::runs::GlassBackdrop::NamedTransparent | crate::runs::GlassBackdrop::Root => {
                    (prepared.version, 0)
                }
            };
            Some((
                publication,
                crate::runs::PublishedGlass {
                    picture: picture.clone(),
                    reader_to_device: crate::read::Map64::from_affine(to_device)
                        .then_after(crate::read::Map64::from_plane(payload.reader.transform)),
                    source_epoch,
                    placement_epoch,
                    semantic_version: prepared.version,
                },
            ))
        })
        .collect();

    for (_, published) in &publications {
        // A node-owned publication outlives this deferred run. Its immutable
        // pixels remain held until the node replaces or drops the token.
        for part in &published.picture.parts {
            renderer.set_evictable(&part.cache, false);
        }
    }
    for (publication, published) in publications {
        publication.publish(published);
    }
    #[cfg(debug_assertions)]
    for (publication, before) in replay_publications {
        assert_eq!(
            publication.snapshot(),
            before,
            "each capture window must retain the complete original live F token and reader frame"
        );
    }

    for (prepared, picture) in scene.glasses.iter().zip(pictures) {
        for &element in &prepared.pieces {
            // `RunScene::new` proved the identity and index, so this is an
            // assignment to every split piece of precisely this plane.
            run.elements[element]
                .plane
                .glass
                .as_mut()
                .expect("validated glass piece")
                .filtered = Some(picture.clone());
        }
    }

    Ok(Stats {
        keys: plan.nodes.len(),
        ..Stats::default()
    })
}

/// Frames a cached backdrop is kept unused.
pub(crate) const KEEP: u64 = 16;

/// A set of glass identities: a bitset, kept canonical (no trailing zero
/// word) so equal sets compare and hash equal.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct GlassSet(Vec<u64>);

impl GlassSet {
    /// `{x}`.
    pub(crate) fn one(x: usize) -> Self {
        let mut set = Self::default();
        set.insert(x);
        set
    }

    pub(crate) fn contains(&self, x: usize) -> bool {
        self.0
            .get(x / 64)
            .is_some_and(|word| word >> (x % 64) & 1 == 1)
    }

    pub(crate) fn insert(&mut self, x: usize) {
        if self.0.len() <= x / 64 {
            self.0.resize(x / 64 + 1, 0);
        }
        self.0[x / 64] |= 1 << (x % 64);
    }

    /// `self ∪ {x}`.
    pub(crate) fn with(&self, x: usize) -> Self {
        let mut set = self.clone();
        set.insert(x);
        set
    }

    /// `self ∩ other`, canonical.
    pub(crate) fn intersect(&self, other: &Self) -> Self {
        let mut words: Vec<u64> = self.0.iter().zip(&other.0).map(|(a, b)| a & b).collect();
        while words.last() == Some(&0) {
            let _ = words.pop();
        }
        Self(words)
    }

    /// `self ∪ other`, canonical.
    pub(crate) fn union(&self, other: &Self) -> Self {
        let len = self.0.len().max(other.0.len());
        let word = |set: &Self, i: usize| set.0.get(i).copied().unwrap_or(0);
        Self((0..len).map(|i| word(self, i) | word(other, i)).collect())
    }

    pub(crate) fn len(&self) -> usize {
        self.0.iter().map(|word| word.count_ones() as usize).sum()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.0.len() * 64).filter(|&x| self.contains(x))
    }
}

/// A rectangle of lattice texels, half-open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Tile {
    pub(crate) x0: i32,
    pub(crate) y0: i32,
    pub(crate) x1: i32,
    pub(crate) y1: i32,
}

impl Tile {
    pub(crate) fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    pub(crate) fn texels(self) -> iced_animate::filter::chain::TexelRect {
        iced_animate::filter::chain::TexelRect::new(
            i64::from(self.x0),
            i64::from(self.y0),
            i64::from(self.x1),
            i64::from(self.y1),
        )
    }

    pub(crate) fn contains(self, x: i64, y: i64) -> bool {
        x >= i64::from(self.x0)
            && y >= i64::from(self.y0)
            && x < i64::from(self.x1)
            && y < i64::from(self.y1)
    }

    pub(crate) fn union(self, other: Self) -> Self {
        Self::new(
            self.x0.min(other.x0),
            self.y0.min(other.y0),
            self.x1.max(other.x1),
            self.y1.max(other.y1),
        )
    }

    pub(crate) fn from_grid(
        grid: [i32; 2],
        size: iced_core::Size<u32>,
    ) -> Result<Self, ResolveError> {
        let end = |axis: usize, length: u32| {
            i32::try_from(i64::from(grid[axis]) + i64::from(length)).map_err(|_| {
                ResolveError::InvalidPicture {
                    region: Self::new(grid[0], grid[1], grid[0], grid[1]),
                    bytes: 0,
                }
            })
        };
        Ok(Self::new(
            grid[0],
            grid[1],
            end(0, size.width)?,
            end(1, size.height)?,
        ))
    }

    fn rgba8_bytes(self) -> Option<u64> {
        u64::from(self.x0.abs_diff(self.x1))
            .checked_mul(u64::from(self.y0.abs_diff(self.y1)))?
            .checked_mul(4)
    }

    fn cell_start(coordinate: i32) -> i32 {
        coordinate.div_euclid(TILE) * TILE
    }

    fn cut_cell(self, x: i32, y: i32) -> Self {
        Self::new(
            x.max(self.x0),
            y.max(self.y0),
            x.saturating_add(TILE).min(self.x1),
            y.saturating_add(TILE).min(self.y1),
        )
    }

    fn grid_count(self) -> u64 {
        let span = |start: i32, end: i32| {
            if end <= start {
                return 0;
            }
            u64::from((end - 1).div_euclid(TILE).abs_diff(start.div_euclid(TILE))) + 1
        };
        span(self.x0, self.x1) * span(self.y0, self.y1)
    }

    /// `rect` cut on the lattice's `TILE` grid (anchored at texel 0).
    pub(crate) fn grid(rect: Self) -> impl Iterator<Item = Self> {
        let first_x = Self::cell_start(rect.x0);
        let first_y = Self::cell_start(rect.y0);
        let last_y = if rect.x1 > rect.x0 && rect.y1 > rect.y0 {
            rect.y1
        } else {
            first_y
        };
        (first_y..last_y).step_by(TILE as usize).flat_map(move |y| {
            (first_x..rect.x1)
                .step_by(TILE as usize)
                .map(move |x| rect.cut_cell(x, y))
        })
    }
}

/// What the engine needs to know of a scene's glass: identities `0..n`
/// (a plane's own, shared by all its pieces, tiles and chunks: D109
/// "identity"), the lattice tiles each backdrop is needed over, the exact
/// per-tile dependencies, and versions.
pub(crate) trait GlassScene {
    fn glass_count(&self) -> usize;
    /// The tiles of glass `x`'s Reader, including its filter reach, with
    /// every glass plane that contributes behind `x` on each tile.
    fn for_each_tile(&self, x: usize, visit: impl FnMut(Tile, &[usize]));
    /// The version of glass `x`: the plane, and the scene content in its
    /// backdrop-root scope.
    fn version(&self, x: usize) -> u64;
}

impl GlassScene for RunScene {
    fn glass_count(&self) -> usize {
        self.glasses.len()
    }

    fn for_each_tile(&self, x: usize, mut visit: impl FnMut(Tile, &[usize])) {
        for tile in &self.glasses[x].tiles {
            visit(tile.tile, &tile.behind);
        }
    }

    fn version(&self, x: usize) -> u64 {
        self.glasses[x].version
    }
}

/// How backdrops and filtered pictures are made: the run operator and the
/// filter executor of a backend.
pub(crate) trait GlassEvaluator {
    /// One coherent picture over a lattice region.
    type Picture;
    /// `B(x, excluded)` over `tiles`, each with the glass planes behind
    /// `x` in it; `nested(y)` is `F(y, excluded ∪ {y})` (reduced), the
    /// picture its replacement composites. Returns the picture and the
    /// texels evaluated.
    fn backdrop<'n>(
        &mut self,
        x: usize,
        excluded: &GlassSet,
        tiles: &[(Tile, Vec<usize>)],
        nested: &'n dyn Fn(usize) -> Option<&'n Self::Picture>,
    ) -> (Self::Picture, u64);
    /// `F = filter(B)`: one run over the coherent picture.
    fn filter(&mut self, x: usize, backdrop: &Self::Picture) -> Self::Picture;
}

/// `Reach(x)` for every glass plane: the glass planes reachable from `x`
/// along "behind `x` within its needed region" edges, one step or more
/// (`x` itself only through a cycle).
pub(crate) fn reach(scene: &impl GlassScene) -> Vec<GlassSet> {
    let n = scene.glass_count();
    let edges: Vec<GlassSet> = (0..n)
        .map(|x| {
            let mut set = GlassSet::default();
            scene.for_each_tile(x, |_, behind| {
                for &y in behind {
                    set.insert(y);
                }
            });
            set
        })
        .collect();
    (0..n)
        .map(|x| {
            let mut seen = edges[x].clone();
            let mut stack: Vec<usize> = edges[x].iter().collect();
            while let Some(y) = stack.pop() {
                for next in edges[y].iter() {
                    if !seen.contains(next) {
                        seen.insert(next);
                        stack.push(next);
                    }
                }
            }
            seen
        })
        .collect()
}

/// A node of the plan: `B(glass, excluded)` (the set already reduced to
/// `Reach(glass)`), its tiles with the glass behind it in each, and its
/// nested backdrops by glass.
#[derive(Debug, Clone)]
pub(crate) struct PlanNode {
    pub(crate) glass: usize,
    pub(crate) excluded: GlassSet,
    pub(crate) tiles: Vec<(Tile, Vec<usize>)>,
    pub(crate) children: Vec<(usize, usize)>,
}

/// Every `(X, S_eff)` the scene needs, in dependency order.
#[derive(Debug, Clone, Default)]
pub(crate) struct Plan {
    pub(crate) nodes: Vec<PlanNode>,
    /// Node indices, every node after the nodes it reads.
    pub(crate) order: Vec<usize>,
    /// Per glass plane, its top-level node `(X, {X} ∩ Reach(X))`.
    pub(crate) roots: Vec<usize>,
}

struct PendingPlanNode {
    index: usize,
    path: GlassSet,
    remaining: std::vec::IntoIter<usize>,
}

#[derive(Debug, Clone)]
struct ExactMembers(Vec<(crate::TextureCacheId, ExactVersion)>);

impl PartialEq for ExactMembers {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.iter().all(|member| other.0.contains(member))
    }
}

impl Eq for ExactMembers {}

#[derive(Debug, Clone)]
struct ExactChildren(Vec<(crate::TextureCacheId, Arc<ExactNodeVersion>)>);

impl PartialEq for ExactChildren {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self.0.iter().all(|(identity, version)| {
                other
                    .0
                    .iter()
                    .any(|(candidate, other)| candidate == identity && other == version)
            })
    }
}

impl Eq for ExactChildren {}

/// Exact persistent-cache validity for one exclusion-keyed graph node.
/// Vectors are mathematical sets keyed by retained identities; equality is
/// independent of a prepared scene's dense enumeration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExactNodeVersion {
    own: (crate::TextureCacheId, ExactVersion),
    excluded: ExactMembers,
    children: ExactChildren,
}

impl Plan {
    /// The plan for every glass plane of `scene`, with `reach` from
    /// [`reach`]. `visit` orders the glass planes and tiles are visited in
    /// (a permutation, for the traversal-order tests; `None`: as given).
    pub(crate) fn build(
        scene: &impl GlassScene,
        reach: &[GlassSet],
        visit: Option<&[usize]>,
    ) -> Self {
        Self::build_checked(scene, reach, visit, |_, _| Ok(()))
            .expect("the reference planner has no admission budget")
    }

    pub(crate) fn build_run(scene: &RunScene, reach: &[GlassSet]) -> Result<Self, ResolveError> {
        // Exclusion paths may evaluate the same logical Reader more than
        // once. Account for every newly admitted node, including its copy
        // of the tile plan and its possible RGBA8 result.
        let costs: Vec<_> = scene
            .glasses
            .iter()
            .map(|glass| {
                glass.tiles.iter().try_fold(
                    glass
                        .output_extra_bytes
                        .checked_add(size_of::<PlanNode>() as u64)?,
                    |bytes, item| {
                        let dependencies =
                            (item.behind.len() as u64).checked_mul(size_of::<usize>() as u64)?;
                        bytes
                            .checked_add(item.tile.rgba8_bytes()?)?
                            .checked_add(size_of::<(Tile, Vec<usize>)>() as u64)?
                            .checked_add(dependencies)
                    },
                )
            })
            .collect();
        let mut budget = ReaderBudget::default();
        Self::build_checked(scene, reach, None, |glass, excluded| {
            let bytes = costs[glass].and_then(|cost| {
                let words = (excluded.0.len() as u64).checked_mul(2 * size_of::<u64>() as u64)?;
                cost.checked_add(words)
            });
            budget.charge(bytes, scene.glasses[glass].identity)
        })
    }

    fn build_checked(
        scene: &impl GlassScene,
        reach: &[GlassSet],
        visit: Option<&[usize]>,
        mut admit: impl FnMut(usize, &GlassSet) -> Result<(), ResolveError>,
    ) -> Result<Self, ResolveError> {
        let n = scene.glass_count();
        let mut plan = Self::default();
        let mut memo: HashMap<(usize, GlassSet), usize> = HashMap::new();
        let identity: Vec<usize> = (0..n).collect();
        let visit = visit.unwrap_or(&identity);
        let mut roots = vec![usize::MAX; n];
        let mut pending = Vec::new();
        for &x in visit {
            let key = GlassSet::one(x).intersect(&reach[x]);
            let (root, first) = plan.enter(scene, &mut memo, x, key, visit, &mut admit)?;
            roots[x] = root;
            pending.extend(first);
            while let Some(node) = pending.last_mut() {
                if let Some(y) = node.remaining.next() {
                    // Reach(Y) ⊆ Reach(X) for a dependency on Y. Reducing
                    // the path exclusion therefore retains every relevant member.
                    let key = node.path.with(y).intersect(&reach[y]);
                    let (child, next) = plan.enter(scene, &mut memo, y, key, visit, &mut admit)?;
                    debug_assert!(child != node.index, "the plan is acyclic by construction");
                    plan.nodes[node.index].children.push((y, child));
                    pending.extend(next);
                } else {
                    plan.nodes[node.index].children.sort_unstable();
                    plan.order.push(node.index);
                    let _ = pending.pop();
                }
            }
        }
        plan.roots = roots;
        Ok(plan)
    }

    fn enter(
        &mut self,
        scene: &impl GlassScene,
        memo: &mut HashMap<(usize, GlassSet), usize>,
        x: usize,
        excluded: GlassSet,
        visit: &[usize],
        admit: &mut impl FnMut(usize, &GlassSet) -> Result<(), ResolveError>,
    ) -> Result<(usize, Option<PendingPlanNode>), ResolveError> {
        let entry = match memo.entry((x, excluded)) {
            std::collections::hash_map::Entry::Occupied(entry) => return Ok((*entry.get(), None)),
            std::collections::hash_map::Entry::Vacant(entry) => entry,
        };
        let excluded = &entry.key().1;
        admit(x, excluded)?;
        let index = self.nodes.len();
        // The path-local exclusion before the reduction: X itself is
        // excluded on its own branch whether or not it can reach itself.
        let path = excluded.with(x);
        let mut tiles = Vec::new();
        let mut behind = GlassSet::default();
        scene.for_each_tile(x, |tile, candidates| {
            let mut ys: Vec<usize> = candidates
                .iter()
                .copied()
                .filter(|&y| !path.contains(y))
                .collect();
            ys.sort_unstable();
            ys.dedup();
            for &y in &ys {
                behind.insert(y);
            }
            tiles.push((tile, ys));
        });
        let order: Vec<usize> = visit
            .iter()
            .copied()
            .filter(|&y| behind.contains(y))
            .collect();
        self.nodes.push(PlanNode {
            glass: x,
            excluded: excluded.clone(),
            tiles,
            children: Vec::with_capacity(order.len()),
        });
        let _ = entry.insert(index);
        Ok((
            index,
            Some(PendingPlanNode {
                index,
                path,
                remaining: order.into_iter(),
            }),
        ))
    }

    /// The exact content version of every node, in this plan's dependency
    /// order. `RunScene::version` includes the real destination prefix;
    /// effective exclusion members and nested outputs are added here.
    pub(crate) fn versions(&self, scene: &impl GlassScene) -> Vec<u64> {
        let mut versions = vec![0_u64; self.nodes.len()];
        for &index in &self.order {
            let node = &self.nodes[index];
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            scene.version(node.glass).hash(&mut hasher);
            for member in node.excluded.iter() {
                scene.version(member).hash(&mut hasher);
            }
            for &(y, child) in &node.children {
                (y, versions[child]).hash(&mut hasher);
            }
            versions[index] = hasher.finish();
        }
        versions
    }

    /// [`Self::versions`] for a production scene, invariant under another
    /// dense enumeration of the same retained planes. Identity/version pairs
    /// are hashed individually then ordered, as sets; child dependencies do
    /// the same. Production [`RunCache`] callers must use these versions.
    pub(crate) fn run_versions(&self, scene: &RunScene) -> Vec<u64> {
        fn member(identity: crate::TextureCacheId, version: u64) -> u64 {
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            (identity, version).hash(&mut hash);
            hash.finish()
        }
        fn set(mut members: Vec<u64>, hasher: &mut impl Hasher) {
            members.sort_unstable();
            members.hash(hasher);
        }

        let mut versions = vec![0_u64; self.nodes.len()];
        for &index in &self.order {
            let node = &self.nodes[index];
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            member(
                scene.glasses[node.glass].identity,
                scene.version(node.glass),
            )
            .hash(&mut hasher);
            set(
                node.excluded
                    .iter()
                    .map(|dense| member(scene.glasses[dense].identity, scene.version(dense)))
                    .collect(),
                &mut hasher,
            );
            set(
                node.children
                    .iter()
                    .map(|&(dense, child)| member(scene.glasses[dense].identity, versions[child]))
                    .collect(),
                &mut hasher,
            );
            versions[index] = hasher.finish();
        }
        versions
    }

    /// Collision-free counterparts of [`Self::run_versions`] for persistent
    /// production cache validation. Hash digests remain useful diagnostics,
    /// but cannot establish semantic equality (D12).
    pub(crate) fn exact_run_versions(&self, scene: &RunScene) -> Vec<Arc<ExactNodeVersion>> {
        let mut versions: Vec<Option<Arc<ExactNodeVersion>>> = vec![None; self.nodes.len()];
        for &index in &self.order {
            let node = &self.nodes[index];
            let own = (
                scene.glasses[node.glass].identity,
                scene.glasses[node.glass].exact_version.clone(),
            );
            let excluded = ExactMembers(
                node.excluded
                    .iter()
                    .map(|dense| {
                        (
                            scene.glasses[dense].identity,
                            scene.glasses[dense].exact_version.clone(),
                        )
                    })
                    .collect(),
            );
            let children = ExactChildren(
                node.children
                    .iter()
                    .map(|&(dense, child)| {
                        (
                            scene.glasses[dense].identity,
                            Arc::clone(versions[child].as_ref().expect("child visited first")),
                        )
                    })
                    .collect(),
            );
            versions[index] = Some(Arc::new(ExactNodeVersion {
                own,
                excluded,
                children,
            }));
        }
        versions
            .into_iter()
            .map(|version| version.expect("every plan node visited"))
            .collect()
    }
}

/// The D109 measurements (design §7.5), per evaluation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    /// Backdrops evaluated (made, not taken from the cache).
    pub(crate) backdrops: u64,
    /// Backdrop texels evaluated.
    pub(crate) texels: u64,
    /// Filter runs.
    pub(crate) filter_runs: u64,
    /// Distinct `(X, S_eff)` the plan holds.
    pub(crate) keys: usize,
    /// Cache entries held after the evaluation.
    pub(crate) entries: usize,
    /// Most cache entries held at once so far.
    pub(crate) peak_entries: usize,
    /// Stores made (each backdrop and each filtered picture is one).
    pub(crate) stores: u64,
}

struct RunCached<P> {
    version: Arc<ExactNodeVersion>,
    filtered: P,
    used: u64,
    publication: Option<crate::runs::WeakGlassPublication>,
}

struct Cached<P> {
    version: u64,
    filtered: P,
    used: u64,
}

/// An order-independent set of stable plane identities. `TextureCacheId`
/// deliberately exposes no ordering; equality is set equality, and hashing
/// sorts each member's hash. Hash collisions only share a bucket—the exact
/// equality check still distinguishes the sets.
#[derive(Debug, Clone)]
struct IdentitySet(Vec<crate::TextureCacheId>);

impl IdentitySet {
    fn of(scene: &RunScene, dense: &GlassSet) -> Self {
        Self(
            dense
                .iter()
                .map(|member| scene.glasses[member].identity)
                .collect(),
        )
    }
}

impl PartialEq for IdentitySet {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.iter().all(|member| other.0.contains(member))
    }
}

impl Eq for IdentitySet {}

impl Hash for IdentitySet {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let mut members: Vec<u64> = self
            .0
            .iter()
            .map(|member| {
                let mut hash = std::collections::hash_map::DefaultHasher::new();
                member.hash(&mut hash);
                hash.finish()
            })
            .collect();
        members.sort_unstable();
        members.hash(state);
    }
}

/// A production cache key. Dense indices are intentionally absent: backend
/// preparation may enumerate the same retained planes in another order on a
/// later segment.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RunKey {
    root: crate::TextureCacheId,
    glass: crate::TextureCacheId,
    excluded: IdentitySet,
    standalone_blur_radius: Option<u32>,
}

impl RunKey {
    fn of(root: crate::TextureCacheId, scene: &RunScene, node: &PlanNode) -> Self {
        Self {
            root,
            glass: scene.glasses[node.glass].identity,
            excluded: IdentitySet::of(scene, &node.excluded),
            standalone_blur_radius: scene.glasses[node.glass]
                .exact_version
                .standalone_blur_radius,
        }
    }
}

/// Persistent production pictures, keyed by retained root and plane
/// identities rather than a prepared scene's transient dense indices. The
/// backend owns one of these across deferred segments and uses [`Plan::order`]
/// to evaluate misses. A cache hit is valid only for the caller-supplied exact
/// node version from [`Plan::versions`].
pub(crate) struct RunCache<P> {
    entries: HashMap<RunKey, RunCached<P>>,
    peak: usize,
}

impl<P> Default for RunCache<P> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            peak: 0,
        }
    }
}

impl<P> RunCache<P> {
    /// Returns a current filtered picture and marks it used this frame.
    pub(crate) fn get(
        &mut self,
        root: crate::TextureCacheId,
        scene: &RunScene,
        node: &PlanNode,
        version: &Arc<ExactNodeVersion>,
        frame: u64,
    ) -> Option<&P> {
        let cached = self.entries.get_mut(&RunKey::of(root, scene, node))?;
        if &cached.version != version {
            return None;
        }
        cached.used = frame;
        cached.publication = scene.publications.get(node.glass).cloned().flatten();
        Some(&cached.filtered)
    }

    /// A dependency already visited in this plan. Its use was stamped when
    /// that node was checked or inserted.
    pub(crate) fn picture(
        &self,
        root: crate::TextureCacheId,
        scene: &RunScene,
        node: &PlanNode,
    ) -> Option<&P> {
        self.entries
            .get(&RunKey::of(root, scene, node))
            .map(|cached| &cached.filtered)
    }

    /// Mutable form used only after a node's exact semantic version has
    /// been evaluated, to attach backend resources derived from the same
    /// immutable picture without changing its cache identity or use stamp.
    #[cfg(feature = "tiny-skia")]
    pub(crate) fn picture_mut(
        &mut self,
        root: crate::TextureCacheId,
        scene: &RunScene,
        node: &PlanNode,
    ) -> Option<&mut P> {
        self.entries
            .get_mut(&RunKey::of(root, scene, node))
            .map(|cached| &mut cached.filtered)
    }

    /// Stores one evaluated `F(X,S)`.
    pub(crate) fn insert(
        &mut self,
        root: crate::TextureCacheId,
        scene: &RunScene,
        node: &PlanNode,
        version: Arc<ExactNodeVersion>,
        filtered: P,
        frame: u64,
    ) {
        let _ = self.entries.insert(
            RunKey::of(root, scene, node),
            RunCached {
                version,
                filtered,
                used: frame,
                publication: scene.publications.get(node.glass).cloned().flatten(),
            },
        );
        self.peak = self.peak.max(self.entries.len());
    }

    /// Releases pictures whose pane died or which went unused for [`KEEP`]
    /// frames. A live offscreen pane and an ownerless standalone read retain
    /// the existing age policy; published/captured copies own their bytes.
    pub(crate) fn finish(&mut self, frame: u64) -> (usize, usize) {
        self.entries.retain(|_, cached| {
            cached.used.wrapping_add(KEEP) > frame
                && cached
                    .publication
                    .as_ref()
                    .is_none_or(crate::runs::WeakGlassPublication::is_alive)
        });
        (self.entries.len(), self.peak)
    }
}

/// The filtered backdrops by `(X, S_eff)`, kept across frames while their
/// versions hold.
pub(crate) struct GlassCache<P> {
    entries: HashMap<(usize, GlassSet), Cached<P>>,
    peak: usize,
    /// The last plan evaluated.
    pub(crate) plan: Plan,
}

impl<P> Default for GlassCache<P> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            peak: 0,
            plan: Plan::default(),
        }
    }
}

impl<P> GlassCache<P> {
    /// Evaluates every glass plane's top-level `F(X, {X}_eff)` for `frame`,
    /// re-making only what changed. `visit`: see [`Plan::build`].
    pub(crate) fn evaluate<E: GlassEvaluator<Picture = P>>(
        &mut self,
        scene: &impl GlassScene,
        evaluator: &mut E,
        frame: u64,
        visit: Option<&[usize]>,
    ) -> Stats {
        let reach = reach(scene);
        let plan = Plan::build(scene, &reach, visit);
        let mut stats = Stats {
            keys: plan.nodes.len(),
            ..Stats::default()
        };
        let versions = plan.versions(scene);
        for &index in &plan.order {
            let node = &plan.nodes[index];
            let version = versions[index];
            let key = (node.glass, node.excluded.clone());
            if let Some(cached) = self.entries.get_mut(&key)
                && cached.version == version
            {
                cached.used = frame;
                continue;
            }
            let children: HashMap<usize, (usize, GlassSet)> = node
                .children
                .iter()
                .map(|&(y, child)| (y, (y, plan.nodes[child].excluded.clone())))
                .collect();
            let entries = &self.entries;
            let nested = |y: usize| {
                children
                    .get(&y)
                    .and_then(|key| entries.get(key))
                    .map(|cached| &cached.filtered)
            };
            let (backdrop, texels) =
                evaluator.backdrop(node.glass, &node.excluded, &node.tiles, &nested);
            let filtered = evaluator.filter(node.glass, &backdrop);
            stats.backdrops += 1;
            stats.texels += texels;
            stats.filter_runs += 1;
            stats.stores += 2;
            let _ = self.entries.insert(
                key,
                Cached {
                    version,
                    filtered,
                    used: frame,
                },
            );
        }
        self.entries
            .retain(|_, cached| cached.used.wrapping_add(KEEP) > frame);
        self.peak = self.peak.max(self.entries.len());
        stats.entries = self.entries.len();
        stats.peak_entries = self.peak;
        self.plan = plan;
        stats
    }

    /// The top-level filtered picture of glass `x` from the last evaluation.
    pub(crate) fn top(&self, x: usize) -> Option<&P> {
        let node = &self.plan.nodes[*self.plan.roots.get(x)?];
        self.entries
            .get(&(node.glass, node.excluded.clone()))
            .map(|cached| &cached.filtered)
    }
}
