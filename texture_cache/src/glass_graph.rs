//! Glass (backdrop-filter) runs: one filtered backdrop per glass plane.
//!
//! - **The backdrop.** `B(X)` is what lies behind glass plane `X` at each
//!   point, over the window prefix: painting order between 3D blocks, depth
//!   inside one (ties by painting order), never `X`'s own pieces. A glass
//!   plane `Y` met behind `X` composites source-over from its own filtered
//!   backdrop `F(Y)`. `F(X)` is one filter run over the one coherent `B(X)`,
//!   so the filter's reach crosses split pieces.
//! - **Compositing (W3C Filter Effects Level 2 §2.1 Step 7).** Every glass
//!   pane and ordinary plane composites source-over (or with its authored
//!   `mix-blend-mode`): `S ← χ·o·C + (1 − χ·o·C_a)·S` where `C = over(p, f)`
//!   (or post-filter `G`). Transparent filtered backdrops leave `S` untouched.
//! - **Order.** Glass planes are evaluated after every glass plane behind
//!   them. Glass in one 3D rendering context can be behind each other
//!   (a cycle); CSS does not define that case. The cycle is broken once by
//!   painting order: the earlier-painted plane is evaluated first and the
//!   later members of the cycle are left out of its backdrop, as if not yet
//!   painted. Every plane therefore has exactly one backdrop per frame.
//! - **Caching.** A backdrop that reads the window prefix (`Root`) is
//!   evaluated on every drawn frame, as in a browser. Named and prepared
//!   backdrops do not read the prefix; their filtered pictures are kept in
//!   [`RunCache`] by plane identity and an exact 128-bit version.
//!
//! The unified paint-order evaluator ([`eval`]) and [`RunCache`] drive both
//! the WGPU and software backends.

pub(crate) mod eval;
#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
#[cfg(feature = "tiny-skia")]
pub(crate) mod soft;
pub(crate) mod types;
pub(crate) use types::*;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use iced_animate::transform::Affine;

/// Hashes the length-delimited byte stream handed to `Hash` with two
/// independently seeded `SipHash` states: a 128-bit structural digest.
pub(crate) struct ExactHasher {
    low: std::collections::hash_map::DefaultHasher,
    high: std::collections::hash_map::DefaultHasher,
}

impl Default for ExactHasher {
    fn default() -> Self {
        let low = std::collections::hash_map::DefaultHasher::new();
        let mut high = std::collections::hash_map::DefaultHasher::new();
        high.write_u64(0x9e37_79b9_7f4a_7c15);
        Self { low, high }
    }
}

impl Hasher for ExactHasher {
    fn finish(&self) -> u64 {
        self.low.finish()
    }

    fn write(&mut self, bytes: &[u8]) {
        let length = (bytes.len() as u64).to_le_bytes();
        self.low.write(&length);
        self.low.write(bytes);
        self.high.write(&length);
        self.high.write(bytes);
    }
}

impl ExactHasher {
    pub(crate) fn version(&self) -> ExactVersion {
        ExactVersion([self.low.finish(), self.high.finish()])
    }
}

/// The exact semantic inputs of a cached (non-root) backdrop, as a 128-bit
/// structural digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ExactVersion([u64; 2]);

impl ExactVersion {
    #[cfg(test)]
    fn fixture(version: u64) -> Self {
        Self([version, !version])
    }
}

/// A fresh version for a backdrop that reads the window prefix: such a
/// backdrop is never reused, so each evaluation is a new publication.
pub(super) fn fresh_root_version() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn hash_f32(value: f32, state: &mut impl Hasher) {
    value.to_bits().hash(state);
}

fn hash_f32s(values: &[f32], state: &mut impl Hasher) {
    for &value in values {
        hash_f32(value, state);
    }
}

fn hash_opt<T, H: Hasher>(value: Option<T>, state: &mut H, f: impl FnOnce(T, &mut H)) {
    value.is_some().hash(state);
    if let Some(value) = value {
        f(value, state);
    }
}

fn hash_rectangle(rect: iced_core::Rectangle, state: &mut impl Hasher) {
    hash_f32s(&[rect.x, rect.y, rect.width, rect.height], state);
}

fn hash_matrix(matrix: iced_animate::transform::Matrix3d, state: &mut impl Hasher) {
    hash_f32s(&matrix.to_array(), state);
}

fn hash_clip(clip: Option<&crate::clip::ClipPolygon>, state: &mut impl Hasher) {
    hash_opt(clip, state, |clip, state| {
        clip.points().len().hash(state);
        for point in clip.points() {
            hash_f32s(&[point.x, point.y], state);
        }
    });
}

fn hash_quality(quality: crate::FilterQuality, state: &mut impl Hasher) {
    let value: u8 = match quality {
        crate::FilterQuality::CatmullRom => 0,
        crate::FilterQuality::Bilinear => 1,
        crate::FilterQuality::Snap => 2,
    };
    value.hash(state);
}

fn hash_owned(owned: Option<[f32; 4]>, state: &mut impl Hasher) {
    hash_opt(owned, state, |owned, state| hash_f32s(&owned, state));
}

fn hash_sample_warp(warp: Option<crate::warp::SampleWarp>, state: &mut impl Hasher) {
    hash_opt(warp, state, |warp, state| {
        match warp.warp {
            crate::warp::Warp::None => 0_u8.hash(state),
            crate::warp::Warp::Genie(genie) => {
                1_u8.hash(state);
                hash_f32(genie.progress(), state);
                let shape = genie.shape();
                let anchor: u8 = match shape.anchor {
                    crate::warp::Corner::TopLeft => 0,
                    crate::warp::Corner::TopRight => 1,
                    crate::warp::Corner::BottomLeft => 2,
                    crate::warp::Corner::BottomRight => 3,
                };
                anchor.hash(state);
                hash_f32s(
                    &[
                        shape.target_width,
                        shape.stretch_power,
                        shape.curve_in,
                        shape.curve_out,
                    ],
                    state,
                );
            }
        }
        hash_rectangle(warp.content, state);
        hash_f32s(warp.corners.radii().as_flattened(), state);
        hash_opt(warp.reader, state, |reader, state| {
            hash_rectangle(reader.bounds, state);
            hash_f32s(reader.corners.radii().as_flattened(), state);
        });
    });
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
    hash_f32s(plane.corners.radii().as_flattened(), state);
    hash_quality(plane.filter, state);
    hash_clip(plane.clip.as_ref(), state);
    hash_opt(plane.shape, state, hash_rectangle);
    hash_opt(plane.window, state, |(window, scale), state| {
        hash_rectangle(window, state);
        hash_f32(scale, state);
    });
    hash_opt(plane.sample_grid, state, |grid, state| {
        hash_f32s(&[grid.origin.x, grid.origin.y, grid.scale], state);
        grid.offset.hash(state);
        hash_opt(grid.frame, state, |frame, state| {
            hash_f32s(&[frame.origin.x, frame.origin.y], state);
            hash_matrix(frame.transform, state);
        });
    });
    (plane.sample_family != 0).hash(state);
    hash_owned(plane.sample_owned, state);
    plane.sample_only.hash(state);
    hash_sample_warp(plane.warp, state);
    hash_opt(plane.piece.as_deref(), state, |points, state| {
        points.len().hash(state);
        for point in points {
            hash_f32s(&[point.x, point.y], state);
        }
    });
    hash_opt(plane.hit, state, hash_rectangle);
    hash_opt(plane.support, state, hash_matrix);
    plane.nested_order.len().hash(state);
    for (scope, map) in &plane.nested_order {
        scope.hash(state);
        hash_matrix(*map, state);
    }
    plane.block.hash(state);
    plane.split_edges.hash(state);
    plane.isolation.hash(state);
    match plane.op {
        crate::glass_graph::RunOp::Over => 0_u8.hash(state),
        crate::glass_graph::RunOp::Glass { opacity, blend } => {
            1_u8.hash(state);
            hash_f32(opacity, state);
            blend.to_u32().hash(state);
        }
        crate::glass_graph::RunOp::Blend { mode } => {
            2_u8.hash(state);
            mode.to_u32().hash(state);
        }
    }
}

fn hash_named_source(named: &crate::node::NamedGlassSource, state: &mut impl Hasher) {
    named.source.hash(state);
    named.space.hash(state);
    (named.size.width, named.size.height).hash(state);
    hash_f32(named.source_scale, state);
    hash_matrix(named.to_target, state);
    hash_quality(named.filter, state);
    hash_f32(named.filter_scale, state);
    named.lattice_shift.hash(state);
    hash_owned(named.window, state);
    (named.sample_family != 0).hash(state);
    hash_owned(named.sample_owned, state);
    hash_opt(named.source_clip, state, hash_rectangle);
    hash_clip(named.destination_clip.as_ref(), state);
    named.epoch.hash(state);
    named.placement_epoch.hash(state);
    named
        .mip
        .as_ref()
        .map(|mip| {
            (
                mip.cache.id(),
                (mip.size.width, mip.size.height),
                mip.origin,
                (mip.level_size.width, mip.level_size.height),
            )
        })
        .hash(state);
    if let Some(mip) = &named.mip {
        hash_opt(Some(mip.bounds), state, hash_rectangle);
    }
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

/// An explicit failure to resolve a production glass run. No caller may
/// reinterpret one as ordinary source-over or as a transparent pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResolveError {
    /// Every glass needs a nonempty output footprint.
    EmptyReaderRegion { identity: crate::TextureCacheId },
    /// The pane's checked reader storage exceeds its budget.
    ReaderBudget { identity: crate::TextureCacheId },
    /// A glass payload named a different root from the run's retained
    /// destination surface.
    WrongRoot {
        identity: crate::TextureCacheId,
        named: crate::TextureCacheId,
        run: crate::TextureCacheId,
    },
    /// A plan dependency was not evaluated before the node that reads it.
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    MissingNested { glass: usize, px: i32, py: i32 },
    /// The coherent reader picture's extent and byte storage disagree.
    InvalidPicture { region: Tile, bytes: usize },
    /// The exact coherent reader picture could not be allocated.
    Allocation { region: Tile, bytes: usize },
    /// The pane's frost does not resolve to a filter operation.
    InvalidFilter,
    /// A grouped glass role did not carry a finite authored opacity in the
    /// documented `0..=1` range.
    InvalidOpacity { element: usize },
    /// Split pieces naming one logical glass identity disagreed about the
    /// operation's painting block, support plane, or authored opacity.
    InvalidGroup { element: usize },
}

impl std::fmt::Display for ResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyReaderRegion { identity } => {
                write!(f, "glass plane {identity} has no empty reader region")
            }
            Self::ReaderBudget { identity } => {
                write!(
                    f,
                    "glass plane {identity} exceeds the per-pane reader budget"
                )
            }
            Self::WrongRoot {
                identity,
                named,
                run,
            } => write!(
                f,
                "glass plane {identity} names root {named}, but its run writes root {run}"
            ),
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

/// A minified named read's pooled mip window
/// ([`Sampling::resolve_mip_window`](crate::snapshot::Sampling::resolve_mip_window)),
/// resolved by the backend for one draw: the texture holding (part of) one
/// mip level of the source's snapshot, and where that level lies.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NamedMip {
    /// The texture holding the window.
    pub(crate) cache: crate::TextureCache,
    /// Its size in texels.
    pub(crate) size: iced_core::Size<u32>,
    /// The source-layout rectangle the whole level covers.
    pub(crate) bounds: iced_core::Rectangle,
    /// The window's texel `(0, 0)` in the level.
    pub(crate) origin: (u32, u32),
    /// The whole level's size in texels.
    pub(crate) level_size: iced_core::Size<u32>,
}

/// The plane a named source is sampled through: its canonical plane
/// ([`named_source_plane`]), read from its pooled mip window when the read
/// minifies (as the software backend and ordinary planes read a snapshot).
/// Its geometry (`transform`, `content`) is the canonical plane's.
#[cfg(feature = "wgpu")]
pub(crate) fn named_sampling_plane(
    named: &crate::node::NamedGlassSource,
) -> Result<crate::ContextPlane, ResolveError> {
    let mut plane = named_source_plane(named)?;
    if let Some(mip) = &named.mip {
        plane.bounds = mip.bounds;
        plane.window = None;
        plane.sample_grid = None;
        plane.mip_window = Some((mip.origin, mip.level_size));
        plane.cache = mip.cache.clone();
    }
    Ok(plane)
}

/// One selected named-source cache as a canonical sampling plane. A tiled
/// cache is a window of the larger source grid: its `bounds` locate the
/// cache texels in that grid, `window` retains the whole grid, and its map
/// carries the whole grid through the retained placement.
pub(crate) fn named_source_plane(
    named: &crate::node::NamedGlassSource,
) -> Result<crate::ContextPlane, ResolveError> {
    use iced_animate::transform::Matrix3d;
    use iced_core::{Point, Rectangle, Size};

    let unit = Rectangle::with_size(Size::new(1.0, 1.0));
    let mut plane = if let Some([offset_x, offset_y, grid_width, grid_height]) = named.window {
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
        let mut plane = crate::ContextPlane::new(
            named.cache.clone(),
            bounds,
            named.source_clip.unwrap_or(whole),
            Matrix3d::new(placement),
        );
        plane.window = Some((whole, named.source_scale));
        plane
    } else {
        crate::ContextPlane::new(
            named.cache.clone(),
            unit,
            named.source_clip.unwrap_or(unit),
            named.to_target,
        )
    };
    plane.filter = named.filter;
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
pub(super) fn named_input_region(
    pane: Tile,
    glass: &GlassPlane,
    plan: &crate::effect::FrostPlan,
    to_device: Affine,
) -> Result<Tile, ResolveError> {
    if glass.mirror || plan.reach() == 0 {
        return Ok(pane);
    }
    let GlassBackdrop::Named(named) = &glass.backdrop else {
        return Err(ResolveError::InvalidFilter);
    };
    let source = named_source_plane(named)?;
    Ok(
        crate::context::plane_device_bbox(&source, to_device).map_or(pane, |[x0, y0, x1, y1]| {
            input_region(pane, plan, &[Tile::new(x0, y0, x1, y1)])
        }),
    )
}

/// Each split reader piece's device footprint, or its required named input.
pub(crate) fn reader_piece_regions(
    run: &Run,
    pieces: &[usize],
    to_device: Affine,
    plan: Option<&crate::effect::FrostPlan>,
) -> Result<Vec<(usize, Tile)>, ResolveError> {
    let mut out = Vec::new();
    for &index in pieces {
        if index >= run.elements.len() {
            continue;
        }
        let reader = marker_plane(run, index);
        let Some(bbox) = crate::context::plane_device_bbox(&reader, to_device) else {
            continue;
        };
        if !nonempty_reader_box(bbox) {
            continue;
        }
        let region = Tile::new(bbox[0], bbox[1], bbox[2], bbox[3]);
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
        out.push((index, region));
    }
    if out.is_empty() {
        let identity = pieces
            .first()
            .and_then(|&piece| run.elements.get(piece))
            .and_then(|element| element.plane.glass.as_ref())
            .map(|glass| glass.identity);
        return match identity {
            Some(identity) => Err(ResolveError::EmptyReaderRegion { identity }),
            None => Err(ResolveError::invalid_picture(Tile::new(0, 0, 0, 0))),
        };
    }
    Ok(out)
}

pub(super) fn nonempty_reader_box([x0, y0, x1, y1]: [i32; 4]) -> bool {
    x0 < x1 && y0 < y1
}

/// The ungrown, clipped device-lattice box of one logical glass reader:
/// where its filtered backdrop is shown.
#[cfg(any(feature = "wgpu", test))]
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

/// Where Mirror reflects for one logical glass reader: the device box of
/// its border box, before any clip. A clip (a scrolling viewport, say) cuts
/// only what is shown, never the filter region (CSS: the border box), so
/// the blur near a clip line does not change as the pane scrolls. For a
/// pane that is not axis-aligned on the device this is the device bounding
/// box of its border box.
pub(crate) fn reader_mirror_box(
    run: &Run,
    pieces: &[usize],
    to_device: Affine,
) -> Result<Tile, ResolveError> {
    pieces
        .iter()
        .filter_map(|&index| {
            let mut reader = (index < run.elements.len()).then(|| marker_plane(run, index))?;
            reader.clip = None;
            let bbox = crate::context::plane_device_bbox(&reader, to_device)?;
            nonempty_reader_box(bbox).then(|| Tile::new(bbox[0], bbox[1], bbox[2], bbox[3]))
        })
        .reduce(Tile::union)
        .ok_or_else(|| ResolveError::invalid_picture(Tile::new(0, 0, 0, 0)))
}

/// The origin and semantic role of one synthetic coverage plane. Reader and
/// picture roles of a logical glass operation share `painting` and `group`;
/// they are never ordered by accidental vector adjacency.
#[derive(Debug, Clone)]
pub(crate) struct GroupPlane {
    pub(crate) original: usize,
    pub(crate) painting: usize,
    pub(crate) group: Option<Group>,
    /// Ordered G storage window for a `FilteredGroup` Picture role.
    pub(crate) post: Option<usize>,
}

/// Backend-independent expansion of a run into ordinary and grouped
/// coverage roles.
#[derive(Debug, Clone)]
pub(crate) struct PreparedGroups {
    pub(crate) planes: Vec<crate::ContextPlane>,
    pub(crate) roles: Vec<GroupPlane>,
}

impl ResolveError {
    /// Shorthand for `Self::InvalidPicture { region, bytes: 0 }`.
    pub(crate) fn invalid_picture(region: Tile) -> Self {
        Self::InvalidPicture { region, bytes: 0 }
    }

    /// Attaches a known pane identity to this error.
    pub(crate) fn for_reader(self, identity: crate::TextureCacheId) -> ReaderFailure {
        ReaderFailure {
            identity: Some(identity),
            error: self,
        }
    }
}

/// A graph or final-role failure, optionally attributed to the offending glass
/// pane so per-pane failures drop only that pane while unattributed run errors
/// propagate cleanly instead of stripping every pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReaderFailure {
    pub(crate) identity: Option<crate::TextureCacheId>,
    pub(crate) error: ResolveError,
}

impl From<ResolveError> for ReaderFailure {
    fn from(error: ResolveError) -> Self {
        let identity = match error {
            ResolveError::ReaderBudget { identity }
            | ResolveError::EmptyReaderRegion { identity }
            | ResolveError::WrongRoot { identity, .. } => Some(identity),
            _ => None,
        };
        Self { identity, error }
    }
}

/// Prepares a run, degrading a pane whose backdrop fails instead of dropping
/// it: its backdrop becomes transparent, so its own content still draws.
/// Only a pane that fails again is left out. A failure that names no pane
/// fails the run.
pub(crate) fn admit_run_with<T>(
    run: &Run,
    mut attempt: impl FnMut(&std::borrow::Cow<'_, [RunElement]>) -> Result<T, ReaderFailure>,
) -> Result<Option<T>, ResolveError> {
    let mut elements = std::borrow::Cow::Borrowed(run.elements.as_slice());
    let mut degraded = Vec::new();
    loop {
        match attempt(&elements) {
            Ok(frame) => return Ok(Some(frame)),
            Err(ReaderFailure {
                identity: failed,
                error,
            }) => {
                let Some(failed_id) = failed else {
                    log::error!("glass run not drawn: {error}");
                    return Err(error);
                };
                let owned = elements.to_mut();
                let count = owned.len();
                if degraded.contains(&failed_id) {
                    log::error!("glass pane {failed_id:?} not drawn: {error}");
                    owned.retain(|element| {
                        element
                            .plane
                            .glass
                            .as_ref()
                            .is_none_or(|glass| glass.identity != failed_id)
                    });
                    if count == owned.len() {
                        return Err(error);
                    }
                } else {
                    log::warn!(
                        "glass pane {failed_id:?} drawn without its backdrop filter: {error}"
                    );
                    degraded.push(failed_id);
                    for element in owned.iter_mut() {
                        if let Some(glass) = element.plane.glass.as_mut()
                            && glass.identity == failed_id
                        {
                            glass.backdrop = GlassBackdrop::NamedTransparent;
                            glass.publication = None;
                        }
                    }
                }
                if owned.is_empty() {
                    return Ok(None);
                }
            }
        }
    }
}

/// Maximum RGBA8 storage for eagerly retaining a complete named derivative.
pub(crate) const NAMED_F_BYTE_LIMIT: u64 = 16 * 1024 * 1024;

/// Reader storage one pane may use: its filter input windows and its
/// filtered output. Enough for an 8K reader with its filter reach.
const READER_BUDGET_BYTES: u64 = 512 * 1024 * 1024;

#[cfg(test)]
std::thread_local! {
    pub(crate) static TEST_READER_BUDGET: std::cell::Cell<u64> =
        const { std::cell::Cell::new(READER_BUDGET_BYTES) };
}

/// Checks one pane's reader storage against the per-pane budget.
pub(super) fn charge_pane(
    bytes: Option<u64>,
    identity: crate::TextureCacheId,
) -> Result<(), ResolveError> {
    #[cfg(test)]
    let limit = TEST_READER_BUDGET.get();
    #[cfg(not(test))]
    let limit = READER_BUDGET_BYTES;
    bytes
        .filter(|&total| total <= limit)
        .map(|_| ())
        .ok_or(ResolveError::ReaderBudget { identity })
}

/// Whether a backdrop reads the window prefix.
pub(super) fn reads_root(backdrop: &GlassBackdrop) -> bool {
    matches!(backdrop, GlassBackdrop::Root)
}

/// The exact version of a backdrop that does not read the window prefix,
/// and of what is derived from it (P over F, the post-C CSS filter): the
/// plane's identity, the device map, and each piece's plane and reader
/// geometry, sample families, frost, edge mode, post filter, picture
/// version and selected source.
pub(super) fn backdrop_version(
    run: &Run,
    identity: crate::TextureCacheId,
    pieces: &[usize],
    to_device: Affine,
) -> ExactVersion {
    let mut version = ExactHasher::default();
    identity.hash(&mut version);
    run.root.id().hash(&mut version);
    to_device.to_array().map(f32::to_bits).hash(&mut version);
    let mut families = Vec::new();
    for &piece in pieces {
        let element = &run.elements[piece];
        let Some(glass) = &element.plane.glass else {
            continue;
        };
        // F reads only through the reader. The pane's own plane matters
        // only when its picture or post-filter is kept with F.
        if glass.picture.is_some() || glass.post_filter.is_some() {
            hash_plane_geometry(&element.plane, &mut version);
            hash_sample_family(element.plane.sample_family, &mut families, &mut version);
        }
        hash_plane_geometry(&glass.reader, &mut version);
        hash_sample_family(glass.reader.sample_family, &mut families, &mut version);
        crate::effect::hash_frost(&glass.frost, &mut version);
        glass.mirror.hash(&mut version);
        hash_post_filter(glass.post_filter.as_deref(), &mut version);
        // A picture frozen into a fresh allocation per run keeps its
        // semantic version; the allocation is not semantic.
        glass.picture.is_some().hash(&mut version);
        glass.picture_version.hash(&mut version);
        match &glass.backdrop {
            GlassBackdrop::Named(named) => {
                0_u8.hash(&mut version);
                hash_named_source(named, &mut version);
                hash_sample_family(named.sample_family, &mut families, &mut version);
            }
            // The same immutable F in a different reader frame needs a
            // different replay map.
            GlassBackdrop::Prepared(published) | GlassBackdrop::NamedPrepared(published) => {
                1_u8.hash(&mut version);
                published.semantic_version.hash(&mut version);
                published
                    .reader_to_device
                    .0
                    .map(f64::to_bits)
                    .hash(&mut version);
            }
            GlassBackdrop::NamedTransparent => 2_u8.hash(&mut version),
            GlassBackdrop::Root => 3_u8.hash(&mut version),
        }
    }
    version.version()
}

/// A post-C CSS group filter's complete geometry and jobs.
fn hash_post_filter(filter: Option<&GroupFilter>, state: &mut impl Hasher) {
    filter.is_some().hash(state);
    let Some(filter) = filter else {
        return;
    };
    filter.filter.hash_exact(state);
    hash_rectangle(filter.source_bounds, state);
    hash_rectangle(filter.output_bounds, state);
    hash_rectangle(filter.output_content, state);
    hash_matrix(filter.local_to_run, state);
    hash_plane_geometry(&filter.local_reader, state);
    filter.local_pictures.len().hash(state);
    for plane in &filter.local_pictures {
        hash_plane_geometry(plane, state);
    }
    filter.output_planes.len().hash(state);
    for plane in &filter.output_planes {
        hash_plane_geometry(plane, state);
    }
    filter.parts.len().hash(state);
    for part in &filter.parts {
        part.job.offset().hash(state);
        part.job.anchor().hash(state);
        part.job.size().width.hash(state);
        part.job.size().height.hash(state);
        hash_f32(part.job.scale(), state);
        hash_rectangle(part.source_bounds, state);
        part.streamed.hash(state);
        part.job.alpha_mask().is_some().hash(state);
        if let Some(mask) = part.job.alpha_mask() {
            mask.handle.id().hash(state);
            mask.size.width.hash(state);
            mask.size.height.hash(state);
            mask.origin.hash(state);
            mask.stamp.hash(state);
        }
        hash_plane_geometry(&part.output, state);
    }
}

/// Run element `index` as a reader: its reader plane, in its block.
pub(super) fn marker_plane(run: &Run, index: usize) -> crate::ContextPlane {
    let element = &run.elements[index];
    let mut plane = element
        .plane
        .glass
        .as_ref()
        .map_or_else(|| element.plane.clone(), |glass| (*glass.reader).clone());
    plane.block = element.block;
    plane.glass = None;
    plane
}

/// Frames a cached backdrop is kept unused.
pub(crate) const KEEP: u64 = 16;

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

    pub(crate) fn texels(self) -> crate::effect::TexelRect {
        crate::effect::TexelRect::new(
            i64::from(self.x0),
            i64::from(self.y0),
            i64::from(self.x1),
            i64::from(self.y1),
        )
    }

    pub(crate) fn from_texels(rect: crate::effect::TexelRect) -> Option<Self> {
        if rect.is_empty() {
            return None;
        }
        Some(Self {
            x0: i32::try_from(rect.x0).ok()?,
            y0: i32::try_from(rect.y0).ok()?,
            x1: i32::try_from(rect.x1).ok()?,
            y1: i32::try_from(rect.y1).ok()?,
        })
    }

    #[cfg(any(test, feature = "tiny-skia"))]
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

    /// The common part, if nonempty.
    pub(crate) fn intersect(self, other: Self) -> Option<Self> {
        let tile = Self::new(
            self.x0.max(other.x0),
            self.y0.max(other.y0),
            self.x1.min(other.x1),
            self.y1.min(other.y1),
        );
        (tile.x0 < tile.x1 && tile.y0 < tile.y1).then_some(tile)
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

    pub(crate) fn rgba8_bytes(self) -> Option<u64> {
        u64::from(self.x0.abs_diff(self.x1))
            .checked_mul(u64::from(self.y0.abs_diff(self.y1)))?
            .checked_mul(4)
    }

    pub(crate) fn to_rect(self) -> iced_core::Rectangle {
        iced_core::Rectangle::new(
            iced_core::Point::new(self.x0 as f32, self.y0 as f32),
            iced_core::Size::new(
                self.x0.abs_diff(self.x1) as f32,
                self.y0.abs_diff(self.y1) as f32,
            ),
        )
    }

    /// Rounds a finite device-space `shown` clip outward to whole lattice
    /// texels and intersects with `whole`.
    pub(crate) fn from_shown(shown: iced_core::Rectangle, whole: Self) -> Option<Self> {
        let x0 = f64::from(shown.x).floor() as i32;
        let y0 = f64::from(shown.y).floor() as i32;
        let x1 = (f64::from(shown.x) + f64::from(shown.width)).ceil() as i32;
        let y1 = (f64::from(shown.y) + f64::from(shown.height)).ceil() as i32;
        (x0 < x1 && y0 < y1)
            .then(|| Self::new(x0, y0, x1, y1))
            .and_then(|tile| tile.intersect(whole))
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn shift(self, dx: i32, dy: i32) -> Option<Self> {
        Some(Self::new(
            self.x0.checked_add(dx)?,
            self.y0.checked_add(dy)?,
            self.x1.checked_add(dx)?,
            self.y1.checked_add(dy)?,
        ))
    }

    pub(crate) fn size(self) -> Result<iced_core::Size<u32>, ResolveError> {
        let width = u32::try_from(self.x1.checked_sub(self.x0).unwrap_or_default()).ok();
        let height = u32::try_from(self.y1.checked_sub(self.y0).unwrap_or_default()).ok();
        match width.zip(height) {
            Some((width, height)) if width > 0 && height > 0 => {
                Ok(iced_core::Size::new(width, height))
            }
            _ => Err(ResolveError::invalid_picture(self)),
        }
    }
}

/// Default resident VRAM/RAM byte budget for [`RunCache`]: 128 MiB.
pub(crate) const RUN_CACHE_MAX_BYTES: u64 = 128 * 1024 * 1024;
/// Default entry cap for [`RunCache`].
pub(crate) const RUN_CACHE_MAX_ENTRIES: usize = 64;

/// Resident byte accounting for pictures held in [`RunCache`].
pub(crate) trait CachedPictureBytes {
    /// Approximate resident RGBA8/GPU storage bytes retained by this picture.
    fn resident_bytes(&self) -> u64;
}

struct RunCached<P> {
    filtered: P,
    bytes: u64,
    used: u64,
    last_access: u64,
    publication: Option<crate::glass_graph::WeakGlassPublication>,
}

/// A cache key: the retained root, the plane's identity and its exact 128-bit
/// version. Root backdrops (which depend on the window prefix) never enter
/// [`RunCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct RunKey {
    root: crate::TextureCacheId,
    glass: crate::TextureCacheId,
    version: ExactVersion,
}

impl RunKey {
    fn same_pane(&self, other: &Self) -> bool {
        self.root == other.root && self.glass == other.glass
    }
}

/// Filtered non-root backdrops by retained root, plane identity and exact
/// version. Kept across frames with at most one earlier version per pane, so
/// a pane switched back (say to its previous blur radius) is not filtered
/// again. Bounded by a resident byte budget, an entry cap, and LRU eviction.
pub(crate) struct RunCache<P> {
    entries: HashMap<RunKey, RunCached<P>>,
    bytes: u64,
    max_bytes: u64,
    max_entries: usize,
    clock: u64,
}

impl<P> Default for RunCache<P> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            max_bytes: RUN_CACHE_MAX_BYTES,
            max_entries: RUN_CACHE_MAX_ENTRIES,
            clock: 0,
        }
    }
}

impl<P> RunCache<P> {
    #[cfg(test)]
    pub(crate) fn with_budget(max_bytes: u64, max_entries: usize) -> Self {
        Self {
            max_bytes,
            max_entries,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn contains_key(
        &self,
        root: crate::TextureCacheId,
        identity: crate::TextureCacheId,
        exact_version: ExactVersion,
    ) -> bool {
        self.entries.contains_key(&RunKey {
            root,
            glass: identity,
            version: exact_version,
        })
    }

    /// A current filtered picture of a backdrop that does not read the
    /// window prefix, marked used this frame.
    pub(crate) fn get_by_key(
        &mut self,
        root: crate::TextureCacheId,
        identity: crate::TextureCacheId,
        exact_version: ExactVersion,
        publication: Option<crate::glass_graph::WeakGlassPublication>,
        frame: u64,
    ) -> Option<&P> {
        let key = RunKey {
            root,
            glass: identity,
            version: exact_version,
        };
        let cached = self.entries.get_mut(&key)?;
        self.clock = self.clock.saturating_add(1);
        cached.used = frame;
        cached.last_access = self.clock;
        cached.publication = publication;
        Some(&cached.filtered)
    }

    /// Stores one evaluated non-root filtered backdrop by `(root, identity,
    /// exact_version)`, evicting least-recently-used entries of earlier frames
    /// past the byte budget or entry cap.
    pub(crate) fn insert_by_key(
        &mut self,
        root: crate::TextureCacheId,
        identity: crate::TextureCacheId,
        exact_version: ExactVersion,
        publication: Option<crate::glass_graph::WeakGlassPublication>,
        filtered: P,
        frame: u64,
    ) where
        P: CachedPictureBytes,
    {
        let key = RunKey {
            root,
            glass: identity,
            version: exact_version,
        };
        let entry_bytes = filtered.resident_bytes();
        self.clock = self.clock.saturating_add(1);
        // Keep only the most recently used other version of this pane.
        let mut others: Vec<(RunKey, u64)> = self
            .entries
            .iter()
            .filter(|(other, _)| other.same_pane(&key) && **other != key)
            .map(|(other, cached)| (*other, cached.last_access))
            .collect();
        others.sort_by_key(|(_, access)| std::cmp::Reverse(*access));
        for (stale, _) in others.into_iter().skip(1) {
            if let Some(removed) = self.entries.remove(&stale) {
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
        }
        if let Some(previous) = self.entries.insert(
            key,
            RunCached {
                filtered,
                bytes: entry_bytes,
                used: frame,
                last_access: self.clock,
                publication,
            },
        ) {
            self.bytes = self.bytes.saturating_sub(previous.bytes);
        }
        self.bytes = self.bytes.saturating_add(entry_bytes);
        // Never evict entries of the current frame while a run may still
        // read them.
        self.evict_lru(Some(frame));
    }

    /// Releases pictures whose pane died and pictures unused for [`KEEP`]
    /// frames; then enforces the byte budget and entry cap. Returns the
    /// entries kept.
    pub(crate) fn finish(&mut self, frame: u64) -> usize {
        self.entries.retain(|_, cached| {
            cached.used.wrapping_add(KEEP) > frame
                && cached
                    .publication
                    .as_ref()
                    .is_none_or(crate::glass_graph::WeakGlassPublication::is_alive)
        });
        self.bytes = self
            .entries
            .values()
            .fold(0_u64, |acc, cached| acc.saturating_add(cached.bytes));
        self.evict_lru(None);
        self.entries.len()
    }

    fn evict_lru(&mut self, protect_frame: Option<u64>) {
        while self.entries.len() > self.max_entries || self.bytes > self.max_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, cached)| protect_frame.is_none_or(|frame| cached.used != frame))
                .min_by_key(|(_, cached)| cached.last_access)
                .map(|(key, _)| *key);
            let Some(victim) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim) {
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
        }
    }
}
