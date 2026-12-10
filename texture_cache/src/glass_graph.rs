//! Glass (backdrop-filter) runs: one filtered backdrop per glass plane.
//!
//! - **The backdrop.** `B(X)` is what lies behind glass plane `X` at each
//!   point, over the window prefix: painting order between 3D blocks, depth
//!   inside one (ties by painting order), never `X`'s own pieces. A glass
//!   plane `Y` met behind `X` is drawn with the replace rule from its own
//!   filtered backdrop `F(Y)`. `F(X)` is one filter run over the one
//!   coherent `B(X)`, so the filter's reach crosses split pieces.
//! - **The replace rule.** `S ← χ·o·over(p, f) + (1 − χ·o)·S`; an ordinary
//!   plane is source-over: `S ← χ·s + (1 − χ·k)·S`.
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
//! The planner and cache drive both the WGPU and software backends through
//! [`RunScene`], [`Plan`], and [`RunCache`].

#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
#[cfg(test)]
pub(crate) mod lattice;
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
fn fresh_root_version() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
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
    for corner in warp.corners.radii().as_flattened() {
        hash_f32(*corner, state);
    }
    warp.reader.is_some().hash(state);
    if let Some(reader) = warp.reader {
        hash_rectangle(reader.bounds, state);
        for corner in reader.corners.radii().as_flattened() {
            hash_f32(*corner, state);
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
    for corner in plane.corners.radii().as_flattened() {
        hash_f32(*corner, state);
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
    plane.split_edges.hash(state);
    plane.isolation.hash(state);
    match plane.op {
        crate::glass_graph::RunOp::Over => 0_u8.hash(state),
        crate::glass_graph::RunOp::Replace { opacity, blend } => {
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
        hash_optional_rectangle(Some(mip.bounds), state);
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
    /// The backend-specific root-surface/graph evaluator is not connected.
    Unsupported { backend: crate::Backend },
    /// Two dense scene entries claimed one plane identity.
    DuplicateIdentity { identity: crate::TextureCacheId },
    /// A piece of a glass plane is absent from the run it names.
    MissingPiece {
        identity: crate::TextureCacheId,
        element: usize,
    },
    /// A prepared plane omitted one or more of its run pieces (or named a
    /// plane which has no run piece at all).
    IncompletePlane {
        identity: crate::TextureCacheId,
        element: usize,
    },
    /// A dense scene entry names no piece of its plane.
    EmptyPlane { identity: crate::TextureCacheId },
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
    /// The backend must return exactly one top-level filtered picture for
    /// every dense plane in the prepared scene, in that order.
    PictureCount { expected: usize, actual: usize },
    /// A plan dependency was not evaluated before the node that reads it.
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
            Self::Unsupported { backend } => {
                write!(f, "{backend:?} does not evaluate glass runs")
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
            Self::IncompletePlane { identity, element } => {
                write!(
                    f,
                    "glass plane {identity} omits run element {element} from its prepared pieces"
                )
            }
            Self::EmptyPlane { identity } => {
                write!(f, "prepared glass plane {identity} has no run pieces")
            }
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
            Self::PictureCount { expected, actual } => write!(
                f,
                "glass plan returned {actual} pictures for {expected} prepared planes"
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
        let Some(element) = run.elements.get(index) else {
            continue;
        };
        let mut reader = element
            .plane
            .glass
            .as_ref()
            .map_or_else(|| element.plane.clone(), |glass| (*glass.reader).clone());
        reader.glass = None;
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

/// The ungrown, clipped device-lattice box of one logical glass reader:
/// where its filtered backdrop is shown.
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
        .filter_map(|&index| unclipped_reader_box(run.elements.get(index)?, to_device))
        .reduce(Tile::union)
        .ok_or(ResolveError::InvalidPicture {
            region: Tile::new(0, 0, 0, 0),
            bytes: 0,
        })
}

/// One reader piece's device box with its clip removed.
fn unclipped_reader_box(element: &RunElement, to_device: Affine) -> Option<Tile> {
    let mut reader = element
        .plane
        .glass
        .as_ref()
        .map_or_else(|| element.plane.clone(), |glass| (*glass.reader).clone());
    reader.glass = None;
    reader.clip = None;
    let bbox = crate::context::plane_device_bbox(&reader, to_device)?;
    nonempty_reader_box(bbox).then(|| Tile::new(bbox[0], bbox[1], bbox[2], bbox[3]))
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

/// Expands each glass element into its independent reader and picture
/// footprints at one explicit logical painting rank.
#[allow(
    clippy::too_many_lines,
    reason = "expand related Reader and Picture geometry in one run pass"
)]
pub(crate) fn prepare_group_planes(run: &Run) -> Result<PreparedGroups, ResolveError> {
    let mut identities = Vec::new();
    let mut specifications: Vec<(
        usize,
        u32,
        Option<iced_animate::transform::Matrix3d>,
        u32,
        iced_animate::compositing::BlendMode,
    )> = Vec::new();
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
        let RunOp::Replace { opacity, blend } = element.plane.op else {
            return Err(ResolveError::InvalidOpacity { element: original });
        };
        if !(opacity.is_finite() && (0.0..=1.0).contains(&opacity)) {
            return Err(ResolveError::InvalidOpacity { element: original });
        }
        let opacity_bits = opacity.to_bits();
        let dense = if let Some(dense) = identities
            .iter()
            .position(|identity| *identity == glass.identity)
        {
            let (_, block, support, authored, authored_blend) = &specifications[dense];
            if *block != element.block
                || *support != element.plane.support
                || *authored != opacity_bits
                || *authored_blend != blend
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
                opacity_bits,
                blend,
            ));
            identities.len() - 1
        };
        let painting = specifications[dense].0;
        let is_named = matches!(
            &glass.backdrop,
            GlassBackdrop::Named(_)
                | GlassBackdrop::NamedPrepared(_)
                | GlassBackdrop::NamedTransparent
        );
        let mode = if let Some(filter) = &glass.post_filter {
            if is_named {
                GroupMode::NamedFilteredGroup
            } else if !filter.reader_mask.is_empty() {
                GroupMode::MaskedFilteredGroup
            } else {
                GroupMode::FilteredGroup
            }
        } else if is_named {
            GroupMode::NamedBackdropPicture
        } else {
            GroupMode::BackdropPicture
        };
        if element.plane.sample_only && glass.picture.is_none() {
            continue;
        }
        let mut reader = if glass.picture.is_none() {
            element.plane.clone()
        } else {
            (*glass.reader).clone()
        };
        let samples_reader =
            glass.picture.is_none() || (reader.bounds.width > 0.0 && reader.bounds.height > 0.0);
        reader.sample_family = if samples_reader {
            reader_families[dense]
        } else {
            0
        };
        reader.block = element.block;
        reader.isolation.clone_from(&element.plane.isolation);
        reader.glass = None;
        reader.op = RunOp::Over;
        reader.opacity = 1.0;
        planes.push(reader);
        roles.push(GroupPlane {
            original,
            painting,
            group: Some(Group {
                identity: dense,
                role: GroupRole::Reader,
                mode,
                opacity,
                blend,
            }),
            post: None,
        });
        if let Some(filter) = &glass.post_filter {
            if painting == original {
                for (post, output) in filter.output_planes.iter().enumerate() {
                    let mut plane = output.clone();
                    plane.block = element.block;
                    plane.isolation.clone_from(&element.plane.isolation);
                    plane.glass = None;
                    plane.op = RunOp::Over;
                    plane.opacity = 1.0;
                    planes.push(plane);
                    roles.push(GroupPlane {
                        original,
                        painting,
                        group: Some(Group {
                            identity: dense,
                            role: GroupRole::Picture,
                            mode,
                            opacity,
                            blend,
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
            plane.op = RunOp::Over;
            plane.opacity = 1.0;
            planes.push(plane);
            roles.push(GroupPlane {
                original,
                painting,
                group: Some(Group {
                    identity: dense,
                    role: GroupRole::Picture,
                    mode,
                    opacity,
                    blend,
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
            | ResolveError::WrongRoot { identity, .. }
            | ResolveError::DuplicateIdentity { identity }
            | ResolveError::MissingPiece { identity, .. }
            | ResolveError::IncompletePlane { identity, .. }
            | ResolveError::EmptyPlane { identity } => Some(identity),
            _ => None,
        };
        Self { identity, error }
    }
}

/// Attributes a `ResolveError` to its offending pane identity using `run` when
/// the error variant identifies a run element index.
pub(crate) fn attribute_run_error(run: &Run, error: ResolveError) -> ReaderFailure {
    let direct = ReaderFailure::from(error);
    if direct.identity.is_some() {
        return direct;
    }
    let identity = match error {
        ResolveError::InvalidOpacity { element } | ResolveError::InvalidGroup { element } => run
            .elements
            .get(element)
            .and_then(|el| el.plane.glass.as_ref())
            .map(|glass| glass.identity),
        _ => None,
    };
    ReaderFailure { identity, error }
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
fn charge_pane(bytes: Option<u64>, identity: crate::TextureCacheId) -> Result<(), ResolveError> {
    #[cfg(test)]
    let limit = TEST_READER_BUDGET.get();
    #[cfg(not(test))]
    let limit = READER_BUDGET_BYTES;
    bytes
        .filter(|&total| total <= limit)
        .map(|_| ())
        .ok_or(ResolveError::ReaderBudget { identity })
}

/// One glass plane in a prepared run. Every split piece of the plane is
/// listed in `pieces` under this one identity.
#[derive(Debug, Clone)]
pub(crate) struct RunGlass {
    pub(crate) identity: crate::TextureCacheId,
    /// Painting-order indices in `Run::elements` belonging to this plane.
    pub(crate) pieces: Vec<usize>,
    /// Disjoint backdrop input windows on the device lattice.
    pub(crate) inputs: Vec<Tile>,
    /// Effective mirror reflection bounds on the device lattice when
    /// `BackdropEdge::Mirror` is active (`border ∩ prefix` for a root
    /// backdrop so uncaptured overhang cannot leak clear colour; full `border`
    /// for named/prepared backdrops).
    pub(crate) mirror_box: Option<Tile>,
    /// Dense indices of the glass planes that lie behind this one somewhere
    /// within its inputs, sorted. Only a backdrop that reads the window
    /// prefix has any.
    pub(crate) behind: Vec<usize>,
    /// The version published with this plane's filtered backdrop: a digest
    /// of `exact_version`, or a fresh serial for a backdrop that reads the
    /// window prefix (never reused).
    pub(crate) version: u64,
    /// The exact inputs of a backdrop that does not read the window prefix;
    /// `None` for one that does, which is never cached.
    exact_version: Option<ExactVersion>,
}

/// The glass planes of one run, validated against it. Identities are dense
/// only inside this value; the cache identity remains `TextureCacheId`.
#[derive(Debug, Clone, Default)]
pub(crate) struct RunScene {
    pub(crate) glasses: Vec<RunGlass>,
    /// Incidental pane ownership, indexed like glasses: dropping a pane
    /// releases its cached picture.
    publications: Vec<Option<crate::glass_graph::WeakGlassPublication>>,
}

impl RunScene {
    /// Validates backend-prepared data against `run`.
    pub(crate) fn new(run: &Run, mut glasses: Vec<RunGlass>) -> Result<Self, ResolveError> {
        let count = glasses.len();
        let mut identities = std::collections::HashSet::new();
        let mut claimed = vec![false; run.elements.len()];
        for (dense, prepared) in glasses.iter_mut().enumerate() {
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
                let payload = run
                    .elements
                    .get(element)
                    .and_then(|piece| piece.plane.glass.as_ref())
                    .filter(|payload| payload.identity == prepared.identity)
                    .ok_or(ResolveError::MissingPiece {
                        identity: prepared.identity,
                        element,
                    })?;
                if payload.root != run.root.id() {
                    return Err(ResolveError::WrongRoot {
                        identity: prepared.identity,
                        named: payload.root,
                        run: run.root.id(),
                    });
                }
                claimed[element] = true;
            }
            if prepared.inputs.is_empty() {
                return Err(ResolveError::EmptyReaderRegion {
                    identity: prepared.identity,
                });
            }
            prepared.behind.sort_unstable();
            prepared.behind.dedup();
            prepared
                .behind
                .retain(|&behind| behind < count && behind != dense);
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
                    .map(crate::glass_graph::GlassPublication::downgrade)
            })
            .collect();
        Ok(Self {
            glasses,
            publications,
        })
    }
}

/// Prepares the backend-independent geometry of one run.
///
/// `prefix` is the whole target on the device lattice: where the window
/// prefix exists. `source_scale` resolves each root reader's texels per
/// logical pixel.
#[cfg(test)]
pub(crate) fn prepare_run_scene(
    run: &Run,
    to_device: Affine,
    prefix: Tile,
    source_scale: impl Fn(crate::TextureCacheId) -> Option<f32>,
) -> Result<RunScene, ResolveError> {
    prepare_run_scene_inner(run, to_device, prefix, source_scale).map_err(|(_, error)| error)
}

/// Like [`prepare_run_scene`], preserving the offending pane's identity on
/// every per-pane failure so admission degrades only the broken pane.
pub(crate) fn prepare_run_scene_attributed(
    run: &Run,
    to_device: Affine,
    prefix: Tile,
    source_scale: impl Fn(crate::TextureCacheId) -> Option<f32>,
) -> Result<RunScene, ReaderFailure> {
    prepare_run_scene_inner(run, to_device, prefix, source_scale).map_err(|(identity, error)| {
        match identity {
            Some(id) => error.for_reader(id),
            None => attribute_run_error(run, error),
        }
    })
}

/// Whether a backdrop reads the window prefix.
fn reads_root(backdrop: &GlassBackdrop) -> bool {
    matches!(backdrop, GlassBackdrop::Root)
}

/// The exact version of a backdrop that does not read the window prefix,
/// and of what is derived from it (P over F, the post-C CSS filter): the
/// plane's identity, the device map, and each piece's plane and reader
/// geometry, sample families, frost, edge mode, post filter, picture
/// version and selected source.
fn backdrop_version(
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
    filter.reader_mask.len().hash(state);
    for part in &filter.reader_mask {
        part.mask.handle.id().hash(state);
        part.mask.size.width.hash(state);
        part.mask.size.height.hash(state);
        part.mask.origin.hash(state);
        part.mask.stamp.hash(state);
        hash_rectangle(part.bounds, state);
        part.storage.hash(state);
        part.owned.hash(state);
        part.split_edges.hash(state);
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "build each glass footprint and its dependencies together"
)]
fn prepare_run_scene_inner(
    run: &Run,
    to_device: Affine,
    prefix: Tile,
    source_scale: impl Fn(crate::TextureCacheId) -> Option<f32>,
) -> Result<RunScene, (Option<crate::TextureCacheId>, ResolveError)> {
    let grouped = prepare_group_planes(run).map_err(|err| {
        let id = match err {
            ResolveError::InvalidOpacity { element } | ResolveError::InvalidGroup { element } => {
                run.elements
                    .get(element)
                    .and_then(|el| el.plane.glass.as_ref())
                    .map(|g| g.identity)
            }
            _ => None,
        };
        (id, err)
    })?;
    let grouped_bboxes: Vec<Option<[i32; 4]>> = grouped
        .planes
        .iter()
        .map(|plane| crate::context::plane_device_bbox(plane, to_device))
        .collect();
    let root_sources: Vec<_> = std::iter::once(prefix)
        .chain(
            grouped_bboxes
                .iter()
                .flatten()
                .map(|&[x0, y0, x1, y1]| Tile::new(x0, y0, x1, y1)),
        )
        .collect();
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
    let reader_bboxes: Vec<Option<[i32; 4]>> = (0..run.elements.len())
        .map(|index| crate::context::plane_device_bbox(&marker_plane(run, index), to_device))
        .collect();

    let mut glasses = Vec::with_capacity(identities.len());
    for (dense, (&identity, pieces)) in identities.iter().zip(&all_pieces).enumerate() {
        let first = pieces[0];
        let payload = run.elements[first]
            .plane
            .glass
            .as_ref()
            .expect("a collected glass payload");
        let scale = match &payload.backdrop {
            GlassBackdrop::Named(named) => named.filter_scale,
            GlassBackdrop::Root => source_scale(payload.source.id())
                .ok_or((Some(identity), ResolveError::InvalidFilter))?,
            // F was already filtered in the exact reader lattice captured
            // with this publication. No Frost plan is run again.
            GlassBackdrop::Prepared(_)
            | GlassBackdrop::NamedPrepared(_)
            | GlassBackdrop::NamedTransparent => 1.0,
        };
        let plan = if matches!(
            payload.backdrop,
            GlassBackdrop::Prepared(_)
                | GlassBackdrop::NamedPrepared(_)
                | GlassBackdrop::NamedTransparent
        ) {
            None
        } else {
            Some(
                crate::effect::FrostPlan::resolve(&payload.frost, scale)
                    .ok_or((Some(identity), ResolveError::InvalidFilter))?,
            )
        };
        let piece_elements: Vec<(usize, [i32; 4])> = pieces
            .iter()
            .filter_map(|&piece| {
                let bbox = reader_bboxes[piece]?;
                nonempty_reader_box(bbox).then_some((piece, bbox))
            })
            .collect();
        let Some(&(pane_piece, [x0, y0, x1, y1])) = piece_elements.first() else {
            return Err((Some(identity), ResolveError::EmptyReaderRegion { identity }));
        };
        let mut output = Tile::new(x0, y0, x1, y1);
        let mut piece_inputs = Vec::with_capacity(piece_elements.len());
        for &(piece, [x0, y0, x1, y1]) in &piece_elements {
            let tile = Tile::new(x0, y0, x1, y1);
            output = output.union(tile);
            let glass = run.elements[piece]
                .plane
                .glass
                .as_ref()
                .expect("collected reader");
            let part = match &plan {
                Some(plan) if matches!(glass.backdrop, GlassBackdrop::Named(_)) => {
                    named_input_region(tile, glass, plan, to_device)
                        .map_err(|err| (Some(identity), err))?
                }
                _ => tile,
            };
            piece_inputs.push(part);
        }
        let (inputs, mirror_box) = match &plan {
            Some(plan) if !payload.mirror => {
                let sources = if reads_root(&payload.backdrop) {
                    &root_sources
                } else {
                    &piece_inputs
                };
                (storage_windows(output, plan, sources), None)
            }
            // Mirror reflects at the effective border box: for a root backdrop,
            // clamped to the target window prefix so uncaptured overhang cannot
            // leak clear colour; for a named/prepared backdrop, the full border
            // box (independent of a surface tile's prefix). Only the subset of
            // `effective_border` the mirrored filter actually reads for the
            // visible output is captured.
            Some(plan) => {
                let border = reader_mirror_box(run, pieces, to_device)
                    .map_err(|err| (Some(identity), err))?;
                let effective_border = if reads_root(&payload.backdrop) {
                    border.intersect(prefix).unwrap_or(output)
                } else {
                    border
                };
                let shift = match &payload.backdrop {
                    GlassBackdrop::Named(named) => named.lattice_shift,
                    _ => (0, 0),
                };
                let shift_rect = |rect: crate::effect::TexelRect, (dx, dy): (i64, i64)| {
                    crate::effect::TexelRect::new(
                        rect.x0.saturating_add(dx),
                        rect.y0.saturating_add(dy),
                        rect.x1.saturating_add(dx),
                        rect.y1.saturating_add(dy),
                    )
                };
                let visible_output = output.intersect(effective_border).unwrap_or(output);
                let needed_shifted = plan.mirrored_input(
                    shift_rect(effective_border.texels(), shift),
                    shift_rect(visible_output.texels(), shift),
                );
                let needed = shift_rect(needed_shifted, (-shift.0, -shift.1));
                let captured = Tile::from_texels(needed)
                    .and_then(|tile| tile.intersect(effective_border))
                    .unwrap_or(visible_output);
                (vec![captured.union(visible_output)], Some(effective_border))
            }
            _ => (vec![output], None),
        };
        let retained = inputs
            .iter()
            .try_fold(0_u64, |n, r| n.checked_add(r.rgba8_bytes()?));
        charge_pane(
            retained.and_then(|retained| retained.checked_add(output.rgba8_bytes()?)),
            identity,
        )
        .map_err(|err| (Some(identity), err))?;

        let (behind, version, exact_version) = if reads_root(&payload.backdrop) {
            (
                behind_root_glass(
                    &grouped,
                    &grouped_bboxes,
                    &marker_plane(run, pane_piece),
                    dense,
                    first,
                    &inputs,
                    to_device,
                ),
                fresh_root_version(),
                None,
            )
        } else {
            // A selected or prepared source is independent of the target
            // prefix and of unrelated run elements.
            let exact = backdrop_version(run, identity, pieces, to_device);
            (Vec::new(), exact.0[0], Some(exact))
        };
        glasses.push(RunGlass {
            identity,
            pieces: pieces.clone(),
            inputs,
            mirror_box,
            behind,
            version,
            exact_version,
        });
    }
    RunScene::new(run, glasses).map_err(|err| (None, err))
}

/// Run element `index` as a reader: its reader plane, in its block.
fn marker_plane(run: &Run, index: usize) -> crate::ContextPlane {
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

/// The dense identities of the glass planes behind the root reader whose
/// first piece is run element `first`, anywhere within `inputs`. Whether a
/// plane can be behind another does not depend on where inside the inputs
/// it is, so the projective test runs once per pair; only the box overlap
/// is tested against the inputs.
fn behind_root_glass(
    grouped: &PreparedGroups,
    grouped_bboxes: &[Option<[i32; 4]>],
    marker: &crate::ContextPlane,
    own: usize,
    first: usize,
    inputs: &[Tile],
    to_device: Affine,
) -> Vec<usize> {
    let mut behind = Vec::new();
    for (index, role) in grouped.roles.iter().enumerate() {
        let Some(group) = &role.group else {
            continue;
        };
        if group.role != GroupRole::Reader
            || group.identity == own
            || behind.contains(&group.identity)
        {
            continue;
        }
        let Some(bbox) = grouped_bboxes[index] else {
            continue;
        };
        let overlaps = inputs.iter().any(|input| {
            bbox[0] < input.x1 && bbox[2] > input.x0 && bbox[1] < input.y1 && bbox[3] > input.y0
        });
        if overlaps
            && crate::context::can_be_behind(
                &grouped.planes[index],
                role.painting,
                marker,
                first,
                to_device,
                bbox,
            )
        {
            behind.push(group.identity);
        }
    }
    behind
}

/// Resolves every glass element of `run`, setting each payload to its
/// filtered backdrop before the ordinary run evaluator sees it. A run
/// without glass is unchanged. The backend evaluates the plan through
/// `InternalRenderer`'s glass hooks; a backend without them reports an
/// error and the run is not drawn (never silently drawn with `over`).
#[allow(
    clippy::too_many_lines,
    reason = "resolve and publish one complete run in order"
)]
pub(crate) fn resolve_run<R: crate::record::InternalRenderer>(
    renderer: &mut R,
    run: &mut Run,
    to_device: Affine,
) -> Result<usize, ReaderFailure> {
    if run
        .elements
        .iter()
        .all(|element| element.plane.glass.is_none())
    {
        return Ok(0);
    }

    let scene = renderer.prepare_glass_scene(run, to_device)?;
    let plan = Plan::build(&scene);
    #[cfg(debug_assertions)]
    let replay_publications: Vec<_> = scene
        .glasses
        .iter()
        .filter_map(|glass| {
            let payload = run.elements[glass.pieces[0]].plane.glass.as_ref()?;
            if !matches!(
                payload.backdrop,
                crate::glass_graph::GlassBackdrop::Prepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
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
        }
        .into());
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
                crate::glass_graph::GlassBackdrop::Prepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
            ) {
                return None;
            }
            let publication = payload.publication.clone()?;
            let (source_epoch, placement_epoch) = match &payload.backdrop {
                crate::glass_graph::GlassBackdrop::Named(named) => {
                    (named.epoch, named.placement_epoch)
                }
                crate::glass_graph::GlassBackdrop::Prepared(published)
                | crate::glass_graph::GlassBackdrop::NamedPrepared(published) => {
                    (published.source_epoch, published.placement_epoch)
                }
                crate::glass_graph::GlassBackdrop::NamedTransparent
                | crate::glass_graph::GlassBackdrop::Root => (prepared.version, 0),
            };
            Some((
                publication,
                crate::glass_graph::PublishedGlass {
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

    Ok(plan.nodes.len())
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
    #[cfg(test)]
    pub(crate) fn with(mut self, x: usize) -> Self {
        self.insert(x);
        self
    }

    /// `self ∪ other`, canonical.
    #[cfg(test)]
    pub(crate) fn union(&self, other: &Self) -> Self {
        let len = self.0.len().max(other.0.len());
        let word = |set: &Self, i: usize| set.0.get(i).copied().unwrap_or(0);
        Self((0..len).map(|i| word(self, i) | word(other, i)).collect())
    }

    #[cfg(test)]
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
}

/// What the planner needs to know of a scene's glass: identities `0..n`
/// (a plane's own, shared by all its pieces), the glass planes behind each,
/// and the painting position that breaks a cycle.
pub(crate) trait GlassScene {
    fn glass_count(&self) -> usize;
    /// The glass planes that lie behind `x` somewhere it reads.
    fn behind(&self, x: usize) -> GlassSet;
    /// The painting index of `x`'s first piece.
    fn painting(&self, x: usize) -> usize;
}

impl GlassScene for RunScene {
    fn glass_count(&self) -> usize {
        self.glasses.len()
    }

    fn behind(&self, x: usize) -> GlassSet {
        let mut set = GlassSet::default();
        for &y in &self.glasses[x].behind {
            set.insert(y);
        }
        set
    }

    fn painting(&self, x: usize) -> usize {
        self.glasses[x].pieces[0]
    }
}

/// One glass plane's backdrop in the plan.
#[derive(Debug, Clone)]
pub(crate) struct PlanNode {
    pub(crate) glass: usize,
    /// Glass planes left out of the backdrop, picture included: the plane
    /// itself and the later members of a cycle through it.
    pub(crate) excluded: GlassSet,
    /// Glass planes behind it, each drawn from its own filtered backdrop:
    /// `(glass, node)`, evaluated before this node.
    pub(crate) children: Vec<(usize, usize)>,
}

/// One backdrop per glass plane, in evaluation order.
#[derive(Debug, Clone, Default)]
pub(crate) struct Plan {
    /// Indexed by glass plane: `nodes[x].glass == x`.
    pub(crate) nodes: Vec<PlanNode>,
    /// Node indices, every node after the nodes it reads.
    pub(crate) order: Vec<usize>,
    /// Per glass plane, its node.
    pub(crate) roots: Vec<usize>,
}

impl Plan {
    /// Orders the glass planes so that each comes after every glass plane
    /// behind it. When the remaining planes form a cycle, the earliest
    /// painted one goes next, and the members it still depends on are left
    /// out of its backdrop. Ties go by painting order, so the plan does not
    /// depend on the scene's dense enumeration.
    pub(crate) fn build(scene: &impl GlassScene) -> Self {
        let n = scene.glass_count();
        let behind: Vec<GlassSet> = (0..n).map(|x| scene.behind(x)).collect();
        let mut remaining: Vec<usize> = (0..n).collect();
        remaining.sort_by_key(|&x| (scene.painting(x), x));
        let mut nodes: Vec<PlanNode> = (0..n)
            .map(|glass| PlanNode {
                glass,
                excluded: GlassSet::one(glass),
                children: Vec::new(),
            })
            .collect();
        let mut done = GlassSet::default();
        let mut order = Vec::with_capacity(n);
        while !remaining.is_empty() {
            let ready = remaining
                .iter()
                .position(|&x| behind[x].iter().all(|y| y == x || done.contains(y)));
            let x = remaining.remove(ready.unwrap_or(0));
            for y in behind[x].iter().filter(|&y| y != x) {
                if done.contains(y) {
                    nodes[x].children.push((y, y));
                } else {
                    nodes[x].excluded.insert(y);
                }
            }
            done.insert(x);
            order.push(x);
        }
        Self {
            nodes,
            order,
            roots: (0..n).collect(),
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

/// A cache key: the retained root, the plane's identity (never a prepared
/// scene's dense index) and the exact version. A `None` version is a
/// backdrop that reads the window prefix, held only until the end of the
/// frame for the glass planes in front of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct RunKey {
    root: crate::TextureCacheId,
    glass: crate::TextureCacheId,
    version: Option<ExactVersion>,
}

impl RunKey {
    fn of(root: crate::TextureCacheId, scene: &RunScene, node: &PlanNode) -> Self {
        let glass = &scene.glasses[node.glass];
        Self {
            root,
            glass: glass.identity,
            version: glass.exact_version,
        }
    }

    fn same_pane(&self, other: &Self) -> bool {
        self.root == other.root && self.glass == other.glass
    }
}

/// Filtered backdrops by retained root, plane identity and exact version.
/// One that does not read the window prefix is kept across frames, with at
/// most one earlier version per pane, so a pane switched back (say to its
/// previous blur radius) is not filtered again. One that does read the
/// window prefix is kept only until [`Self::finish`]. Bounded by a resident
/// byte budget, an entry cap, and LRU eviction.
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

    /// A current filtered picture of a backdrop that does not read the
    /// window prefix, marked used this frame.
    pub(crate) fn get(
        &mut self,
        root: crate::TextureCacheId,
        scene: &RunScene,
        node: &PlanNode,
        frame: u64,
    ) -> Option<&P> {
        scene.glasses[node.glass].exact_version?;
        let cached = self.entries.get_mut(&RunKey::of(root, scene, node))?;
        self.clock = self.clock.saturating_add(1);
        cached.used = frame;
        cached.last_access = self.clock;
        cached.publication = scene.publications.get(node.glass).cloned().flatten();
        Some(&cached.filtered)
    }

    /// A node already evaluated or found this frame.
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

    /// Mutable form, to attach backend resources derived from the same
    /// picture without changing its version or use stamp.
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

    /// Stores one evaluated filtered backdrop, evicting least-recently-used
    /// entries of earlier frames past the byte budget or entry cap.
    pub(crate) fn insert(
        &mut self,
        root: crate::TextureCacheId,
        scene: &RunScene,
        node: &PlanNode,
        filtered: P,
        frame: u64,
    ) where
        P: CachedPictureBytes,
    {
        let entry_bytes = filtered.resident_bytes();
        self.clock = self.clock.saturating_add(1);
        let key = RunKey::of(root, scene, node);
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
                publication: scene.publications.get(node.glass).cloned().flatten(),
            },
        ) {
            self.bytes = self.bytes.saturating_sub(previous.bytes);
        }
        self.bytes = self.bytes.saturating_add(entry_bytes);
        // Never evict entries of the current frame while a plan may still
        // read them.
        self.evict_lru(Some(frame));
    }

    /// Releases backdrops that read the window prefix, pictures whose pane
    /// died, and pictures unused for [`KEEP`] frames; then enforces the
    /// byte budget and entry cap. Returns the entries kept.
    pub(crate) fn finish(&mut self, frame: u64) -> usize {
        self.entries.retain(|key, cached| {
            key.version.is_some()
                && cached.used.wrapping_add(KEEP) > frame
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

/// The part of the target that the run's root backdrops read: the union of
/// their input windows. `None` when no backdrop reads the window prefix.
pub(crate) fn root_input_region(run: &Run, scene: &RunScene) -> Option<Tile> {
    scene
        .glasses
        .iter()
        .filter(|glass| {
            run.elements[glass.pieces[0]]
                .plane
                .glass
                .as_ref()
                .is_some_and(|payload| reads_root(&payload.backdrop))
        })
        .flat_map(|glass| glass.inputs.iter().copied())
        .reduce(Tile::union)
}
