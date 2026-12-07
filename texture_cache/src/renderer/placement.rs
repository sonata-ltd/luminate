//! Composite placement geometry, viewport bounds, and glass-element builders.

use iced_animate::transform::{Affine, Homography, Transform};
use iced_core::{Point, Rectangle, Size, Vector};

use crate::record::{Composite, Frost, TextureRenderer};
use crate::texture_cache::TextureCache;

use super::core::Transformations;
#[cfg(feature = "wgpu")]
use super::core::whole_pixels;

/// Where a composite lands: its map to the root of the renderer and to
/// device pixels, and the rectangles it is drawn over.
#[derive(Debug, Clone, Copy)]
pub(super) struct Placed {
    /// From the texture's layout space to the renderer's root, through
    /// every inherited transformation. Projective under perspective.
    pub(super) to_root: Homography,
    /// From device pixels back to the texture's layout space.
    pub(super) to_local: Homography,
    /// The device pixels the quad covers: the bounds of its corners (of the
    /// part in front of the eye, under perspective), grown by a pixel for
    /// the outer half of its edge ramp, which reaches half a pixel past an
    /// edge whether the edge is slanted or merely falls between two pixels.
    pub(super) device: Rectangle,
    /// Under perspective, the largest `w` of `to_local` at a drawn device
    /// pixel: see [`w_limit`]. `0` for an affine map.
    pub(super) w_limit: f32,
    /// The map from the texture's layout space to device pixels, composed
    /// in `f64` from the same `f32` maps: what the read object is built
    /// from (`read::ReadMap`, D44 R2, D52.3).
    pub(super) to_device: crate::read::Map64,
}

/// `to_root`, a map into the logical pixels of the device grid a recording
/// computes in, carried into those of the texture it records into: less
/// the texture's place `grid` (device pixels) in that grid, so that where a
/// composite inside a window of a logical target is noted (the store chains
/// it through the window's own placement) is in the window's own pixels.
pub(super) fn own_logical(grid: Vector, scale_factor: f32, to_root: Homography) -> Homography {
    if grid == Vector::ZERO {
        return to_root;
    }
    let s = scale_factor.max(f32::MIN_POSITIVE);
    Homography::from(Affine::with_translation(Vector::new(
        -grid.x / s,
        -grid.y / s,
    ))) * to_root
}

/// A renderer's `grid` (whole device pixels, set from integers by
/// `enter_grid`) as the integers it was set from.
#[allow(clippy::cast_possible_truncation)] // whole numbers within `i32`
pub(super) fn grid_of(grid: Vector) -> (i32, i32) {
    (grid.x as i32, grid.y as i32)
}

/// `outer * inner` computed in `f64`, each coefficient rounded once: two
/// large translations that cancel leave the small one they meant.
fn wide_product(outer: Affine, inner: Affine) -> Affine {
    let m = outer.to_array().map(f64::from);
    let n = inner.to_array().map(f64::from);
    Affine::new(
        (m[0] * n[0] + m[2] * n[1]) as f32,
        (m[1] * n[0] + m[3] * n[1]) as f32,
        (m[0] * n[2] + m[2] * n[3]) as f32,
        (m[1] * n[2] + m[3] * n[3]) as f32,
        (m[0] * n[4] + m[2] * n[5] + m[4]) as f32,
        (m[1] * n[4] + m[3] * n[5] + m[5]) as f32,
    )
}

/// The largest `w` that `to_device`'s inverse may have at a device pixel for
/// that pixel to be drawn: the reciprocal of the cut in front of the eye
/// that clipping, bounds and hit testing make on `rect`
/// (`Homography::near_cut`). The inverse's `w` at a pixel is `1 / w` of the
/// point it finds, so a backend that draws only pixels where `0 < w ≤ limit`
/// draws exactly the clipped quad — the polygon the hit test finds points
/// in — whatever rectangle its primitive covers. `0` (no limit) for an
/// affine map, where `w` is one everywhere; never infinite, since nothing
/// non-finite reaches a backend.
fn w_limit(to_device: Homography, rect: Rectangle) -> f32 {
    if to_device.to_affine().is_some() {
        return 0.0;
    }
    (1.0 / to_device.near_cut(rect)).min(f32::MAX)
}

impl Placed {
    /// `None` when the map, or an inherited one, collapses the quad: a
    /// collapsed composite has nothing to show (CSS draws nothing under a
    /// non-invertible matrix either). `None` too when anything here comes
    /// out non-finite — a map that overflows `f32` on the quad, however
    /// finite its coefficients — or when the whole quad is behind the eye,
    /// since nothing non-finite may reach a backend; such a composite draws
    /// nothing.
    pub(super) fn new(
        inherited: &Transformations,
        scale_factor: f32,
        transform: Transform,
        bounds: Rectangle,
    ) -> Option<Self> {
        let inherited = Affine::from(inherited.current());
        let flat = transform.flatten();
        let wide_device =
            crate::read::Map64::scale(f64::from(scale_factor), f64::from(scale_factor))
                .then_after(crate::read::Map64::from_affine(inherited));

        if let Some(affine) = flat.to_affine() {
            // The 2D arithmetic, exactly as it has always been — but for
            // translations past `2^16`, which meet in `f64` (a tile far from
            // its layer's origin is composited from its own corner, inside
            // a recording moved as far the other way: see `node::draw_tile`).
            let to_root = if [inherited, affine]
                .iter()
                .any(|map| map.translation().x.abs().max(map.translation().y.abs()) > 65_536.0)
            {
                wide_product(inherited, affine)
            } else {
                inherited * affine
            };
            let to_device = Affine::with_scale(scale_factor, scale_factor) * to_root;
            let to_local = to_device.inverse()?;

            // An axis-aligned edge at x = 20.7 covers pixel 20 by 0.3, but a
            // primitive over the exact rectangle never rasterises that pixel,
            // whose centre lies outside it. Under a pixel-aligned map the
            // extra ring ramps to zero coverage and changes nothing.
            let device = to_device.bounds_of(bounds).expand(1.0);

            let finite = to_root.is_finite() && crate::geometry::is_finite(device);
            return finite.then_some(Self {
                to_root: to_root.into(),
                to_local: to_local.into(),
                device,
                w_limit: 0.0,
                to_device: wide_device.then_after(crate::read::Map64::from_affine(affine)),
            });
        }

        let to_root = Homography::from(inherited) * flat;
        let to_device = Homography::from(Affine::with_scale(scale_factor, scale_factor)) * to_root;
        let to_local = to_device.inverse()?;
        // The part of the quad in front of the eye; a cut at the eye's plane
        // reaches very far out, and the clip is applied before anything is
        // sized from this.
        let device = to_device.bounds_of(bounds).expand(1.0);
        let finite = to_root.is_finite() && crate::geometry::is_finite(device);
        finite.then_some(Self {
            to_root,
            to_local,
            device,
            w_limit: w_limit(to_device, bounds),
            to_device: wide_device.then_after(crate::read::Map64::from_homography(flat)),
        })
    }

    /// For a tile, the cut at the eye's plane the whole layer has, so that
    /// its tiles end on one line; see [`Composite`]'s `owned`.
    pub(super) fn cut_as(
        mut self,
        owned: Option<([f32; 4], Rectangle, f32)>,
        inherited: &Transformations,
        scale_factor: f32,
        transform: Transform,
    ) -> Self {
        if let Some((_, whole, _)) = owned
            && self.w_limit > 0.0
            && let Some(layer) = Self::new(inherited, scale_factor, transform, whole)
        {
            self.w_limit = layer.w_limit;
        }
        self
    }

    /// The map from device pixels to the layout space as an affine one: the
    /// map itself, or under perspective its Jacobian at the centre of the
    /// covered device rectangle — what a measure that cannot vary per pixel
    /// (the genie's frame) takes.
    pub(super) fn local_affine(&self) -> Affine {
        self.to_local
            .to_affine()
            .unwrap_or_else(|| crate::geometry::jacobian(self.to_local, self.device.center()))
    }
}

/// The part of the device rectangle `device` that `clip` (in the renderer's
/// current space) lets through and the target shows (`shown`, device
/// pixels: see `shown_device`), in device pixels and back in that space:
/// what a wgpu primitive is drawn over, as the software raster is.
///
/// Not the whole quad: `iced_wgpu` sets the render pass's viewport to a
/// primitive's bounds, and wgpu refuses a viewport larger than the device's
/// texture limit, which a composite scaled up, or flung far by a huge map,
/// exceeds on finite numbers. The projection and the mask are built for this
/// rectangle, so the pixels it covers are drawn exactly as before. `None`
/// when nothing of the quad is visible, or nothing finite results.
#[cfg(feature = "wgpu")]
pub(super) fn visible(
    inherited: &Transformations,
    scale_factor: f32,
    device: Rectangle,
    clip: Rectangle,
    shown: Rectangle,
    limit: u32,
) -> Option<(Rectangle, Rectangle)> {
    let to_device =
        Affine::with_scale(scale_factor, scale_factor) * Affine::from(inherited.current());
    let clip = to_device.bounds_of(clip);
    if !crate::geometry::is_finite(clip) {
        return None;
    }
    // On whole device pixels: the rasteriser snaps a primitive's corners to
    // its sub-pixel grid (1/256 px on the adapters measured), so a primitive
    // with a fractional corner is drawn up to 1/512 px from where its
    // projection assumes, and two primitives sharing one map (the tiles of a
    // layer, or a layer and the same layer in tiles) would read the texture
    // at points up to 1/256 px apart. A Catmull-Rom of a one-pixel pattern
    // turns that into 2 of 255. Whole pixels snap to themselves.
    let device = whole_pixels(device.intersection(&clip)?.intersection(&shown)?);
    // iced sets the scissor to `drawn · scale` with its corners ROUNDED
    // (exactly `device`: what `render` gets as its clip bounds) and the
    // VIEWPORT to it unrounded. No luminate primitive draws under that
    // viewport any more (D70: every one draws in `render`, its own pass), so
    // D66's quarter-pixel overhang — which kept an adapter that truncates a
    // fractional viewport edge from dropping a column of a draw in iced's
    // pass — is gone (D69 (c)). wgpu still validates the viewport: see
    // `viewport_safe`.
    let drawn = to_device.inverse()?.bounds_of(viewport_safe(device, limit));
    crate::geometry::is_finite(drawn).then_some((device, drawn))
}

/// D69: `device` (whole device pixels, within a target, so no side past
/// `limit`, the device's `max_texture_dimension_2d`) as the rectangle a
/// primitive's bounds are handed to iced over. iced sets the pass's
/// viewport to the bounds times the scale, unrounded, which wgpu refuses
/// wider or taller than `limit`; the round trip through the logical space
/// can land a few ulps long, so an axis whose side reaches the limit is
/// handed a quarter pixel inside it at each end (each axis on its own).
/// Every corner stays within a quarter pixel of `device`'s, so iced's
/// rounded scissor — `render`'s clip bounds — is still exactly `device`;
/// what the primitive draws never depends on the viewport (it draws in
/// `render`, D70).
#[cfg(feature = "wgpu")]
pub(super) fn viewport_safe(device: Rectangle, limit: u32) -> Rectangle {
    let limit = limit as f32;
    let inset = |side: f32| if side + 0.5 > limit { 0.25 } else { 0.0 };
    let (x, y) = (inset(device.width), inset(device.height));
    Rectangle {
        x: device.x + x,
        y: device.y + y,
        width: device.width - 2.0 * x,
        height: device.height - 2.0 * y,
    }
}

/// The independent Reader and P roles of one grouped backdrop operation.
/// Every returned element shares one block and stable identity; the empty
/// readers on P pieces prevent a split painted shape from duplicating the
/// logical pane reader.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one placement defines the ordered Reader, Picture and filtered output roles"
)]
pub(super) fn grouped_glass_elements(
    identity: crate::TextureCacheId,
    publication: &crate::glass_graph::GlassPublication,
    picture_version: u64,
    post_filter: Option<crate::record::GroupedGlassFilter>,
    root: crate::TextureCacheId,
    authored_scope: Option<crate::TextureCacheId>,
    backdrop: &crate::glass_graph::GlassBackdrop,
    source: &TextureCache,
    picture: &TextureCache,
    picture_bounds: Rectangle,
    picture_content: Rectangle,
    pane_bounds: Rectangle,
    mut composite: Composite,
    frost: &Frost,
    mirror: bool,
    opacity: f32,
    block: u32,
    reader_is_outer_content: bool,
    software_final_transform: Option<iced_animate::transform::Matrix3d>,
) -> Vec<crate::glass_graph::RunElement> {
    let transform = composite.transform.to_matrix();
    composite.warp_frame = Some(pane_bounds);
    composite.opacity = 1.0;
    // A shader backend retains the canonical live warp on the final role
    // planes. TinySkia instead supplies the approved affine stand-in here:
    // the local C/filter lattice remains unchanged, while the backdrop
    // Reader and final Reader/P/G roles share the stand-in in device space.
    let final_transform = software_final_transform.unwrap_or(transform);
    let mut final_composite = composite.clone();
    if software_final_transform.is_some() {
        final_composite.warp = crate::warp::Warp::None;
    }

    let post_filter = post_filter.map(|filter| {
        // C is stored in the layer's own pre-composite lattice. Corners are
        // the filter job's input mask; the current target clip remains a
        // destination clip on G, after the authored filter.
        let mut local = composite.clone();
        local.transform = Transform::IDENTITY;
        local.opacity = 1.0;
        local.corners = iced_core::border::Radius::default();
        local.warp = crate::warp::Warp::None;
        local.clip = None;
        local.viewport_clip = false;
        let mut local_reader = crate::ContextPlane::new(
            picture.clone(),
            pane_bounds,
            pane_bounds,
            iced_animate::transform::Matrix3d::IDENTITY,
        );
        local_reader.opacity = 1.0;
        local_reader.filter = composite.quality;
        local_reader.shape = Some(pane_bounds);
        local_reader.support = Some(crate::glass_graph::FLAT_SUPPORT);
        let local_pictures = crate::glass_graph::planes_of(
            picture,
            picture_bounds,
            picture_content,
            &local,
            iced_animate::transform::Matrix3d::IDENTITY,
            1.0,
        );

        let mut output = final_composite.clone();
        output.opacity = 1.0;
        output.corners = iced_core::border::Radius::default();
        let warped = output.warp.is_live();
        let shared_multipart = filter.parts.len() > 1;
        let output_bounds = filter
            .parts
            .iter()
            .map(|part| part.output_bounds)
            .reduce(|whole, part| whole.union(&part))
            .unwrap_or(filter.output_bounds);
        let shared_family = crate::sampling::fresh_family();
        let region_count = filter
            .parts
            .iter()
            .map(|part| part.region_index)
            .max()
            .map_or(0, |max| max + 1);
        let mut region_counts = vec![0usize; region_count];
        for part in &filter.parts {
            region_counts[part.region_index] += 1;
        }
        let region_families: Vec<u64> = (0..region_count)
            .map(|_| crate::sampling::fresh_family())
            .collect();
        let mut output_planes = Vec::with_capacity(filter.parts.len());
        let mut parts = Vec::with_capacity(filter.parts.len());
        for part in &filter.parts {
            let mut planes = crate::glass_graph::planes_of(
                picture,
                part.output_bounds,
                filter.output_content,
                &output,
                final_transform,
                1.0,
            );
            debug_assert_eq!(
                planes.len(),
                1,
                "one bounded post-C window has one output plane"
            );
            let Some(mut plane) = planes.pop() else {
                continue;
            };
            plane.sample_grid = None;
            plane.sample_only = false;
            if warped {
                // Live genie warps index into one unified warp layer.
                plane.content = output_bounds;
                plane.shape = Some(output_bounds);
                plane.window = shared_multipart.then_some((output_bounds, part.job.scale()));
                plane.sample_owned = shared_multipart.then_some([
                    part.owned.x,
                    part.owned.y,
                    part.owned.x + part.owned.width,
                    part.owned.y + part.owned.height,
                ]);
                plane.sample_family = shared_family;
            } else {
                // Each disconnected output region keeps its own tight coverage
                // and sampling family so empty transparent gaps between source
                // and distant shadows never overdraw or share a giant box.
                let region_multipart = region_counts[part.region_index] > 1;
                plane.content = part.owned;
                plane.shape = Some(part.region_bounds);
                plane.window = region_multipart.then_some((part.region_bounds, part.job.scale()));
                plane.sample_owned = region_multipart.then_some([
                    part.owned.x,
                    part.owned.y,
                    part.owned.x + part.owned.width,
                    part.owned.y + part.owned.height,
                ]);
                plane.sample_family = region_families[part.region_index];
            }
            parts.push(crate::glass_graph::GroupFilterPart {
                job: part.job.clone(),
                source_bounds: part.source_bounds,
                streamed: part.streamed,
                output: plane.clone(),
            });
            output_planes.push(plane);
        }
        // A group's live warp is authored on its border-box frame, not on
        // the allocation holding P/G (which may include reconstruction
        // gutters or member spill). Keep the output storage geometry while
        // retaining that independent semantic warp frame.
        for plane in &mut output_planes {
            if let Some(warp) = plane.warp.as_mut() {
                warp.content = pane_bounds;
            }
        }
        std::sync::Arc::new(crate::glass_graph::GroupFilter {
            filter: filter.filter,
            source_bounds: filter.source_bounds,
            output_bounds,
            output_content: filter.output_content,
            // G is placed with the same final role transform as its Reader
            // and P. On TinySkia that is the approved affine stand-in for a
            // live warp; retaining the pre-warp map here would move only the
            // post-C output while the unfiltered group already matched its
            // explicit affine counterpart.
            local_to_run: software_final_transform.unwrap_or(transform),
            local_reader,
            local_pictures,
            output_planes,
            parts,
        })
    });

    let mut reader = crate::ContextPlane::new(
        picture.clone(),
        pane_bounds,
        pane_bounds,
        software_final_transform.unwrap_or(transform),
    );
    reader.opacity = 1.0;
    reader.corners = composite.corners;
    reader.filter = composite.quality;
    reader.clip.clone_from(&composite.clip);
    reader.shape = Some(pane_bounds);
    reader.support = Some(crate::glass_graph::FLAT_SUPPORT);
    reader.op = crate::glass_graph::RunOp::Replace { opacity };
    reader.block = block;

    let payload = |reader: crate::ContextPlane, picture: Option<TextureCache>| {
        crate::glass_graph::GlassPlane {
            identity,
            root,
            authored_scope,
            backdrop: backdrop.clone(),
            reader: Box::new(reader),
            source: source.clone(),
            picture,
            post_filter: post_filter.clone(),
            picture_version,
            publication: Some(publication.clone()),
            frost: frost.clone(),
            mirror,
            filtered: None,
        }
    };

    // On a shader backend `glass.reader` is the canonical pre-warp graph
    // reader and the enclosing outer plane carries the live inverse warp.
    // TinySkia has no live inverse warp, so both Reader and outer geometry
    // use its one approved affine stand-in.
    let mut final_reader = reader.clone();
    final_reader.transform = final_transform;
    final_reader.warp = None;
    let mut outer_planes = if software_final_transform.is_some() {
        vec![final_reader]
    } else if composite.warp.is_live() {
        post_filter
            .as_ref()
            .filter(|filter| !filter.output_planes.is_empty())
            .map_or_else(
                || {
                    let mut outer = final_composite.clone();
                    outer.opacity = 1.0;
                    if post_filter.is_some() {
                        // C already contains the authored corners; G spill
                        // is not cut to them again at the final store.
                        outer.corners = iced_core::border::Radius::default();
                    }
                    crate::glass_graph::planes_of(
                        picture,
                        picture_bounds,
                        picture_content,
                        &outer,
                        final_transform,
                        1.0,
                    )
                },
                |filter| filter.output_planes.clone(),
            )
    } else {
        vec![reader.clone()]
    };
    for outer in &mut outer_planes {
        outer.block = block;
        outer.op = crate::glass_graph::RunOp::Replace { opacity };
        outer.opacity = 1.0;
        if let Some(warp) = outer.warp.as_mut() {
            warp.content = pane_bounds;
            warp.reader = Some(crate::warp::SampleReader {
                bounds: if reader_is_outer_content {
                    warp.content
                } else {
                    pane_bounds
                },
                corners: composite.corners,
            });
        }
        outer.glass = Some(payload(reader.clone(), None));
    }
    let mut elements: Vec<_> = outer_planes
        .into_iter()
        .map(|plane| crate::glass_graph::RunElement { plane, block })
        .collect();

    let empty = Rectangle::new(Point::ORIGIN, Size::ZERO);
    for mut plane in crate::glass_graph::planes_of(
        picture,
        picture_bounds,
        picture_content,
        &final_composite,
        final_transform,
        1.0,
    ) {
        if let Some(warp) = plane.warp.as_mut() {
            warp.content = pane_bounds;
        }
        plane.opacity = 1.0;
        if plane.sample_only {
            elements.push(crate::glass_graph::RunElement { plane, block });
            continue;
        }
        plane.op = crate::glass_graph::RunOp::Replace { opacity };
        plane.block = block;
        let mut empty_reader = crate::ContextPlane::new(picture.clone(), empty, empty, transform);
        empty_reader.shape = Some(empty);
        empty_reader.support = plane.support;
        empty_reader.nested_order.clone_from(&plane.nested_order);
        empty_reader.block = block;
        plane.glass = Some(payload(empty_reader, Some(picture.clone())));
        elements.push(crate::glass_graph::RunElement { plane, block });
    }
    elements
}

/// Adds storage windows of the same immutable named Reader without
/// duplicating P or its post-filter. Each clone retains the exact Reader
/// geometry/group identity; only the selected source window differs.
pub(super) fn append_grouped_reader_backdrops(
    elements: &mut Vec<crate::glass_graph::RunElement>,
    backdrops: impl IntoIterator<Item = crate::glass_graph::GlassBackdrop>,
) {
    let readers: Vec<_> = elements
        .iter()
        .filter(|element| {
            element
                .plane
                .glass
                .as_ref()
                .is_some_and(|glass| glass.picture.is_none())
        })
        .cloned()
        .collect();
    for backdrop in backdrops {
        let source = match &backdrop {
            crate::glass_graph::GlassBackdrop::Named(named) => Some(named.cache.clone()),
            crate::glass_graph::GlassBackdrop::Prepared(_)
            | crate::glass_graph::GlassBackdrop::NamedPrepared(_) => None,
            crate::glass_graph::GlassBackdrop::NamedTransparent
            | crate::glass_graph::GlassBackdrop::Root => {
                continue;
            }
        };
        for mut element in readers.iter().cloned() {
            // This is another immutable storage window of the same Reader,
            // not another pane. It remains a graph piece so named-backdrop
            // sampling can select its half-open owned domain, but final
            // group geometry is emitted only by the original Reader.
            element.plane.sample_only = true;
            let glass = element
                .plane
                .glass
                .as_mut()
                .expect("a grouped Reader clone retains its payload");
            glass.backdrop = backdrop.clone();
            if let Some(source) = &source {
                glass.source = source.clone();
            }
            elements.push(element);
        }
    }
}

// A standalone blur of a window-anchored snapshot can keep F over the
// source and its spill. The final Reader still carries the pane's exact
// transform, bounds, corners, clip and opacity. Keep the pane-sized demand
// when the source derivative would require partitioning.
pub(super) fn snapshot_blur_support(
    renderer: &impl TextureRenderer,
    sources: &[crate::node::NamedGlassSource],
    pane: Rectangle,
    transform: Transform,
    frost: &Frost,
) -> Option<Rectangle> {
    let [source] = sources else { return None };
    if renderer.recording().is_some()
        || Affine::from(renderer.transformation()) != Affine::IDENTITY
        || source.space != crate::node::NamedSourceSpace::Target
        || !frost.filter.filters().is_empty()
        || source.destination_clip.is_some()
    {
        return None;
    }
    let scale = source.filter_scale;
    let reach = crate::effect::FrostPlan::resolve(frost, scale)?.reach() as f32 / scale;
    let unit = Rectangle::with_size(Size::new(1.0, 1.0));
    let support = source.to_target.to_affine()?.bounds_of(unit).expand(reach);
    let input = support.expand(reach);
    let size = Size::new(
        (input.width * scale).ceil() as u32,
        (input.height * scale).ceil() as u32,
    );
    let texels = u64::from(size.width) * u64::from(size.height);
    (texels <= crate::glass_graph::NAMED_F_BYTE_LIMIT / 4
        && transform.to_affine()?.bounds_of(pane).is_within(&support)
        && renderer.fits(size))
    .then_some(support)
}

/// Every immutable snapshot window as one logical standalone Reader group.
/// Overlapping gutters are replacement samples of the same canonical source
/// lattice; the group identity ensures the pane is filtered and folded once.
#[allow(clippy::too_many_arguments)]
pub(super) fn frosted_live_element(
    source: crate::node::NamedGlassSource,
    root: crate::TextureCacheId,
    bounds: Rectangle,
    transform: Transform,
    opacity: f32,
    frost: &Frost,
    block: u32,
) -> crate::glass_graph::RunElement {
    let cache = source.cache.clone();
    let mut plane = crate::ContextPlane::new(cache.clone(), bounds, bounds, transform.to_matrix());
    plane.opacity = 1.0;
    plane.corners = frost.corners;
    plane.filter = source.filter;
    plane.support = Some(crate::glass_graph::FLAT_SUPPORT);
    plane.op = crate::glass_graph::RunOp::Replace { opacity };
    plane.block = block;
    let reader = Box::new(plane.clone());
    let identity = {
        use std::hash::{Hash as _, Hasher as _};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        cache.id().sort_key().hash(&mut hasher);
        [bounds.x, bounds.y, bounds.width, bounds.height]
            .map(f32::to_bits)
            .hash(&mut hasher);
        transform
            .to_matrix()
            .to_array()
            .map(f32::to_bits)
            .hash(&mut hasher);
        frost.radius.to_bits().hash(&mut hasher);
        crate::TextureCacheId::synthetic(hasher.finish())
    };
    plane.glass = Some(crate::glass_graph::GlassPlane {
        identity,
        root,
        authored_scope: None,
        backdrop: crate::glass_graph::GlassBackdrop::Named(source),
        reader,
        source: cache,
        picture: None,
        post_filter: None,
        picture_version: 0,
        publication: None,
        frost: frost.clone(),
        mirror: false,
        filtered: None,
    });
    crate::glass_graph::RunElement { plane, block }
}

#[allow(
    clippy::too_many_arguments,
    reason = "maps all snapshot glass draw parameters onto RunElements"
)]
pub(super) fn frosted_snapshot_elements(
    input: &crate::record::FrostedSnapshotInput,
    sources: Vec<crate::node::NamedGlassSource>,
    filter_support: Option<Rectangle>,
    root: crate::TextureCacheId,
    bounds: Rectangle,
    transform: Transform,
    opacity: f32,
    frost: &Frost,
    block: u32,
) -> Vec<crate::glass_graph::RunElement> {
    sources
        .into_iter()
        .enumerate()
        .map(|(index, source)| {
            let cache = source.cache.clone();
            let destination_clip = source.destination_clip.clone();
            let mut plane =
                crate::ContextPlane::new(cache.clone(), bounds, bounds, transform.to_matrix());
            plane.opacity = 1.0;
            plane.corners = frost.corners;
            plane.filter = input.quality;
            plane.support = Some(crate::glass_graph::FLAT_SUPPORT);
            plane.op = crate::glass_graph::RunOp::Replace { opacity };
            plane.block = block;
            plane.clip = destination_clip;
            let reader = if let Some(support) = filter_support {
                let mut reader = crate::ContextPlane::new(
                    cache.clone(),
                    support,
                    support,
                    iced_animate::transform::Matrix3d::IDENTITY,
                );
                reader.support = plane.support;
                Box::new(reader)
            } else {
                Box::new(plane.clone())
            };
            // Every source window is retained for one logical backdrop
            // sample. Only the first carries the pane's final Reader role;
            // the rest are data witnesses, never duplicate full-pane draws.
            plane.sample_only = index != 0;
            plane.glass = Some(crate::glass_graph::GlassPlane {
                identity: input.identity,
                root,
                authored_scope: None,
                backdrop: crate::glass_graph::GlassBackdrop::Named(source),
                reader,
                source: cache,
                picture: None,
                post_filter: None,
                picture_version: 0,
                publication: None,
                frost: frost.clone(),
                mirror: false,
                filtered: None,
            });
            crate::glass_graph::RunElement { plane, block }
        })
        .collect()
}
