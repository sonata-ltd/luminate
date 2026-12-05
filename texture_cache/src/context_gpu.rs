//! A 3D rendering context on wgpu (D71 phase 3, D80): see `context.rs` for
//! what is drawn and `shader/context.wgsl` for the two stages.
//!
//! - **Stage S** stores every plane's canonical sample per device pixel it
//!   may cover, bit-exactly (`Rgba32Uint`, `f32` bits), in a sample atlas:
//!   one plane texture bound per draw, so no binding limit caps a scene.
//! - **Stage C** values every pixel once from the CPU's plan
//!   (`context/gpu_plan.rs`, uploaded as a data texture) and the atlas,
//!   over a copy of the target (D67's destination), and stores the bytes
//!   its integer enclosure decides (finish pass GPUK). For small single-plane
//!   draws into transferable native targets, the synchronous decision reads the
//!   sample and destination directly and avoids compiling a composition shader.
//!
//! A sample depends only on its plane and pixel and is stored exactly, and
//! stage C reads every element of a pixel's tile, so how the work is cut
//! into bands or draws never changes a byte (D80's proof). When the atlas
//! for the whole context would pass the device's texture limit or
//! [`ATLAS_BUDGET`], the context is drawn in rectangular bands (spatial
//! streaming), each complete. Data textures and render targets only: no
//! storage buffers, no multisampling, no per-sample shading (the GL adapter
//! case).

#![allow(
    clippy::many_single_char_names, // rectangles' l, t, r, b and x, y
    clippy::cast_possible_wrap,     // pixel sizes far below i32::MAX
    clippy::single_match_else
)]

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use iced_core::{Rectangle, Vector};
use iced_wgpu::graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};
use iced_wgpu::wgpu;

use crate::blend::counts;
use crate::context::PreparedGpu;
use crate::context::gpu_plan::GpuPlan;

const SHADER: &str = concat!(
    include_str!("shader/context.wgsl"),
    include_str!("shader/warp.wgsl"),
    include_str!("shader/footprint.wgsl")
);

mod correction;
mod glass;
mod identity;
mod owner_rows;
pub(crate) mod shader_source;
mod single;
pub(crate) use glass::{FrozenSources, NativeFrameTiles, RootPrefix, RootStorage};

#[cfg(test)]
thread_local! {
    pub(crate) static FORCE_CPU_DECISION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(test)]
pub(crate) fn with_forced_cpu_decisions<T>(force: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_CPU_DECISION.with(|v| v.set(self.0));
        }
    }
    let _restore = Restore(FORCE_CPU_DECISION.with(|v| v.replace(force)));
    f()
}
#[cfg(test)]
mod feature_tests;
#[cfg(test)]
mod multipart_tests;
#[cfg(test)]
mod native_read_tests;
#[cfg(test)]
mod replay_tests;
#[cfg(test)]
mod warp_tests;

/// Submit an OWNED post-segment encoder. Never called from an iced
/// Primitive callback: public iced present has already finished its
/// staging belt and submitted the preceding semantic segment.
fn submit_prefix(device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) {
    let _span = crate::timing::cpu_span("correction prefix submit");
    let continuation = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("iced frame after exact pixel decision"),
    });
    let prefix = std::mem::replace(encoder, continuation);
    queue.submit(Some(prefix.finish()));
    segment_stats(|s| s.submissions += 1);
}

/// Complete host-side costs of the semantic segment path, including waits.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SegmentStats {
    pub(crate) segments: u64,
    pub(crate) presents: u64,
    pub(crate) submissions: u64,
    pub(crate) readbacks: u64,
    pub(crate) wait_ns: u64,
    pub(crate) sample_preparations: u64,
    pub(crate) sample_vertices: u64,
    pub(crate) scope_companions: u64,
    pub(crate) scope_bounded_companions: u64,
    pub(crate) scope_native_replays: u64,
    pub(crate) scope_native_tile_copies: u64,
}

thread_local! {
    static SEGMENT_STATS: std::cell::Cell<SegmentStats> = const { std::cell::Cell::new(SegmentStats {
        segments: 0, presents: 0, submissions: 0, readbacks: 0, wait_ns: 0,
        sample_preparations: 0, sample_vertices: 0,
        scope_companions: 0, scope_bounded_companions: 0, scope_native_replays: 0, scope_native_tile_copies: 0,
    }) };
}

pub(crate) fn segment_stats(f: impl FnOnce(&mut SegmentStats)) {
    SEGMENT_STATS.with(|cell| {
        let mut stats = cell.get();
        f(&mut stats);
        cell.set(stats);
    });
}

pub(crate) fn segment_metrics() -> SegmentStats {
    SEGMENT_STATS.with(std::cell::Cell::get)
}

struct Pending {
    corrector: correction::Corrector,
    primitive: ContextPrimitive,
    drawn: Arc<Drawn>,
    band: usize,
    target: wgpu::TextureView,
    clip: Rectangle<u32>,
}

struct ActiveBand {
    edges: Option<identity::Edges>,
    transferable: bool,
    index: usize,
    total: usize,
    pending: Vec<Pending>,
    // Held across iced's per-present pipeline trim until the next spatial band.
    prepared: Option<(u64, Arc<Drawn>)>,
}

impl ActiveBand {
    /// Complete this semantic segment before any later draw can read it.
    fn finish(&mut self) {
        assert!(
            self.pending.len() + usize::from(self.edges.is_some()) <= 1,
            "each context has its own semantic segment"
        );
        if let Some(edges) = self.edges.take() {
            edges.finish();
        }
        for pending in self.pending.drain(..) {
            pending.corrector.finish(
                &pending.primitive,
                &pending.drawn,
                &pending.drawn.bands[pending.band],
                &pending.target,
                pending.clip,
            );
        }
    }
}

thread_local! {
    static ACTIVE_BAND: std::cell::RefCell<Vec<ActiveBand>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Render one semantic segment, completing its spatial bands in order.
/// The source views are retained by the primitive; output bands are
/// disjoint. A later band reads only its untouched destination pixels.
pub(crate) fn present_segment(
    renderer: &mut iced_wgpu::Renderer,
    clear: Option<iced_core::Color>,
    target: &wgpu::TextureView,
    viewport: &Viewport,
) {
    let _span = crate::timing::cpu_span("context segment present plus correction");
    segment_stats(|s| s.segments += 1);
    let mut clear = clear;
    for_each_band(target, || {
        {
            let _span = crate::timing::cpu_span("stock segment prepare encode submit");
            renderer.present(clear.take(), target.texture().format(), target, viewport);
        }
        segment_stats(|s| {
            s.presents += 1;
            s.submissions += 1;
        });
    });
}

fn for_each_band(target: &wgpu::TextureView, mut present: impl FnMut()) {
    let mut band = ActiveBand {
        edges: None,
        index: 0,
        transferable: identity::transferable(target.texture()),
        total: 0,
        pending: Vec::new(),
        prepared: None,
    };
    loop {
        ACTIVE_BAND.with(|active| active.borrow_mut().push(band));
        present();
        band = ACTIVE_BAND.with(|active| active.borrow_mut().pop().expect("active segment"));
        band.finish();
        band.index += 1;
        if band.index >= band.total {
            break;
        }
    }
}

/// Texels of the sample atlas at most (16 bytes each): spatial streaming
/// past it.
const ATLAS_BUDGET: u64 = 4 << 20;

/// What a plane's samples are shaded with (`context.wgsl`'s `Plane`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct PlaneParams {
    u: [f32; 4],
    v: [f32; 4],
    w: [f32; 4],
    bounds: [f32; 4],
    extra: [f32; 4],
    window: [f32; 4],
    per_unit: [f32; 4],
    family: [u32; 4],
    owned: [f32; 4],
    warp: crate::warp::SampleUniform,
    reader: crate::warp::ReaderUniform,
    colour_read: [[f32; 4]; 4],
    colour_grid: [f32; 4],
    /// R2-F-only device raster origin, then enabled/native-read flags.
    snapshot_area: [f32; 4],
}

impl PlaneParams {
    /// At unit scale the `ReadMap` copy flag certifies identity rows and integer
    /// anchors. All three reconstruction filters select the texel if its
    /// centre is inside the shading box and f32 retains the half pixel.
    fn contains_identity_centres(&self, plan: &GpuPlan) -> bool {
        self.w[3] == 2.0
            && (0..2).all(|axis| {
                let origin = i64::from(plan.origin[axis]);
                let end = origin + i64::from(plan.size[axis]);
                let anchor = [self.u[3], self.v[3]][axis] as i64;
                let local = origin - anchor;
                let limit = end - anchor;
                let first = local + self.bounds[axis] as i64;
                let stop = limit + self.bounds[axis] as i64;
                [origin, end, local, limit, first, stop]
                    .into_iter()
                    .all(|v| (-(1 << 22)..(1 << 22)).contains(&v))
                    && first >= self.per_unit[axis + 2] as i64
                    && stop <= (self.per_unit[axis + 2] + self.window[axis + 2]) as i64
            })
    }

    pub(crate) fn enable_snapshot_geometry(&mut self) {
        self.snapshot_area[2] = -1.0;
    }
    fn family(&self) -> u64 {
        u64::from(self.family[0]) | (u64::from(self.family[1]) << 32)
    }

    fn read(&self) -> crate::sampling::WindowRead {
        crate::sampling::WindowRead {
            read: crate::read::ReadMap::from_uniform([self.u, self.v, self.w, self.bounds]),
            grid: (self.per_unit[0], self.per_unit[1]),
            offset: (self.window[0] as i64, self.window[1] as i64),
            domain: (self.per_unit[2] as i64, self.per_unit[3] as i64),
            owned: self.owned,
        }
    }

    /// The allocation-independent primary texture map carried by this
    /// sample. Final retained F/G roles reuse it for every physical window
    /// and for R4 level selection.
    pub(crate) fn source_read(&self) -> crate::read::ReadMap {
        crate::read::ReadMap::from_uniform([self.u, self.v, self.w, self.bounds])
    }

    pub(crate) fn footprint_mapping(&self) -> crate::snapshot_footprint_gpu::Mapping {
        crate::snapshot_footprint_gpu::Mapping {
            domain: [
                self.per_unit[2],
                self.per_unit[3],
                self.per_unit[0],
                self.per_unit[1],
            ],
            warp: self.warp,
            colour_read: self.colour_read,
            colour_grid: self.colour_grid,
            flags: [
                u32::from(self.warp.phases[0] > 0.0 || self.warp.phases[1] > 0.0),
                u32::from(self.family[3] != 0),
                self.extra[3] as u32,
                0,
            ],
        }
    }

    /// Replace only the primary coordinate map. Window offsets, ownership,
    /// reconstruction quality and group identity remain part-local.
    pub(crate) fn set_source_read(&mut self, read: crate::read::ReadMap) {
        let [u, v, w, bounds] = read.uniform();
        self.u = u;
        self.v = v;
        self.w = w;
        self.bounds = bounds;
    }
}

const PARAMS_SIZE: u64 = std::mem::size_of::<PlaneParams>() as u64;

/// Stage C's uniform (`context.wgsl`'s `Compose`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ComposeParams {
    origin: [i32; 2],
    size: [u32; 2],
    tiles_x: u32,
    data_shifts: u32,
    tiles_at: u32,
    entries_at: u32,
    lines_at: u32,
    orders_at: u32,
    records_at: u32,
    regions_at: u32,
    members_at: u32,
    elements_at: u32,
    flags: u32,
    marker: u32,
}

const COMPOSE_SIZE: u64 = std::mem::size_of::<ComposeParams>() as u64;

/// Stage C's report: the undecided pixels' count, and three spare words.
const REPORT_SIZE: u64 = 16;

static NEXT: AtomicU64 = AtomicU64::new(0);

type SnapshotAreaViews = (Arc<wgpu::TextureView>, Option<Arc<wgpu::TextureView>>);
type SampleRegion = (usize, [u32; 4]);

/// One 3D rendering context drawn into the frame.
#[derive(Debug, Clone)]
pub(crate) struct ContextPrimitive {
    id: u64,
    /// Per plane: its texture, and what it is shaded with.
    planes: Vec<Option<(Arc<wgpu::TextureView>, PlaneParams)>>,
    /// Per plane, the native encoded R2-F-only device raster. D43 continues
    /// to use `planes` exactly.
    snapshot_areas: Vec<Option<SnapshotAreaViews>>,
    /// Independent filtered F stream for glass with its own picture P.
    /// P and F remain separate exact canonical operands until composition.
    backdrops: Shaded,
    /// What stage C reads, in device-grid pixels.
    plan: Arc<GpuPlan>,
    /// Per source plane, including the exact authored f32 opacity bits.
    ops: Vec<crate::runs::RunOp>,
    groups: Vec<Option<crate::coverage::run::Group>>,
    marker: Option<usize>,
    /// The device-grid pixels the context covers.
    device: Rectangle,
    /// The target's first pixel in the device grid (`in_grid`).
    grid: Vector,
    /// Blended by fixed function (`testing::fixed_function_blend`).
    fixed: bool,
    scope_over_target: bool,
    scope_underlay: Option<Arc<wgpu::TextureView>>,
    /// `testing::context_atlas_budget` on the thread that drew it (`0`: the
    /// default budget).
    budget: u64,
    /// `testing::mark_undecided_context_pixels` on the thread that drew it.
    mark: bool,
    force_cpu: bool,
    #[cfg(test)]
    general_pipelines: bool,
}

/// Per plane: its texture and what it is shaded with, or `None` when it
/// has no texture (or no finite map): it then shows nothing and hides
/// nothing.
pub(crate) type Shaded = Vec<Option<(Arc<wgpu::TextureView>, PlaneParams)>>;

fn with_read_encoding(
    sample: Option<(Arc<wgpu::TextureView>, PlaneParams)>,
    encoded: bool,
) -> Option<(Arc<wgpu::TextureView>, PlaneParams)> {
    sample.map(|(view, mut params)| {
        params.extra[2] = if encoded { 1. } else { 0. };
        (view, params)
    })
}

pub(crate) fn lattice_read_sample(
    read: crate::stored_view::ReadView,
    region: crate::glass_graph::Tile,
) -> Option<(Arc<wgpu::TextureView>, PlaneParams)> {
    let (view, encoded) = read.into_parts();
    with_read_encoding(lattice_sample(view, region), encoded)
}

#[cfg(test)]
pub(crate) fn lattice_read_sample_for_role(
    read: crate::stored_view::ReadView,
    region: crate::glass_graph::Tile,
    role: &crate::ContextPlane,
    to_device: iced_animate::transform::Affine,
    canonical: Option<&(Arc<wgpu::TextureView>, PlaneParams)>,
) -> Option<(Arc<wgpu::TextureView>, PlaneParams)> {
    let (view, encoded) = read.into_parts();
    with_read_encoding(
        lattice_sample_for_role(view, region, role, to_device, canonical),
        encoded,
    )
}

/// One semantic F lattice, stored in overlapping allocations. `owned`
/// rectangles partition `full`; `storage` includes the reconstruction halo.
/// The returned samples have one family and preserve input part order.
/// Geometry/witnesses remain the caller's canonical semantic role.
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "keep shared ownership and per-window sample rules together"
)]
pub(crate) fn multipart_lattice_read_samples(
    parts: Vec<(
        crate::stored_view::ReadView,
        crate::glass_graph::Tile,
        crate::glass_graph::Tile,
    )>,
    full: crate::glass_graph::Tile,
    lattice_to_target: crate::read::Map64,
    role: &crate::ContextPlane,
    to_device: iced_animate::transform::Affine,
    canonical: Option<&PlaneParams>,
) -> Option<(u64, Shaded)> {
    use crate::read::{Map64, ReadMap};
    let width = i64::from(full.x1) - i64::from(full.x0);
    let height = i64::from(full.y1) - i64::from(full.y0);
    if width <= 0 || height <= 0 || parts.is_empty() {
        return None;
    }
    let exact = |v: i64| {
        assert!(
            v.abs() <= (1 << 24),
            "F lattice address exceeds exact shader integer range"
        );
        v as f32
    };
    let size = iced_core::Size::new(exact(width), exact(height));
    let full_map =
        lattice_to_target.then_after(Map64::translate(f64::from(full.x0), f64::from(full.y0)));
    // A warped role requires its own frozen canonical source. Never infer
    // that source frame from the allocation of the resolved F picture.
    if role.warp.is_some() && canonical.is_none() {
        return None;
    }
    // Preserve the role's canonical clamp even at a zero-motion endpoint:
    // the legacy dual-map reader still applies that clamp before F mapping.
    let common = if role.warp.is_some() {
        let mut params = *canonical?;
        let grid_from_f = role_device_from_grid(role, to_device, &params)
            .inverse()?
            .then_after(full_map);
        params.colour_read = ReadMap::new(
            grid_from_f,
            Rectangle::with_size(size),
            (size.width, size.height),
        )?
        .uniform();
        params.colour_grid = [size.width, size.height, 0.0, 0.0];
        // Unlike legacy window-local dual maps, mode 2 uses the full F
        // lattice and subtracts allocation offsets only from integer taps.
        params.family[3] = 2;
        params.extra[1] = 0.0;
        params.extra[3] = crate::FilterQuality::Bilinear.shader_mode();
        params
    } else {
        let [u, v, w, bounds] = multipart_lattice_read_map(full, lattice_to_target)?.uniform();
        PlaneParams {
            u,
            v,
            w,
            bounds,
            extra: [1., 0., 0., crate::FilterQuality::Bilinear.shader_mode()],
            window: [0.; 4],
            per_unit: [size.width, size.height, 0., 0.],
            family: [0; 4],
            owned: [0.; 4],
            warp: bytemuck::Zeroable::zeroed(),
            reader: bytemuck::Zeroable::zeroed(),
            colour_read: [[0.; 4]; 4],
            colour_grid: [0.; 4],
            snapshot_area: [0.; 4],
        }
    };
    let family = crate::sampling::fresh_family();
    let relative = |x: i32, origin: i32| exact(i64::from(x) - i64::from(origin));
    let mut samples = Vec::with_capacity(parts.len());
    for (read, storage, owned) in parts {
        assert!(
            owned.x0 >= full.x0
                && owned.y0 >= full.y0
                && owned.x1 <= full.x1
                && owned.y1 <= full.y1
                && owned.x0 < owned.x1
                && owned.y0 < owned.y1,
            "F ownership must lie in its semantic lattice"
        );
        assert!(
            storage.x0 <= owned.x0
                && storage.y0 <= owned.y0
                && storage.x1 >= owned.x1
                && storage.y1 >= owned.y1,
            "F allocation must contain its owned region and kernel halo"
        );
        assert!(
            i64::from(storage.x0) <= (i64::from(owned.x0) - 1).max(i64::from(full.x0))
                && i64::from(storage.y0) <= (i64::from(owned.y0) - 1).max(i64::from(full.y0))
                && i64::from(storage.x1) >= (i64::from(owned.x1) + 1).min(i64::from(full.x1))
                && i64::from(storage.y1) >= (i64::from(owned.y1) + 1).min(i64::from(full.y1)),
            "F bilinear allocation is missing a cross-window kernel tap"
        );
        let (view, encoded) = read.into_parts();
        assert_eq!(
            i64::from(view.texture().width()),
            i64::from(storage.x1) - i64::from(storage.x0)
        );
        assert_eq!(
            i64::from(view.texture().height()),
            i64::from(storage.y1) - i64::from(storage.y0)
        );
        let mut params = common;
        params.family[0] = family as u32;
        params.family[1] = (family >> 32) as u32;
        params.window = [
            relative(storage.x0, full.x0),
            relative(storage.y0, full.y0),
            common.per_unit[0],
            common.per_unit[1],
        ];
        params.owned = [
            relative(owned.x0, full.x0),
            relative(owned.y0, full.y0),
            relative(owned.x1, full.x0),
            relative(owned.y1, full.y0),
        ];
        samples.push(with_read_encoding(Some((view, params)), encoded));
    }
    Some((family, samples))
}

/// The canonical target-pixel to local-F read shared by every physical F
/// window. R4 consumes this exact object for footprint selection; allocation
/// offsets enter only integer texel addressing in the sample family.
pub(crate) fn multipart_lattice_read_map(
    full: crate::glass_graph::Tile,
    lattice_to_target: crate::read::Map64,
) -> Option<crate::read::ReadMap> {
    let width = i64::from(full.x1) - i64::from(full.x0);
    let height = i64::from(full.y1) - i64::from(full.y0);
    if width <= 0 || height <= 0 {
        return None;
    }
    let width = width as f32;
    let height = height as f32;
    if !(width.is_finite() && height.is_finite()) {
        return None;
    }
    let full_map = lattice_to_target.then_after(crate::read::Map64::translate(
        f64::from(full.x0),
        f64::from(full.y0),
    ));
    crate::read::ReadMap::new(
        full_map,
        iced_core::Rectangle::with_size(iced_core::Size::new(width, height)),
        (width, height),
    )
}

/// Independent device-lattice sample map for a resolved filtered picture.
/// Geometry is supplied separately; a pane's box never changes this map.
pub(crate) fn lattice_sample(
    view: Arc<wgpu::TextureView>,
    region: crate::glass_graph::Tile,
) -> Option<(Arc<wgpu::TextureView>, PlaneParams)> {
    if region.x1 <= region.x0 || region.y1 <= region.y0 {
        return None;
    }
    let size = iced_core::Size::new(
        u32::try_from(region.x1 - region.x0).ok()?,
        u32::try_from(region.y1 - region.y0).ok()?,
    );
    mapped_lattice_sample(
        view,
        crate::read::Map64::translate(f64::from(region.x0), f64::from(region.y0)),
        size,
    )
}

/// F remains an independent device lattice. Its warped Reader's canonical
/// map supplies geometry and membership; a second `ReadMap` carries that
/// inverse-warp source coordinate into F without changing either frame.
#[cfg(test)]
pub(crate) fn lattice_sample_for_role(
    view: Arc<wgpu::TextureView>,
    region: crate::glass_graph::Tile,
    role: &crate::ContextPlane,
    to_device: iced_animate::transform::Affine,
    canonical: Option<&(Arc<wgpu::TextureView>, PlaneParams)>,
) -> Option<(Arc<wgpu::TextureView>, PlaneParams)> {
    if role.warp.is_none() {
        return lattice_sample(view, region);
    }
    let (_, mut params) = canonical.cloned()?;
    let width = region.x1.checked_sub(region.x0)?;
    let height = region.y1.checked_sub(region.y0)?;
    if width <= 0 || height <= 0 {
        return None;
    }
    let device_from_grid = role_device_from_grid(role, to_device, &params);
    let grid_from_f = device_from_grid
        .inverse()?
        .then_after(crate::read::Map64::translate(
            f64::from(region.x0),
            f64::from(region.y0),
        ));
    let size = iced_core::Size::new(width as f32, height as f32);
    let read = crate::read::ReadMap::new(
        grid_from_f,
        Rectangle::with_size(size),
        (size.width, size.height),
    )?;
    params.colour_read = read.uniform();
    params.colour_grid = [size.width, size.height, 0.0, 0.0];
    params.family[3] = 1;
    params.extra[1] = 0.0;
    params.extra[3] = crate::FilterQuality::Bilinear.shader_mode();
    Some((view, params))
}

fn role_device_from_grid(
    role: &crate::ContextPlane,
    to_device: iced_animate::transform::Affine,
    params: &PlaneParams,
) -> crate::read::Map64 {
    let layer = role.layer();
    let local_from_grid = if let Some(grid) = role.sample_grid {
        crate::read::Map64::translate(f64::from(grid.origin.x), f64::from(grid.origin.y))
            .then_after(crate::read::Map64::scale(
                1.0 / f64::from(grid.scale),
                1.0 / f64::from(grid.scale),
            ))
    } else {
        crate::read::Map64::translate(f64::from(layer.x), f64::from(layer.y))
            .then_after(crate::read::Map64::scale(
                f64::from(layer.width) / f64::from(params.per_unit[0]),
                f64::from(layer.height) / f64::from(params.per_unit[1]),
            ))
            .then_after(crate::read::Map64::translate(
                -f64::from(params.per_unit[2]),
                -f64::from(params.per_unit[3]),
            ))
    };
    crate::read::Map64::from_affine(to_device)
        .then_after(crate::read::Map64::from_homography(
            role.transform.flatten(),
        ))
        .then_after(local_from_grid)
}

/// Canonical role sampling geometry, independent of any storage allocation.
/// `texels` is the explicit complete semantic source grid, never a part size.
#[allow(
    clippy::too_many_lines,
    reason = "one complete `PlaneParams` construction"
)]
pub(crate) fn canonical_role_params(
    plane: &crate::ContextPlane,
    to_device: iced_animate::transform::Affine,
    texels: iced_core::Size<u32>,
) -> Option<PlaneParams> {
    let read = crate::sampling::WindowRead::new(plane, to_device, texels)?;
    for coordinate in [read.offset.0, read.offset.1, read.domain.0, read.domain.1] {
        assert!(
            i32::try_from(coordinate).is_ok() && coordinate as f32 as i64 == coordinate,
            "source grid exceeds exact GPU integer address capacity"
        );
    }
    let [u, v, w, bounds] = read.read.uniform();
    let ramp = plane.warp.map(|_| {
        let map = iced_animate::transform::Homography::from(to_device) * plane.transform.flatten();
        let inverse = map.inverse().expect("a canonical warp read is invertible");
        let local = inverse.to_affine().unwrap_or_else(|| {
            crate::geometry::jacobian(inverse, map.bounds_of(plane.layer()).expand(1.0).center())
        });
        let (x, y) = crate::geometry::edge_scale(local);
        x.min(y)
    });
    let params = PlaneParams {
        u,
        v,
        w,
        bounds,
        extra: [
            match plane.op {
                crate::runs::RunOp::Over => plane.opacity.clamp(0.0, 1.0),
                crate::runs::RunOp::Replace { .. } => 1.0,
            },
            // D72 (`context.wgsl` `fs_sample`).
            if plane.warp.is_none()
                && matches!(plane.op, crate::runs::RunOp::Over)
                && crate::runs::identity_element(plane, to_device, texels)
            {
                1.0
            } else {
                0.0
            },
            0.0,
            plane.filter.shader_mode(),
        ],
        window: [
            read.offset.0 as f32,
            read.offset.1 as f32,
            read.grid.0,
            read.grid.1,
        ],
        per_unit: [
            read.grid.0,
            read.grid.1,
            read.domain.0 as f32,
            read.domain.1 as f32,
        ],
        family: [
            plane.sample_family as u32,
            (plane.sample_family >> 32) as u32,
            0,
            0,
        ],
        owned: read.owned,
        warp: plane.warp.map_or_else(bytemuck::Zeroable::zeroed, |warp| {
            // Same frame scale as the legacy whole-picture warp:
            // inverse map, or its Jacobian at the whole projected
            // rectangle's centre. Storage windows never choose it.
            let map =
                iced_animate::transform::Homography::from(to_device) * plane.transform.flatten();
            let inverse = map.inverse().expect("a canonical warp read is invertible");
            let local = inverse.to_affine().unwrap_or_else(|| {
                crate::geometry::jacobian(
                    inverse,
                    map.bounds_of(plane.layer()).expand(1.0).center(),
                )
            });
            let (x, y) = crate::geometry::edge_scale(local);
            crate::composite::Frame::new(plane.layer(), warp.content, warp.corners, x.min(y))
                .warp_uniform(warp.warp)
        }),
        reader: plane.warp.map_or_else(bytemuck::Zeroable::zeroed, |warp| {
            crate::composite::Frame::reader_uniform(plane.layer(), warp, ramp.expect("warp ramp"))
        }),
        colour_read: [[0.0; 4]; 4],
        colour_grid: [0.0; 4],
        snapshot_area: [
            0.0,
            0.0,
            if plane.snapshot.is_some() { -1.0 } else { 0.0 },
            0.0,
        ],
    };
    let finite = [
        params.u,
        params.v,
        params.w,
        params.bounds,
        params.extra,
        params.window,
        params.per_unit,
        params.warp.phases,
        params.warp.curve,
        params.warp.extent,
        params.warp.inset_span,
        params.warp.radius,
        params.reader.bounds,
        params.reader.rows,
        params.reader.radius,
        params.owned,
    ]
    .iter()
    .flatten()
    .all(|value| value.is_finite());
    finite.then_some(params)
}

/// Target→local-output map for one retained post-filter job. Its `bounds`
/// and `texels` describe the complete job, even when that job is physically
/// split again. `shape` describes coverage of the complete authored G and
/// supplies its near plane; it must not stretch this job across other jobs.
pub(crate) fn semantic_role_read(
    role: &crate::ContextPlane,
    to_device: iced_animate::transform::Affine,
    texels: iced_core::Size<u32>,
) -> Option<crate::read::ReadMap> {
    let mut semantic = role.clone();
    if semantic.shape.is_some() {
        semantic.window = None;
        semantic.sample_grid = None;
        semantic.sample_owned = None;
        semantic.sample_only = false;
    }
    canonical_role_params(&semantic, to_device, texels).map(|params| params.source_read())
}

/// An independent retained lattice drawn through `to_device`. This is the
/// same canonical [`ReadMap`](crate::read::ReadMap) construction as an
/// ordinary plane, but its geometry is supplied separately by the grouped
/// evaluator. It is used when an exclusion-keyed F texture is sampled into
/// the layer-local intentional C store.
pub(crate) fn mapped_lattice_sample(
    view: Arc<wgpu::TextureView>,
    to_device: crate::read::Map64,
    size: iced_core::Size<u32>,
) -> Option<(Arc<wgpu::TextureView>, PlaneParams)> {
    if size.width == 0 || size.height == 0 {
        return None;
    }
    let layer = Rectangle::with_size(iced_core::Size::new(size.width as f32, size.height as f32));
    let read = crate::read::ReadMap::new(to_device, layer, (layer.width, layer.height))?;
    let [u, v, w, bounds] = read.uniform();
    Some((
        view,
        PlaneParams {
            u,
            v,
            w,
            bounds,
            extra: [1., 0., 0., 1.],
            window: [0.; 4],
            per_unit: [layer.width, layer.height, 0., 0.],
            family: [0; 4],
            owned: [0., 0., layer.width, layer.height],
            warp: bytemuck::Zeroable::zeroed(),
            reader: bytemuck::Zeroable::zeroed(),
            colour_read: [[0.0; 4]; 4],
            colour_grid: [0.0; 4],
            snapshot_area: [0.0; 4],
        },
    ))
}

/// Evaluate retained exact geometry over an already initialised target.
/// `grid` is the global reader/device coordinate of target texel (0,0).
/// A marker's source is None and its dummy operation is ignored.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_retained(
    renderer: &mut iced_wgpu::Renderer,
    context: crate::context::certified::Context,
    ops: Vec<crate::runs::RunOp>,
    samples: Shaded,
    marker: Option<usize>,
    region: crate::glass_graph::Tile,
    grid: [i32; 2],
    target: &wgpu::TextureView,
) {
    render_retained_with_backdrops(
        renderer,
        context,
        ops,
        samples,
        Vec::new(),
        Vec::new(),
        marker,
        region,
        grid,
        target,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_retained_with_backdrops(
    renderer: &mut iced_wgpu::Renderer,
    context: crate::context::certified::Context,
    ops: Vec<crate::runs::RunOp>,
    samples: Shaded,
    backdrops: Shaded,
    snapshot_areas: Vec<Option<(crate::stored_view::ReadView, (i32, i32))>>,
    marker: Option<usize>,
    region: crate::glass_graph::Tile,
    grid: [i32; 2],
    target: &wgpu::TextureView,
) {
    render_roles(
        renderer,
        context,
        ops,
        samples,
        backdrops,
        snapshot_areas,
        Vec::new(),
        false,
        None,
        marker,
        region,
        grid,
        target,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_retained_with_snapshot_areas(
    renderer: &mut iced_wgpu::Renderer,
    context: crate::context::certified::Context,
    ops: Vec<crate::runs::RunOp>,
    samples: Shaded,
    snapshot_areas: Vec<Option<(crate::stored_view::ReadView, (i32, i32))>>,
    marker: Option<usize>,
    region: crate::glass_graph::Tile,
    grid: [i32; 2],
    target: &wgpu::TextureView,
) {
    render_roles(
        renderer,
        context,
        ops,
        samples,
        Vec::new(),
        snapshot_areas,
        Vec::new(),
        false,
        None,
        marker,
        region,
        grid,
        target,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_retained_grouped(
    renderer: &mut iced_wgpu::Renderer,
    context: crate::context::certified::Context,
    ops: Vec<crate::runs::RunOp>,
    samples: Shaded,
    groups: Vec<Option<crate::coverage::run::Group>>,
    marker: Option<usize>,
    region: crate::glass_graph::Tile,
    grid: [i32; 2],
    target: &wgpu::TextureView,
) {
    render_retained_grouped_with_snapshot_areas(
        renderer,
        context,
        ops,
        samples,
        Vec::new(),
        groups,
        false,
        None,
        marker,
        region,
        grid,
        target,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_retained_grouped_with_snapshot_areas(
    renderer: &mut iced_wgpu::Renderer,
    context: crate::context::certified::Context,
    ops: Vec<crate::runs::RunOp>,
    samples: Shaded,
    snapshot_areas: Vec<Option<(crate::stored_view::ReadView, (i32, i32))>>,
    groups: Vec<Option<crate::coverage::run::Group>>,
    scope_over_target: bool,
    scope_underlay: Option<Arc<wgpu::TextureView>>,
    marker: Option<usize>,
    region: crate::glass_graph::Tile,
    grid: [i32; 2],
    target: &wgpu::TextureView,
) {
    use crate::coverage::run::{ElementOp, RunElement, validate_groups};

    assert_eq!(groups.len(), samples.len());
    let elements: Vec<_> = context
        .elements
        .iter()
        .map(|e| RunElement {
            footprint: &e.footprint,
            block: e.block,
            op: ElementOp::Over,
        })
        .collect();
    let paintings: Vec<_> = context.elements.iter().map(|e| e.painting).collect();
    let element_groups: Vec<_> = context
        .elements
        .iter()
        .map(|e| groups[e.plane].clone())
        .collect();
    validate_groups(&elements, &paintings, &element_groups, region.x0, region.y0)
        .unwrap_or_else(|error| crate::coverage::undecided(error));
    render_roles(
        renderer,
        context,
        ops,
        samples,
        Vec::new(),
        snapshot_areas,
        groups,
        scope_over_target,
        scope_underlay,
        marker,
        region,
        grid,
        target,
    );
}

#[allow(clippy::too_many_arguments)]
fn render_roles(
    renderer: &mut iced_wgpu::Renderer,
    context: crate::context::certified::Context,
    ops: Vec<crate::runs::RunOp>,
    samples: Shaded,
    backdrops: Shaded,
    snapshot_areas: Vec<Option<(crate::stored_view::ReadView, (i32, i32))>>,
    groups: Vec<Option<crate::coverage::run::Group>>,
    scope_over_target: bool,
    scope_underlay: Option<Arc<wgpu::TextureView>>,
    marker: Option<usize>,
    region: crate::glass_graph::Tile,
    grid: [i32; 2],
    target: &wgpu::TextureView,
) {
    use iced_core::Renderer as _;
    use iced_wgpu::primitive::Renderer as _;
    let size = [
        u32::try_from(region.x1 - region.x0).expect("positive reader width"),
        u32::try_from(region.y1 - region.y0).expect("positive reader height"),
    ];
    let prepared = PreparedGpu {
        device: Rectangle {
            x: region.x0 as f32,
            y: region.y0 as f32,
            width: size[0] as f32,
            height: size[1] as f32,
        },
        plan: Arc::new(crate::context::gpu_plan::build(
            &context,
            [region.x0, region.y0],
            size,
        )),
        ops,
        marker,
    };
    drop(context);
    let target_size = iced_core::Size::new(target.texture().width(), target.texture().height());
    let bounds = Rectangle::with_size(iced_core::Size::new(
        target_size.width as f32,
        target_size.height as f32,
    ));
    renderer.reset(bounds);
    let mut primitive = ContextPrimitive::new(&prepared, samples)
        .with_snapshot_areas(snapshot_areas)
        .with_backdrops(backdrops)
        .with_groups(groups)
        .in_grid(Vector::new(grid[0] as f32, grid[1] as f32));
    assert!(scope_underlay.is_none() || !scope_over_target);
    primitive.scope_over_target = scope_over_target;
    primitive.scope_underlay = scope_underlay;
    if scope_over_target || primitive.scope_underlay.is_some() {
        primitive.fixed = false;
    }
    renderer.draw_primitive(bounds, primitive);
    let viewport = Viewport::with_physical_size(target_size, 1.0);
    present_segment(renderer, None, target, &viewport);
}

impl ContextPrimitive {
    pub(crate) fn shading_reads(
        planes: &[crate::ContextPlane],
        to_device: iced_animate::transform::Affine,
        reads: Vec<Option<(crate::stored_view::ReadView, iced_core::Size<u32>)>>,
    ) -> Shaded {
        let mut encodings = Vec::with_capacity(reads.len());
        let views = reads
            .into_iter()
            .map(|read| {
                let encoded = read.map(|(read, size)| {
                    let (view, encoded) = read.into_parts();
                    (view, size, encoded)
                });
                encodings.push(encoded.as_ref().is_some_and(|(_, _, encoded)| *encoded));
                encoded.map(|(view, size, _)| (view, size))
            })
            .collect();
        Self::shading(planes, to_device, views)
            .into_iter()
            .zip(encodings)
            .map(|(sample, encoded)| with_read_encoding(sample, encoded))
            .collect()
    }

    fn pipeline_features(&self) -> (usize, usize) {
        let history = if self.scope_underlay.is_some() {
            shader_source::COMPOSE_SCOPE_HISTORY
        } else {
            0
        };
        #[cfg(test)]
        if self.general_pipelines {
            return (shader_source::SAMPLE_GENERAL, 15 | history);
        }
        let mut sample_features = 0;
        for (_, params) in self.planes.iter().chain(&self.backdrops).flatten() {
            if params.extra[2] == 0.0 {
                sample_features |= 4;
            }
            // Geometry-only AREA (negative z), a prepared secondary area
            // raster, and either dual colour-map mode all need the general
            // read route. Include regular samples and independent F reads.
            if params.snapshot_area[2] != 0.0 || params.family[3] != 0 {
                sample_features |= shader_source::SAMPLE_AUXILIARY;
            }
            if params.warp.phases[0] > 0.0 || params.warp.phases[1] > 0.0 {
                sample_features |= 1;
            }
            // The exact predicates at read_point and the dual colour-read
            // division site, evaluated on their actual captured uniforms.
            // A warp's independent nonlinear evaluator is not altered.
            let affine = |h: &[f32; 4]| h[0] == 0.0 && h[1] == 0.0 && h[2] == 1.0;
            if !affine(&params.w) || (params.family[3] != 0 && !affine(&params.colour_read[2])) {
                sample_features |= 2;
            }
        }
        if sample_features == 0
            && let [Some((_, p))] = self.planes.as_slice()
            && self.backdrops.iter().all(Option::is_none)
            && p.extra[0] == 1.0
            && p.extra[1] == 1.0
            && p.contains_identity_centres(&self.plan)
        {
            sample_features = shader_source::SAMPLE_IDENTITY;
        }
        // These bits describe only branches reachable in this captured
        // primitive. Tile flag2 is written from exact depth comparisons by
        // gpu_plan::build; no camera/adapter/scene heuristic is involved.
        let features = usize::from(self.groups.iter().any(Option::is_some))
            | (usize::from(self.plan.has_depth) << 1)
            | (usize::from(self.marker.is_some()) << 2)
            | (usize::from(self.plan.cut != 0) << 3);
        (
            sample_features,
            features | (usize::from(self.single_over_plane()) << 4) | history,
        )
    }

    /// One actual Over sample contributes at most one entry to each whole
    /// tile or cut region. The fold needs no Replace or independent
    /// role/read branches. Identity copying is decided separately from
    /// the payload bit emitted by Stage S.
    fn single_over_plane(&self) -> bool {
        let [Some((_, params))] = self.planes.as_slice() else {
            return false;
        };
        self.plan.context.elements.len() == 1
            && self.plan.context.elements[0].plane == 0
            && self.plan.elements.len() == 1
            && self.plan.elements[0].0 == 0
            && matches!(self.ops.as_slice(), [crate::runs::RunOp::Over])
            && matches!(self.groups.as_slice(), [None])
            && matches!(self.backdrops.as_slice(), [None])
            && self.marker.is_none()
            && !self.plan.has_depth
            && params.family[2] == 0
            && params.family[3] == 0
            && params.warp.phases[0] == 0.
            && params.warp.phases[1] == 0.
    }

    /// The primitive for `prepared`, with each plane's texture and shading
    /// (`shaded`, [`ContextPrimitive::shading`]).
    pub(crate) fn new(prepared: &PreparedGpu, planes: Shaded) -> Self {
        let settings = crate::diagnostics::settings().gpu;
        #[cfg(test)]
        let force_cpu = settings.force_context_cpu || FORCE_CPU_DECISION.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let force_cpu = settings.force_context_cpu;
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            snapshot_areas: vec![None; planes.len()],
            planes,
            backdrops: vec![None; prepared.ops.len()],
            plan: prepared.plan.clone(),
            ops: prepared.ops.clone(),
            groups: vec![None; prepared.ops.len()],
            marker: prepared.marker,
            device: prepared.device,
            grid: Vector::ZERO,
            fixed: settings.fixed_function_blend,
            scope_over_target: false,
            scope_underlay: None,
            budget: settings.context_atlas_budget,
            mark: settings.mark_undecided,
            force_cpu,
            #[cfg(test)]
            general_pipelines: false,
        }
    }

    fn with_backdrops(mut self, mut backdrops: Shaded) -> Self {
        assert!(backdrops.len() <= self.planes.len());
        backdrops.resize(self.planes.len(), None);
        self.backdrops = backdrops;
        self
    }

    pub(crate) fn with_snapshot_areas(
        mut self,
        mut areas: Vec<Option<(crate::stored_view::ReadView, (i32, i32))>>,
    ) -> Self {
        assert!(areas.len() <= self.planes.len());
        areas.resize(self.planes.len(), None);
        for ((plane, held), area) in self
            .planes
            .iter_mut()
            .zip(&mut self.snapshot_areas)
            .zip(areas)
        {
            let (Some((_, params)), Some((read, origin))) = (plane, area) else {
                continue;
            };
            let class = read.area_class();
            let (view, encoded) = read.into_parts();
            assert!(
                encoded,
                "snapshot footprint raster must expose native stored bytes"
            );
            params.snapshot_area = [
                origin.0 as f32,
                origin.1 as f32,
                1.0,
                if class.is_some() { 1. } else { 0. },
            ];
            *held = Some((view, class));
        }
        self
    }

    fn with_groups(mut self, mut groups: Vec<Option<crate::coverage::run::Group>>) -> Self {
        assert!(groups.len() <= self.planes.len());
        groups.resize(self.planes.len(), None);
        for (plane, group) in self.planes.iter_mut().zip(&groups) {
            if let Some((_, params)) = plane {
                params.family[2] = u32::from(group.is_some());
            }
        }
        self.groups = groups;
        self
    }

    /// Atlas sample entries and each real element's optional F entry.
    fn report_entry_bytes(&self) -> u64 {
        if self.scope_underlay.is_some() { 12 } else { 8 }
    }

    fn sample_entries(&self) -> (Vec<SampleRegion>, Vec<Option<usize>>) {
        let mut entries = self.plan.elements.clone();
        let mut filtered = vec![None; entries.len()];
        for (i, &(plane, region)) in self.plan.elements.iter().enumerate() {
            if self.backdrops[plane].is_some() {
                filtered[i] = Some(entries.len());
                entries.push((self.planes.len() + plane, region));
            }
        }
        (entries, filtered)
    }

    /// What each of `planes` is shaded with, drawn into a space `to_device`
    /// maps to device pixels, with its texture (`None` draws nothing of
    /// that plane).
    pub(crate) fn shading(
        planes: &[crate::ContextPlane],
        to_device: iced_animate::transform::Affine,
        views: Vec<Option<(Arc<wgpu::TextureView>, iced_core::Size<u32>)>>,
    ) -> Shaded {
        planes
            .iter()
            .zip(views)
            .map(|(plane, view)| {
                let (view, texels) = view?;
                canonical_role_params(plane, to_device, texels).map(|params| (view, params))
            })
            .collect()
    }

    /// Composited into a target whose first pixel is `grid`'s pixel of the
    /// device grid it was prepared in (`TextureRenderer::record_in_grid`,
    /// D28): only where it lands moves, by whole pixels.
    #[must_use]
    pub(crate) fn in_grid(mut self, grid: Vector) -> Self {
        self.device.x -= grid.x;
        self.device.y -= grid.y;
        self.grid = grid;
        self
    }
}

/// A disjoint rectangle of plan pixels with its own sample atlas layout.
struct Band {
    bounds: [u32; 4],
    /// Its sample draws: each plane's vertex range.
    draws: Vec<(usize, std::ops::Range<u32>)>,
    /// Atlas locations of each element in this band, for flagged reads.
    places: Vec<(u32, u32)>,
    compose: Option<wgpu::BindGroup>,
}

/// What one context drew this frame.
struct Drawn {
    host: bool,
    sample_features: usize,
    compose_features: usize,
    atlas: wgpu::TextureView,
    mask: wgpu::TextureView,
    mask_texture: wgpu::Texture,
    /// The atlas's and the plan's textures, back to the pools at `trim`.
    atlas_texture: wgpu::Texture,
    data: Option<wgpu::Texture>,
    vertices: wgpu::Buffer,
    _params: wgpu::Buffer,
    _compose: wgpu::Buffer,
    plane_groups: Vec<Option<wgpu::BindGroup>>,
    scope_history: Option<wgpu::BindGroup>,
    bands: Vec<Band>,
    /// The plan's pixels in the target, within the frame.
    shown: Rectangle<u32>,
    /// The plan's first pixel in the target's pixels.
    origin: (i64, i64),
    /// Count and (pixel, destination bytes) records of undecided pixels.
    report: wgpu::Buffer,
}

pub(crate) struct ContextPipeline {
    #[cfg(test)]
    fixed_constructions: usize,
    #[cfg(test)]
    compose_features_built: Vec<u32>,
    #[cfg(test)]
    sample_features_built: Vec<u32>,
    correction: correction::Corrector,
    sample_pipeline: [Option<wgpu::RenderPipeline>; shader_source::SAMPLE_VARIANTS],
    // Finite semantic feature combinations; empty slots own no pipeline.
    // Only actual requested combinations are compiled.
    compose_exact: [Option<wgpu::RenderPipeline>; 64],
    compose_fixed: [Option<wgpu::RenderPipeline>; 32],
    tables_layout: wgpu::BindGroupLayout,
    cubic: Option<(wgpu::BindGroupLayout, wgpu::BindGroup)>,
    plane_layout: wgpu::BindGroupLayout,
    compose_layout: wgpu::BindGroupLayout,
    scope_history_layout: Option<wgpu::BindGroupLayout>,
    destination_layout: wgpu::BindGroupLayout,
    tables_group: wgpu::BindGroup,
    tables: wgpu::Buffer,
    destination: Option<crate::blend::Destination>,
    format: wgpu::TextureFormat,
    /// Device packing dimension, reducible for atlas and plan paging tests.
    packing_limit: u32,
    stride: u64,
    compose_stride: u64,
    drawn: HashMap<u64, Arc<Drawn>>,
    identity: Option<identity::Pipeline>,
    single_levels: Option<wgpu::TextureView>,
    identity_draws: HashMap<u64, identity::Draw>,
    /// Atlases and plan textures of earlier frames, reused: allocating
    /// (and zeroing) tens of megabytes a frame dominated the context's cost.
    atlas_pool: Vec<wgpu::Texture>,
    mask_pool: Vec<wgpu::Texture>,
    data_pool: Vec<wgpu::Texture>,
    /// D46: the passes' timestamps, on a device that has them.
    timer: Option<crate::timing::Timer>,
}

/// Reuse an exact descriptor so a previous large frame cannot inflate a small one.
fn take_texture(
    pool: &mut Vec<wgpu::Texture>,
    device: &wgpu::Device,
    label: &str,
    usage: wgpu::TextureUsages,
    size: wgpu::Extent3d,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    let wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: layers,
    } = size;
    if let Some(at) = pool.iter().position(|t| t.size() == size) {
        if crate::timing::cpu_enabled() {
            eprintln!(
                "overview texture pool: reuse {label} actual={width}x{height} layers={layers} format={format:?}"
            );
        }
        return pool.swap_remove(at);
    }
    if crate::timing::cpu_enabled() {
        eprintln!(
            "overview texture pool: allocate {label} actual={width}x{height} layers={layers} format={format:?} retained={}",
            pool.len()
        );
    }
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// Retain up to four recently returned descriptors per kind. Budgets
/// apply to idle texel payload per pipeline, including old frames.
fn trim_pool(pool: &mut Vec<wgpu::Texture>, mut bytes: u64) {
    pool.reverse();
    let mut count = 0;
    pool.retain(|t| {
        let cost = u64::from(t.width())
            * u64::from(t.height())
            * u64::from(t.depth_or_array_layers())
            * u64::from(t.format().block_copy_size(None).unwrap());
        if count == 4 || cost > bytes {
            return false;
        }
        bytes -= cost;
        count += 1;
        true
    });
    pool.reverse();
}

/// The sample atlas's format: `f32` bits, stored exactly.
const ATLAS: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;

impl Pipeline for ContextPipeline {
    #[allow(clippy::too_many_lines)] // every pipeline of a context, described once
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let build_started = std::env::var("LUMINATE_BENCH_PIPELINES")
            .is_ok_and(|value| value == "1")
            .then(std::time::Instant::now);
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: if binding == 4 {
                    wgpu::TextureViewDimension::D2Array
                } else {
                    wgpu::TextureViewDimension::D2
                },
                multisampled: false,
            },
            count: None,
        };
        let uniform = |binding, dynamic, size| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        let plane_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache context plane layout"),
            entries: &[
                texture(0, wgpu::TextureSampleType::Float { filterable: false }),
                uniform(2, true, PARAMS_SIZE),
                texture(8, wgpu::TextureSampleType::Float { filterable: false }),
                texture(9, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });
        let compose_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache context compose layout"),
            entries: &[
                texture(3, wgpu::TextureSampleType::Uint),
                texture(4, wgpu::TextureSampleType::Uint),
                texture(7, wgpu::TextureSampleType::Uint),
                uniform(5, false, COMPOSE_SIZE),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(REPORT_SIZE),
                    },
                    count: None,
                },
            ],
        });
        let tables_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache context tables layout"),
            entries: &[crate::blend::tables_entry(1)],
        });
        let destination_layout = crate::blend::destination_layout(device);
        let tables = crate::blend::Tables::buffer(device);
        let tables_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache context tables"),
            layout: &tables_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 1,
                resource: tables.as_entire_binding(),
            }],
        });
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment);
        let pipeline = Self {
            #[cfg(test)]
            fixed_constructions: 0,
            #[cfg(test)]
            compose_features_built: Vec::new(),
            #[cfg(test)]
            sample_features_built: Vec::new(),
            correction: correction::Corrector::new(device, queue, format),
            sample_pipeline: std::array::from_fn(|_| None),
            compose_exact: std::array::from_fn(|_| None),
            compose_fixed: std::array::from_fn(|_| None),
            tables_layout,
            cubic: None,
            plane_layout,
            compose_layout,
            scope_history_layout: None,
            destination_layout,
            tables_group,
            tables,
            destination: None,
            format,
            packing_limit: device.limits().max_texture_dimension_2d,
            stride: alignment.max(PARAMS_SIZE).next_multiple_of(alignment),
            compose_stride: alignment.max(COMPOSE_SIZE).next_multiple_of(alignment),
            drawn: HashMap::new(),
            identity: None,
            single_levels: None,
            identity_draws: HashMap::new(),
            atlas_pool: Vec::new(),
            mask_pool: Vec::new(),
            data_pool: Vec::new(),
            timer: crate::timing::Timer::of(device, queue),
        };
        if let Some(start) = build_started {
            eprintln!(
                "overview pipeline: context format={format:?} CPU construction {:.2} ms",
                start.elapsed().as_secs_f64() * 1000.0
            );
        }
        pipeline
    }

    fn trim(&mut self) {
        self.identity_draws.clear();
        let retained = ACTIVE_BAND.with(|active| {
            active
                .borrow()
                .last()
                .and_then(|band| band.prepared.as_ref().map(|(id, _)| *id))
        });
        for (id, drawn) in self.drawn.drain() {
            if Some(id) != retained {
                self.atlas_pool.push(drawn.atlas_texture.clone());
                self.mask_pool.push(drawn.mask_texture.clone());
                self.data_pool.extend(drawn.data.iter().cloned());
            }
        }
        trim_pool(&mut self.atlas_pool, 8 << 20);
        trim_pool(&mut self.mask_pool, 2 << 20);
        trim_pool(&mut self.data_pool, 6 << 20);
    }
}

impl ContextPipeline {
    /// Feature flags disable only branches already false for the captured
    /// primitive. The general variants remain available on demand.
    #[allow(
        clippy::too_many_lines,
        reason = "keep the whole render pipeline descriptor together"
    )]
    fn build_variant(
        &self,
        device: &wgpu::Device,
        sample: bool,
        fixed: bool,
        features: usize,
    ) -> wgpu::RenderPipeline {
        let started = crate::timing::cpu_enabled().then(std::time::Instant::now);
        let (entry, format, constant) = if sample {
            ("fs_sample", ATLAS, "SAMPLE_FEATURES")
        } else if fixed {
            ("fs_compose_fixed", self.format, "COMPOSE_FEATURES")
        } else {
            ("fs_compose_exact", self.format, "COMPOSE_FEATURES")
        };
        // Remove only branches proven inactive by this captured primitive
        // before Naga builds its call graph. Override constants alone leave
        // dead warp/group helpers in SPIR-V for the driver to compile.
        let shader_span = crate::timing::cpu_span("context shader module");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(entry),
            source: wgpu::ShaderSource::Wgsl(
                shader_source::source(
                    if sample {
                        features
                    } else {
                        shader_source::SAMPLE_GENERAL
                    },
                    if sample { 15 } else { features },
                )
                .into(),
            ),
        });
        drop(shader_span);
        let layouts = if sample {
            [
                &self.plane_layout,
                if features == shader_source::SAMPLE_CUBIC {
                    &self.cubic.as_ref().expect("prepared cubic sampler").0
                } else {
                    &self.tables_layout
                },
            ]
        } else if fixed {
            [&self.compose_layout, &self.tables_layout]
        } else {
            [&self.compose_layout, &self.destination_layout]
        };
        let scoped_layouts;
        let layouts: &[_] = if !sample && features & shader_source::COMPOSE_SCOPE_HISTORY != 0 {
            let history = self
                .scope_history_layout
                .as_ref()
                .expect("prepared scope layout");
            scoped_layouts = [layouts[0], layouts[1], history];
            &scoped_layouts
        } else {
            &layouts
        };
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry),
            bind_group_layouts: layouts,
            push_constant_ranges: &[],
        });
        let vertices = [wgpu::VertexBufferLayout {
            array_stride: 24,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x2],
        }];
        let mut targets = vec![Some(wgpu::ColorTargetState {
            format,
            blend: fixed.then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        if sample && shader_source::writes_mask(features) {
            targets.push(Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R32Uint,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }));
        }
        let built = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(if sample { "vs_sample" } else { "vs_compose" }),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: if sample { &vertices } else { &[] },
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[(constant, features as f64)],
                    ..Default::default()
                },
                targets: &targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        if let Some(started) = started {
            eprintln!(
                "overview pipeline variant: {entry} format={format:?} {constant}={features} inclusive_us={}",
                started.elapsed().as_micros()
            );
        }
        built
    }

    fn ensure_sample(&mut self, device: &wgpu::Device, features: usize) {
        if features == shader_source::SAMPLE_CUBIC && self.cubic.is_none() {
            let cubic_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("native cubic decode table"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
            let cubic_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("native cubic decode table"),
                layout: &cubic_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.tables.as_entire_binding(),
                }],
            });
            self.cubic = Some((cubic_layout, cubic_group));
        }
        if self.sample_pipeline[features].is_none() {
            self.sample_pipeline[features] =
                Some(self.build_variant(device, true, false, features));
            #[cfg(test)]
            self.sample_features_built.push(features as u32);
        }
    }

    fn ensure_compose(&mut self, device: &wgpu::Device, fixed: bool, features: usize) {
        if (if fixed {
            &self.compose_fixed[features]
        } else {
            &self.compose_exact[features]
        })
        .is_some()
        {
            return;
        }
        if features & shader_source::COMPOSE_SCOPE_HISTORY != 0 {
            assert!(!fixed, "paired history requires an exact destination");
            self.scope_history_layout.get_or_insert_with(|| {
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("context retained native scope history"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    }],
                })
            });
        }
        let built = self.build_variant(device, false, fixed, features);
        #[cfg(test)]
        self.compose_features_built.push(features as u32);
        if fixed {
            self.compose_fixed[features] = Some(built);
            #[cfg(test)]
            {
                self.fixed_constructions += 1;
            }
        } else {
            self.compose_exact[features] = Some(built);
        }
    }

    #[cfg(test)]
    fn ensure_fixed(&mut self, device: &wgpu::Device) {
        self.ensure_compose(device, true, 15);
    }
}

#[cfg(test)]
#[test]
#[ignore = "needs a GPU adapter"]
fn exact_pipeline_does_not_construct_fixed_function_variant() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as iced_core::renderer::Headless>::new(
            iced_core::Font::DEFAULT,
            iced_core::Pixels(16.0),
            Some("wgpu"),
        ),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let mut pipeline = ContextPipeline::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    assert_eq!(
        pipeline.fixed_constructions, 0,
        "exact rendering must not compile a fixed-function diagnostic pipeline"
    );
    pipeline.ensure_fixed(&gpu.device);
    pipeline.ensure_fixed(&gpu.device);
    assert_eq!(
        pipeline.fixed_constructions, 1,
        "explicit use compiles exactly once"
    );
}

struct PackedRegions {
    places: Vec<(u32, u32)>,
    size: iced_core::Size<u32>,
}

/// `regions` (width, height) packed into shelves `width` wide: each one's
/// corner and the occupied extent; `None` past `height`.
fn pack(regions: &[(u32, u32)], width: u32, height: u32) -> Option<PackedRegions> {
    let mut order: Vec<usize> = (0..regions.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(regions[i].1));
    let mut places = vec![(0, 0); regions.len()];
    let mut used_width = 0;
    let (mut x, mut y, mut shelf) = (0_u32, 0_u32, 0_u32);
    for i in order {
        let (w, h) = regions[i];
        if w == 0 || h == 0 {
            continue;
        }
        if w > width {
            return None;
        }
        if x + w > width {
            y += shelf;
            x = 0;
            shelf = 0;
        }
        places[i] = (x, y);
        x += w;
        used_width = used_width.max(x);
        shelf = shelf.max(h);
        if y + shelf > height {
            return None;
        }
    }
    Some(PackedRegions {
        places,
        size: iced_core::Size::new(used_width, y + shelf),
    })
}

impl Primitive for ContextPrimitive {
    type Pipeline = ContextPipeline;

    #[allow(clippy::too_many_lines)] // every buffer and target of one context
    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        use wgpu::util::DeviceExt as _;

        let _span = crate::timing::cpu_span("context prepare resources upload");
        pipeline.identity_draws.remove(&self.id);
        if let Some((_, drawn)) = ACTIVE_BAND.with(|active| {
            active
                .borrow_mut()
                .last_mut()?
                .prepared
                .take_if(|(id, _)| *id == self.id)
        }) {
            pipeline.drawn.insert(self.id, drawn);
            return;
        }
        if crate::timing::cpu_enabled() && std::env::var_os("LUMINATE_BENCH_DETAIL").is_some() {
            eprintln!(
                "overview captured context: format={:?} features={:?} elements={} planes={} replace={} backdrops={} groups={} identity_samples={} marker={:?} plan={}x{}",
                pipeline.format,
                self.pipeline_features(),
                self.plan.elements.len(),
                self.planes.iter().flatten().count(),
                self.ops
                    .iter()
                    .filter(|op| matches!(op, crate::runs::RunOp::Replace { .. }))
                    .count(),
                self.backdrops.iter().flatten().count(),
                self.groups.iter().flatten().count(),
                self.planes
                    .iter()
                    .chain(&self.backdrops)
                    .flatten()
                    .filter(|(_, params)| params.extra[1] > 0.5)
                    .count(),
                self.marker,
                self.plan.size[0],
                self.plan.size[1],
            );
        }
        let plan = &self.plan;
        let [width, height] = plan.size;
        let limit = device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || plan.elements.is_empty() {
            return;
        }
        // Unreachable: a plan is cut to its target, which the device holds
        // (GATE C-R16: explicit, never a silent drop).
        if width > limit || height > limit {
            log::error!(
                "a 3D rendering context of {width}x{height} device pixels is past the device's \
                 {limit}-pixel textures; it is not drawn"
            );
            return;
        }
        // The plan's pixels in the target, within the frame.
        let frame = viewport.physical_size();
        let (left, top) = (self.device.x as i64, self.device.y as i64);
        let clamp = |value: i64, max: u32| value.clamp(0, i64::from(max)) as u32;
        let (x0, y0) = (clamp(left, frame.width), clamp(top, frame.height));
        let (x1, y1) = (
            clamp(left + i64::from(width), frame.width),
            clamp(top + i64::from(height), frame.height),
        );
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let (sample_features, features) = self.pipeline_features();
        let shown = Rectangle {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        };
        let budget = if self.budget == 0 {
            ATLAS_BUDGET
        } else {
            self.budget
        };
        // The edge map addresses a complete, bounded plan. Streamed, scoped
        // and diagnostic draws retain the general decision machinery.
        let cut_identity = features == 24
            && !self.mark
            && self.budget == 0
            && !self.scope_over_target
            && self.scope_underlay.is_none()
            && shown.width == width
            && shown.height == height
            && u64::from(width) * u64::from(height) <= 65_536
            && std::env::var_os("LUMINATE_TRACE_SAMPLE_PIXEL").is_none();
        if sample_features == shader_source::SAMPLE_IDENTITY
            && ((features == 16 && plan.full_single) || cut_identity)
            && !self.fixed
            && !self.force_cpu
            && ACTIVE_BAND
                .with(|active| active.borrow().last().is_some_and(|band| band.transferable))
            && let Some(pitch) = identity::pitch(
                device,
                shown,
                budget,
                if cut_identity { plan.cut } else { 0 },
            )
        {
            let (source, p) = self.planes[0].as_ref().expect("single identity source");
            let source_origin = [
                i64::from(x0) + self.grid.x as i64 + p.bounds[0] as i64
                    - p.u[3] as i64
                    - p.window[0] as i64,
                i64::from(y0) + self.grid.y as i64 + p.bounds[1] as i64
                    - p.v[3] as i64
                    - p.window[1] as i64,
            ]
            .map(|v| v as i32);
            let direct = pipeline
                .identity
                .get_or_insert_with(|| identity::Pipeline::new(device, pipeline.format));
            pipeline.identity_draws.insert(
                self.id,
                direct.prepare(
                    device,
                    source,
                    source_origin,
                    shown,
                    pitch,
                    cut_identity.then_some(plan),
                ),
            );
            return;
        }
        // The affine sampler already returns the same texel on this grid.
        // Reuse it when warm rather than compiling a second first-use
        // program solely for an identity draw.
        let sample_features = if sample_features == shader_source::SAMPLE_IDENTITY
            && pipeline.sample_pipeline[sample_features].is_none()
            && pipeline.sample_pipeline[0].is_some()
        {
            0
        } else {
            sample_features
        };
        // A bounded single-plane decision needs one readback, just like the
        // normal same-frame correction. Keep large scenes on the GPU.
        let host = matches!(features, 16 | 24)
            && matches!(sample_features, 0 | shader_source::SAMPLE_IDENTITY)
            && !self.fixed
            && !self.mark
            && !self.force_cpu
            && self.budget == 0
            && !self.scope_over_target
            && self.scope_underlay.is_none()
            && u64::from(width) * u64::from(height) <= 65_536
            && ACTIVE_BAND
                .with(|active| active.borrow().last().is_some_and(|band| band.transferable))
            && std::env::var_os("LUMINATE_TRACE_SAMPLE_PIXEL").is_none();
        let sample_features = if host
            && device.limits().max_storage_buffers_per_shader_stage >= 1
            && self.planes[0].as_ref().is_some_and(|(_, p)| {
                p.extra[3] == 0. || sample_features == shader_source::SAMPLE_IDENTITY
            }) {
            shader_source::SAMPLE_CUBIC
        } else {
            sample_features
        };
        pipeline.ensure_sample(device, sample_features);
        if !host {
            pipeline.ensure_compose(device, self.fixed, features);
        }

        // Each element's region: the plan pixels its samples may be read at.
        let (sample_entries, filtered_entries) = self.sample_entries();
        let regions: Vec<[u32; 4]> = sample_entries.iter().map(|(_, region)| *region).collect();
        let atlas_width = if host {
            width
        } else {
            pipeline.packing_limit.min(4096.max(width))
        };
        let atlas_rows =
            (budget / u64::from(atlas_width)).clamp(1, u64::from(pipeline.packing_limit)) as u32;
        let report_pixels = (u64::from(device.limits().max_storage_buffer_binding_size)
            - REPORT_SIZE)
            / self.report_entry_bytes();
        let mut pending = vec![[0, 0, width, height]];
        let mut layout = Vec::new();
        let mut atlas_size = wgpu::Extent3d::default();
        while let Some(bounds @ [left, top, right, bottom]) = pending.pop() {
            let sizes: Vec<_> = regions
                .iter()
                .map(|&[x0, y0, x1, y1]| {
                    (
                        x1.min(right).saturating_sub(x0.max(left)),
                        y1.min(bottom).saturating_sub(y0.max(top)),
                    )
                })
                .collect();
            let pixels = u64::from(right - left) * u64::from(bottom - top);
            // A single pixel is the indivisible unit of composition. If a
            // forced budget cannot hold its operands, use the rows they need.
            let rows = if pixels == 1 { limit } else { atlas_rows };
            if pixels <= report_pixels
                && let Some(packed) = pack(&sizes, atlas_width, rows)
            {
                atlas_size.width = atlas_size.width.max(packed.size.width);
                atlas_size.height = atlas_size.height.max(packed.size.height);
                layout.push((bounds, sizes, packed.places));
            } else if bottom - top > 1 {
                let mid = top + (bottom - top) / 2;
                pending.extend([[left, mid, right, bottom], [left, top, right, mid]]);
            } else {
                assert!(right - left > 1, "one pixel must fit the sample atlas");
                let mid = left + (right - left) / 2;
                pending.extend([[mid, top, right, bottom], [left, top, mid, bottom]]);
            }
        }
        let max_pixels = layout
            .iter()
            .map(|([x0, y0, x1, y1], ..)| u64::from(x1 - x0) * u64::from(y1 - y0))
            .max()
            .unwrap_or(0);

        // The data texture: the plan, then each band's element places.
        let mut texels = if host {
            Vec::new()
        } else {
            plan.texels.clone()
        };
        let [
            tiles_at,
            entries_at,
            lines_at,
            orders_at,
            records_at,
            regions_at,
            members_at,
        ] = plan.sections;
        let mut elements_at = Vec::with_capacity(layout.len());
        for (bounds, _, places) in &layout {
            elements_at.push(texels.len() as u32);
            for (index, region) in regions.iter().enumerate() {
                let (ax, ay) = places[index];
                // Atlas pixel of plan pixel `rel`: `(ax, ay) + rel − corner`,
                // the corner being the region's first pixel in this band.
                texels.push([ax, ay, region[0].max(bounds[0]), region[1].max(bounds[1])]);
                let mut op = match self.ops[sample_entries[index].0 % self.planes.len()] {
                    crate::runs::RunOp::Over => [0; 4],
                    crate::runs::RunOp::Replace { opacity } => {
                        // f32 -> f64 and multiplication by 2^24 are exact,
                        // including subnormals. These are outward bounds;
                        // the CPU tier retains every authored opacity bit.
                        let scaled = f64::from(opacity.clamp(0.0, 1.0)) * 16_777_216.0;
                        [1, scaled.floor() as u32, scaled.ceil() as u32, 0]
                    }
                };
                op[3] = filtered_entries
                    .get(index)
                    .copied()
                    .flatten()
                    .map_or(0, |entry| entry as u32 + 1);
                if let Some(group) = &self.groups[sample_entries[index].0 % self.planes.len()] {
                    use num_traits::ToPrimitive as _;
                    let scaled =
                        &group.opacity * crate::coverage::Q::from_integer(16_777_216.into());
                    let mode = match group.mode {
                        crate::coverage::run::GroupMode::BackdropPicture => 0,
                        crate::coverage::run::GroupMode::FilteredGroup => 2,
                        crate::coverage::run::GroupMode::NamedFilteredGroup => 4,
                        crate::coverage::run::GroupMode::NamedBackdropPicture => 6,
                    };
                    op = [
                        mode + match group.role {
                            crate::coverage::run::GroupRole::Reader => 2,
                            crate::coverage::run::GroupRole::Picture => 3,
                        },
                        scaled
                            .floor()
                            .to_integer()
                            .to_u32()
                            .expect("valid group opacity"),
                        scaled
                            .ceil()
                            .to_integer()
                            .to_u32()
                            .expect("valid group opacity"),
                        u32::try_from(group.identity).expect("group index") + 1,
                    ];
                }
                texels.push(op);
            }
        }
        // The plan and per-band addresses form one linear texel stream.
        // Spill it across array layers when it exceeds one device texture.
        let side = 1u32 << pipeline.packing_limit.ilog2();
        let max_width = if texels.len() > (2048 * u64::from(side)) as usize {
            side
        } else {
            side.min(2048)
        };
        // datum() uses bit shifts for addressing. Only the final row can
        // be partial, including a small plan that fits entirely in one row.
        let data_width = texels
            .len()
            .clamp(1, max_width as usize)
            .next_power_of_two() as u32;
        let data_shifts = data_width.ilog2() | (side.ilog2() << 8);
        let data = (!host).then(|| {
            let row = data_width as usize;
            let rows = texels.len().div_ceil(row).max(1);
            texels.resize(rows * row, [0; 4]);
            let layers = rows.div_ceil(side as usize) as u32;
            let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let label = "iced_texture_cache context plan";
            let data = take_texture(
                &mut pipeline.data_pool,
                device,
                label,
                usage,
                wgpu::Extent3d {
                    width: data_width,
                    height: rows.min(side as usize) as u32,
                    depth_or_array_layers: layers,
                },
                ATLAS,
            );
            for (layer, page) in texels.chunks(row * side as usize).enumerate() {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &data,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(page),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(data_width * 16),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: data_width,
                        height: (page.len() / row) as u32,
                        depth_or_array_layers: 1,
                    },
                );
            }
            data
        });
        let data_view = data.as_ref().map(|texture| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        });
        // Every atlas texel read was written by this frame's stage S first:
        // what a reused atlas held before is never read.
        let atlas_texture = take_texture(
            &mut pipeline.atlas_pool,
            device,
            "iced_texture_cache context samples",
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            atlas_size,
            ATLAS,
        );
        let atlas = atlas_texture.create_view(&wgpu::TextureViewDescriptor::default());
        // The canonical f32 warp mask is an independent operand. Storing
        // its bits preserves every value; colour's fixed24 encoding is
        // deliberately not reused for this mask.
        let writes_mask = shader_source::writes_mask(sample_features);
        let mask_texture = take_texture(
            &mut pipeline.mask_pool,
            device,
            "iced_texture_cache context masks",
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            if writes_mask {
                atlas_size
            } else {
                wgpu::Extent3d::default()
            },
            wgpu::TextureFormat::R32Uint,
        );
        let mask = mask_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let owner_inputs = std::cell::OnceCell::new();
        let owners_trace = crate::timing::cpu_enabled();
        let mut owner_work = owner_rows::Work::default();
        let owner_span = crate::timing::cpu_span("context sample ownership and quad construction");
        // Stage S's quads: per band, per element with a texture.
        let mut vertices: Vec<[f32; 6]> = Vec::new();
        let mut band_draws = Vec::with_capacity(layout.len());
        for (bounds, sizes, places) in &layout {
            let mut owner_rows = owner_rows::Rows::new(owners_trace);
            let mut draws = Vec::new();
            for (index, (plane, _)) in sample_entries.iter().enumerate() {
                let (w, h) = sizes[index];
                let source = if *plane < self.planes.len() {
                    &self.planes[*plane]
                } else {
                    &self.backdrops[*plane - self.planes.len()]
                };
                if w == 0 || h == 0 || source.is_none() {
                    continue;
                }
                let (ax, ay) = places[index];
                let region = regions[index];
                // From an atlas pixel to its device-grid pixel.
                let shift = [
                    (plan.origin[0] + region[0].max(bounds[0]) as i32 - ax as i32) as f32,
                    (plan.origin[1] + region[1].max(bounds[1]) as i32 - ay as i32) as f32,
                ];
                let mut quad = |source, left: u32, top: u32, right: u32, bottom: u32| {
                    let start = u32::try_from(vertices.len()).expect("sample vertex address");
                    let (l, t, r, b) = (left as f32, top as f32, right as f32, bottom as f32);
                    for (x, y) in [(l, t), (r, t), (l, b), (l, b), (r, t), (r, b)] {
                        vertices.push([
                            x,
                            y,
                            shift[0],
                            shift[1],
                            atlas_size.width as f32,
                            atlas_size.height as f32,
                        ]);
                    }
                    draws.push((
                        source,
                        start..u32::try_from(vertices.len()).expect("sample vertex address"),
                    ));
                };
                let family = source.as_ref().expect("source checked").1.family();
                let shared = *plane < self.planes.len()
                    && family != 0
                    && self
                        .planes
                        .iter()
                        .flatten()
                        .filter(|(_, p)| p.family() == family)
                        .count()
                        > 1;
                let warped = source.as_ref().expect("source checked").1.warp.phases;
                let dual_f = source.as_ref().expect("source checked").1.family[3] == 2;
                if shared && (warped[0] > 0.0 || warped[1] > 0.0 || dual_f) {
                    // The GPU's inverse warp chooses its source window. A
                    // CPU powf may differ at a half-open boundary, so every
                    // retained candidate shades and nonowners discard. Stage
                    // C and exact correction consume this very atlas value.
                    for (candidate, source) in self.planes.iter().enumerate() {
                        if source.as_ref().is_some_and(|(_, p)| p.family() == family) {
                            quad(candidate, ax, ay, ax + w, ay + h);
                        }
                    }
                } else if !shared {
                    quad(*plane, ax, ay, ax + w, ay + h);
                } else {
                    // Each storage piece receives the SAME family sample at
                    // this device pixel, including pieces whose owner has no
                    // surviving geometric element. Stage C and its flagged
                    // fallback both read these canonical atlas values.
                    let inputs = owner_inputs.get_or_init(|| owner_rows::Inputs::new(&self.planes));
                    for y in ay..ay + h {
                        let origin = (
                            i64::from(ax) + shift[0] as i64,
                            i64::from(y) + shift[1] as i64,
                        );
                        for run in owner_rows.get(inputs, *plane, origin, w) {
                            if let Some(source) = run.owner {
                                quad(source, ax + run.start, y, ax + run.end, y + 1);
                            }
                        }
                    }
                }
            }
            if owners_trace {
                owner_work.add(&owner_rows.work);
            }
            band_draws.push(draws);
        }
        drop(owner_span);
        if owners_trace {
            eprintln!(
                "context shared owner work: requested={} resolutions={} row_hits={} missing_checks={} bands={} vertices={}",
                owner_work.requested,
                owner_work.resolutions,
                owner_work.hits,
                owner_work.missing_checks,
                layout.len(),
                vertices.len()
            );
        }
        if vertices.is_empty() {
            return;
        }
        segment_stats(|s| {
            s.sample_preparations += 1;
            s.sample_vertices += vertices.len() as u64;
        });
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iced_texture_cache context sample quads"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let stride = pipeline.stride as usize;
        let mut bytes = vec![0_u8; stride * (self.planes.len() + self.backdrops.len()).max(1)];
        for (chunk, plane) in bytes
            .chunks_exact_mut(stride)
            .zip(self.planes.iter().chain(&self.backdrops))
        {
            if let Some((_, params)) = plane {
                chunk[..PARAMS_SIZE as usize].copy_from_slice(bytemuck::bytes_of(params));
            }
        }
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iced_texture_cache context plane params"),
            contents: &bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let plane_groups = self
            .planes
            .iter()
            .chain(&self.backdrops)
            .enumerate()
            .map(|(index, plane)| {
                let (view, _) = plane.as_ref()?;
                let area = self.snapshot_areas.get(index).and_then(Option::as_ref);
                let class = area.and_then(|(_, class)| class.as_ref()).unwrap_or(view);
                let area = area.map_or(view, |(area, _)| area);
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("iced_texture_cache context plane"),
                    layout: &pipeline.plane_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &params,
                                offset: 0,
                                size: wgpu::BufferSize::new(PARAMS_SIZE),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(area),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::TextureView(class),
                        },
                    ],
                }))
            })
            .collect();
        let compose_stride = pipeline.compose_stride as usize;
        let mut compose_bytes = vec![0_u8; compose_stride * layout.len()];
        let origin = (
            i64::from(plan.origin[0]) - self.grid.x as i64,
            i64::from(plan.origin[1]) - self.grid.y as i64,
        );
        for (band, chunk) in compose_bytes.chunks_exact_mut(compose_stride).enumerate() {
            let params = ComposeParams {
                origin: [origin.0 as i32, origin.1 as i32],
                size: [width, height],
                tiles_x: plan.tiles_x,
                data_shifts,
                tiles_at,
                entries_at,
                lines_at,
                orders_at,
                records_at,
                regions_at,
                members_at,
                elements_at: elements_at[band],
                flags: u32::from(self.mark)
                    | (u32::from(self.groups.iter().any(Option::is_some)) << 2)
                    | (u32::from(self.force_cpu) << 1)
                    | (u32::from(self.scope_over_target) << 3)
                    | (u32::from(writes_mask) << 4),
                marker: self.marker.map_or(0, |m| m as u32 + 1),
            };
            chunk[..COMPOSE_SIZE as usize].copy_from_slice(bytemuck::bytes_of(&params));
        }
        let compose = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iced_texture_cache context compose params"),
            contents: &compose_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let report = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache context report"),
            size: if host {
                REPORT_SIZE
            } else {
                REPORT_SIZE + max_pixels * self.report_entry_bytes()
            },
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scope_history = self.scope_underlay.as_ref().map(|outside| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("context retained native scope opening"),
                layout: pipeline
                    .scope_history_layout
                    .as_ref()
                    .expect("prepared scope layout"),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(outside),
                }],
            })
        });
        // Single Over has no group masks. Reuse that binding for the
        // compact colour/threshold texture in its exact fragment program.
        let mask_or_levels = if features & 16 != 0 && !self.fixed && !host {
            pipeline
                .single_levels
                .get_or_insert_with(|| crate::blend::Tables::new().single_levels(device, queue))
        } else {
            &mask
        };
        let bands = layout
            .iter()
            .zip(band_draws)
            .enumerate()
            .map(|(band, ((bounds, _, places), draws))| Band {
                bounds: *bounds,
                draws,
                places: places.clone(),
                compose: data_view.as_ref().map(|view| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("iced_texture_cache context compose"),
                        layout: &pipeline.compose_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&atlas),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &compose,
                                    offset: (band * compose_stride) as u64,
                                    size: wgpu::BufferSize::new(COMPOSE_SIZE),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: report.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: wgpu::BindingResource::TextureView(mask_or_levels),
                            },
                        ],
                    })
                }),
            })
            .collect();
        // The copy of the frame under the context: as large as the frame.
        if !host {
            let _ = crate::blend::Destination::ensure(
                &mut pipeline.destination,
                device,
                &pipeline.destination_layout,
                &pipeline.tables,
                pipeline.format,
                frame,
            );
        }
        let _ = pipeline.drawn.insert(
            self.id,
            Arc::new(Drawn {
                compose_features: features,
                host,
                sample_features,
                atlas,
                atlas_texture,
                mask,
                mask_texture,
                data,
                vertices,
                _params: params,
                _compose: compose,
                plane_groups,
                scope_history,
                bands,
                shown: Rectangle {
                    x: x0,
                    y: y0,
                    width: x1 - x0,
                    height: y1 - y0,
                },
                origin,
                report,
            }),
        );
    }

    #[allow(
        clippy::too_many_lines,
        reason = "keep sample atlas and composition pass ordering together"
    )]
    fn render(
        &self,
        pipeline: &Self::Pipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
    ) {
        let _span = crate::timing::cpu_span("context encode");
        if let Some(draw) = pipeline.identity_draws.get(&self.id) {
            let shown = draw.shown;
            let x = shown.x.max(clip_bounds.x);
            let y = shown.y.max(clip_bounds.y);
            let right = (shown.x + shown.width).min(clip_bounds.x + clip_bounds.width);
            let bottom = (shown.y + shown.height).min(clip_bounds.y + clip_bounds.height);
            if x < right && y < bottom {
                let clip = Rectangle {
                    x,
                    y,
                    width: right - x,
                    height: bottom - y,
                };
                pipeline
                    .identity
                    .as_ref()
                    .expect("prepared identity")
                    .render(draw, target, clip, encoder, pipeline.timer.as_ref());
                if let Some(edges) =
                    draw.read_edges(&pipeline.correction, &self.plan, target, clip, encoder)
                {
                    ACTIVE_BAND.with(|active| {
                        active
                            .borrow_mut()
                            .last_mut()
                            .expect("identity edges require a semantic segment")
                            .edges = Some(edges);
                    });
                }
            }
            return;
        }
        let Some(drawn) = pipeline.drawn.get(&self.id) else {
            return;
        };
        let features = drawn.compose_features;
        let shown = drawn.shown;
        let x0 = shown.x.max(clip_bounds.x);
        let y0 = shown.y.max(clip_bounds.y);
        let x1 = (shown.x + shown.width).min(clip_bounds.x + clip_bounds.width);
        let y1 = (shown.y + shown.height).min(clip_bounds.y + clip_bounds.height);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let exact = pipeline
            .destination
            .as_ref()
            .filter(|destination| !self.fixed && destination.takes(target.texture()));
        if exact.is_none() && !self.fixed && !drawn.host {
            // D70: never blended by fixed function in place of the exact
            // blend; unreachable by construction (`counts::refused`).
            counts::refused(target.texture().format());
            return;
        }
        let offset =
            |plane: usize| u32::try_from(pipeline.stride * plane as u64).unwrap_or(u32::MAX);
        let indices = ACTIVE_BAND.with(|active| {
            let mut active = active.borrow_mut();
            if let Some(active) = active.last_mut() {
                active.total = drawn.bands.len();
                if active.index + 1 < active.total {
                    active.prepared = Some((self.id, Arc::clone(drawn)));
                }
                active.index..active.index + 1
            } else {
                0..drawn.bands.len()
            }
        });
        for index in indices {
            let band = &drawn.bands[index];
            // Convert both axes from the plan's grid to the clipped target.
            let [left, top, right, bottom] = band.bounds;
            let x = |p| (drawn.origin.0 + i64::from(p)).clamp(i64::from(x0), i64::from(x1)) as u32;
            let y = |p| (drawn.origin.1 + i64::from(p)).clamp(i64::from(y0), i64::from(y1)) as u32;
            let (left, top, right, bottom) = (x(left), y(top), x(right), y(bottom));
            if right <= left || bottom <= top {
                continue;
            }
            let clip = Rectangle {
                x: left,
                y: top,
                width: right - left,
                height: bottom - top,
            };
            if !drawn.host {
                if let Some(destination) = exact {
                    destination.copy(encoder, target.texture(), &clip);
                }
                encoder.clear_buffer(&drawn.report, 0, Some(REPORT_SIZE));
            }
            // Stage S.
            let timer = crate::timing::begin(pipeline.timer.as_ref(), "context samples");
            {
                let attachments = [
                    Some(wgpu::RenderPassColorAttachment {
                        view: &drawn.atlas,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &drawn.mask,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ];
                let count = 1 + usize::from(shader_source::writes_mask(drawn.sample_features));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("iced_texture_cache context samples"),
                    color_attachments: &attachments[..count],
                    depth_stencil_attachment: None,
                    timestamp_writes: crate::timing::writes(timer.as_ref()),
                    occlusion_query_set: None,
                });
                pass.set_pipeline(
                    pipeline.sample_pipeline[drawn.sample_features]
                        .as_ref()
                        .expect("sample pipeline prepared"),
                );
                pass.set_vertex_buffer(0, drawn.vertices.slice(..));
                pass.set_bind_group(
                    1,
                    if drawn.sample_features == shader_source::SAMPLE_CUBIC {
                        &pipeline.cubic.as_ref().expect("prepared cubic sampler").1
                    } else {
                        &pipeline.tables_group
                    },
                    &[],
                );
                for (plane, range) in &band.draws {
                    let Some(Some(group)) = drawn.plane_groups.get(*plane) else {
                        continue;
                    };
                    pass.set_bind_group(0, group, &[offset(*plane)]);
                    pass.draw(range.clone(), 0..1);
                }
            }
            crate::timing::finish(timer, encoder);
            if !drawn.host {
                // Stage C.
                let timer = crate::timing::begin(pipeline.timer.as_ref(), "context compose");
                counts::add(&counts::EXACT_PASSES, 1);
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("iced_texture_cache context compose"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: crate::timing::writes(timer.as_ref()),
                    occlusion_query_set: None,
                });
                if let Some(destination) = exact {
                    pass.set_pipeline(
                        pipeline.compose_exact[features]
                            .as_ref()
                            .expect("exact pipeline prepared"),
                    );
                    pass.set_bind_group(1, destination.bind_group(), &[]);
                    if let Some(history) = &drawn.scope_history {
                        pass.set_bind_group(2, history, &[]);
                    }
                } else {
                    pass.set_pipeline(
                        pipeline.compose_fixed[features]
                            .as_ref()
                            .expect("fixed pipeline prepared"),
                    );
                    pass.set_bind_group(1, &pipeline.tables_group, &[]);
                }
                pass.set_bind_group(0, band.compose.as_ref().expect("prepared composition"), &[]);
                pass.set_scissor_rect(clip.x, clip.y, clip.width, clip.height);
                pass.draw(0..3, 0..1);
                drop(pass);
                crate::timing::finish(timer, encoder);
            }
            if exact.is_some() || drawn.host {
                ACTIVE_BAND.with(|active| {
                    let mut active = active.borrow_mut();
                    let state = active
                        .last_mut()
                        .expect("context requires a semantic segment");
                    state.pending.push(Pending {
                        corrector: pipeline.correction.clone(),
                        primitive: self.clone(),
                        drawn: Arc::clone(drawn),
                        band: index,
                        target: target.clone(),
                        clip,
                    });
                });
            }
        }
    }
}
