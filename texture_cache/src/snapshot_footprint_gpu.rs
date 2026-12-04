//! The approved GPU inverse warp evaluated on D44's clipped pixel polygon.
//! Its immutable float vertices are also the sparse mip-demand geometry;
//! host arithmetic never substitutes a CPU `powf` for the sampled map.

use iced_core::Size;
use iced_wgpu::wgpu::{self, util::DeviceExt};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curved_storage_stages_validate_without_private_expanded_polygons() {
        let module = naga::front::wgsl::parse_str(CURVED_SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(CURVED_SHADER)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("curved storage stages validate");
        assert_eq!(module.entry_points.len(), 3);
        // The budget includes all simultaneously live expanded storage and readback.
        assert_eq!(CURVED_WORK_STRIDE, 8304);
        for (x, y, size) in work_windows(
            Size::new(19, 13),
            3 * CURVED_WORK_STRIDE,
            CURVED_WORK_STRIDE,
            1,
        ) {
            assert!(
                u64::from(size.width) * u64::from(size.height) * CURVED_WORK_STRIDE
                    <= 3 * CURVED_WORK_STRIDE
            );
            assert!(x + size.width <= 19 && y + size.height <= 13);
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn curved_boundaries_keep_domain_coverage_and_operands_across_work_windows() {
        use bytemuck::Zeroable as _;
        use iced_core::{Font, Pixels, renderer::Headless};
        let renderer = iced_test::futures::futures::executor::block_on(
            <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
        let pipeline = Pipeline::new(&gpu.device);
        let read = crate::read::ReadMap::from_uniform([
            [0.125, 0.0, 0.0, 0.0],
            [0.0, 0.125, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, f32::MAX],
        ]);
        let mut mapping = Mapping::zeroed();
        mapping.domain = [0.0, 0.0, 1.0, 1.0];
        mapping.flags = [1, 0, 0, 0];
        mapping.warp.phases = [1.0, 0.25, 0.1, 2.0];
        mapping.warp.curve = [1.0, 1.0, 0.0, 0.0];
        mapping.warp.extent = [1.0, 1.0, 1.0, 0.0];
        mapping.warp.inset_span = [0.0, 0.0, 1.0, 1.0];
        for second_cut in [false, true] {
            mapping.flags[1] = u32::from(second_cut);
            mapping.colour_read = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.5, 0.5, 0.0],
                [0.0, 0.0, 0.0, 0.75],
            ];
            let key = Key {
                read,
                mapping,
                origin: (0, 0),
                size: Size::new(8, 8),
            };
            let collect = |budget| {
                let mut values = vec![None; 64];
                pipeline.run_curved_windows_with_budget(
                    &gpu.device,
                    &gpu.queue,
                    key.clone(),
                    budget,
                    |tile| {
                        assert!(
                            tile.polygons.len() as u64
                                * std::mem::size_of::<CurvedPolygon>() as u64
                                <= budget
                        );
                        for y in 0..tile.key.size.height {
                            for x in 0..tile.key.size.width {
                                let (boundary, points) =
                                    tile.boundary_at(x, y).expect("active curve");
                                assert!(
                                    boundary.visible_fraction >= 0.0
                                        && boundary.visible_fraction <= 1.0
                                );
                                let index = (tile.key.origin.1 as usize + y as usize) * 8
                                    + tile.key.origin.0 as usize
                                    + x as usize;
                                values[index] = Some((
                                    boundary.domain,
                                    boundary.visible_fraction.to_bits(),
                                    points.to_vec(),
                                ));
                            }
                        }
                    },
                );
                values.into_iter().map(Option::unwrap).collect::<Vec<_>>()
            };
            let full = collect(CURVED_WORK_BYTES);
            let tiled = collect(3 * CURVED_WORK_STRIDE);
            assert_eq!(
                full, tiled,
                "all boundary operands/domain/coverage are partition exact"
            );
            if second_cut {
                assert!(full.iter().any(|v| v.0 == 1));
                assert!(full.iter().any(|v| v.0 == 0 && f32::from_bits(v.1) < 1.0));
            } else {
                for y in 0..8 {
                    for x in 0..7 {
                        for j in 0..16 {
                            let left = &full[y * 8 + x].2;
                            let right = &full[y * 8 + x + 1].2;
                            assert_eq!(
                                left[16 + j],
                                right[if j == 0 { 0 } else { 64 - j }],
                                "shared curved edge"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn actual_shader_footprints_preserve_active_warp_and_second_map_domains() {
        use bytemuck::Zeroable as _;
        use iced_core::{Font, Pixels, Rectangle, renderer::Headless};
        let renderer = iced_test::futures::futures::executor::block_on(
            <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
        let pipeline = Pipeline::new(&gpu.device);
        let read = crate::read::ReadMap::new(
            crate::read::Map64::IDENTITY,
            Rectangle::with_size(Size::new(1.0, 1.0)),
            (1.0, 1.0),
        )
        .unwrap();
        let mut mapping = Mapping::zeroed();
        mapping.domain = [0.0, 0.0, 1.0, 1.0];
        mapping.flags = [1, 0, 0, 0];
        mapping.warp.phases = [0.5, 0.5, 1.0, 2.0];
        mapping.warp.extent = [1.0, 1.0, 1.0, 0.0];
        mapping.warp.inset_span = [0.0, 0.0, 1.0, 1.0];
        let key = Key {
            read,
            mapping,
            origin: (0, 0),
            size: Size::new(1, 1),
        };
        let active = pipeline.run(&gpu.device, &gpu.queue, key.clone());
        let polygon = &active.polygons[0];
        assert_eq!(polygon.domain, 0);
        assert_eq!(polygon.count, 4);
        assert_eq!(
            &polygon.lattice[..4],
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        );
        assert_eq!(polygon.points.map(|p| p[0])[..4], [0.0, 1.0, 1.0, 0.0]);
        assert!(polygon.points[0][1] > 0.0 && polygon.points[0][1] < 1.0);
        assert!(
            polygon.points[2][1] > 1.0,
            "source exterior remains an actual coordinate, not a zero sentinel"
        );
        let mut dual = key;
        dual.mapping.flags = [0, 1, 0, 0];
        dual.mapping.colour_read = read.uniform();
        dual.mapping.colour_read[2] = [0.0, 0.0, -1.0, 0.0];
        assert_eq!(
            pipeline.run(&gpu.device, &gpu.queue, dual.clone()).polygons[0].domain,
            1
        );
        dual.mapping.colour_read[2] = [1.0, 0.0, -0.5, 0.0];
        assert_eq!(
            pipeline.run(&gpu.device, &gpu.queue, dual.clone()).polygons[0].domain,
            2
        );
        dual.mapping.colour_read[2] = [1.0, 0.0, 0.125, 0.0];
        dual.mapping.colour_read[3][3] = 0.25;
        let clipped = pipeline.run(&gpu.device, &gpu.queue, dual);
        assert_eq!(clipped.polygons[0].domain, 0);
        assert_eq!(clipped.polygons[0].visible_fraction, 0.125);
        assert_eq!(
            &clipped.polygons[0].lattice[..4],
            &[[0.0, 0.0], [0.125, 0.0], [0.125, 1.0], [0.0, 1.0]]
        );
        assert_eq!(
            &clipped.polygons[0].points[..4],
            &[[0.0, 0.0], [0.5, 0.0], [0.5, 4.0], [0.0, 8.0]]
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn finite_metric_overflow_keeps_actual_full_and_clipped_lattice() {
        use bytemuck::Zeroable as _;
        use iced_core::{Font, Pixels, renderer::Headless};
        let renderer = iced_test::futures::futures::executor::block_on(
            <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
        let pipeline = Pipeline::new(&gpu.device);
        let extent = 2.0_f32.powi(22);
        let mut mapping = Mapping::zeroed();
        mapping.domain = [0.0, 0.0, extent, extent];
        mapping.flags = [1, 0, 0, 0];
        mapping.warp.phases = [1.0, 0.25, 2.0_f32.powi(-24), 0.0];
        mapping.warp.curve = [1.0, 1.0, 0.0, 0.0];
        mapping.warp.extent = [extent, extent, 1.0, 0.0];
        mapping.warp.inset_span = [0.0, 0.0, 1.0, 1.0];
        for partial in [false, true] {
            let read = crate::read::ReadMap::from_uniform([
                [extent, 0.0, 0.0, 0.0],
                [0.0, extent, 0.0, 0.0],
                [if partial { 0.5 } else { 0.0 }, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, if partial { 1.25 } else { 0.0 }],
            ]);
            let result = pipeline.run(
                &gpu.device,
                &gpu.queue,
                Key {
                    read,
                    mapping,
                    origin: (0, 0),
                    size: Size::new(1, 1),
                },
            );
            let p = &result.polygons[0];
            assert_eq!(p.domain, 0);
            assert_eq!(p.count, 4);
            assert_eq!(p.visible_fraction, if partial { 0.5 } else { 1.0 });
            assert!(p.points[..4].iter().flatten().all(|v| v.is_finite()));
            assert_eq!(
                crate::snapshot_mip::choose_metrics(p.sum, p.det2),
                crate::snapshot_mip::FootprintLevels::Invalid
            );
            let edge = if partial { 0.5 } else { 1.0 };
            assert_eq!(
                &p.lattice[..4],
                &[[0.0, 0.0], [edge, 0.0], [edge, 1.0], [0.0, 1.0]]
            );
            assert!(matches!(
                crate::snapshot_stencil::mapped_class(
                    &p.points[..4],
                    &p.lattice[..4],
                    p.visible_fraction,
                    p.sum,
                    p.det2
                ),
                Some(crate::snapshot_stencil::Class::Area(_))
            ));
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn narrow_positive_width_is_area_domain_while_d43_keeps_its_cutoff() {
        use bytemuck::Zeroable as _;
        use iced_core::{Font, Pixels, renderer::Headless};
        let renderer = iced_test::futures::futures::executor::block_on(
            <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
        let source = format!(
            "{}\n{}",
            SHADER,
            r"
@compute @workgroup_size(8,8) fn domain_probe(@builtin(global_invocation_id) id:vec3<u32>) {
    if(any(id.xy>=mapped_params.size)){return;}
    let pixel=mapped_params.origin+vec2<i32>(id.xy);
    var polygon=fp_footprint(mapped_params.read,mapped_params.mapping,pixel);
    let h=fp_raw_corner(mapped_params.read,pixel,vec2<f32>(0.5));
    let point=vec2<f32>(mapped_params.read[3].x+divide(h.x,h.z),mapped_params.read[3].y+divide(h.y,h.z));
    let uv=(clamp(point,mapped_params.mapping.domain.xy,mapped_params.mapping.domain.xy+mapped_params.mapping.domain.zw)-mapped_params.mapping.domain.xy)/mapped_params.mapping.domain.zw;
    let actual=sample_warp_geometry(mapped_params.mapping.warp,uv);
    polygon.points[7]=vec2<f32>(sample_warp(mapped_params.mapping.warp,uv).z,actual.w);
    polygon.points[6]=actual.xy;
    output[id.y*mapped_params.size.x+id.x]=polygon;
}"
        );
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("point cutoff and area domain"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = Pipeline {
            curved: std::sync::OnceLock::new(),
            pipeline: gpu
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("domain_probe"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                }),
        };
        let read = crate::read::ReadMap::from_uniform([
            [0.001, 0.0, -0.00049, 0.0],
            [0.0, 0.001, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, f32::MAX],
        ]);
        let mut mapping = Mapping::zeroed();
        mapping.domain = [0.0, 0.0, 1.0, 1.0];
        mapping.flags = [1, 0, 0, 0];
        mapping.warp.phases = [1.0, 0.25, 0.00005, 2.0];
        mapping.warp.curve = [0.0, 1.0, 0.0, 0.0];
        mapping.warp.extent = [1.0, 1.0, 1.0, 0.0];
        mapping.warp.inset_span = [0.0, 0.0, 1.0, 1.0];
        let mut key = Key {
            read,
            mapping,
            origin: (0, 0),
            size: Size::new(1, 1),
        };
        let narrow = pipeline.run(&gpu.device, &gpu.queue, key.clone());
        let polygon = &narrow.polygons[0];
        assert_eq!(polygon.domain, 0);
        assert_eq!(narrow.minified(), Some(true));
        assert!(polygon.points[7][1] > 0.0 && polygon.points[7][1] <= 1e-4);
        assert!(
            polygon.points[6]
                .iter()
                .all(|&coordinate| (0.0..=1.0).contains(&coordinate)),
            "point lies inside source, so cutoff alone rejects it"
        );
        assert_eq!(polygon.points[7][0], 0.0, "D43 cutoff remains exact");
        key.mapping.warp.phases[2] = 0.0;
        assert_eq!(
            pipeline.run(&gpu.device, &gpu.queue, key.clone()).polygons[0].domain,
            2,
            "zero-width edge with positive interior is unbounded, not invalid"
        );
        key.mapping.warp.phases[1] = 1.0;
        assert_eq!(
            pipeline.run(&gpu.device, &gpu.queue, key).polygons[0].domain,
            1,
            "fully collapsed has no front area"
        );
    }

    #[test]
    fn bounded_work_windows_cover_long_rows_and_dispatch_edges_once() {
        for (size, bytes, stride, dispatch) in [
            (Size::new(23, 17), 88 * 5, 88, 1),
            (Size::new(19, 21), 16 * 100, 16, 1),
        ] {
            let mut visits = vec![0; size.width as usize * size.height as usize];
            for (x, y, tile) in work_windows(size, bytes, stride, dispatch) {
                assert!(u64::from(tile.width) * u64::from(tile.height) * stride <= bytes);
                assert!(tile.width.div_ceil(8) <= dispatch && tile.height.div_ceil(8) <= dispatch);
                for row in y..y + tile.height {
                    for column in x..x + tile.width {
                        visits[(row * size.width + column) as usize] += 1;
                    }
                }
            }
            assert!(visits.into_iter().all(|count| count == 1));
        }
    }
}

/// Physical work windows only: every logical pixel is visited exactly once.
pub(crate) fn work_windows(
    size: Size<u32>,
    bytes: u64,
    stride: u64,
    dispatch: u32,
) -> Vec<(u32, u32, Size<u32>)> {
    let cells = bytes / stride;
    assert!(cells > 0 && dispatch > 0);
    let edge = u64::from(dispatch) * 8;
    let width = u64::from(size.width).min(cells).min(edge) as u32;
    assert!(width > 0 && size.height > 0);
    let height = u64::from(size.height)
        .min(cells / u64::from(width))
        .min(edge) as u32;
    let mut windows = Vec::new();
    for y in (0..size.height).step_by(height as usize) {
        for x in (0..size.width).step_by(width as usize) {
            windows.push((
                x,
                y,
                Size::new(width.min(size.width - x), height.min(size.height - y)),
            ));
        }
    }
    windows
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Mapping {
    pub(crate) domain: [f32; 4],
    pub(crate) warp: crate::warp::SampleUniform,
    pub(crate) colour_read: [[f32; 4]; 4],
    pub(crate) colour_grid: [f32; 4],
    pub(crate) flags: [u32; 4],
}

impl PartialEq for Mapping {
    fn eq(&self, other: &Self) -> bool {
        bytemuck::bytes_of(self) == bytemuck::bytes_of(other)
    }
}

impl Mapping {
    /// Whether the actual warp needs the canonical curved boundary kernel.
    fn has_curved_boundary(&self) -> bool {
        let phases = self.warp.phases;
        self.flags[0] != 0
            && !(phases[0] <= 0.0 && phases[1] <= 0.0)
            && !(phases[2] == 1.0 && (phases[1] == 0.0 || phases[0] * phases[3] == 0.0))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Key {
    pub(crate) read: crate::read::ReadMap,
    pub(crate) mapping: Mapping,
    pub(crate) origin: (i32, i32),
    pub(crate) size: Size<u32>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Polygon {
    pub(crate) points: [[f32; 2]; 8],
    /// Actual GPU pre-warp destination lattice paired with `points`, after
    /// both inverse-read and colour-map near clipping, in retained order.
    pub(crate) lattice: [[f32; 2]; 8],
    pub(crate) count: u32,
    pub(crate) sum: f32,
    pub(crate) det2: f32,
    pub(crate) visible_fraction: f32,
    pub(crate) domain: u32,
    _padding: u32,
}

impl Polygon {
    pub(crate) fn footprint(&self) -> Option<crate::read::AreaFootprint> {
        let domain = match self.domain {
            0 => crate::read::AreaDomain::Finite,
            1 => crate::read::AreaDomain::NoFront,
            2 => crate::read::AreaDomain::Unbounded,
            _ => return None,
        };
        (self.count <= 8).then(|| crate::read::AreaFootprint {
            points: self.points[..self.count as usize].to_vec(),
            sum: self.sum,
            det2: self.det2,
            visible_fraction: self.visible_fraction,
            domain,
        })
    }
}

#[derive(Debug)]
pub(crate) struct Footprints {
    pub(crate) key: Key,
    pub(crate) polygons: Vec<Polygon>,
    pub(crate) curved: Vec<Boundary>,
    pub(crate) boundary_vertices: Vec<[f32; 2]>,
}

/// Curved geometry's domain/coverage are separate from base-polygon LOD.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Boundary {
    pub(crate) start: usize,
    pub(crate) count: usize,
    pub(crate) domain: u32,
    pub(crate) visible_fraction: f32,
}

// At most eight pre-warp clipped edges, sixteen points per edge. Clipping
// those128 edges against one colour-map near plane emits at most256 vertices.
const CURVED_CAPACITY: usize = 8 * 16 * 2;
const CURVED_WORK_BYTES: u64 = 4 * 1024 * 1024;
// Include the raw lattice,128 mapped vertices and output/readback storage.
const CURVED_RAW_STRIDE: u64 = 80;
const CURVED_MAPPED_STRIDE: u64 = 128 * 32;
const CURVED_WORK_STRIDE: u64 =
    CURVED_RAW_STRIDE + CURVED_MAPPED_STRIDE + 2 * std::mem::size_of::<CurvedPolygon>() as u64;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CurvedPolygon {
    points: [[f32; 2]; CURVED_CAPACITY],
    count: u32,
    domain: u32,
    visible_fraction: f32,
    padding: u32,
}

impl Footprints {
    #[cfg(test)]
    pub(crate) fn minified(&self) -> Option<bool> {
        self.polygons.iter().try_fold(false, |found, polygon| {
            use crate::{
                read::AreaDomain,
                snapshot_mip::{FootprintLevels, choose_metrics},
            };
            let footprint = polygon.footprint()?;
            match footprint.domain {
                AreaDomain::NoFront => Some(found),
                AreaDomain::Unbounded => Some(true),
                AreaDomain::Finite => match choose_metrics(footprint.sum, footprint.det2) {
                    FootprintLevels::Invalid => None,
                    FootprintLevels::LevelZero => Some(found),
                    FootprintLevels::Minified(_) => Some(true),
                },
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn window(&self, x: u32, y: u32, size: Size<u32>) -> Self {
        let mut key = self.key.clone();
        key.origin = (
            key.origin.0.checked_add(i32::try_from(x).unwrap()).unwrap(),
            key.origin.1.checked_add(i32::try_from(y).unwrap()).unwrap(),
        );
        key.size = size;
        let mut polygons = Vec::with_capacity(size.width as usize * size.height as usize);
        let mut curved = Vec::new();
        let mut boundary_vertices = Vec::new();
        for row in y..y + size.height {
            let start = row as usize * self.key.size.width as usize + x as usize;
            polygons.extend_from_slice(&self.polygons[start..start + size.width as usize]);
            if !self.curved.is_empty() {
                for boundary in &self.curved[start..start + size.width as usize] {
                    let mut copied = *boundary;
                    copied.start = boundary_vertices.len();
                    boundary_vertices.extend_from_slice(
                        &self.boundary_vertices[boundary.start..boundary.start + boundary.count],
                    );
                    curved.push(copied);
                }
            }
        }
        Self {
            key,
            polygons,
            curved,
            boundary_vertices,
        }
    }

    pub(crate) fn boundary_at(&self, x: u32, y: u32) -> Option<(&Boundary, &[[f32; 2]])> {
        let boundary = self
            .curved
            .get((u64::from(y) * u64::from(self.key.size.width) + u64::from(x)) as usize)?;
        Some((
            boundary,
            &self.boundary_vertices[boundary.start..boundary.start + boundary.count],
        ))
    }

    pub(crate) fn at(&self, x: u32, y: u32) -> Option<crate::read::AreaFootprint> {
        self.polygons
            .get((u64::from(y) * u64::from(self.key.size.width) + u64::from(x)) as usize)?
            .footprint()
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    read: [[f32; 4]; 4],
    mapping: Mapping,
    origin: [i32; 2],
    size: [u32; 2],
}

const SHADER: &str = concat!(
    include_str!("shader/divide.wgsl"),
    "\n",
    include_str!("shader/warp.wgsl"),
    "\n",
    include_str!("shader/footprint.wgsl"),
    "\n",
    "struct MappedParams { read: array<vec4<f32>,4>, mapping: FootprintMap, origin: vec2<i32>, size: vec2<u32> }\n",
    "@group(0) @binding(0) var<uniform> mapped_params: MappedParams;\n",
    "@group(0) @binding(1) var<storage,read_write> output: array<FootprintPolygon>;\n",
    "@compute @workgroup_size(8,8) fn mapped(@builtin(global_invocation_id) at: vec3<u32>) {\n",
    "if(any(at.xy>=mapped_params.size)){return;}\n",
    "output[at.y*mapped_params.size.x+at.x]=fp_footprint(mapped_params.read,mapped_params.mapping,mapped_params.origin+vec2<i32>(at.xy));}\n",
);

#[derive(Debug)]
pub(crate) struct Pipeline {
    pipeline: wgpu::ComputePipeline,
    curved: std::sync::OnceLock<CurvedPipelines>,
}

const CURVED_SHADER: &str = concat!(
    include_str!("shader/divide.wgsl"),
    "\n",
    include_str!("shader/warp.wgsl"),
    "\n",
    include_str!("shader/footprint.wgsl"),
    "\n",
    include_str!("shader/footprint_curved.wgsl"),
);

#[derive(Debug)]
struct CurvedPipelines {
    layout: wgpu::BindGroupLayout,
    stages: [wgpu::ComputePipeline; 3],
}

impl CurvedPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let _span = crate::timing::cpu_span("curved geometry cold pipelines");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("canonical n16 streamed boundary"),
            source: wgpu::ShaderSource::Wgsl(CURVED_SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bounded curved geometry stages"),
            entries: &std::array::from_fn::<_, 4, _>(|binding| wgpu::BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: false }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let stages = ["curved_raw", "curved_map", "curved_finish"].map(|entry| {
            let _stage = crate::timing::cpu_span("curved geometry cold stage");
            if crate::timing::cpu_enabled() {
                eprintln!("curved pipeline begin {entry}");
            }
            let stage = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            if crate::timing::cpu_enabled() {
                eprintln!("curved pipeline end {entry}");
            }
            stage
        });
        Self { layout, stages }
    }
}

fn read_curved_boundaries(device: &wgpu::Device, readback: &wgpu::Buffer, tile: &mut Footprints) {
    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("curved geometry wait");
    rx.recv().expect("curved callback").expect("curved mapped");
    if crate::timing::cpu_enabled() {
        eprintln!("curved readback end");
    }
    let data = readback.slice(..).get_mapped_range();
    for polygon in bytemuck::cast_slice::<u8, CurvedPolygon>(&data) {
        assert_ne!(
            polygon.domain, 4,
            "curved clip exceeded its proven capacity; no truncated geometry is accepted"
        );
        assert!(
            polygon.count as usize <= CURVED_CAPACITY,
            "proven curved clip vertex bound"
        );
        let start = tile.boundary_vertices.len();
        tile.boundary_vertices
            .extend_from_slice(&polygon.points[..polygon.count as usize]);
        tile.curved.push(Boundary {
            start,
            count: polygon.count as usize,
            domain: polygon.domain,
            visible_fraction: polygon.visible_fraction,
        });
    }
    drop(data);
    readback.unmap();
    crate::diagnostics::add(|local| &local.snapshot_warp_readbacks, 1);
}

impl Pipeline {
    /// Stream expanded boundaries; no whole-raster n16 allocation is retained.
    /// Consumers must use boundary domain/coverage with base Polygon LOD only.
    pub(crate) fn run_curved_windows(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: Key,
        consume: impl FnMut(Footprints),
    ) {
        self.run_curved_windows_with_budget(device, queue, key, CURVED_WORK_BYTES, consume);
    }

    fn run_curved_windows_with_budget(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: Key,
        work_bytes: u64,
        mut consume: impl FnMut(Footprints),
    ) {
        if !key.mapping.has_curved_boundary() {
            consume(self.run(device, queue, key));
            return;
        }
        let pipeline = self.curved.get_or_init(|| CurvedPipelines::new(device));
        let stride = std::mem::size_of::<CurvedPolygon>() as u64;
        let budget = work_bytes.min(u64::from(device.limits().max_storage_buffer_binding_size));
        assert!(device.limits().max_compute_workgroups_per_dimension >= 128);
        for (x, y, size) in work_windows(
            key.size,
            budget,
            CURVED_WORK_STRIDE,
            device.limits().max_compute_workgroups_per_dimension,
        ) {
            let mut tile_key = key.clone();
            tile_key.origin = (
                i32::try_from(i64::from(key.origin.0) + i64::from(x)).expect("curved x origin"),
                i32::try_from(i64::from(key.origin.1) + i64::from(y)).expect("curved y origin"),
            );
            tile_key.size = size;
            let mut tile = self.run(device, queue, tile_key.clone());
            let mut mapping = key.mapping;
            mapping.flags[3] = 16; // Fixed canonical kernel, not a quality knob.
            let params = Params {
                read: key.read.uniform(),
                mapping,
                origin: [tile_key.origin.0, tile_key.origin.1],
                size: [size.width, size.height],
            };
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bytes = u64::from(size.width) * u64::from(size.height) * stride;
            let output = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bounded curved geometry"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let storage = |label, stride| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: u64::from(size.width) * u64::from(size.height) * stride,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };
            let raw = storage("bounded raw curved lattice", CURVED_RAW_STRIDE);
            let mapped = storage("bounded mapped curved vertices", CURVED_MAPPED_STRIDE);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: raw.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mapped.as_entire_binding(),
                    },
                ],
            });
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            for (stage, depth) in pipeline.stages.iter().zip([1, 128, 1]) {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(stage);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), depth);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
            if crate::timing::cpu_enabled() {
                eprintln!("curved submit begin bytes={bytes}");
            }
            queue.submit([encoder.finish()]);
            if crate::timing::cpu_enabled() {
                eprintln!("curved submit end; readback begin");
            }
            read_curved_boundaries(device, &readback, &mut tile);
            consume(tile);
        }
    }

    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("actual warped snapshot footprint"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("actual warped snapshot footprint"),
            layout: None,
            module: &module,
            entry_point: Some("mapped"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            pipeline,
            curved: std::sync::OnceLock::new(),
        }
    }

    pub(crate) fn run(&self, device: &wgpu::Device, queue: &wgpu::Queue, key: Key) -> Footprints {
        use bytemuck::Zeroable as _;

        let stride = std::mem::size_of::<Polygon>() as u64;
        let mut polygons = vec![
            Polygon::zeroed();
            (u64::from(key.size.width) * u64::from(key.size.height)) as usize
        ];
        for (x, y, size) in work_windows(
            key.size,
            u64::from(device.limits().max_storage_buffer_binding_size),
            stride,
            device.limits().max_compute_workgroups_per_dimension,
        ) {
            let params = Params {
                read: key.read.uniform(),
                mapping: key.mapping,
                origin: [
                    i32::try_from(i64::from(key.origin.0) + i64::from(x))
                        .expect("footprint raster origin"),
                    i32::try_from(i64::from(key.origin.1) + i64::from(y))
                        .expect("footprint raster origin"),
                ],
                size: [size.width, size.height],
            };
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mapped footprint geometry"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bytes = u64::from(size.width) * u64::from(size.height) * stride;
            let output = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mapped footprint vertices"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mapped footprint sparse demand"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: output.as_entire_binding(),
                    },
                ],
            });
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
            queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = tx.send(result);
                });
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("mapped footprint readback wait");
            rx.recv()
                .expect("mapped footprint readback callback")
                .expect("mapped footprint readable");
            let data = readback.slice(..).get_mapped_range();
            let values: &[Polygon] = bytemuck::cast_slice(&data);
            for row in 0..size.height {
                let destination = (y + row) as usize * key.size.width as usize + x as usize;
                let source = row as usize * size.width as usize;
                polygons[destination..destination + size.width as usize]
                    .copy_from_slice(&values[source..source + size.width as usize]);
            }
            drop(data);
            readback.unmap();
            crate::diagnostics::add(|local| &local.snapshot_warp_readbacks, 1);
        }
        crate::diagnostics::add(
            |local| &local.snapshot_warp_footprints,
            polygons.len() as u64,
        );
        Footprints {
            key,
            polygons,
            curved: Vec::new(),
            boundary_vertices: Vec::new(),
        }
    }
}
