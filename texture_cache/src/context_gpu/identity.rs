//! Exact Over for a single native identity plane. Whole pixels stay on
//! the GPU. A sparse transfer carries the original operands of partial
//! pixels to the same-frame exact decision before later segments draw.
use super::{GpuPlan, correction::Corrector, single};
use crate::blend::counts;
use crate::coverage::run::{ElementOp, RunElement};
use iced_core::Rectangle;
use iced_wgpu::wgpu::{self, util::DeviceExt as _};
use std::sync::{Arc, Weak};

pub(super) struct Pipeline {
    compute: wgpu::ComputePipeline,
    levels: wgpu::Buffer,
    scratch: Option<wgpu::Buffer>,
    covered: Option<(Weak<GpuPlan>, Arc<Coverage>)>,
}

pub(super) struct Draw {
    pub(super) shown: Rectangle<u32>,
    pitch: u32,
    scratch: wgpu::Buffer,
    group: wgpu::BindGroup,
    covered: Option<Arc<Coverage>>,
}

pub(super) fn transferable(target: &wgpu::Texture) -> bool {
    crate::blend::exact_format(target.format()).is_some()
        && target.sample_count() == 1
        && target
            .usage()
            .contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST)
}

pub(super) fn pitch(
    device: &wgpu::Device,
    shown: Rectangle<u32>,
    budget: u64,
    cuts: usize,
) -> Option<u32> {
    let pitch = shown
        .width
        .next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / 4);
    let bytes = u64::from(pitch) * 4 * u64::from(shown.height) + 20 * cuts as u64;
    let coverage_words = if cuts == 0 {
        1
    } else {
        u64::from(shown.width) * u64::from(shown.height)
    };
    let level_bytes = (4096 + 3 * 256 + coverage_words) * 4;
    let limits = device.limits();
    (limits.max_storage_buffers_per_shader_stage >= 2
        && limits.max_compute_workgroup_size_x >= 8
        && limits.max_compute_invocations_per_workgroup >= 8
        && level_bytes <= u64::from(limits.max_storage_buffer_binding_size)
        && level_bytes <= limits.max_buffer_size
        && bytes <= u64::from(limits.max_storage_buffer_binding_size)
        && bytes <= limits.max_buffer_size
        && bytes <= budget.saturating_mul(16)
        && shown.width.div_ceil(8).max(shown.height) <= limits.max_compute_workgroups_per_dimension)
        .then_some(pitch)
}

impl Pipeline {
    pub(super) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("whole identity context"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shader/context_identity.wgsl").into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("whole identity context"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[(
                    "BGRA",
                    f64::from(u32::from(format == wgpu::TextureFormat::Bgra8UnormSrgb)),
                )],
                ..Default::default()
            },
            cache: None,
        });
        let mut table = crate::blend::Tables::new().identity_levels();
        table.push(0); // Minimum size of the trailing runtime array.
        let levels = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whole identity colour levels"),
            contents: bytemuck::cast_slice(&table),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Self {
            compute: pipeline,
            levels,
            scratch: None,
            covered: None,
        }
    }

    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        source: &wgpu::TextureView,
        origin: [i32; 2],
        shown: Rectangle<u32>,
        pitch: u32,
        cut_plan: Option<&Arc<GpuPlan>>,
    ) -> Draw {
        let covered = cut_plan.map(|plan| {
            let key = Arc::downgrade(plan);
            if let Some((cached, coverage)) = &self.covered
                && cached.ptr_eq(&key)
            {
                return coverage.clone();
            }
            let coverage = Arc::new(Coverage::new(plan, device));
            self.covered = Some((key, coverage.clone()));
            coverage
        });
        let cuts = covered.as_ref().map_or(0, |c| c.edges.len());
        let bytes = u64::from(pitch) * 4 * u64::from(shown.height) + 20 * cuts as u64;
        if self.scratch.as_ref().is_none_or(|b| b.size() < bytes) {
            self.scratch = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("whole identity destination bytes"),
                size: bytes,
                mapped_at_creation: false,
                usage: wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::STORAGE,
            }));
        }
        let scratch = self.scratch.as_ref().expect("sized scratch");
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whole identity region"),
            contents: bytemuck::cast_slice(&[
                origin[0] as u32,
                origin[1] as u32,
                shown.width,
                shown.height,
                pitch,
                if covered.is_some() {
                    pitch * shown.height
                } else {
                    0
                },
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bindings = [
            wgpu::BindingResource::TextureView(source),
            uniform.as_entire_binding(),
            covered
                .as_ref()
                .map_or(&self.levels, |c| &c.levels)
                .as_entire_binding(),
            scratch.as_entire_binding(),
        ];
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whole identity region"),
            layout: &self.compute.get_bind_group_layout(0),
            entries: &std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: bindings[i].clone(),
            }),
        });
        Draw {
            shown,
            pitch,
            scratch: scratch.clone(),
            group,
            covered,
        }
    }

    pub(super) fn render(
        &self,
        draw: &Draw,
        target: &wgpu::TextureView,
        clip: Rectangle<u32>,
        encoder: &mut wgpu::CommandEncoder,
        timer: Option<&crate::timing::Timer>,
    ) {
        let tex = wgpu::TexelCopyTextureInfo {
            texture: target.texture(),
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: clip.x,
                y: clip.y,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        };
        let buf = wgpu::TexelCopyBufferInfo {
            buffer: &draw.scratch,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 4
                    * (u64::from(clip.y - draw.shown.y) * u64::from(draw.pitch)
                        + u64::from(clip.x - draw.shown.x)),
                bytes_per_row: Some(draw.pitch * 4),
                rows_per_image: None,
            },
        };
        let size = wgpu::Extent3d {
            width: clip.width,
            height: clip.height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(tex, buf, size);
        counts::add(&counts::EXACT_PASSES, 1);
        counts::add(&counts::COPIES, 1);
        counts::add(
            &counts::COPIED_BYTES,
            u64::from(clip.width) * u64::from(clip.height) * 4,
        );
        let stamp = crate::timing::begin(timer, "context identity");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("whole identity context"),
            timestamp_writes: stamp.as_ref().map(crate::timing::PassTimer::compute_writes),
        });
        pass.set_pipeline(&self.compute);
        pass.set_bind_group(0, &draw.group, &[]);
        pass.dispatch_workgroups(draw.shown.width.div_ceil(8), draw.shown.height, 1);
        drop(pass);
        crate::timing::finish(stamp, encoder);
        encoder.copy_buffer_to_texture(buf, tex, size);
    }
}

/// Whole and empty samples can be decided by the existing native Over.
/// Keep only the remaining edge pixels for the exact same-frame decision.
struct Coverage {
    levels: wgpu::Buffer,
    edges: Vec<([u32; 2], [u32; 4])>,
}

impl Coverage {
    fn new(plan: &GpuPlan, device: &wgpu::Device) -> Self {
        let mut data = crate::blend::Tables::new().identity_levels();
        let mut edges = Vec::new();
        let [left, top, right, bottom] = plan.elements[0].1;
        for y in 0..plan.size[1] {
            for x in 0..plan.size[0] {
                let area = single::coverage(plan, x, y);
                let class = if x < left
                    || y < top
                    || x >= right
                    || y >= bottom
                    || area[1] == 0 && area[3] == 0
                {
                    1
                } else if area == [1 << 31, 1 << 31, 1, 0] {
                    0
                } else {
                    edges.push(([x, y], area));
                    edges.len() as u32 + 1
                };
                data.push(class);
            }
        }
        let levels = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("identity levels and coverage"),
            contents: bytemuck::cast_slice(&data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Self { levels, edges }
    }
}

pub(super) struct Edges {
    corrector: Corrector,
    plan: Arc<GpuPlan>,
    covered: Arc<Coverage>,
    staging: wgpu::Buffer,
    target: wgpu::Texture,
    shown: Rectangle<u32>,
    clip: Rectangle<u32>,
}

impl Draw {
    /// Encode the transfer beside its producing dispatch. Only the target
    /// scissor was copied into the scratch buffer, so the decision below
    /// must also ignore every edge outside it.
    pub(super) fn read_edges(
        &self,
        corrector: &Corrector,
        plan: &Arc<GpuPlan>,
        target: &wgpu::TextureView,
        clip: Rectangle<u32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Option<Edges> {
        let covered = self.covered.as_ref().filter(|c| !c.edges.is_empty())?;
        let bytes = covered.edges.len() as u64 * 20;
        let staging = corrector.staging(bytes);
        encoder.copy_buffer_to_buffer(
            &self.scratch,
            u64::from(self.pitch) * u64::from(self.shown.height) * 4,
            &staging,
            0,
            bytes,
        );
        Some(Edges {
            corrector: corrector.clone(),
            plan: plan.clone(),
            covered: covered.clone(),
            staging,
            target: target.texture().clone(),
            shown: self.shown,
            clip,
        })
    }
}

impl Edges {
    pub(super) fn finish(self) {
        let bytes = self
            .corrector
            .mapped(&self.staging, std::time::Instant::now());
        let e = &self.plan.context.elements[0];
        let element = RunElement {
            footprint: &e.footprint,
            block: e.block,
            op: ElementOp::Over,
        };
        let bgra = self.target.format() == wgpu::TextureFormat::Bgra8UnormSrgb;
        let mut output = Vec::<u8>::new();
        let mut start = [0; 2];
        let flush = |start: [u32; 2], out: &[u8]| {
            if !out.is_empty() {
                self.corrector.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        origin: wgpu::Origin3d {
                            x: start[0],
                            y: start[1],
                            z: 0,
                        },
                        ..self.target.as_image_copy()
                    },
                    out,
                    wgpu::TexelCopyBufferLayout::default(),
                    wgpu::Extent3d {
                        width: out.len() as u32 / 4,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
            }
        };
        for ((point, area), record) in self.covered.edges.iter().zip(bytes.as_chunks::<20>().0) {
            let x = self.shown.x + point[0];
            let y = self.shown.y + point[1];
            if x < self.clip.x
                || y < self.clip.y
                || x >= self.clip.x + self.clip.width
                || y >= self.clip.y + self.clip.height
            {
                continue;
            }
            if start[1] != y || start[0] + output.len() as u32 / 4 != x {
                flush(start, &output);
                output.clear();
                start = [x, y];
            }
            let raw = std::array::from_fn(|i| {
                u32::from_le_bytes(record[4 * i..4 * i + 4].try_into().unwrap())
            });
            let dst = record[16..20].try_into().unwrap();
            let mut result = single::decide(&self.plan, &element, *point, raw, dst, *area);
            if bgra {
                result.swap(0, 2);
            }
            output.extend(result);
        }
        flush(start, &output);
    }
}
