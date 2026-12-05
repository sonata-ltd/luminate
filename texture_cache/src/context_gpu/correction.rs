//! Same-frame CPU decisions for pixels the GPU cannot certify. Only a
//! count is read when every pixel is decided; otherwise read flagged IDs
//! and their samples, retain exact geometry, and draw sparse corrections.

use std::sync::{Arc, OnceLock, atomic::Ordering};

use iced_wgpu::wgpu;

use super::{Band, ContextPrimitive, Drawn, REPORT_SIZE, segment_stats, submit_prefix};
use crate::coverage::run::{ElementOp, RunElement, Space};
use crate::coverage::{Q, run};
use wgpu::util::DeviceExt as _;

#[derive(Clone)]
pub(super) struct Corrector {
    device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    pipeline: Arc<OnceLock<wgpu::RenderPipeline>>,
    #[cfg(test)]
    builds: Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    flagged: Arc<std::sync::atomic::AtomicU64>,
}

impl Corrector {
    pub(super) fn finish(
        &self,
        primitive: &ContextPrimitive,
        drawn: &Drawn,
        band: &Band,
        target: &wgpu::TextureView,
        clip: iced_core::Rectangle<u32>,
    ) {
        let _span = crate::timing::cpu_span("context correction total");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("post-segment exact pixel decisions"),
            });
        if drawn.host {
            super::single::finish(self, primitive, drawn, band, target, clip, &mut encoder);
            return;
        }
        self.trace_pixel(primitive, drawn, band, &mut encoder);
        self.correct(primitive, drawn, band, &mut encoder, target);
        {
            let _span = crate::timing::cpu_span("correction final submit");
            self.queue.submit(Some(encoder.finish()));
        }
        segment_stats(|s| s.submissions += 1);
    }
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            format,
            pipeline: Arc::new(OnceLock::new()),
            #[cfg(test)]
            builds: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            #[cfg(test)]
            flagged: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    #[cfg(test)]
    pub(super) fn build_count(&self) -> usize {
        self.builds.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn flagged_count(&self) -> u64 {
        self.flagged.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn pipeline_owner(&self) -> std::sync::Weak<OnceLock<wgpu::RenderPipeline>> {
        Arc::downgrade(&self.pipeline)
    }

    fn build_pipeline(&self) -> wgpu::RenderPipeline {
        let _span = crate::timing::cpu_span("context correction pipeline");
        #[cfg(test)]
        let _ = self.builds.fetch_add(1, Ordering::Relaxed);
        let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("exact context corrections"),
            source: wgpu::ShaderSource::Wgsl(r"
                struct V { @builtin(position) position: vec4<f32>, @location(0) colour: vec4<f32> }
                @vertex fn vertex(@location(0) position: vec2<f32>, @location(1) colour: vec4<f32>) -> V {
                    return V(vec4<f32>(position, 0.0, 1.0), colour);
                }
                @fragment fn fragment(v: V) -> @location(0) vec4<f32> { return v.colour; }
            ".into()),
        });
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("exact context corrections"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vertex"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: 24,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4],
                    }],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fragment"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::PointList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
    }

    pub(super) fn staging(&self, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flagged context readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    /// The only wait is explicit and counted, including the zero-count
    /// probe. Prefix submission preserves previous draws and uploads.
    pub(super) fn read(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
    ) -> Vec<u8> {
        let _span = crate::timing::cpu_span("correction readback submit wait copy");
        let started = std::time::Instant::now();
        submit_prefix(&self.device, &self.queue, encoder);
        self.mapped(staging, started)
    }

    /// Read a transfer already submitted with its producing command stream.
    pub(super) fn mapped(&self, staging: &wgpu::Buffer, started: std::time::Instant) -> Vec<u8> {
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
        crate::diagnostics::add(|local| &local.sync_readbacks, 1);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("context decision readback device poll");
        receive
            .recv()
            .expect("context decision mapping callback")
            .expect("context decision readback mapping");
        let bytes = staging.slice(..).get_mapped_range().to_vec();
        staging.unmap();
        segment_stats(|s| {
            s.readbacks += 1;
            s.wait_ns += u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        });
        bytes
    }

    // Temporary diagnostic: actual Stage-S operands and source bytes at one
    // selected global pixel. No work/readback without the explicit env hook.
    #[allow(
        clippy::too_many_lines,
        reason = "keep the trace buffer offsets beside their decoding"
    )]
    fn trace_pixel(
        &self,
        primitive: &ContextPrimitive,
        drawn: &Drawn,
        band: &Band,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let Ok(spec) = std::env::var("LUMINATE_TRACE_SAMPLE_PIXEL") else {
            return;
        };
        let Some((x, y)) = spec.split_once(',') else {
            return;
        };
        let (Ok(px), Ok(py)) = (x.parse::<i32>(), y.parse::<i32>()) else {
            return;
        };
        let plan = &primitive.plan;
        let (x, y) = (
            i64::from(px) - i64::from(plan.origin[0]),
            i64::from(py) - i64::from(plan.origin[1]),
        );
        if x < 0 || y < 0 || x >= i64::from(plan.size[0]) || y >= i64::from(plan.size[1]) {
            return;
        }
        let (x, y) = (x as u32, y as u32);
        if x < band.bounds[0] || x >= band.bounds[2] || y < band.bounds[1] || y >= band.bounds[3] {
            return;
        }
        let (entries, _) = primitive.sample_entries();
        for (element, &(index, region)) in entries.iter().enumerate() {
            if primitive.marker == Some(element)
                || x < region[0]
                || x >= region[2]
                || y < region[1]
                || y >= region[3]
            {
                continue;
            }
            let Some((view, params)) = primitive
                .planes
                .iter()
                .chain(&primitive.backdrops)
                .nth(index)
                .and_then(Option::as_ref)
            else {
                continue;
            };
            let staging = self.staging(128);
            let copy = |encoder: &mut wgpu::CommandEncoder,
                        texture: &wgpu::Texture,
                        x: u32,
                        y: u32,
                        offset: u64| {
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset,
                            bytes_per_row: None,
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
            };
            let (ax, ay) = band.places[element];
            let (ax, ay) = (
                ax + x - region[0].max(band.bounds[0]),
                ay + y - region[1].max(band.bounds[1]),
            );
            copy(encoder, &drawn.atlas_texture, ax, ay, 0);
            let writes_mask = super::shader_source::writes_mask(drawn.sample_features);
            if writes_mask {
                copy(encoder, &drawn.mask_texture, ax, ay, 16);
            }
            let point = params.source_read().eval((i64::from(px), i64::from(py)));
            let footprint = params
                .source_read()
                .area_footprint((i64::from(px), i64::from(py)));
            let mut taps = Vec::new();
            let mut footprint_row = Vec::new();
            let texture = view.texture();
            let rgba8 = matches!(
                texture.format(),
                wgpu::TextureFormat::Rgba8Unorm
                    | wgpu::TextureFormat::Rgba8UnormSrgb
                    | wgpu::TextureFormat::Bgra8Unorm
                    | wgpu::TextureFormat::Bgra8UnormSrgb
            );
            if rgba8
                && texture.usage().contains(wgpu::TextureUsages::COPY_SRC)
                && params.family[3] == 0
            {
                if let Some(footprint) = &footprint {
                    let x = footprint
                        .points
                        .iter()
                        .map(|p| p[0])
                        .fold(f32::INFINITY, f32::min)
                        .floor() as i32
                        - params.window[0] as i32;
                    let y = footprint
                        .points
                        .iter()
                        .map(|p| p[1])
                        .fold(f32::INFINITY, f32::min)
                        .floor() as i32
                        - params.window[1] as i32;
                    if y >= 0 && y < texture.height() as i32 {
                        for dx in 0..8 {
                            if x + dx >= 0 && x + dx < texture.width() as i32 {
                                copy(
                                    encoder,
                                    texture,
                                    (x + dx) as u32,
                                    y as u32,
                                    64 + footprint_row.len() as u64 * 4,
                                );
                                footprint_row.push((x + dx, y));
                            }
                        }
                    }
                }
                if let Some((u, v)) = point {
                    let u = u.clamp(params.per_unit[2], params.per_unit[2] + params.per_unit[0]);
                    let v = v.clamp(params.per_unit[3], params.per_unit[3] + params.per_unit[1]);
                    let start = (
                        (u - 0.5).floor() as i32 - params.window[0] as i32,
                        (v - 0.5).floor() as i32 - params.window[1] as i32,
                    );
                    for (i, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                        let tx = (start.0 + dx).clamp(0, texture.width() as i32 - 1) as u32;
                        let ty = (start.1 + dy).clamp(0, texture.height() as i32 - 1) as u32;
                        copy(encoder, texture, tx, ty, 20 + i as u64 * 4);
                        taps.push((tx, ty));
                    }
                }
            }
            let mut area_at = None;
            let mut class_copied = false;
            if let Some((area, class)) =
                primitive.snapshot_areas.get(index).and_then(Option::as_ref)
            {
                let at = (
                    px - params.snapshot_area[0] as i32,
                    py - params.snapshot_area[1] as i32,
                );
                if at.0 >= 0
                    && at.1 >= 0
                    && at.0 < area.texture().width() as i32
                    && at.1 < area.texture().height() as i32
                    && area
                        .texture()
                        .usage()
                        .contains(wgpu::TextureUsages::COPY_SRC)
                {
                    copy(encoder, area.texture(), at.0 as u32, at.1 as u32, 36);
                    area_at = Some(at);
                    if let Some(class) = class {
                        // Rgba32Float copies require a 16-byte aligned offset.
                        copy(encoder, class.texture(), at.0 as u32, at.1 as u32, 48);
                        class_copied = true;
                    }
                }
            }
            let bytes = self.read(encoder, &staging);
            let retained_class = class_copied.then(|| {
                std::array::from_fn::<_, 4, _>(|c| {
                    f32::from_le_bytes(bytes[48 + c * 4..52 + c * 4].try_into().unwrap())
                })
            });
            let sample: [u32; 4] = std::array::from_fn(|c| {
                u32::from_le_bytes(bytes[c * 4..c * 4 + 4].try_into().unwrap())
            });
            let mask = if writes_mask {
                f32::from_le_bytes(bytes[16..20].try_into().unwrap())
            } else {
                1.0
            };
            let source: Vec<_> = taps
                .iter()
                .enumerate()
                .map(|(i, at)| (at, &bytes[20 + i * 4..24 + i * 4]))
                .collect();
            let footprint_bytes: Vec<_> = footprint_row
                .iter()
                .enumerate()
                .map(|(i, at)| (at, &bytes[64 + i * 4..68 + i * 4]))
                .collect();
            eprintln!(
                "SAMPLE_TRACE id={} pixel=({px},{py}) plan={:?}/{:?} grid={:?} element={element} plane={index} group={:?} format={:?} dims={}x{} point={point:?} footprint={footprint:?} sample={sample:?} mask={mask:?} taps={source:?} footprint_row={footprint_bytes:?} area_at={area_at:?} retained_class={retained_class:?} area={:?} params={params:?}",
                primitive.id,
                plan.origin,
                plan.size,
                primitive.grid,
                primitive.groups.get(index),
                texture.format(),
                texture.width(),
                texture.height(),
                &bytes[36..40]
            );
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the flagged-pixel readback and exact store share one transaction"
    )]
    pub(super) fn correct(
        &self,
        primitive: &ContextPrimitive,
        drawn: &Drawn,
        band: &Band,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
    ) {
        let count_buffer = self.staging(REPORT_SIZE);
        encoder.copy_buffer_to_buffer(&drawn.report, 0, &count_buffer, 0, REPORT_SIZE);
        let count_bytes = self.read(encoder, &count_buffer);
        let count = u32::from_le_bytes(count_bytes[..4].try_into().expect("count"));
        #[cfg(test)]
        let _ = self.flagged.fetch_add(u64::from(count), Ordering::Relaxed);
        if crate::timing::cpu_enabled() {
            eprintln!(
                "overview correction: flagged={count} plan={}x{}",
                primitive.plan.size[0], primitive.plan.size[1]
            );
        }
        if count == 0 {
            return;
        }
        let _ = crate::diagnostics::gpu()
            .context_undecided
            .fetch_add(u64::from(count), Ordering::Relaxed);
        if primitive.mark {
            return;
        }
        let plan = &primitive.plan;
        let entry_bytes = primitive.report_entry_bytes();
        let payload_bytes = u64::from(count) * entry_bytes;
        let records_buffer = self.staging(payload_bytes);
        encoder.copy_buffer_to_buffer(
            &drawn.report,
            REPORT_SIZE,
            &records_buffer,
            0,
            payload_bytes,
        );
        let records = self.read(encoder, &records_buffer);
        let outside: Vec<[u8; 4]> = if primitive.scope_underlay.is_some() {
            records
                .chunks_exact(entry_bytes as usize)
                .map(|bytes| bytes[8..12].try_into().expect("stored native O bytes"))
                .collect()
        } else {
            Vec::new()
        };
        let records: Vec<(u32, [u8; 4])> = records
            .chunks_exact(entry_bytes as usize)
            .map(|r| {
                (
                    u32::from_le_bytes(r[..4].try_into().expect("pixel index")),
                    r[4..8].try_into().expect("stored native N bytes"),
                )
            })
            .collect();
        // Copies are 16 bytes each and use no row padding for one texel.
        // Read only elements whose sample was actually written at the
        // flagged pixel; every other element's footprint misses it.
        let (sample_entries, filtered_entries) = primitive.sample_entries();
        let mut reads = Vec::new();
        for (pixel, &(index, _)) in records.iter().enumerate() {
            let (x, y) = (index % plan.size[0], index / plan.size[0]);
            for (element, (_, region)) in sample_entries.iter().enumerate() {
                if primitive.marker == Some(element) {
                    continue;
                }
                if x < region[0] || x >= region[2] || y < region[1] || y >= region[3] {
                    continue;
                }
                let (ax, ay) = band.places[element];
                reads.push((
                    pixel,
                    element,
                    ax + x - region[0].max(band.bounds[0]),
                    ay + y - region[1].max(band.bounds[1]),
                ));
            }
        }
        let mut samples = vec![vec![[0_u32; 4]; sample_entries.len()]; records.len()];
        // The parallel R32Uint atlas carries the canonical role mask's f32
        // bits. It is not a colour operand and must never be rounded to the
        // sample atlas's fixed24 representation.
        let mut masks = vec![vec![1.0_f32.to_bits(); sample_entries.len()]; records.len()];
        if !reads.is_empty() {
            // RGBA32Uint copies require a 16-byte-aligned buffer offset.
            // Keep one padded 32-byte record: colour at 0, mask at 16.
            let buffer = self.staging(reads.len() as u64 * 32);
            for (i, &(_, _, x, y)) in reads.iter().enumerate() {
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &drawn.atlas_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: i as u64 * 32,
                            bytes_per_row: None,
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
                if !super::shader_source::writes_mask(drawn.sample_features) {
                    continue;
                }
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &drawn.mask_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: i as u64 * 32 + 16,
                            bytes_per_row: None,
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
            }
            let bytes = self.read(encoder, &buffer);
            for ((pixel, element, _, _), raw) in reads.iter().zip(bytes.as_chunks::<32>().0) {
                samples[*pixel][*element] = std::array::from_fn(|c| {
                    u32::from_le_bytes(raw[c * 4..c * 4 + 4].try_into().expect("sample"))
                        & 0x1ff_ffff
                });
                if super::shader_source::writes_mask(drawn.sample_features) {
                    masks[*pixel][*element] =
                        u32::from_le_bytes(raw[16..20].try_into().expect("group mask"));
                }
            }
        }
        let elements: Vec<_> = plan
            .context
            .elements
            .iter()
            .map(|e| RunElement {
                footprint: &e.footprint,
                block: e.block,
                op: match primitive.ops[e.plane] {
                    crate::runs::RunOp::Over => ElementOp::Over,
                    crate::runs::RunOp::Replace { opacity } => ElementOp::Replace {
                        opacity: crate::coverage::q32(opacity.clamp(0.0, 1.0))
                            .expect("finite opacity"),
                    },
                },
            })
            .collect();
        let mut vertices = Vec::<[f32; 6]>::with_capacity(records.len());
        let groups: Vec<_> = plan
            .context
            .elements
            .iter()
            .map(|element| primitive.groups[element.plane].clone())
            .collect();
        let paintings: Vec<_> = plan
            .context
            .elements
            .iter()
            .map(|element| element.painting)
            .collect();
        let start = std::time::Instant::now();
        let decide_span = crate::timing::cpu_span("exact CPU pixel decisions");
        for (pixel, (((index, stored), samples), masks)) in
            records.iter().zip(samples).zip(masks).enumerate()
        {
            let (x, y) = (index % plan.size[0], index / plan.size[0]);
            let operands: Vec<[Q; 4]> = samples
                .into_iter()
                .map(|s| s.map(|v| Q::new(v.into(), (1_u32 << 24).into())))
                .collect();
            let sample_q: Vec<[Q; 4]> = filtered_entries
                .iter()
                .enumerate()
                .map(|(i, filtered)| {
                    let p = &operands[i];
                    match filtered {
                        None => p.clone(),
                        Some(index) => {
                            let keep = Q::from_integer(1.into()) - &p[3];
                            std::array::from_fn(|c| &p[c] + &keep * &operands[*index][c])
                        }
                    }
                })
                .collect();
            let mask_q: Vec<Q> = masks
                .into_iter()
                .map(|bits| {
                    crate::coverage::q32(f32::from_bits(bits))
                        .unwrap_or_else(|| Q::from_integer(2.into()))
                })
                .collect();
            let dst = run::decode(Space::Linear, *stored);
            let outside = outside
                .get(pixel)
                .map(|bytes| run::decode(Space::Linear, *bytes));
            let (px, py) = (plan.origin[0] + x as i32, plan.origin[1] + y as i32);
            let decision = if groups.iter().any(Option::is_some) {
                run::evaluate_pixel_grouped_masked_in_destination(
                    &elements,
                    &paintings,
                    &groups,
                    primitive.marker,
                    &sample_q,
                    &mask_q,
                    if let Some(outside) = &outside {
                        run::GroupDestination::Continued {
                            actual: &dst,
                            outside,
                        }
                    } else if primitive.scope_over_target {
                        run::GroupDestination::Opening(&dst)
                    } else {
                        run::GroupDestination::Actual(&dst)
                    },
                    Space::Linear,
                    px,
                    py,
                )
            } else {
                match primitive.marker {
                    None => run::evaluate_pixel(&elements, &sample_q, &dst, Space::Linear, px, py),
                    Some(marker) => run::evaluate_pixel_behind(
                        &elements,
                        marker,
                        &sample_q,
                        &dst,
                        Space::Linear,
                        px,
                        py,
                    ),
                }
            };
            // Primitive::render is infallible. An unimplemented exact
            // decision must fail visibly; substituting an enclosure end
            // would present an apparently successful, inexact frame.
            let byte = decision
                .unwrap_or_else(|error| panic!("exact context pixel decision failed: {error:?}"))
                .byte;
            let colour = byte.map(|v| f32::from(v) / 255.0);
            let linear =
                |v: u8| crate::coverage::table::LINEAR[usize::from(v)] as f32 / 16_777_216.0;
            vertices.push([
                ((drawn.origin.0 + i64::from(x)) as f32 + 0.5) * 2.0
                    / target.texture().width() as f32
                    - 1.0,
                1.0 - ((drawn.origin.1 + i64::from(y)) as f32 + 0.5) * 2.0
                    / target.texture().height() as f32,
                linear(byte[0]),
                linear(byte[1]),
                linear(byte[2]),
                colour[3],
            ]);
        }
        drop(decide_span);
        log::debug!(
            "decided {count} flagged context pixels in {:?}",
            start.elapsed()
        );
        let vertices = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("exact context corrected pixels"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let pipeline = self.pipeline.get_or_init(|| self.build_pipeline());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("exact context corrected pixels"),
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
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.draw(0..count, 0..1);
    }
}
