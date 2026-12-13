//! GPU decoration pipeline: packs each draw's `DeviceStroke` into a per-frame
//! dynamic uniform buffer and evaluates `shader/decoration.wgsl` inside iced's
//! active render pass with hardware `PREMULTIPLIED_ALPHA_BLENDING`.
//!
//! Zero storage buffers and zero textures are bound by the main analytic
//! pipeline so it operates cleanly under WebGL2 / GLES 3.0 downlevel limits.
//! Overflow dash patterns exceeding [`MAX_GPU_DASH_SEGMENTS`] fall back to
//! cached CPU-rasterised strip textures imported into the renderer's texture
//! store.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use iced_animate::__internal::decoration::{
    MAX_GPU_DASH_SEGMENTS, device_bounds_f64, prepare_device_stroke,
};
use iced_animate::__internal::dither;
use iced_animate::decoration::DecorationLine;
use iced_animate::gradient::Encoding;
use iced_core::{Color, Rectangle, Size};
use iced_graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};

use crate::gradient::intersect;

use super::{DecorationCache, DecorationPaint, Device, f64_rect_to_pixels, visible_rect_to_pixels};

/// Consecutive lightly-used frames before shrinking an oversized uniform pool.
const SHRINK_IDLE_FRAMES: u32 = 4;

/// Maximum pixels per uploaded CPU-fallback strip tile for overflow dash arrays.
const EXT_DASH_STRIP_PIXELS: i64 = 4 * 1024 * 1024;

/// The analytic decoration shader.
pub(crate) const SHADER: &str = include_str!("../shader/decoration.wgsl");

/// Per-draw uniform parameters (`176` bytes = `11 × vec4`, aligned to the
/// device's dynamic uniform buffer stride).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// Tight quad in device pixels: `[left, top, right, bottom]`.
    quad: [f32; 4],
    /// `[ref_x, ref_y, 2.0 / target_w, 2.0 / target_h]`.
    ref_target: [f32; 4],
    /// `[proj_rel.x, proj_rel.y, dir.x, dir.y]`.
    origin_dir: [f32; 4],
    /// `[x_lo, x_hi, half_t, param0]`.
    geom0: [f32; 4],
    /// `[param1, phase, 0.0, 0.0]`.
    geom1: [f32; 4],
    /// Unpremultiplied `[r, g, b, a_effective]` in the target's blending space
    /// (linear when `GAMMA_CORRECTION` is enabled, encoded sRGB under
    /// `web-colors`).
    color: [f32; 4],
    /// Even-expanded dash segments `0..4` in device pixels.
    dash0: [f32; 4],
    /// Even-expanded dash segments `4..8` in device pixels.
    dash1: [f32; 4],
    /// Even-expanded dash segments `8..12` in device pixels.
    dash2: [f32; 4],
    /// Even-expanded dash segments `12..16` in device pixels.
    dash3: [f32; 4],
    /// `[style, cap, dash_len, flags]` (`flags & 1 != 0` means `clip_ends`).
    info: [u32; 4],
}

const PARAMS_SIZE: u64 = std::mem::size_of::<Params>() as u64;
const _: () = assert!(PARAMS_SIZE == 176);
const _: () = assert!(MAX_GPU_DASH_SEGMENTS == 16);

/// Rounds [`PARAMS_SIZE`] up to the next multiple of `alignment.max(16)`.
const fn aligned_uniform_stride(alignment: u32) -> u64 {
    let align = if alignment > 16 { alignment as u64 } else { 16 };
    PARAMS_SIZE.div_ceil(align) * align
}

/// Converts a decoration colour and opacity into the target's blending space:
/// linear light when [`iced_graphics::color::GAMMA_CORRECTION`] is `true`,
/// encoded sRGB when `iced/web-colors` is enabled.
fn stroke_color(color: Color, opacity: f32) -> [f32; 4] {
    let alpha = (color.a * opacity).clamp(0.0, 1.0);
    if iced_graphics::color::GAMMA_CORRECTION {
        [
            crate::effect::srgb_to_linear(color.r),
            crate::effect::srgb_to_linear(color.g),
            crate::effect::srgb_to_linear(color.b),
            alpha,
        ]
    } else {
        [color.r, color.g, color.b, alpha]
    }
}

/// One GPU analytic decoration draw primitive.
#[derive(Debug)]
pub(crate) struct DecorationPrimitive {
    paint: DecorationPaint,
    /// Root-logical bounds handed to iced (with the local transformation
    /// already cancelled out so far coordinates never lose `f32` precision).
    root: Rectangle,
    /// Local transformation scale factor (`transformation.scale_factor()`).
    local_scale: f64,
    /// Local transformation translation (`transformation.translation()`).
    local_translation: [f64; 2],
    /// Slot index assigned during `prepare()`.
    slot: AtomicUsize,
    llvmpipe_gl: bool,
}

impl DecorationPrimitive {
    /// Creates a decoration primitive for `paint` drawn over `root` under
    /// `transformation`.
    pub(crate) fn new(
        paint: &DecorationPaint,
        root: Rectangle,
        transformation: iced_core::Transformation,
    ) -> Self {
        let t = transformation.translation();
        Self {
            paint: paint.clone(),
            root,
            local_scale: f64::from(transformation.scale_factor()),
            local_translation: [f64::from(t.x), f64::from(t.y)],
            slot: AtomicUsize::new(usize::MAX),
            llvmpipe_gl: false,
        }
    }

    pub(crate) fn llvmpipe_gl(mut self, llvmpipe_gl: bool) -> Self {
        self.llvmpipe_gl = llvmpipe_gl;
        self
    }
}

struct PreparedDraw {
    dynamic_offset: u32,
    target_size: (f32, f32),
}

/// Growable/shrinkable dynamic uniform buffer for per-draw [`Params`].
struct UniformPool {
    stride: u64,
    capacity: usize,
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    shadow: Vec<u8>,
    used: usize,
    peak: usize,
    idle_frames: u32,
}

impl UniformPool {
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let stride = aligned_uniform_stride(device.limits().min_uniform_buffer_offset_alignment);
        let capacity = 16;
        let (buffer, group) = Self::allocate(device, layout, stride, capacity);
        Self {
            stride,
            capacity,
            buffer,
            group,
            shadow: Vec::new(),
            used: 0,
            peak: 0,
            idle_frames: 0,
        }
    }

    fn allocate(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        stride: u64,
        capacity: usize,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache decoration params"),
            size: stride * capacity as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache decoration params"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(PARAMS_SIZE),
                }),
            }],
        });
        (buffer, group)
    }

    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        params: &Params,
    ) -> u32 {
        let index = self.used;
        self.used += 1;
        self.peak = self.peak.max(self.used);
        let stride_usize = self.stride as usize;
        let byte_offset = index * stride_usize;
        if self.shadow.len() < byte_offset + stride_usize {
            self.shadow.resize(byte_offset + stride_usize, 0);
        }
        let bytes = bytemuck::bytes_of(params);
        self.shadow[byte_offset..byte_offset + bytes.len()].copy_from_slice(bytes);

        if self.used > self.capacity {
            let mut new_cap = self.capacity.max(16);
            while new_cap < self.used {
                new_cap = new_cap.saturating_mul(2);
            }
            let (buffer, group) = Self::allocate(device, layout, self.stride, new_cap);
            self.buffer = buffer;
            self.group = group;
            self.capacity = new_cap;
            queue.write_buffer(&self.buffer, 0, &self.shadow[..self.used * stride_usize]);
        } else {
            queue.write_buffer(&self.buffer, byte_offset as u64, bytes);
        }
        u32::try_from(byte_offset).unwrap_or(u32::MAX)
    }

    fn trim(&mut self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout) {
        if self.capacity > 256 && self.peak * 4 < self.capacity {
            self.idle_frames += 1;
            if self.idle_frames >= SHRINK_IDLE_FRAMES {
                let target = self.peak.next_power_of_two().max(64);
                let (buffer, group) = Self::allocate(device, layout, self.stride, target);
                self.buffer = buffer;
                self.group = group;
                self.capacity = target;
                self.shadow.clear();
                self.shadow.shrink_to(target * self.stride as usize);
                self.idle_frames = 0;
            }
        } else {
            self.idle_frames = 0;
        }
        self.used = 0;
        self.peak = 0;
    }
}

/// Shared GPU decoration pipeline stored in `iced_wgpu`'s primitive storage.
pub(crate) struct DecorationPipeline {
    device: wgpu::Device,
    params_layout: wgpu::BindGroupLayout,
    render_pipeline: wgpu::RenderPipeline,
    uniforms: UniformPool,
    prepared: Vec<Option<PreparedDraw>>,
    llvmpipe_gl: bool,
}

fn build_pipeline(
    device: &wgpu::Device,
    params_layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("iced_texture_cache decoration"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("iced_texture_cache decoration"),
        bind_group_layouts: &[params_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iced_texture_cache decoration"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

impl Pipeline for DecorationPipeline {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache decoration params"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(PARAMS_SIZE),
                },
                count: None,
            }],
        });
        let render_pipeline = build_pipeline(device, &params_layout, format);
        let uniforms = UniformPool::new(device, &params_layout);
        Self {
            device: device.clone(),
            params_layout,
            render_pipeline,
            uniforms,
            prepared: Vec::new(),
            llvmpipe_gl: false,
        }
    }

    fn trim(&mut self) {
        if !self.prepared.is_empty() && self.llvmpipe_gl {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        self.prepared.clear();
        self.uniforms.trim(&self.device, &self.params_layout);
    }
}

impl Params {
    fn from_stroke(
        shown: [i32; 4],
        ref_px: [f64; 2],
        target: Size<u32>,
        stroke: &iced_animate::__internal::decoration::DeviceStroke,
        color: [f32; 4],
    ) -> Self {
        Self {
            quad: [
                shown[0] as f32,
                shown[1] as f32,
                shown[2] as f32,
                shown[3] as f32,
            ],
            ref_target: [
                ref_px[0] as f32,
                ref_px[1] as f32,
                2.0 / target.width as f32,
                2.0 / target.height as f32,
            ],
            origin_dir: [
                stroke.proj_rel[0],
                stroke.proj_rel[1],
                stroke.dir[0],
                stroke.dir[1],
            ],
            geom0: [stroke.x_lo, stroke.x_hi, stroke.half_t, stroke.param0],
            geom1: [stroke.param1, stroke.phase, 0.0, 0.0],
            color,
            dash0: [
                stroke.dash[0],
                stroke.dash[1],
                stroke.dash[2],
                stroke.dash[3],
            ],
            dash1: [
                stroke.dash[4],
                stroke.dash[5],
                stroke.dash[6],
                stroke.dash[7],
            ],
            dash2: [
                stroke.dash[8],
                stroke.dash[9],
                stroke.dash[10],
                stroke.dash[11],
            ],
            dash3: [
                stroke.dash[12],
                stroke.dash[13],
                stroke.dash[14],
                stroke.dash[15],
            ],
            info: [
                stroke.style,
                stroke.cap,
                stroke.dash_len,
                u32::from(stroke.clip_ends),
            ],
        }
    }
}

impl Primitive for DecorationPrimitive {
    type Pipeline = DecorationPipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        pipeline.llvmpipe_gl = self.llvmpipe_gl;
        let slot = pipeline.prepared.len();
        pipeline.prepared.push(None);
        self.slot.store(slot, Ordering::Relaxed);

        if !self.paint.drawable() {
            return;
        }
        let sf = f64::from(viewport.scale_factor());
        let grid_k = if self.root.width > 0.0 {
            f64::from(bounds.width) / f64::from(self.root.width)
        } else {
            1.0
        };
        let scale = sf * self.local_scale * grid_k;
        if !(scale.is_finite() && scale > 0.0) {
            return;
        }
        let grid_offset = [
            (f64::from(bounds.x) - f64::from(self.root.x) * grid_k) * sf,
            (f64::from(bounds.y) - f64::from(self.root.y) * grid_k) * sf,
        ];
        let offset = [
            self.local_translation[0] * grid_k * sf + grid_offset[0],
            self.local_translation[1] * grid_k * sf + grid_offset[1],
        ];
        if !offset.iter().all(|v| v.is_finite()) {
            return;
        }

        let Some(bounds_f64) = device_bounds_f64(
            self.paint.line(),
            self.paint.start(),
            self.paint.end(),
            scale,
            offset,
        ) else {
            return;
        };

        let target = viewport.physical_size();
        if target.width == 0 || target.height == 0 {
            return;
        }
        let screen = [
            0,
            0,
            i32::try_from(target.width).unwrap_or(i32::MAX),
            i32::try_from(target.height).unwrap_or(i32::MAX),
        ];
        let mut pixels = f64_rect_to_pixels(bounds_f64);
        if let Some(visible) = self.paint.visible() {
            let Some(vis_pixels) = visible_rect_to_pixels(visible, scale, offset) else {
                return;
            };
            let Some(clipped) = intersect(pixels, vis_pixels) else {
                return;
            };
            pixels = clipped;
        }
        let Some(shown) = intersect(pixels, screen) else {
            return;
        };

        // Re-anchor in f64 at the floored midpoint of `shown` so scrolled
        // coordinates stay drift-free in f32 shader arithmetic.
        let ref_px = [
            f64::midpoint(f64::from(shown[0]), f64::from(shown[2])).floor(),
            f64::midpoint(f64::from(shown[1]), f64::from(shown[3])).floor(),
        ];

        let Some(stroke) = prepare_device_stroke(
            self.paint.line(),
            self.paint.start(),
            self.paint.end(),
            scale,
            offset,
            ref_px,
        ) else {
            return;
        };

        let color = stroke_color(self.paint.line().color(), self.paint.opacity());
        let params = Params::from_stroke(shown, ref_px, target, &stroke, color);
        let dynamic_offset =
            pipeline
                .uniforms
                .push(device, queue, &pipeline.params_layout, &params);

        pipeline.prepared[slot] = Some(PreparedDraw {
            dynamic_offset,
            target_size: (target.width as f32, target.height as f32),
        });
    }

    fn draw(&self, pipeline: &Self::Pipeline, render_pass: &mut wgpu::RenderPass<'_>) -> bool {
        let slot = self.slot.load(Ordering::Relaxed);
        let Some(prepared) = pipeline.prepared.get(slot).and_then(Option::as_ref) else {
            return true;
        };
        render_pass.set_viewport(
            0.0,
            0.0,
            prepared.target_size.0,
            prepared.target_size.1,
            0.0,
            1.0,
        );
        render_pass.set_pipeline(&pipeline.render_pipeline);
        render_pass.set_bind_group(0, &pipeline.uniforms.group, &[prepared.dynamic_offset]);
        render_pass.draw(0..6, 0..1);
        true
    }
}

/// Cache key for GPU-uploaded CPU-rasterised overflow dash tiles.
#[derive(Debug)]
struct ExtDashKey {
    line: DecorationLine,
    device: Device,
    visible: [i32; 4],
    max_dim: u32,
}

impl PartialEq for ExtDashKey {
    fn eq(&self, other: &Self) -> bool {
        self.visible == other.visible
            && self.max_dim == other.max_dim
            && self.device.exact_eq(&other.device)
            && self.line.exact_eq(&other.line)
    }
}

impl Eq for ExtDashKey {}

/// Retained uploaded textures for a `wgpu` decoration whose expanded dash
/// array exceeds [`MAX_GPU_DASH_SEGMENTS`].
#[derive(Debug)]
pub(crate) struct ExtDashRaster {
    key: ExtDashKey,
    tiles: Vec<(crate::TextureCache, [i32; 4])>,
}

impl DecorationCache {
    /// Returns cached GPU textures covering `visible` for an overflow dash
    /// decoration, rasterising on the CPU in `WGPU_TRANSFER_ENCODING` and
    /// importing into the caller's `wgpu` texture store on cache miss.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gpu_ext_dash_tiles(
        &self,
        paint: &DecorationPaint,
        device: Device,
        visible: [i32; 4],
        scale_factor: f32,
        max_dim: u32,
        holds: impl Fn(&crate::TextureCache) -> bool,
        mut import: impl FnMut(&crate::TransferImage) -> Option<crate::TextureCache>,
    ) -> Vec<(crate::TextureCache, [i32; 4])> {
        let key = ExtDashKey {
            line: paint.line().clone(),
            device,
            visible,
            max_dim,
        };
        let mut slot = self.gpu_raster.borrow_mut();
        if let Some(raster) = &*slot
            && raster.key == key
            && raster.tiles.iter().all(|(tex, _)| holds(tex))
        {
            return raster.tiles.clone();
        }

        let max_side = i32::try_from(max_dim.max(1)).unwrap_or(i32::MAX);
        let (encoding, storage) = if iced_graphics::color::GAMMA_CORRECTION {
            (Encoding::Linear, dither::Storage::Srgb)
        } else {
            (Encoding::Srgb, dither::Storage::AsComputed)
        };

        let mut tiles = Vec::new();
        let mut left = visible[0];
        while left < visible[2] {
            let right = left.saturating_add(max_side).min(visible[2]);
            let tile_w = i64::from(right) - i64::from(left);
            let rows_per_strip = i32::try_from((EXT_DASH_STRIP_PIXELS / tile_w.max(1)).max(1))
                .unwrap_or(1)
                .min(max_side);
            let mut top = visible[1];
            while top < visible[3] {
                let bottom = top.saturating_add(rows_per_strip).min(visible[3]);
                let rect = [left, top, right, bottom];
                let w = u32::try_from(i64::from(right) - i64::from(left)).unwrap_or(0);
                let h = u32::try_from(i64::from(bottom) - i64::from(top)).unwrap_or(0);
                if w > 0 && h > 0 {
                    let pixels = device.shade_rect(paint.line(), rect, encoding, storage);
                    let bytes: Vec<u8> = pixels.into_iter().flatten().collect();
                    let transfer = crate::TransferImage {
                        size: Size::new(w, h),
                        scale: scale_factor,
                        encoding: crate::WGPU_TRANSFER_ENCODING,
                        bytes: Arc::from(bytes),
                    };
                    if let Some(tex) = import(&transfer) {
                        tiles.push((tex, rect));
                    }
                }
                top = bottom;
            }
            left = right;
        }

        *slot = Some(ExtDashRaster {
            key,
            tiles: tiles.clone(),
        });
        tiles
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate() -> (naga::Module, naga::valid::ModuleInfo) {
        let src = SHADER;
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(module) => module,
            Err(error) => panic!("{}", error.emit_to_string(src)),
        };
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(src)));
        (module, info)
    }

    #[test]
    fn the_shader_validates_under_empty_capabilities() {
        let (module, _) = validate();
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("Params"))
            .expect("Params struct present");
        let naga::TypeInner::Struct { span, .. } = ty.inner else {
            panic!("Params is a struct");
        };
        assert_eq!(u64::from(span), PARAMS_SIZE, "Params layout mismatch");
        assert_eq!(PARAMS_SIZE, 176);
    }

    #[test]
    fn decoration_primitive_uses_hardware_blending_in_iceds_render_pass() {
        let source = include_str!("gpu.rs");
        let (code, _) = source.split_once("#[cfg(test)]").expect("test module");
        let (_, impl_block) = code
            .split_once("impl Primitive for DecorationPrimitive")
            .expect("DecorationPrimitive implements Primitive");
        assert!(
            impl_block.contains("fn draw("),
            "DecorationPrimitive must implement Primitive::draw"
        );
        assert!(
            !impl_block.contains("fn render("),
            "DecorationPrimitive must not break render passes with Primitive::render"
        );
    }

    #[test]
    fn uniform_stride_respects_device_alignment() {
        assert_eq!(aligned_uniform_stride(1), 176);
        assert_eq!(aligned_uniform_stride(16), 176);
        assert_eq!(aligned_uniform_stride(32), 192);
        assert_eq!(aligned_uniform_stride(64), 192);
        assert_eq!(aligned_uniform_stride(256), 256);
        assert_eq!(aligned_uniform_stride(512), 512);
    }

    #[test]
    fn stroke_color_follows_gamma_correction_and_opacity() {
        let mid_gray = Color::from_rgba8(128, 128, 128, 0.8);
        let c = stroke_color(mid_gray, 0.5);
        assert!((c[3] - 0.4).abs() < 1e-6);
        if iced_graphics::color::GAMMA_CORRECTION {
            let want = crate::effect::srgb_to_linear(128.0 / 255.0);
            for &val in &c[..3] {
                assert!((val - want).abs() < 1e-6);
            }
        } else {
            let want = 128.0 / 255.0;
            for &val in &c[..3] {
                assert!((val - want).abs() < 1e-6);
            }
        }
    }
}
