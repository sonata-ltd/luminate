//! D67: the one blend operation of every composite on wgpu (flat and 3D),
//! `shader/blend.wgsl`. This module builds its tables and mirrors its
//! integer arithmetic on the CPU, so the unit tests can hold the shader's
//! definition to an independent `f64` reference and prove the properties
//! the passes rely on (the identity of a transparent source, every byte
//! stored back as itself).
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use iced_wgpu::wgpu;

/// 2^24: the fixed point of linear light.
const ONE: u32 = 1 << 24;

/// The sRGB decode (IEC 61966-2-1), `0..=1` encoded to linear.
fn decode(e: f64) -> f64 {
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// The tables of `blend.wgsl`'s `BlendTables`, as uploaded: `linear[k]` is
/// decode(k/255)·2^24 rounded to nearest, `midpoint[k]` (k < 255) is
/// ceil(decode((k+½)/255)·2^24), the last entry past every value; `cap[a]`
/// D85's largest valid colour byte at alpha byte `a`
/// (`iced_animate::premultiplied::srgb_cap`, the one definition).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Tables {
    linear: [u32; 256],
    midpoint: [u32; 256],
    cap: [u32; 256],
}

impl Tables {
    pub(crate) fn new() -> Self {
        let mut linear = [0; 256];
        let mut midpoint = [u32::MAX; 256];
        for (k, value) in linear.iter_mut().enumerate() {
            *value = (decode(k as f64 / 255.0) * f64::from(ONE)).round() as u32;
        }
        for (k, value) in midpoint.iter_mut().take(255).enumerate() {
            *value = (decode((k as f64 + 0.5) / 255.0) * f64::from(ONE)).ceil() as u32;
        }
        let cap = iced_animate::premultiplied::srgb_cap().map(u32::from);
        Self {
            linear,
            midpoint,
            cap,
        }
    }

    pub(crate) fn identity_levels(&self) -> Vec<u32> {
        let mut data = Vec::with_capacity(3 * 256 + 4096);
        data.extend(self.linear);
        data.extend(self.midpoint);
        data.extend(self.cap);
        data.extend(self.encode_buckets());
        data
    }

    fn encode_buckets(&self) -> impl Iterator<Item = u32> + '_ {
        (0..4096).map(|bucket| self.midpoint.partition_point(|t| *t <= bucket << 12) as u32)
    }

    /// Tables for the same fixed-point source-over on stored raster bytes.
    /// The 12-bit prefix of a 24-bit light level identifies a bucket spanning
    /// at most one encode threshold. The dispatch checks that threshold once.
    /// For each source alpha, tabulate the kept destination contribution and
    /// the output alpha at each possible destination byte.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn raster_levels(&self) -> Vec<u32> {
        let fixed = |x: f32| (x * ONE as f32 + 0.5).floor() as u32;
        let mut data = Vec::with_capacity(3 * 256 + 4096 + 65_536 * 2);
        data.extend(iced_animate::dither::srgb_decoded().map(fixed));
        data.extend(self.cap);
        data.extend(self.midpoint);
        data.extend(self.encode_buckets());
        for alpha in 0..256 {
            let s = fixed((alpha as f32) * (1.0 / 255.0));
            let keep = u64::from(ONE - s);
            for k in 0..256 {
                data.push(((u64::from(self.linear[k]) * keep + (1 << 23)) >> 24) as u32);
                data.push(((u64::from(s) * 255 + k as u64 * keep + (1 << 23)) >> 24) as u32);
            }
        }
        data
    }

    /// D85: the colour byte stored for the nearest byte `nearest` at the
    /// final stored alpha byte `alpha` (`blend.wgsl`'s `blend_store_colour`).
    #[cfg(test)]
    fn store_colour(&self, nearest: u32, alpha: u32) -> u32 {
        nearest.min(self.cap[alpha as usize])
    }

    /// The byte `blend_encode` stores for `v`.
    #[cfg(test)]
    fn encode(&self, v: u32) -> u32 {
        let mut b = 0;
        let mut step = 128;
        while step > 0 {
            if v >= self.midpoint[(b + step - 1) as usize] {
                b += step;
            }
            step >>= 1;
        }
        b
    }

    /// `blend.wgsl`'s `blend_over`, on the CPU.
    #[cfg(test)]
    fn over(&self, source: [f32; 4], under: [u8; 4]) -> [u8; 4] {
        let fixed = |x: f32| (x.clamp(0.0, 1.0) * 16_777_216.0 + 0.5).floor() as u32;
        let a = source[3].clamp(0.0, 1.0);
        let s = fixed(a);
        let keep = ONE - s;
        let scale = |x: u32, y: u32| ((u64::from(x) * u64::from(y) + (1 << 23)) >> 24) as u32;
        let mut out = [0; 4];
        let alpha =
            ((u64::from(s) * 255 + u64::from(under[3]) * u64::from(keep) + (1 << 23)) >> 24) as u32;
        for i in 0..3 {
            let c = fixed(source[i].clamp(0.0, a));
            let nearest = self.encode(c + scale(self.linear[usize::from(under[i])], keep));
            out[i] = self.store_colour(nearest, alpha) as u8;
        }
        out[3] = alpha as u8;
        out
    }

    /// `blend.wgsl`'s `blend_resolve`, on the CPU.
    #[cfg(test)]
    pub(crate) fn resolve(&self, samples: [[u8; 4]; 4]) -> [u8; 4] {
        let mut out = [0; 4];
        let alpha = (samples.iter().map(|s| u32::from(s[3])).sum::<u32>() + 2) >> 2;
        for i in 0..3 {
            let sum: u32 = samples.iter().map(|s| self.linear[usize::from(s[i])]).sum();
            out[i] = self.store_colour(self.encode((sum + 2) >> 2), alpha) as u8;
        }
        out[3] = alpha as u8;
        out
    }

    /// The uniform buffer the shaders read the tables from.
    pub(crate) fn buffer(device: &wgpu::Device) -> wgpu::Buffer {
        use wgpu::util::DeviceExt as _;
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iced_texture_cache blend tables"),
            contents: bytemuck::bytes_of(&Self::new()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE,
        })
    }
}

/// `blend.wgsl` itself, to be appended to a shader that declares
/// `blend_tables` (a `var<uniform> blend_tables: BlendTables`).
pub(crate) const SHADER: &str = include_str!("shader/blend.wgsl");

/// The size of the tables' uniform.
pub(crate) const TABLES_SIZE: u64 = std::mem::size_of::<Tables>() as u64;

/// Whether a target of `format` can take the exact blend: 8-bit sRGB, the
/// cache format's storage (D58); and the format its stored bytes are read
/// through (no transfer).
pub(crate) fn exact_format(format: wgpu::TextureFormat) -> Option<wgpu::TextureFormat> {
    match format {
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb => {
            Some(format.remove_srgb_suffix())
        }
        _ => None,
    }
}

/// D70: what presents a frame drawn in `frame_format` onto a presentation
/// target: the frame straight into the target when the target IS such a
/// frame (its format, and `COPY_SRC` for the exact blend's destination
/// copies), else into an offscreen frame of the frame format, converted to
/// the target by one pass. Never a hardware blend: the conversion writes
/// every pixel, unblended.
pub(crate) struct Presenter {
    /// The offscreen frame, while one is needed: grown, never shrunk, to the
    /// largest target presented.
    offscreen: Option<wgpu::Texture>,
    /// The conversion's pipeline, for the target format it was built for.
    convert: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    layout: Option<wgpu::BindGroupLayout>,
    tables: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for Presenter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Presenter")
            .field(
                "offscreen",
                &self.offscreen.as_ref().map(wgpu::Texture::size),
            )
            .finish_non_exhaustive()
    }
}

/// The conversion of an offscreen frame to a presentation target: each
/// texel's stored bytes (read through the frame's view without its
/// transfer) decoded exactly by the table, written unblended; the target's
/// own store then encodes it as iced's own pipelines' output would be (an
/// sRGB target stores the very byte back, a unorm or float target the
/// linear value, as iced writes linear colour into it).
const CONVERT: &str = r"
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var<uniform> blend_tables: BlendTables;
@vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return blend_source(blend_bytes(textureLoad(frame, vec2<i32>(floor(position.xy)), 0)));
}
";

/// The conversion's pipeline onto a target of `format`: unblended.
fn conversion_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("iced_texture_cache presentation conversion"),
        source: wgpu::ShaderSource::Wgsl(format!("{CONVERT}\n{SHADER}").into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("iced_texture_cache presentation conversion"),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iced_texture_cache presentation conversion"),
        layout: Some(&pipeline_layout),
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
                blend: None,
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

impl Presenter {
    pub(crate) const fn new() -> Self {
        Self {
            offscreen: None,
            convert: None,
            layout: None,
            tables: None,
        }
    }

    /// Whether `target` takes the frame straight: drawn in `frame_format`,
    /// unless a test forces the offscreen path (`testing::force_uncopyable_surface`).
    pub(crate) fn direct(target: &wgpu::Texture, frame_format: wgpu::TextureFormat) -> bool {
        target.format() == frame_format && !crate::diagnostics::settings().gpu.uncopyable_surface
    }

    /// The offscreen frame for a target of `size`, drawn in `format`.
    pub(crate) fn offscreen(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        size: wgpu::Extent3d,
    ) -> wgpu::TextureView {
        let fits = self.offscreen.as_ref().is_some_and(|held| {
            held.format() == format && held.width() == size.width && held.height() == size.height
        });
        if !fits {
            self.offscreen = Some(device.create_texture(&wgpu::TextureDescriptor {
                label: Some("iced_texture_cache offscreen frame"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[format.remove_srgb_suffix()],
            }));
            counts::add(
                &counts::OFFSCREEN_BYTES,
                u64::from(size.width) * u64::from(size.height) * 4,
            );
        }
        self.offscreen
            .as_ref()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()))
            .expect("the offscreen frame was just made")
    }

    /// Converts the offscreen frame (drawn by [`offscreen`](Self::offscreen))
    /// onto `target`, every pixel, in one pass recorded on `encoder`.
    pub(crate) fn convert(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) {
        let Some(frame) = &self.offscreen else {
            return;
        };
        let layout = self.layout.get_or_insert_with(|| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iced_texture_cache presentation conversion"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    tables_entry(1),
                ],
            })
        });
        let tables = self.tables.get_or_insert_with(|| Tables::buffer(device));
        if self
            .convert
            .as_ref()
            .is_none_or(|(built, _)| *built != format)
        {
            self.convert = Some((format, conversion_pipeline(device, layout, format)));
        }
        let Some((_, pipeline)) = &self.convert else {
            return;
        };
        let bytes = frame.create_view(&wgpu::TextureViewDescriptor {
            format: Some(frame.format().remove_srgb_suffix()),
            ..wgpu::TextureViewDescriptor::default()
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache presentation conversion"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&bytes),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tables.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iced_texture_cache presentation conversion"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
        counts::converted();
    }
}

/// The layout of the bind group an exact pass reads its destination and
/// the tables through: `blend_tables` at binding 1, the destination's copy
/// (its stored bytes, `texture_2d<f32>`) at binding 2.
#[allow(dead_code)]
pub(crate) fn destination_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("iced_texture_cache blend destination layout"),
        entries: &[
            tables_entry(1),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

/// The layout entry of the tables' uniform at `binding`.
pub(crate) fn tables_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(TABLES_SIZE),
        },
        count: None,
    }
}

/// Counts of the exact blend's work, for the measurements (D67, D70):
/// passes and copies issued, bytes copied, draws refused (a target the
/// exact blend cannot take: unreachable by construction, see `refused`),
/// identity-capable passes, presentation conversions and offscreen frame
/// bytes allocated.
#[cfg_attr(not(any(test, feature = "internal-testing")), allow(dead_code))]
pub(crate) mod counts {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(crate) static EXACT_PASSES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static COPIES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static COPIED_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static REFUSED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static OFFSCREEN_BYTES: AtomicU64 = AtomicU64::new(0);

    thread_local! {
        /// Presentation conversions recorded on this thread (a present
        /// runs on the thread that presents: parallel tests count apart).
        static CONVERSIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    /// One presentation conversion on this thread.
    pub(crate) fn converted() {
        CONVERSIONS.with(|count| count.set(count.get() + 1));
    }

    pub(crate) fn add(counter: &AtomicU64, n: u64) {
        let _ = counter.fetch_add(n, Ordering::Relaxed);
    }

    /// D70: a luminate draw onto a target the exact blend cannot take (not
    /// 8-bit sRGB storage, or without `COPY_SRC`). Unreachable by
    /// construction: every frame is drawn in a [`frame_format`](super::frame_format)
    /// target with `COPY_SRC` (`Presenter`), every cache in
    /// [`CACHE_FORMAT`](crate::CACHE_FORMAT) with it. Should it ever happen,
    /// the draw is NOT blended by fixed function: it is not drawn, and the
    /// error is logged (once per process) and counted
    /// (`testing::blend_counts`).
    #[allow(dead_code)]
    pub(crate) fn refused(format: iced_wgpu::wgpu::TextureFormat) {
        if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
            log::error!(
                "iced_texture_cache: a draw onto a {format:?} target without COPY_SRC or 8-bit \
                 sRGB storage cannot take the exact blend and is not drawn (D70); this is a bug"
            );
        }
    }

    /// `(exact passes, copies, copied bytes, refused draws)` so far.
    pub(crate) fn read() -> (u64, u64, u64, u64) {
        (
            EXACT_PASSES.load(Ordering::Relaxed),
            COPIES.load(Ordering::Relaxed),
            COPIED_BYTES.load(Ordering::Relaxed),
            REFUSED.load(Ordering::Relaxed),
        )
    }

    /// `(presentation conversions on this thread, offscreen frame bytes
    /// allocated in the process)` so far.
    pub(crate) fn presentation() -> (u64, u64) {
        (
            CONVERSIONS.with(std::cell::Cell::get),
            OFFSCREEN_BYTES.load(Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(l: f64) -> f64 {
        if l <= 0.003_130_8 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        }
    }

    #[test]
    fn raster_buckets_contain_at_most_one_srgb_midpoint() {
        let tables = Tables::new();
        let levels = tables.raster_levels();
        for i in 0..4096u32 {
            let first = levels[3 * 256 + i as usize];
            let last = ((i + 1) << 12).min(ONE + 1) - 1;
            for value in [i << 12, last] {
                assert_eq!(
                    first + u32::from(value >= tables.midpoint[first as usize]),
                    tables.encode(value)
                );
            }
        }
    }

    #[test]
    fn every_byte_encodes_back_to_itself() {
        let t = Tables::new();
        for k in 0..=255 {
            assert_eq!(t.encode(t.linear[k as usize]), k, "byte {k}");
        }
    }

    /// A transparent source leaves every VALID texel as it is. (Every pass
    /// discards a transparent fragment rather than storing it, so an
    /// invalid texel under one, iced's, is not touched either: D85's hold
    /// is never a silent change to bytes nothing was drawn over.)
    #[test]
    fn a_transparent_source_leaves_every_byte_as_it_is() {
        let t = Tables::new();
        let mut checked = 0;
        for k in 0..=255_u8 {
            for a in 0..=255_u8 {
                let under = [k, 255 - k, k / 2, a];
                if under[..3].iter().any(|&c| !valid(c, a)) {
                    continue;
                }
                checked += 1;
                assert_eq!(t.over([0.0; 4], under), under);
            }
        }
        assert!(checked > 1_000, "{checked}");
    }

    #[test]
    fn an_opaque_source_replaces_what_is_under_it() {
        let t = Tables::new();
        for k in 0..=255_u8 {
            let source = [decode(f64::from(k) / 255.0) as f32; 3];
            let got = t.over([source[0], source[1], source[2], 1.0], [3, 200, 77, 9]);
            assert_eq!(got, [k, k, k, 255], "byte {k}");
        }
    }

    /// The operation against the `f64` reference: source-over in linear
    /// light, the nearest encoded byte; asserted wherever the exact value
    /// lies at least 1/1000 of a step from a tie.
    #[test]
    fn the_blend_is_source_over_in_linear_light_to_nearest() {
        let t = Tables::new();
        let mut checked = 0;
        for under in (0..=255_u8).step_by(3) {
            for colour in (0..=255_u8).step_by(5) {
                for alpha in [0.1_f32, 0.35, 0.5, 0.6, 0.9] {
                    let s = (decode(f64::from(colour) / 255.0) * f64::from(alpha)) as f32;
                    let a = f64::from(alpha);
                    let exact =
                        encode(f64::from(s) + decode(f64::from(under) / 255.0) * (1.0 - a)) * 255.0;
                    let got = t.over([s, s, s, alpha], [under, under, under, 255]);
                    if (exact - exact.floor() - 0.5).abs() > 1e-3 {
                        assert_eq!(
                            f64::from(got[0]),
                            exact.round(),
                            "{colour} at {alpha} over {under}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 5000, "{checked}");
    }

    /// Composites draw directly inside iced's active render pass via
    /// `Primitive::draw` using hardware `PREMULTIPLIED_ALPHA_BLENDING`,
    /// supporting any target format without copying the render target.
    #[test]
    fn composite_primitive_draws_in_iceds_pass() {
        let source = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/composite.rs"),
        )
        .expect("composite.rs");
        let (_, impl_block) = source
            .split_once("impl Primitive for CompositePrimitive")
            .expect("CompositePrimitive implements Primitive");
        assert!(
            impl_block.contains("fn draw("),
            "CompositePrimitive must implement `Primitive::draw` for hardware blending"
        );
        assert!(
            !impl_block.contains("fn render("),
            "CompositePrimitive must not fall back to `Primitive::render`"
        );
    }

    /// The presentation conversion, with this blend, parses and validates.
    #[test]
    fn the_conversion_shader_validates() {
        let source = format!("{CONVERT}\n{SHADER}");
        let module = naga::front::wgsl::parse_str(&source).expect("WGSL parses");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        let _ = validator.validate(&module).expect("WGSL validates");
    }

    /// The static 3D context shader parses and validates under empty
    /// capabilities (no fragment storage writes or multisampled shading).
    #[test]
    fn the_context_shader_validates() {
        let source = format!(
            "{}\n{}",
            include_str!("shader/warp.wgsl"),
            include_str!("shader/context.wgsl"),
        );
        let module = naga::front::wgsl::parse_str(&source).expect("WGSL parses");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        let _ = validator.validate(&module).expect("WGSL validates");
    }

    /// A stored texel as a composite's source reads it: each colour byte's
    /// exact decode (`blend_exact_decode`), alpha as stored (`k / 255`).
    fn stored(t: &Tables, texel: [u8; 4]) -> [f32; 4] {
        let c = |k: u8| t.linear[usize::from(k)] as f32 / 16_777_216.0;
        [
            c(texel[0]),
            c(texel[1]),
            c(texel[2]),
            f32::from(texel[3]) / 255.0,
        ]
    }

    /// D72, the derivation, in numbers. iced's texel `[241, 31, 80, 223]`:
    /// decoded into the premultiplied working space its red is 0.87964,
    /// above its alpha 223/255 = 0.87451, so it is no premultiplied colour
    /// there; the largest valid red at that alpha, stored to nearest, is
    /// 240 (encode(0.87451)·255 = 240.38), and 240's decode (0.87136) is
    /// within the alpha. Accounting for the ALPHA's storage too: 241's
    /// bucket starts at decode(240.5/255) = 0.875488, below the top of
    /// alpha 223's bucket (223.5/255 = 0.876471), so an opaque red at an
    /// alpha in [0.875488, 0.876471) stores as `(241, 223)` when colour and
    /// alpha are each rounded to nearest on their own: the texel is a valid
    /// STORAGE of a valid colour, though no valid working value at its
    /// stored alpha. The working-space hold is the exact blend's and the
    /// gradient's rule (`srgb_cap`: decode(k) at most the alpha level), so
    /// non-identity operations keep it; an identity copies the bytes (D72).
    #[test]
    fn d72_why_241_at_223_is_held_to_240() {
        let t = Tables::new();
        let alpha = 223.0 / 255.0;
        assert!(decode(241.0 / 255.0) > alpha);
        assert!(decode(240.0 / 255.0) <= alpha);
        assert_eq!((encode(alpha) * 255.0).round(), 240.0);
        assert!(decode(240.5 / 255.0) < 223.5 / 255.0, "241 is reachable");
        assert!(decode(241.5 / 255.0) >= 223.5 / 255.0, "242 is not");
        // Any non-identity operation holds it: over a transparent
        // destination at full opacity, the arithmetic stores 240.
        assert_eq!(
            t.over(stored(&t, [241, 31, 80, 223]), [0; 4]),
            [240, 31, 80, 223]
        );
    }

    /// D72: a colour byte above its alpha byte is NOT invalid in itself: the
    /// rule is in the working space. Every texel whose decoded colour is at
    /// most its alpha (`200` at `150`: 0.578 within 0.588; `240` at `223`;
    /// `12` at `1`) is a premultiplied colour and goes through the exact
    /// blend's arithmetic unclamped: over a transparent destination it
    /// stores back as itself, over an opaque one as the `f64` model of the
    /// unclamped source-over in linear light.
    #[test]
    fn valid_colours_above_their_alpha_byte_are_never_clamped() {
        let t = Tables::new();
        let mut above = 0;
        for a in 0..=255_u8 {
            for c in 0..=255_u8 {
                let source = stored(&t, [c, c, c, a]);
                if source[0] > source[3] {
                    continue;
                }
                if c > a {
                    above += 1;
                }
                assert_eq!(t.over(source, [0; 4]), [c, c, c, a], "{c} at {a}");
                let under = 77_u8;
                let exact = encode(
                    f64::from(source[0])
                        + decode(f64::from(under) / 255.0) * (1.0 - f64::from(source[3])),
                ) * 255.0;
                if (exact - exact.floor() - 0.5).abs() > 1e-3 {
                    assert_eq!(
                        f64::from(t.over(source, [under, under, under, 255])[0]),
                        exact.round(),
                        "{c} at {a} over {under}"
                    );
                }
            }
        }
        assert!(
            above > 10_000,
            "{above} valid texels with colour above alpha"
        );
        for texel in [[200, 200, 200, 150], [240, 31, 80, 223], [12, 12, 12, 1]] {
            assert_eq!(t.over(stored(&t, texel), [0; 4]), texel, "{texel:?}");
        }
    }

    /// D72: a non-identity operation enforces the working-space contract:
    /// every texel whose decoded colour exceeds its alpha is held to its
    /// alpha first, so it stores (over transparency) the alpha itself as
    /// D85 stores it: the nearest VALID byte, the largest whose decode is
    /// at most the alpha. (Before D85: the nearest byte of the alpha, one
    /// more at 124 alpha bytes.)
    #[test]
    fn invalid_texels_are_held_to_their_alpha_in_the_working_space() {
        let t = Tables::new();
        let mut held = 0;
        for a in 0..=255_u8 {
            let limit = reference_cap(a);
            for c in 0..=255_u8 {
                let source = stored(&t, [c, 0, 0, a]);
                if source[0] <= source[3] {
                    continue;
                }
                held += 1;
                assert_eq!(t.over(source, [0; 4]), [limit, 0, 0, a], "{c} at {a}");
            }
        }
        assert!(held > 10_000, "{held}");
    }

    /// D85: ONE limit at every alpha byte. The largest colour byte the
    /// blend stores at an alpha byte (a source held to its alpha, over
    /// transparency) is the gradient quantiser's cap (`srgb_cap`), which is
    /// the reference's. Before D85 the blend stored the NEAREST byte of the
    /// alpha, one past the cap at the 124 alpha bytes whose encoded value's
    /// fraction is at least ½ (1, 2, 4, 8, ... 254), never more.
    #[test]
    fn d85_the_blend_limit_is_the_gradient_cap() {
        let t = Tables::new();
        let cap = iced_animate::dither::srgb_cap();
        let mut was_past = 0;
        for a in 0..=255_u8 {
            let c = cap[usize::from(a)];
            let held = t.over(stored(&t, [255, 255, 255, a]), [0; 4]);
            assert_eq!(held, [c, c, c, a], "{a}");
            assert_eq!(c, reference_cap(a), "{a}");
            let nearest = (encode(f64::from(a) / 255.0) * 255.0).round() as u8;
            assert!(nearest == c || nearest == c + 1, "{a}");
            if nearest != c {
                was_past += 1;
            }
        }
        assert_eq!(was_past, 124);
    }

    /// D85, independently of `iced_animate::premultiplied`: whether colour
    /// byte `k` at alpha byte `a` is a premultiplied colour, by the inverse
    /// transfer (`k/255 ≤ encode(a/255)`, equivalent to `decode(k/255) ≤
    /// a/255`); never decided by `f64` noise (asserted).
    fn valid(k: u8, a: u8) -> bool {
        let margin = f64::from(k) / 255.0 - encode(f64::from(a) / 255.0);
        assert!(
            margin.abs() > 1e-9 || (k == a && (a == 0 || a == 255)),
            "{k} at {a} lies on the limit"
        );
        margin <= 1e-9
    }

    /// The largest valid colour byte at alpha byte `a` (see [`valid`]).
    fn reference_cap(a: u8) -> u8 {
        static CAPS: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        CAPS.get_or_init(|| {
            (0..=255_u8)
                .map(|a| (0..=255_u8).rev().find(|&k| valid(k, a)).unwrap_or(0))
                .collect()
        })[usize::from(a)]
    }

    /// The destinations D85's store tests blend over: transparent, and
    /// valid translucent texels (at their cap and below it) at low, middle
    /// and high alphas.
    fn d85_unders() -> Vec<[u8; 4]> {
        let mut unders = vec![[0; 4]];
        for a in [1_u8, 2, 3, 37, 128, 200, 254] {
            let cap = reference_cap(a);
            unders.push([cap, cap / 2, 0, a]);
        }
        unders
    }

    /// D85: every store of the blend is a premultiplied colour at its FINAL
    /// stored alpha, and of those the nearest the exact source-over in
    /// linear light. Exhaustive over every alpha byte and every candidate
    /// colour byte of the source (valid or not: an invalid one is held to
    /// its alpha first), at opacities 1, ½ and 0.3, over transparency and
    /// over valid translucent texels. Validity is asserted for every store;
    /// the nearest wherever the exact value lies at least 1/1000 of a step
    /// from a tie.
    #[test]
    fn d85_every_blend_store_is_valid_and_the_nearest_valid() {
        let t = Tables::new();
        let unders = d85_unders();
        let (mut stores, mut nearest, mut capped) = (0, 0, 0);
        for a in 0..=255_u8 {
            for c in 0..=255_u8 {
                for opacity in [1.0_f32, 0.5, 0.3] {
                    let source = stored(&t, [c, c, c, a]).map(|v| v * opacity);
                    for &under in &unders {
                        let got = t.over(source, under);
                        stores += 1;
                        assert!(
                            got[0] <= reference_cap(got[3]) && got[1] <= reference_cap(got[3]),
                            "[{c}, {a}] at {opacity} over {under:?}: {got:?} is past its alpha"
                        );
                        // The exact model: the held source in f64.
                        let alpha = f64::from(source[3]);
                        let alpha_steps = alpha * 255.0 + f64::from(under[3]) * (1.0 - alpha);
                        if (alpha_steps - alpha_steps.floor() - 0.5).abs() < 1e-3 {
                            continue;
                        }
                        let stored_alpha = alpha_steps.round() as u8;
                        assert_eq!(got[3], stored_alpha, "alpha of [{c}, {a}] over {under:?}");
                        for i in 0..2 {
                            let colour = f64::from(source[i]).min(alpha);
                            let steps = encode(
                                colour + decode(f64::from(under[i]) / 255.0) * (1.0 - alpha),
                            ) * 255.0;
                            if (steps - steps.floor() - 0.5).abs() < 1e-3 {
                                continue;
                            }
                            let want = (steps.round() as u8).min(reference_cap(stored_alpha));
                            if want < steps.round() as u8 {
                                capped += 1;
                            }
                            nearest += 1;
                            assert_eq!(
                                got[i], want,
                                "[{c}, {a}] at {opacity} over {under:?}, channel {i}"
                            );
                        }
                    }
                }
            }
        }
        assert!(nearest > stores, "{nearest} channels of {stores} stores");
        assert!(capped > 1_000, "{capped} stores held at the cap");
    }

    /// D85: a store at alpha 0 holds no colour, whatever lies under it or
    /// comes in; and repeated composites of a stored texel over
    /// transparency hold still (a stored texel is valid, so it is read
    /// unheld and stores back as itself).
    #[test]
    fn d85_zero_alpha_and_repeated_composites() {
        let t = Tables::new();
        // A source so faint its alpha stores as 0 (255/1024 of a step), its
        // colour at that alpha (3 steps to nearest).
        let faint = 1.0 / 1024.0;
        assert_eq!(t.over([faint; 4], [0; 4]), [0; 4]);
        for c in 0..=255_u8 {
            for a in 0..=255_u8 {
                let first = t.over(stored(&t, [c, c, c, a]), [0; 4]);
                let second = t.over(stored(&t, first), [0; 4]);
                assert_eq!(second, first, "[{c}, {a}]: not stable");
                assert!(valid(first[0], first[3]), "[{c}, {a}]: {first:?}");
            }
        }
    }

    /// D85: the exact resolve of four stored samples is valid at its own
    /// (rounded) alpha and the nearest valid: every set of four valid
    /// samples drawn from a low-alpha palette, where an alpha rounding
    /// down most often leaves the averaged colour past it.
    #[test]
    fn d85_every_resolve_is_valid() {
        let t = Tables::new();
        let mut palette = vec![[0_u8; 4]];
        for a in [1_u8, 2, 3, 5, 9, 37, 254, 255] {
            let cap = reference_cap(a);
            palette.push([cap, cap / 3, 0, a]);
        }
        let mut capped = 0;
        for s0 in &palette {
            for s1 in &palette {
                for s2 in &palette {
                    for s3 in &palette {
                        let got = t.resolve([*s0, *s1, *s2, *s3]);
                        assert!(
                            valid(got[0], got[3]) && valid(got[1], got[3]),
                            "{s0:?} {s1:?} {s2:?} {s3:?}: {got:?}"
                        );
                        let alpha = (u32::from(s0[3])
                            + u32::from(s1[3])
                            + u32::from(s2[3])
                            + u32::from(s3[3])
                            + 2)
                            >> 2;
                        assert_eq!(u32::from(got[3]), alpha);
                        for i in 0..2 {
                            let mean = [s0, s1, s2, s3]
                                .iter()
                                .map(|s| decode(f64::from(s[i]) / 255.0))
                                .sum::<f64>()
                                / 4.0;
                            let steps = encode(mean) * 255.0;
                            if (steps - steps.floor() - 0.5).abs() < 1e-3 {
                                continue;
                            }
                            let want = (steps.round() as u8).min(reference_cap(got[3]));
                            if want < steps.round() as u8 {
                                capped += 1;
                            }
                            assert_eq!(got[i], want, "{s0:?} {s1:?} {s2:?} {s3:?}, channel {i}");
                        }
                    }
                }
            }
        }
        assert!(capped > 100, "{capped} resolves held at the cap");
    }

    #[test]
    fn alpha_rounds_half_up() {
        let t = Tables::new();
        assert_eq!(t.over([0.0, 0.0, 0.0, 0.5], [0; 4])[3], 128);
    }
}
