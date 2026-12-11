//! Owned GPU texture storage, and the per-device pool of reusable scratch
//! textures.
//!
//! A [`StoredView`] renders and is read through its texture's own format
//! (an sRGB texture decodes in hardware), so no backend needs to
//! reinterpret a texture (`DownlevelFlags::VIEW_FORMATS`; GL cannot).
use iced_wgpu::wgpu;
use std::sync::{Arc, Mutex, PoisonError, Weak};

#[derive(Clone, Debug)]
pub(crate) struct StoredView {
    render: Arc<wgpu::TextureView>,
    /// Tracks ownership clones of this `StoredView` independently from
    /// `CompositePipeline`'s bind-group cache (which retains `Arc<wgpu::TextureView>`
    /// directly via [`render`](Self::render)). When unique, no other
    /// `WgpuTexture`, same-device publication payload, or frozen read holds
    /// this storage, so in-place reuse is safe.
    owner: Arc<()>,
}

/// A hardware-decoded read of a texture.
#[derive(Clone, Debug)]
pub(crate) struct ReadView {
    render: Arc<wgpu::TextureView>,
}

pub(crate) struct WeakStoredView {
    render: Weak<wgpu::TextureView>,
}

impl WeakStoredView {
    pub(crate) fn is_alive(&self) -> bool {
        self.render.strong_count() > 0
    }
}

impl StoredView {
    pub(crate) fn create(device: &wgpu::Device, descriptor: &wgpu::TextureDescriptor<'_>) -> Self {
        let texture = device.create_texture(descriptor);
        let render = Arc::new(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        Self {
            render,
            owner: Arc::new(()),
        }
    }

    pub(crate) fn render(&self) -> &Arc<wgpu::TextureView> {
        &self.render
    }

    pub(crate) fn read(&self) -> ReadView {
        ReadView::decoded(self.render.clone())
    }

    /// Diagnostics only. Cache reuse is governed by `read_in/frame` and
    /// [`is_unshared`](Self::is_unshared), not pipeline bind-group caches.
    pub(crate) fn downgrade(&self) -> WeakStoredView {
        WeakStoredView {
            render: Arc::downgrade(&self.render),
        }
    }

    /// Whether nothing else owns a cloned [`StoredView`] handle to this
    /// storage (ignoring `CompositePipeline`'s cached `Arc<wgpu::TextureView>`
    /// binding).
    pub(crate) fn is_unshared(&self) -> bool {
        Arc::strong_count(&self.owner) == 1
    }

    /// Whether nothing but this handle refers to the storage or its view.
    fn is_unique(&self) -> bool {
        Arc::strong_count(&self.render) == 1 && Arc::strong_count(&self.owner) == 1
    }
}

impl ReadView {
    /// A hardware-decoded read of `view`.
    pub(crate) fn decoded(view: Arc<wgpu::TextureView>) -> Self {
        Self { render: view }
    }

    /// Hardware-decoded view (sRGB transfer handled by the GPU sampler).
    pub(crate) fn render(&self) -> &Arc<wgpu::TextureView> {
        &self.render
    }
}

/// What identifies interchangeable scratch storage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ScratchKey {
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
}

impl ScratchKey {
    fn of(texture: &wgpu::Texture) -> Self {
        Self {
            width: texture.width(),
            height: texture.height(),
            format: texture.format(),
            usage: texture.usage(),
        }
    }

    fn bytes(self) -> u64 {
        u64::from(self.width)
            * u64::from(self.height)
            * u64::from(self.format.block_copy_size(None).unwrap_or(4))
    }
}

/// Frames a free scratch texture is kept before it is released.
const SCRATCH_IDLE_FRAMES: u64 = 8;

/// The most bytes of free scratch textures kept between frames.
const SCRATCH_FREE_BYTES: u64 = 256 << 20;

#[derive(Default)]
struct ScratchState {
    frame: u64,
    /// Handed out and not yet seen free at a frame boundary.
    lent: Vec<(ScratchKey, StoredView)>,
    /// Free since the frame noted, oldest first.
    free: Vec<(ScratchKey, StoredView, u64)>,
}

/// Per-device pool of single-level 2D scratch textures (glass prefixes,
/// scope companions, grouped-compose targets, reduce intermediates), so
/// per-frame work reuses storage instead of allocating whole targets.
///
/// Ownership decides reuse: the pool keeps a handle to every texture it
/// lends; at a frame boundary, after every command of the frame has been
/// submitted, a lent texture nobody else holds any more becomes free.
/// Holders simply drop their handle when done.
#[derive(Default)]
pub(crate) struct ScratchPool {
    state: Mutex<ScratchState>,
}

impl std::fmt::Debug for ScratchPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScratchPool").finish_non_exhaustive()
    }
}

impl ScratchPool {
    /// A texture as `descriptor` describes (single level, single sample,
    /// 2D), free storage of that size, format and usage when there is
    /// some. Its contents are undefined: clear or overwrite it.
    pub(crate) fn take(
        &self,
        device: &wgpu::Device,
        descriptor: &wgpu::TextureDescriptor<'_>,
    ) -> StoredView {
        debug_assert_eq!(descriptor.mip_level_count, 1);
        debug_assert_eq!(descriptor.sample_count, 1);
        debug_assert_eq!(descriptor.size.depth_or_array_layers, 1);
        let key = ScratchKey {
            width: descriptor.size.width,
            height: descriptor.size.height,
            format: descriptor.format,
            usage: descriptor.usage,
        };
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let view = match state.free.iter().rposition(|(free, ..)| *free == key) {
            Some(index) => state.free.remove(index).1,
            None => StoredView::create(device, descriptor),
        };
        debug_assert_eq!(ScratchKey::of(view.render().texture()), key);
        state.lent.push((key, view.clone()));
        view
    }

    /// Frees the lent textures nobody holds and releases those idle for
    /// [`SCRATCH_IDLE_FRAMES`] or past [`SCRATCH_FREE_BYTES`]. Call after
    /// every command of the frame was submitted.
    pub(crate) fn frame_boundary(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.frame += 1;
        let frame = state.frame;
        let (done, lent): (Vec<_>, Vec<_>) = std::mem::take(&mut state.lent)
            .into_iter()
            .partition(|(_, view)| view.is_unique());
        state.lent = lent;
        state
            .free
            .extend(done.into_iter().map(|(key, view)| (key, view, frame)));
        state
            .free
            .retain(|(.., since)| since + SCRATCH_IDLE_FRAMES > frame);
        let mut bytes: u64 = state.free.iter().map(|(key, ..)| key.bytes()).sum();
        let mut excess = 0;
        while bytes > SCRATCH_FREE_BYTES && excess < state.free.len() {
            bytes -= state.free[excess].0.bytes();
            excess += 1;
        }
        let _ = state.free.drain(..excess);
    }

    /// Lent and free textures. Diagnostics only.
    #[cfg(test)]
    fn counts(&self) -> (usize, usize) {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        (state.lent.len(), state.free.len())
    }
}

/// Copies a whole texture onto a render target of any format, texel for
/// texel, through a draw: the load decodes what the source stores and the
/// target's store encodes it, so an sRGB, linear or float frame lands in an
/// sRGB or UNORM target as iced's own pipelines would have written it.
/// For targets that take no copy (`COPY_DST`), and format conversions.
pub(crate) struct Blitter {
    layout: wgpu::BindGroupLayout,
    shader: wgpu::ShaderModule,
    pipelines: Mutex<Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>>,
}

impl std::fmt::Debug for Blitter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Blitter").finish_non_exhaustive()
    }
}

const BLIT: &str = r"
@group(0) @binding(0) var frame: texture_2d<f32>;
@vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(frame, vec2<i32>(floor(position.xy)), 0);
}
";

impl Blitter {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache blit"),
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
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT.into()),
        });
        Self {
            layout,
            shader,
            pipelines: Mutex::new(Vec::new()),
        }
    }

    fn pipeline(&self, device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        let mut pipelines = self
            .pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some((_, pipeline)) = pipelines.iter().find(|(built, _)| *built == format) {
            return pipeline.clone();
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache blit"),
            bind_group_layouts: &[&self.layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iced_texture_cache blit"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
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
        });
        pipelines.push((format, pipeline.clone()));
        pipeline
    }

    /// Records the copy of all of `source` onto `target` (the same size).
    pub(crate) fn blit(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
        target: &wgpu::TextureView,
    ) {
        let pipeline = self.pipeline(device, target.texture().format());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache blit"),
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(source),
            }],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iced_texture_cache blit"),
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
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor(width: u32) -> wgpu::TextureDescriptor<'static> {
        wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::CACHE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        }
    }

    /// Storage is reused only after its holder dropped it and a frame
    /// boundary passed, only for the same key, and released when idle.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn scratch_storage_is_reused_after_release_and_retired_when_idle() {
        use iced_core::renderer::Headless;
        let renderer =
            iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
                iced_core::Font::DEFAULT,
                iced_core::Pixels(16.0),
                Some("wgpu"),
            ))
            .expect("a GPU adapter");
        let gpu = crate::renderer::gpu_for_tests(&renderer).expect("a wgpu renderer");
        let pool = ScratchPool::default();
        let first = pool.take(&gpu.device, &descriptor(8));
        let id = first.render().texture().clone();
        pool.frame_boundary();
        // Still held: never handed out twice.
        let second = pool.take(&gpu.device, &descriptor(8));
        assert_ne!(*second.render().texture(), id);
        drop((first, second));
        pool.frame_boundary();
        assert_eq!(pool.counts(), (0, 2));
        // Another size is new storage; the same size is the old storage.
        let other = pool.take(&gpu.device, &descriptor(16));
        assert_eq!(other.render().texture().width(), 16);
        let again = pool.take(&gpu.device, &descriptor(8));
        assert_eq!(pool.counts().1, 1);
        drop((other, again));
        for _ in 0..=SCRATCH_IDLE_FRAMES {
            pool.frame_boundary();
        }
        assert_eq!(pool.counts(), (0, 0), "idle storage is released");
    }
}
