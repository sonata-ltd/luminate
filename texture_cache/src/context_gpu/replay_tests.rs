//! Public-API replay proof. The simulated later primitive deliberately
//! overwrites an earlier input; restoring that input is essential.
use super::*;
use iced_core::Renderer as _;
use iced_core::renderer::{Headless, Quad};
use iced_core::{Color, Point, Size};
use iced_wgpu::primitive::Renderer as _;
use std::sync::atomic::AtomicBool;

#[derive(Debug)]
struct Probe {
    source: wgpu::Texture,
    before: wgpu::Buffer,
    corrected: Arc<AtomicBool>,
    writer: bool,
}
struct Empty;
impl Pipeline for Empty {
    fn new(_: &wgpu::Device, _: &wgpu::Queue, _: wgpu::TextureFormat) -> Self {
        Self
    }
}
fn clear(encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, colour: wgpu::Color) {
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("replay proof clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(colour),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
}
impl Primitive for Probe {
    type Pipeline = Empty;
    fn prepare(
        &self,
        _: &mut Empty,
        _: &wgpu::Device,
        _: &wgpu::Queue,
        _: &Rectangle,
        _: &Viewport,
    ) {
    }
    fn render(
        &self,
        _: &Empty,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        _: &Rectangle<u32>,
    ) {
        if self.writer {
            clear(
                encoder,
                &self
                    .source
                    .create_view(&wgpu::TextureViewDescriptor::default()),
                wgpu::Color::BLUE,
            );
        } else {
            encoder.copy_texture_to_buffer(
                self.source.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.before,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            encoder.copy_texture_to_buffer(
                target.texture().as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.before,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 256,
                        bytes_per_row: Some(256),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: 2,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            if self.corrected.load(Ordering::Relaxed) {
                clear(encoder, target, wgpu::Color::GREEN);
            }
        }
    }
}
fn read(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let (send, recv) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = send.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    recv.recv().unwrap().unwrap();
    let bytes = buffer.slice(..).get_mapped_range().to_vec();
    buffer.unmap();
    bytes
}

#[test]
#[ignore = "needs a GPU adapter"]
fn stock_iced_replay_preserves_order_after_restoring_mutable_inputs() {
    replay_probe(false);
}

#[test]
#[ignore = "adapter diagnostic: Intel returns stale bytes after repeated staging maps"]
fn repeated_staging_mapping_observes_the_latest_copy() {
    replay_probe(true);
}

#[allow(
    clippy::too_many_lines,
    reason = "checkpoint, mutation, restoration and staged reads are asserted in order"
)]
fn replay_probe(check_reused: bool) {
    let mut renderer =
        iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
            iced_core::Font::DEFAULT,
            iced_core::Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let (device, queue) = (gpu.device.clone(), gpu.queue.clone());
    let texture = |label| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    };
    let (source, initial, target) = (
        texture("mutable input"),
        texture("input checkpoint"),
        texture("hidden attempt"),
    );
    let before = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 512,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    clear(
        &mut encoder,
        &source.create_view(&wgpu::TextureViewDescriptor::default()),
        wgpu::Color::RED,
    );
    encoder.copy_texture_to_texture(
        source.as_image_copy(),
        initial.as_image_copy(),
        source.size(),
    );
    queue.submit(Some(encoder.finish()));
    let corrected = Arc::new(AtomicBool::new(false));
    let bounds = Rectangle::with_size(Size::new(2.0, 1.0));
    renderer.reset(bounds);
    renderer.fill_quad(
        Quad {
            bounds,
            ..Quad::default()
        },
        Color::from_rgb8(255, 0, 0),
    );
    #[cfg(feature = "tiny-skia")]
    let crate::Renderer::Primary(gpu) = &mut renderer else {
        panic!("wgpu");
    };
    #[cfg(not(feature = "tiny-skia"))]
    let gpu = &mut renderer;
    gpu.inner_mut().start_layer(bounds);
    for writer in [false, true] {
        gpu.inner_mut().draw_primitive(
            bounds,
            Probe {
                source: source.clone(),
                before: before.clone(),
                corrected: corrected.clone(),
                writer,
            },
        );
    }
    gpu.inner_mut().end_layer();
    gpu.inner_mut().start_layer(bounds);
    gpu.inner_mut().fill_quad(
        Quad {
            bounds: Rectangle::new(Point::new(1.0, 0.0), Size::new(1.0, 1.0)),
            ..Quad::default()
        },
        Color::from_rgb8(0, 0, 255),
    );
    gpu.inner_mut().end_layer();
    #[cfg(feature = "tiny-skia")]
    let crate::Renderer::Primary(gpu) = &mut renderer else {
        panic!("wgpu");
    };
    #[cfg(not(feature = "tiny-skia"))]
    let gpu = &mut renderer;
    let viewport = Viewport::with_physical_size(Size::new(2, 1), 1.0);
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    gpu.inner_mut()
        .present(Some(Color::TRANSPARENT), target.format(), &view, &viewport);
    let first = read(&device, &before);
    assert_eq!(&first[..4], &[255, 0, 0, 255]);
    assert_eq!(&first[256..260], &[255, 0, 0, 255], "prior iced draw");
    // Restore every mutable input before replay; merely retaining the
    // draw list would otherwise read the later writer's blue input.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_texture(
        initial.as_image_copy(),
        source.as_image_copy(),
        source.size(),
    );
    queue.submit(Some(encoder.finish()));
    corrected.store(true, Ordering::Relaxed);
    gpu.inner_mut()
        .present(Some(Color::TRANSPARENT), target.format(), &view, &viewport);
    let second = read(&device, &before);
    assert_eq!(
        &second[..4],
        &first[..4],
        "same canonical input after restoration"
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let final_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("completed replay"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &final_buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &before,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    queue.submit(Some(encoder.finish()));
    let final_bytes = read(&device, &final_buffer);
    let reused_bytes = read(&device, &before);
    if check_reused {
        assert_eq!(
            &reused_bytes[..8],
            &final_bytes[..8],
            "reused staging holds the latest submitted copy"
        );
    }
    assert_eq!(
        &final_bytes[..8],
        &[0, 255, 0, 255, 0, 0, 255, 255],
        "correction before later iced draw"
    );
}
