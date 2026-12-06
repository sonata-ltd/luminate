use super::*;

/// Retained F belongs to its old reader frame, not the current capture target.
/// Interior solid bands independently identify the transformed source region;
/// whole versus reversed physical owners additionally checks seam semantics.
#[test]
#[ignore = "needs a GPU adapter"]
fn retained_publication_rebases_translation_scale_and_projective_reader() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let gpu = iced_test::futures::futures::executor::block_on(async {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            flags: crate::compositor::instance_flags(),
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .expect("GPU adapter");
        crate::compositor::request_gpu(
            &adapter,
            crate::compositor::headless_format(),
            None,
            iced_graphics::Shell::headless(),
            "retained reader rebase",
        )
        .await
        .expect("GPU device")
    });
    let store = WgpuCacheStore::new(gpu, iced_core::Font::DEFAULT, iced_core::Pixels(16.0));
    let old_region = Tile::new(8, 4, 16, 8);
    let destination = Tile::new(0, 0, 8, 4);
    let node = super::super::PlanNode {
        glass: 0,
        excluded: super::super::GlassSet::default(),
        tiles: vec![(destination, vec![])],
        children: vec![],
    };
    let source = crate::TextureCache::new();
    let mut reader = crate::ContextPlane::new(
        source,
        Rectangle::with_size(Size::new(8., 4.)),
        Rectangle::with_size(Size::new(8., 4.)),
        Matrix3d::IDENTITY,
    );
    let projective = Matrix3d::new([
        1., 0., 0., 0.0625, 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ]);
    for (map, blue_x) in [
        (Matrix3d::IDENTITY, 6),
        (Matrix3d::with_scale(0.75, 1., 1.), 4),
        (projective, 4),
    ] {
        reader.transform = map;
        let mut whole_bytes = None;
        for split in [false, true] {
            let windows = if split {
                // Reverse order deliberately; each side retains the other's
                // single bilinear tap, with disjoint native centre ownership.
                vec![
                    (Tile::new(11, 4, 16, 8), Tile::new(12, 4, 16, 8)),
                    (Tile::new(8, 4, 13, 8), Tile::new(8, 4, 12, 8)),
                ]
            } else {
                vec![(old_region, old_region)]
            };
            let (frozen, parts) = prepared_native_parts(&store, windows);
            let publication = crate::glass_graph::PublishedGlass {
                picture: crate::glass_graph::GlassPicture {
                    parts,
                    region: [8, 4, 16, 8],
                    post: vec![],
                },
                reader_to_device: crate::read::Map64::translate(8., 4.),
                source_epoch: 1,
                placement_epoch: 1,
                semantic_version: 1,
            };
            let result = prepared_backdrop(
                &store,
                &publication,
                &reader,
                &node,
                Affine::IDENTITY,
                &frozen,
            )
            .expect("retained publication rebase");
            let output = result.stored.singular().expect("small output");
            let bytes =
                crate::renderer::read_back(store.gpu(), output.view.render(), Size::new(8, 4));
            let pixel = |x: usize| &bytes[(8 + x) * 4..(8 + x + 1) * 4];
            assert_eq!(pixel(1), [255, 0, 0, 255], "left source band after {map:?}");
            assert_eq!(
                pixel(blue_x),
                [0, 0, 255, 255],
                "right source band after {map:?}"
            );
            if let Some(expected) = &whole_bytes {
                assert_eq!(&bytes, expected, "whole/reversed parts {map:?}");
            } else {
                whole_bytes = Some(bytes);
            }
        }
    }
}

fn prepared_native_parts(
    store: &WgpuCacheStore,
    windows: Vec<(Tile, Tile)>,
) -> (FrozenSources, Vec<crate::glass_graph::GlassPicturePart>) {
    let mut frozen = FrozenSources::default();
    let mut parts = Vec::new();
    for (storage, owned) in windows {
        let view = target(store, storage).expect("native source");
        let size = size(storage).unwrap();
        let mut rgba = Vec::new();
        for _ in storage.y0..storage.y1 {
            for x in storage.x0..storage.x1 {
                // Red and blue are invariant under BGRA channel order
                // once uploaded in the native CACHE_FORMAT below.
                let pixel = if x < 12 {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                };
                let native = if crate::CACHE_FORMAT == wgpu::TextureFormat::Bgra8UnormSrgb {
                    [pixel[2], pixel[1], pixel[0], pixel[3]]
                } else {
                    pixel
                };
                rgba.extend_from_slice(&native);
            }
        }
        store.gpu().queue.write_texture(
            view.render().texture().as_image_copy(),
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width * 4),
                rows_per_image: Some(size.height),
            },
            wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
        );
        let part = stored_part(store, view, storage, owned).unwrap();
        frozen.views.insert(part.cache.id(), (part.view, size));
        parts.push(crate::glass_graph::GlassPicturePart {
            cache: part.cache,
            to_device: crate::read::Map64::translate(f64::from(storage.x0), f64::from(storage.y0)),
            size,
            storage: [storage.x0, storage.y0, storage.x1, storage.y1],
            owned: [owned.x0, owned.y0, owned.x1, owned.y1],
        });
    }
    (frozen, parts)
}
