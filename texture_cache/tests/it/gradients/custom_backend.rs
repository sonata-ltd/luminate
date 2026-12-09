//! An independent backend consuming the paints produced by `GradientLayer`.
use iced_animate::__internal::dither::Storage;
use iced_animate::gradient::{Encoding, Gradient, GradientMix, LineOffset, Side};
use iced_core::{
    Background, Color, Element, Layout, Point, Rectangle, Size, Transformation, image, layout,
    mouse, renderer, widget::Tree,
};
use iced_texture_cache::{GradientCache, GradientPaint, GradientRenderer, gradient};

struct Frame {
    pixels: [[Option<[u8; 4]>; 20]; 18],
    storage: Storage,
}

impl renderer::Renderer for Frame {
    fn start_layer(&mut self, _: Rectangle) {
        unreachable!()
    }
    fn end_layer(&mut self) {
        unreachable!()
    }
    fn start_transformation(&mut self, _: Transformation) {
        unreachable!()
    }
    fn end_transformation(&mut self) {
        unreachable!()
    }
    fn fill_quad(&mut self, _: renderer::Quad, _: impl Into<Background>) {
        unreachable!()
    }
    fn reset(&mut self, _: Rectangle) {
        unreachable!()
    }
    fn allocate_image(
        &mut self,
        _: &image::Handle,
        _: impl FnOnce(Result<image::Allocation, image::Error>) + Send + 'static,
    ) {
        unreachable!()
    }
}

impl GradientRenderer for Frame {
    fn gradient_encoding(&self) -> Encoding {
        Encoding::Linear
    }

    fn draw_gradient(&mut self, paint: &GradientPaint, _: &GradientCache) {
        assert!(paint.resolved().is_none());
        paint.rasterize(
            2.0,
            [-3.0, 1.0],
            [6, 4, 18, 16],
            self.gradient_encoding(),
            self.storage,
            |rect, pixels| {
                let [left, top, right, bottom] = rect.map(|v| usize::try_from(v).unwrap());
                assert_eq!(pixels.len(), (right - left) * (bottom - top));
                for (row, src) in self.pixels[top..bottom]
                    .iter_mut()
                    .zip(pixels.chunks_exact(right - left))
                {
                    for (dst, pixel) in row[left..right].iter_mut().zip(src) {
                        assert!(dst.replace(*pixel).is_none());
                    }
                }
            },
        );
    }
}

#[test]
fn renderer_draws_cross_fades_and_snapshots_in_both_storage_encodings() {
    let midpoint = LineOffset::fraction(0.5);
    let split = Gradient::linear(Side::Right)
        .stop_at(Color::from_rgb(1.0, 0.0, 0.0), midpoint.clone())
        .stop_at(Color::from_rgb(0.0, 1.0, 0.0), midpoint);
    let blue = Gradient::linear(Side::Right).stop(Color::from_rgb(0.0, 0.0, 1.0));
    let terms = [(0.25, split), (0.75, blue)];

    for mix in [GradientMix::new(terms.clone()), GradientMix::frozen(terms)] {
        let element: Element<'_, (), (), Frame> = gradient(mix)
            .gradient_box(Rectangle {
                x: 1.0,
                y: 0.0,
                width: 6.0,
                height: 6.0,
            })
            .opacity(0.5)
            .dither(false)
            .into();
        let widget = element.as_widget();
        let tree = Tree::new(widget);
        let node = layout::Node::new(Size::new(8.0, 6.0)).move_to(Point::new(3.0, 2.0));
        let viewport = Rectangle {
            x: 3.0,
            y: 2.0,
            width: 8.0,
            height: 5.0,
        };

        for (storage, quarter, three_quarters) in
            [(Storage::AsComputed, 32, 96), (Storage::Srgb, 99, 165)]
        {
            let mut frame = Frame {
                storage,
                pixels: [[None; 20]; 18],
            };
            widget.draw(
                &tree,
                &mut frame,
                &(),
                &renderer::Style::default(),
                Layout::new(&node),
                mouse::Cursor::Unavailable,
                &viewport,
            );
            for (y, row) in frame.pixels.iter().enumerate() {
                for (x, pixel) in row.iter().enumerate() {
                    assert_eq!(
                        pixel.is_some(),
                        (6..17).contains(&x) && (5..15).contains(&y)
                    );
                }
            }
            // Both sides of the hard stop, clear of the frozen texels' bilinear transition.
            // Premultiplied linear RGB is (1/8, 0, 3/8) or (0, 1/8, 3/8).
            assert_eq!(frame.pixels[9][7], Some([quarter, 0, three_quarters, 128]));
            assert_eq!(frame.pixels[9][14], Some([0, quarter, three_quarters, 128]));
        }
    }
}
