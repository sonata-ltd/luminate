//! The software present: `iced_tiny_skia` 0.14.1's
//! `window::compositor::present` (MIT licence, (c) 2019 Héctor Ramón, iced
//! contributors), step for step, with its damage made whole.
//!
//! `Layer::damage` pairs a layer's text items by index and maps both items'
//! visible bounds with the *previous* item's transformation, without
//! comparing the two items' transformations or clips: when a translated text
//! group (a canvas's) is followed at its index by another item, that item's
//! damage lands elsewhere and it is never drawn where it is; a text group
//! that only moves is not damaged at all. Here every pair whose
//! transformations or clips differ is also damaged wholly, each item in its
//! own space. Quad shadows no longer reach `iced_tiny_skia` inside a quad
//! (`tape`), so the rest of iced's damage is whole.

use std::collections::VecDeque;
use std::sync::Arc;

use iced_core::{Color, Rectangle};
use iced_graphics::{Viewport, damage};
use iced_tiny_skia::Layer;

/// Maximum buffer age kept in [`History::frames`]. Swapchains use 2–4 buffers;
/// capping here bounds memory even if a compositor transiently reports a huge
/// buffer age.
const MAX_HISTORY_AGE: u8 = 8;

/// Frames between decaying [`History::max_age`] down to the peak age observed
/// in the most recent window so a transient spike never grows history
/// monotonically forever.
const AGE_DECAY_WINDOW: u32 = 64;

/// The frames presented, newest first, as `iced_tiny_skia`'s surface keeps
/// them.
#[derive(Debug, Default)]
pub(crate) struct History {
    frames: VecDeque<Frame>,
    max_age: u8,
    recent_max_age: u8,
    age_window: u32,
}

#[derive(Clone, Debug)]
struct Frame {
    layers: Arc<[Layer]>,
    background: Color,
}

impl History {
    /// Forgets every frame: the buffer's contents are unknown.
    pub(crate) fn clear(&mut self) {
        self.frames.clear();
        self.max_age = 0;
        self.recent_max_age = 0;
        self.age_window = 0;
    }

    /// Draws the frame `renderer` holds over `pixels` — a buffer showing the
    /// frame presented `age` presents ago (`0`: unknown) — redrawing only
    /// what changed since. Returns whether anything was drawn.
    pub(crate) fn draw(
        &mut self,
        renderer: &mut iced_tiny_skia::Renderer,
        pixels: &mut [u32],
        clip_mask: &mut tiny_skia::Mask,
        age: u8,
        viewport: &Viewport,
        background: Color,
    ) -> bool {
        let physical = viewport.physical_size();
        let whole = Rectangle::with_size(viewport.logical_size());

        let bounded_age = age.min(MAX_HISTORY_AGE);
        self.max_age = self.max_age.max(bounded_age);
        self.recent_max_age = self.recent_max_age.max(bounded_age);
        self.age_window = self.age_window.saturating_add(1);
        if self.age_window >= AGE_DECAY_WINDOW {
            self.max_age = self.recent_max_age;
            self.recent_max_age = 0;
            self.age_window = 0;
        }

        let last = if age > 0 {
            self.frames.get(usize::from(age) - 1).cloned()
        } else {
            None
        };
        let current = renderer.layers();
        let damage = if let Some(last) = last.as_ref().filter(|last| last.background == background)
        {
            damage::diff(
                &last.layers,
                current,
                |layer| vec![layer.bounds],
                layer_damage,
            )
        } else {
            vec![whole]
        };

        let keep = usize::from(self.max_age).saturating_sub(1);
        if damage.is_empty() {
            if let Some(last) = last {
                self.frames.truncate(keep);
                self.frames.push_front(last);
            }
            return false;
        }
        let layers: Arc<[Layer]> = Arc::from(current.to_vec());
        self.frames.truncate(keep);
        self.frames.push_front(Frame { layers, background });

        let damage = damage::group(damage, whole);
        let mut pixmap = tiny_skia::PixmapMut::from_bytes(
            bytemuck::cast_slice_mut(pixels),
            physical.width,
            physical.height,
        )
        .expect("a pixel map of the viewport's size");
        renderer.draw(&mut pixmap, clip_mask, viewport, &damage, background);
        true
    }
}

/// `Layer::damage`, plus the text pairs it maps in the wrong space: see the
/// module documentation.
fn layer_damage(previous: &Layer, current: &Layer) -> Vec<Rectangle> {
    let mut damage = Layer::damage(previous, current);
    if previous.bounds != current.bounds || crate::tape::stock() {
        // Both layers' bounds are damage already.
        return damage;
    }
    for (a, b) in previous.text.iter().zip(&current.text) {
        if a.transformation() != b.transformation() || a.clip_bounds() != b.clip_bounds() {
            for item in [a, b] {
                let clip = item.clip_bounds();
                damage.extend(
                    item.as_slice()
                        .iter()
                        .filter_map(iced_graphics::text::Text::visible_bounds)
                        .filter_map(|bounds| {
                            if clip == Rectangle::INFINITE {
                                Some(bounds)
                            } else {
                                bounds.intersection(&clip)
                            }
                        })
                        .map(|bounds| bounds * item.transformation()),
                );
            }
        }
    }
    damage
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::{Font, Pixels, Size};

    #[test]
    fn background_damage_follows_the_acquired_buffer() {
        let mut renderer = iced_tiny_skia::Renderer::new(Font::DEFAULT, Pixels(12.0));
        let viewport = Viewport::with_physical_size(Size::new(1, 1), 1.0);
        let mut history = History::default();
        let mut mask = tiny_skia::Mask::new(1, 1).unwrap();
        let mut buffers = [[0u32]; 2];
        let mut draw = |buffer: usize, age, color| {
            let pixels = &mut buffers[buffer];
            let drawn = history.draw(&mut renderer, pixels, &mut mask, age, &viewport, color);
            (drawn, pixels[0])
        };

        let (_, black) = draw(0, 0, Color::BLACK);
        draw(1, 0, Color::BLACK);
        draw(0, 2, Color::BLACK);
        let (drawn, white) = draw(1, 2, Color::WHITE);
        assert!(drawn);
        assert_ne!(black, white);
        assert_eq!(draw(0, 2, Color::WHITE), (true, white));

        assert_eq!(draw(1, 2, Color::BLACK), (true, black));
        assert_eq!(draw(0, 2, Color::WHITE), (false, white));
        assert_eq!(draw(1, 2, Color::BLACK), (false, black));

        history.clear();
        assert!(history.draw(
            &mut renderer,
            &mut buffers[0],
            &mut mask,
            1,
            &viewport,
            Color::BLACK
        ));
        assert_eq!(buffers[0][0], black);
    }

    #[test]
    fn zero_damage_frames_share_layers_via_arc_and_bound_history_length() {
        let mut renderer = iced_tiny_skia::Renderer::new(Font::DEFAULT, Pixels(12.0));
        let viewport = Viewport::with_physical_size(Size::new(4, 4), 1.0);
        let mut history = History::default();
        let mut mask = tiny_skia::Mask::new(4, 4).unwrap();
        let mut pixels = [0u32; 16];

        assert!(history.draw(
            &mut renderer,
            &mut pixels,
            &mut mask,
            0,
            &viewport,
            Color::BLACK
        ));
        assert!(history.draw(
            &mut renderer,
            &mut pixels,
            &mut mask,
            2,
            &viewport,
            Color::BLACK
        ));
        assert_eq!(history.frames.len(), 2);

        // Zero-damage frame must share the exact same `Arc<[Layer]>` allocation.
        let before = Arc::clone(&history.frames[1].layers);
        assert!(!history.draw(
            &mut renderer,
            &mut pixels,
            &mut mask,
            2,
            &viewport,
            Color::BLACK
        ));
        assert_eq!(history.frames.len(), 2);
        assert!(Arc::ptr_eq(&history.frames[0].layers, &before));

        // A transient huge age is capped and then decays back down over two
        // windows (the remainder of the spike's window plus one clean window).
        let _ = history.draw(
            &mut renderer,
            &mut pixels,
            &mut mask,
            200,
            &viewport,
            Color::WHITE,
        );
        assert_eq!(history.max_age, MAX_HISTORY_AGE);
        for _ in 0..2 * AGE_DECAY_WINDOW {
            let _ = history.draw(
                &mut renderer,
                &mut pixels,
                &mut mask,
                2,
                &viewport,
                Color::WHITE,
            );
        }
        assert_eq!(history.max_age, 2);
        assert!(history.frames.len() <= 2);
    }

    #[test]
    fn layer_damage_clips_text_bounds_against_item_clip_bounds() {
        use iced_core::{Point, Transformation};
        use iced_graphics::geometry::Renderer as _;

        let mut prev_renderer = iced_tiny_skia::Renderer::new(Font::DEFAULT, Pixels(16.0));
        let mut curr_renderer = iced_tiny_skia::Renderer::new(Font::DEFAULT, Pixels(16.0));
        let root = Rectangle::with_size(Size::new(200.0, 200.0));
        let clip_prev = Rectangle::new(Point::ORIGIN, Size::new(30.0, 20.0));
        let clip_curr = Rectangle::new(Point::ORIGIN, Size::new(40.0, 20.0));
        let text = iced_graphics::text::Text::Cached {
            content: "a long line of clipped text".into(),
            bounds: Rectangle::new(Point::ORIGIN, Size::new(150.0, 20.0)),
            color: Color::BLACK,
            size: Pixels(16.0),
            line_height: Pixels(20.0),
            font: Font::DEFAULT,
            align_x: iced_core::text::Alignment::Left,
            align_y: iced_core::alignment::Vertical::Top,
            shaping: iced_core::text::Shaping::Basic,
            clip_bounds: Rectangle::new(Point::ORIGIN, Size::new(150.0, 20.0)),
        };

        let build = |renderer: &mut iced_tiny_skia::Renderer, clip: Rectangle, tx: f32| {
            iced_core::Renderer::reset(renderer, root);
            iced_core::Renderer::start_transformation(
                renderer,
                Transformation::translate(tx, 10.0),
            );
            let geometry = iced_tiny_skia::Geometry::Live {
                primitives: Vec::new(),
                images: Vec::new(),
                text: vec![text.clone()],
                clip_bounds: clip,
            };
            renderer.draw_geometry(geometry);
            iced_core::Renderer::end_transformation(renderer);
        };
        build(&mut prev_renderer, clip_prev, 50.0);
        build(&mut curr_renderer, clip_curr, 50.0);

        let damage = layer_damage(&prev_renderer.layers()[0], &curr_renderer.layers()[0]);
        assert_ne!(damage.len(), 0);
        // The extra damage emitted by our clip/transform check must never
        // exceed the clipped width (40px at x=50..90, not the unclipped 150px).
        let max_right = damage
            .iter()
            .map(|r| r.x + r.width)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_right <= 90.0 + 1e-3,
            "text damage must be clipped to item.clip_bounds(): {damage:?}"
        );
    }
}
