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

use iced_core::{Color, Rectangle};
use iced_graphics::{Viewport, damage};
use iced_tiny_skia::Layer;

/// The frames presented, newest first, as `iced_tiny_skia`'s surface keeps
/// them.
#[derive(Debug, Default)]
pub(crate) struct History {
    frames: VecDeque<Frame>,
    max_age: u8,
}

#[derive(Clone, Debug)]
struct Frame {
    layers: Vec<Layer>,
    background: Color,
}

impl History {
    /// Forgets every frame: the buffer's contents are unknown.
    pub(crate) fn clear(&mut self) {
        self.frames.clear();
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

        self.max_age = self.max_age.max(age);
        self.frames.truncate(usize::from(self.max_age));

        let current = renderer.layers().to_vec();
        let last = if age > 0 {
            self.frames.get(usize::from(age) - 1)
        } else {
            None
        };
        let damage = if let Some(last) = last.filter(|last| last.background == background) {
            damage::diff(
                &last.layers,
                &current,
                |layer| vec![layer.bounds],
                layer_damage,
            )
        } else {
            vec![whole]
        };

        if damage.is_empty() {
            if let Some(last) = last {
                let last = last.clone();
                self.frames.push_front(last);
            }
            return false;
        }
        self.frames.push_front(Frame {
            layers: current,
            background,
        });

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
                damage.extend(
                    item.as_slice()
                        .iter()
                        .filter_map(iced_graphics::text::Text::visible_bounds)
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
}
