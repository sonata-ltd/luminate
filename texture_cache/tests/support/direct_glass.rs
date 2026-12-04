use iced::advanced::renderer;
use iced::{Rectangle, Size};
use iced_texture_cache::testing::{composition_runs, composition_runs_enabled};
use iced_texture_cache::{Element, Frost, Renderer, TextureCache, TextureRenderer as _};

pub(super) struct CompositionRuns(bool);

impl CompositionRuns {
    pub(super) fn select(enabled: bool) -> Self {
        let previous = composition_runs_enabled();
        composition_runs(enabled);
        Self(previous)
    }
}

impl Drop for CompositionRuns {
    fn drop(&mut self) {
        composition_runs(self.0);
    }
}

/// Draws through the direct glass protocol so the legacy derivative tests
/// can exercise its cell cache. Public `Frosted` uses an immutable snapshot.
pub(super) fn pane(
    source: &TextureCache,
    frost: Frost,
    opacity: f32,
    size: Size,
) -> Element<'static, ()> {
    iced::Element::new(DirectGlass {
        source: source.clone(),
        frost,
        opacity,
        size,
    })
}

struct DirectGlass {
    source: TextureCache,
    frost: Frost,
    opacity: f32,
    size: Size,
}

impl iced::advanced::Widget<(), iced::Theme, Renderer> for DirectGlass {
    fn size(&self) -> Size<iced::Length> {
        Size::new(self.size.width.into(), self.size.height.into())
    }

    fn layout(
        &mut self,
        _tree: &mut iced::advanced::widget::Tree,
        _renderer: &Renderer,
        limits: &iced::advanced::layout::Limits,
    ) -> iced::advanced::layout::Node {
        iced::advanced::layout::atomic(limits, self.size.width, self.size.height)
    }

    fn draw(
        &self,
        _tree: &iced::advanced::widget::Tree,
        renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        layout: iced::advanced::Layout<'_>,
        _cursor: iced::mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        if let Some(clip) = bounds.intersection(viewport) {
            renderer.draw_frosted_in_viewport(
                &self.source,
                bounds,
                clip,
                iced_texture_cache::transform::Transform::IDENTITY,
                self.opacity,
                self.frost.clone(),
            );
        }
    }
}
