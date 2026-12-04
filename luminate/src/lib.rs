#![doc = include_str!("../README.md")]

pub mod descriptor;
pub mod theme;
pub mod widget;

mod app;
mod luminate;

pub use app::{application, daemon};
pub use iced;
pub use iced_animate as animate;
pub use iced_page_router as router;
pub use iced_texture_cache as texture;
/// Luminate's containers: iced's `column`, `row`, `grid`, `keyed::column`,
/// `container`, `button` and `scrollable`, adapted to report how they draw
/// (see [`iced_texture_cache::report`]), so that a layer around them finds
/// its members without drawing what is out of view. Use them rather than
/// iced's inside layers: iced's work there too, but a layer cannot know how
/// they draw and traverses its whole content (out of view included) every
/// time it finds its members.
pub use iced_texture_cache::{
    Button, Column, Container, Grid, Row, Scrollable, button, column, container, grid, keyed, row,
    scrollable,
};
/// Luminate's stack: see [`iced_texture_cache::Stack`]. Use it rather than
/// `iced::widget::stack` inside layers whose members may overflow: iced's
/// stack opens layers luminate must take for clips, which cut overflowing
/// members at its viewport.
pub use iced_texture_cache::{Stack, stack};
pub use luminate::Luminate;
pub use theme::Theme;

/// The renderer every Luminate element is drawn by: `iced_texture_cache`'s,
/// which iced's `application(..)` picks up from the view's element type.
pub type Renderer = iced_texture_cache::Renderer;

/// An iced element drawn with [`Theme`] by [`Renderer`]: what every
/// [`Luminate`] builder returns and what a page's `view` produces.
pub type Element<'a, Message> = iced::Element<'a, Message, Theme, Renderer>;

/// A router whose pages draw with [`Theme`] and receive a [`Luminate`] as
/// their context (the default). Pages write
/// `type Context = Luminate; type Theme = iced_luminate::Theme; type Renderer = iced_luminate::Renderer;`.
pub type Router<Context = Luminate> = iced_page_router::Router<Context, Theme, Renderer>;

// The widget namespace's `column!` and `row!` (re-exported as
// `widget::{column, row}`): the reporting containers' macros, reached
// through `$crate` so that a consumer needs neither `iced_texture_cache` as a
// dependency nor any import of its own, whatever it renamed this crate to.
#[doc(hidden)]
#[macro_export]
macro_rules! __luminate_column {
    ($($x:tt)*) => { $crate::texture::column![$($x)*] };
}
#[doc(hidden)]
#[macro_export]
macro_rules! __luminate_row {
    ($($x:tt)*) => { $crate::texture::row![$($x)*] };
}
