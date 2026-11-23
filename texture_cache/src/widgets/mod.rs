//! Luminate's containers: `iced_widget` 0.14's (MIT), adapted to report how
//! they draw their children (see [`crate::report`]), so that a
//! [`Layer`](crate::Layer) around them finds its members without drawing
//! what is out of view. Their API is iced's; their style types are iced's
//! own (`iced_widget::{container, button, scrollable}`), so a theme that
//! styles iced's styles these.
// Adapted from `iced_widget` 0.14 and kept as close to it as possible, so
// that a later iced is easy to compare against: its own style, not ours.
#![allow(
    missing_debug_implementations,
    unreachable_pub,
    clippy::too_many_lines,
    clippy::ref_option,
    clippy::map_unwrap_or,
    clippy::unnecessary_semicolon,
    clippy::nonminimal_bool,
    clippy::if_not_else,
    clippy::mismatching_type_param_order
)]
pub mod button;
pub mod column;
pub mod container;
pub mod grid;
pub mod keyed_column;
pub mod row;
pub mod scrollable;
