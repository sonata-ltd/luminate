//! `iced_luminate`'s integration tests: one harness, one module per feature.
//! Frame digests come from `luminate_testkit`; the simulator tests arm the
//! process-level `watchdog`.

use luminate_testkit::digest;

mod app;
mod text;
mod watchdog;
mod widgets;
