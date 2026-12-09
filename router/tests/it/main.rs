//! `iced_page_router`'s integration tests: one harness. What a page author
//! relies on (`lifecycle`), the history edge cases (`behaviour`), and one
//! end-to-end run through iced's headless renderer (`simulator`).

mod behaviour;
mod lifecycle;
mod simulator;
