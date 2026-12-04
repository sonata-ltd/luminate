//! Waking windows when a gradient pipeline built in the background is ready
//! (decision 4, 2026-12-01).
//!
//! A windowed `wgpu` renderer builds a gradient variant's render pipeline
//! on a thread of its own and draws the CPU's raster of the gradient until
//! it is ready (`gpu.rs`). When a build finishes, every window must draw
//! again: the fill that drew the raster then invalidates its region in the
//! layers around it and draws through the pipeline. iced 0.14 gives library
//! code no way to redraw a window from another thread (a widget can ask
//! only its own window, and only from its `update`; see
//! `docs/design/gradient.md`, "Pipelines built in the background"), so
//! the wake goes through iced's runtime:
//!
//! - [`pipeline_wakes`], a `Subscription` an application adds (its items
//!   mapped to any message whose `update` does nothing: iced redraws every
//!   window after a message), or
//! - [`wake_on_pipelines`], a `Task` started once (batched with the boot
//!   task) that redraws every window (`window::Action::RedrawAll`) after
//!   each build, with no message at all. `iced_luminate::application` and
//!   `iced_luminate::daemon` start it themselves: iced's builder replaces
//!   an application's subscription when it sets its own, so an entry point
//!   cannot add a subscription that survives the application's.
//!
//! Without either, the CPU's raster stays until the window draws again for
//! any other reason (an event, an animation, a message).

use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;
use std::task::{Context, Poll, Waker};

use iced_runtime::futures::Subscription;
use iced_runtime::futures::futures::stream::{self, Stream};
use iced_runtime::{Action, Task, task, window};

/// Builds finished so far, and who waits for the next.
struct Builds {
    finished: u64,
    waiting: Vec<Waker>,
}

static BUILDS: Mutex<Builds> = Mutex::new(Builds {
    finished: 0,
    waiting: Vec::new(),
});

/// Builds finished so far in the process.
pub(crate) fn finished() -> u64 {
    BUILDS.lock().map_or(0, |builds| builds.finished)
}

/// A pipeline built in the background is ready (or failed): wakes whatever
/// waits.
#[cfg_attr(not(feature = "wgpu"), allow(dead_code))] // only `wgpu` builds pipelines
pub(crate) fn notify() {
    let waiting = match BUILDS.lock() {
        Ok(mut builds) => {
            builds.finished += 1;
            std::mem::take(&mut builds.waiting)
        }
        Err(_) => return,
    };
    for waker in waiting {
        waker.wake();
    }
}

/// Resolves with the count of builds finished once it is past `seen`.
struct Past {
    seen: u64,
}

impl Future for Past {
    type Output = u64;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<u64> {
        let Ok(mut builds) = BUILDS.lock() else {
            return Poll::Pending;
        };
        if builds.finished != self.seen {
            return Poll::Ready(builds.finished);
        }
        if !builds.waiting.iter().any(|w| w.will_wake(context.waker())) {
            builds.waiting.push(context.waker().clone());
        }
        Poll::Pending
    }
}

/// One item per gradient pipeline finished in the background (coalesced:
/// builds finished before the stream is polled again give one item).
fn builds() -> impl Stream<Item = ()> {
    stream::unfold(finished(), |seen| async move {
        let now = Past { seen }.await;
        Some(((), now))
    })
}

/// A subscription that yields `()` whenever a gradient pipeline built in
/// the background is ready. Map it to a message your `update` ignores;
/// iced redraws every window after a message, and each gradient drawn from
/// the CPU's raster meanwhile is drawn by its pipeline.
///
/// `iced_luminate::application` and `iced_luminate::daemon` need neither
/// this nor [`wake_on_pipelines`]: they start the latter themselves.
///
/// ```no_run
/// # #[derive(Debug, Clone)] enum Message { PipelineReady }
/// # struct App;
/// fn subscription(_: &App) -> iced::Subscription<Message> {
///     iced_texture_cache::pipeline_wakes().map(|()| Message::PipelineReady)
/// }
/// ```
pub fn pipeline_wakes() -> Subscription<()> {
    Subscription::run(builds)
}

/// A task, started once with the application (batch it with the task
/// `boot` returns), that redraws every window whenever a gradient pipeline
/// built in the background is ready, with no message. It never produces
/// an output and runs as long as the application.
///
/// ```no_run
/// # #[derive(Debug, Clone)] enum Message {}
/// # struct App;
/// fn boot() -> (App, iced::Task<Message>) {
///     (App, iced_texture_cache::wake_on_pipelines())
/// }
/// ```
pub fn wake_on_pipelines<Message: Send + 'static>() -> Task<Message> {
    Task::stream(builds()).then(|()| task::effect(Action::Window(window::Action::RedrawAll)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_runtime::futures::futures::{StreamExt as _, executor::block_on};

    #[test]
    fn wake_task_redraws_for_each_batch_on_a_bounded_stack() {
        std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(|| {
                let mut stream = task::into_stream(wake_on_pipelines::<()>()).unwrap();
                for _ in 0..10_000 {
                    notify();
                    notify();
                    let revision = finished();
                    assert!(matches!(
                        block_on(stream.next()),
                        Some(Action::Window(window::Action::RedrawAll))
                    ));
                    let mut cx = Context::from_waker(Waker::noop());
                    let pending = stream.as_mut().poll_next(&mut cx).is_pending();
                    // Other tests can finish a process-wide build between polls.
                    assert!(pending || finished() != revision);
                }
                drop(stream);
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
