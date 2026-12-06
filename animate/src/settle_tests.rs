use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::*;

/// Serialises tests in this module so process-wide `settle::message()` calls
/// in one test cannot mark another concurrent test's settle-only frame as
/// having work.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A window's frame clock.
struct Clock(Instant);

impl Clock {
    fn new() -> Self {
        Self(Instant::now())
    }

    /// The next frame's `RedrawRequested`.
    fn redraw(&mut self) -> Event {
        self.0 += Duration::from_millis(16);
        Event::Window(window::Event::RedrawRequested(self.0))
    }
}

/// One update of `window`'s root for `event`, its content asking when
/// `asking` and then doing `content` with the shell: the shell's request.
fn pass(
    window: &Window,
    event: &Event,
    asking: bool,
    content: impl FnOnce(&mut Shell<'_, ()>),
) -> RedrawRequest {
    let mut messages: Vec<()> = Vec::new();
    let mut shell = Shell::new(&mut messages);
    window.update(event, &mut shell, |shell| {
        if asking {
            assert!(ask(Reason::Moved), "inside the root");
        }
        content(shell);
    });
    shell.redraw_request()
}

/// One frame of one update pass, then the draw: whether it asked for the
/// next frame.
fn frame(window: &Window, clock: &mut Clock, asking: bool) -> bool {
    let event = clock.redraw();
    let request = pass(window, &event, asking, |_| {});
    window.draw(|| {});
    request == RedrawRequest::NextFrame
}

/// A widget asking for the next frame itself.
fn request(shell: &mut Shell<'_, ()>) {
    shell.request_redraw();
}

/// An event between frames that nothing reacts to.
fn moved() -> Event {
    Event::Mouse(mouse::Event::CursorMoved {
        position: iced_core::Point::ORIGIN,
    })
}

#[test]
fn the_first_frame_is_ordinary_and_its_ask_honoured_once() {
    let _serial = serial();
    let mut clock = Clock::new();
    let window = Window::new(None);
    assert!(frame(&window, &mut clock, true), "the first frame's ask");
    assert!(
        !frame(&window, &mut clock, true),
        "the settle-only frame after it asks for nothing"
    );
    assert!(
        !frame(&window, &mut clock, true),
        "a frame nothing observable asked for (an exposed surface) neither"
    );
}

#[test]
fn any_event_between_frames_is_work() {
    let _serial = serial();
    let mut clock = Clock::new();
    let window = Window::new(None);
    assert!(frame(&window, &mut clock, true));
    let _ = pass(&window, &moved(), false, |_| {});
    assert!(
        frame(&window, &mut clock, true),
        "an event nothing reacted to: the frame after is ordinary"
    );
    assert!(!frame(&window, &mut clock, true), "and settles once");
}

#[test]
fn asks_coalesce_into_one_request() {
    let _serial = serial();
    let mut clock = Clock::new();
    let window = Window::new(None);
    let event = clock.redraw();
    let request = pass(&window, &event, true, |_| {
        assert!(ask(Reason::New) && ask(Reason::Layer));
    });
    assert_eq!(request, RedrawRequest::NextFrame, "one frame for all");
}

#[test]
fn a_request_of_the_last_pass_makes_the_next_frame_ordinary() {
    let _serial = serial();
    // Q4: iced keeps the request of the last update pass of a frame only.
    let mut clock = Clock::new();
    let window = Window::new(None);
    assert!(frame(&window, &mut clock, true));
    // The settle-only frame: a widget asks for the next frame itself
    // (an animation started), in its last pass.
    let event = clock.redraw();
    let _ = pass(&window, &event, false, |_| {});
    let _ = pass(&window, &event, false, request);
    window.draw(|| {});
    assert!(
        frame(&window, &mut clock, true),
        "asked for by the view: an ordinary frame"
    );
    // A request of an earlier pass only (iced drops it) is not work.
    let event = clock.redraw();
    let _ = pass(&window, &event, false, request);
    let _ = pass(&window, &event, false, |_| {});
    window.draw(|| {});
    assert!(
        !frame(&window, &mut clock, true),
        "an earlier pass's request"
    );
}

#[test]
fn a_frame_reaching_a_timed_request_is_ordinary() {
    let _serial = serial();
    let mut clock = Clock::new();
    let window = Window::new(None);
    // A timed request (a caret blink) two frames ahead, with an ask.
    let event = clock.redraw();
    let at = clock.0 + Duration::from_millis(40);
    let request = pass(&window, &event, true, |shell| shell.request_redraw_at(at));
    window.draw(|| {});
    assert_eq!(request, RedrawRequest::NextFrame);
    assert!(
        !frame(&window, &mut clock, true),
        "before the time: settle-only, even though the request is not repeated"
    );
    assert!(!frame(&window, &mut clock, true), "still before it");
    assert!(frame(&window, &mut clock, true), "at or past it: ordinary");
    assert!(!frame(&window, &mut clock, true), "reached once");
}

#[test]
fn a_view_built_anew_between_frames_is_work_inside_a_frame_not() {
    let _serial = serial();
    let mut clock = Clock::new();
    let window = Window::new(None);
    assert!(frame(&window, &mut clock, true));
    drop(window.rebuilt(None));
    assert!(frame(&window, &mut clock, true), "rebuilt between frames");
    // Rebuilt inside the frame, between its passes (its own messages).
    let event = clock.redraw();
    let _ = pass(&window, &event, true, |_| {});
    drop(window.rebuilt(None));
    let request = pass(&window, &event, true, |_| {});
    window.draw(|| {});
    assert_eq!(
        request,
        RedrawRequest::Wait,
        "settle-only: the rebuild is its own"
    );
    assert!(
        !frame(&window, &mut clock, true),
        "and no work for the next"
    );
}

#[test]
fn a_message_between_frames_is_work_one_of_the_frame_itself_not() {
    let _serial = serial();
    let mut clock = Clock::new();
    let (a, b) = (Window::new(None), Window::new(None));
    assert!(frame(&a, &mut clock, true));
    assert!(frame(&b, &mut clock, true));
    // A message of a's frame, processed before it is drawn.
    let event = clock.redraw();
    let _ = pass(&a, &event, true, |_| {});
    message();
    let _ = pass(&a, &event, true, |_| {});
    a.draw(|| {});
    assert!(!frame(&a, &mut clock, true), "its own message: settle-only");
    assert!(frame(&b, &mut clock, true), "for another window: work");
    message();
    assert!(
        frame(&a, &mut clock, true),
        "a message between frames: work"
    );
}

#[test]
fn settling_alone_never_sustains_frames() {
    let _serial = serial();
    // Asks every frame, with any cycle of passes and layouts: one
    // settling frame, then nothing.
    for period in [1_usize, 2, 3] {
        let mut clock = Clock::new();
        let window = Window::new(None);
        let mut asked = Vec::new();
        for frame in 0..12 {
            let event = clock.redraw();
            let mut request = RedrawRequest::Wait;
            for pass_ in 0..=(frame % period) {
                request = pass(&window, &event, pass_ % 2 == frame % 2, |shell| {
                    shell.invalidate_layout();
                });
            }
            window.draw(|| {});
            asked.push(request == RedrawRequest::NextFrame);
            if request != RedrawRequest::NextFrame {
                break;
            }
        }
        assert!(
            asked.len() <= 2 && asked.last() == Some(&false),
            "period {period}: {asked:?}"
        );
    }
}

#[test]
fn identical_frame_instants_in_two_windows_are_independent() {
    let _serial = serial();
    let now = Instant::now();
    let (a, b) = (Window::new(None), Window::new(None));
    let mut clocks = (Clock(now), Clock(now));
    assert!(frame(&a, &mut clocks.0, true));
    // b's first frame at the same instant: its own, ordinary.
    assert!(frame(&b, &mut clocks.1, true));
    assert!(!frame(&a, &mut clocks.0, true), "a settles");
    let _ = pass(&b, &moved(), false, |_| {});
    assert!(frame(&b, &mut clocks.1, true), "b had work, a did not");
    assert!(!frame(&b, &mut clocks.1, true));
}

#[test]
fn a_root_given_another_windows_id_starts_afresh() {
    let _serial = serial();
    let (first, second) = (window::Id::unique(), window::Id::unique());
    let mut clock = Clock::new();
    let window = Window::new(Some(first));
    assert!(frame(&window, &mut clock, true));
    // A settle-only frame, its own rebuild no work.
    let event = clock.redraw();
    assert_eq!(pass(&window, &event, true, |_| {}), RedrawRequest::Wait);
    drop(window.rebuilt(Some(first)));
    assert_eq!(pass(&window, &event, true, |_| {}), RedrawRequest::Wait);
    // Given another window's interface, the root keeps no record of the
    // first window's frames: this is a new window's first frame.
    drop(window.rebuilt(Some(second)));
    assert_eq!(
        pass(&window, &event, true, |_| {}),
        RedrawRequest::NextFrame
    );
    window.draw(|| {});
    assert!(!frame(&window, &mut clock, true));
}

#[test]
fn a_frame_never_drawn_leaves_the_next_ordinary() {
    let _serial = serial();
    let mut clock = Clock::new();
    let window = Window::new(None);
    assert!(frame(&window, &mut clock, true));
    let event = clock.redraw();
    let _ = pass(&window, &event, true, |_| {});
    // Not drawn (iced gave up on it).
    assert!(frame(&window, &mut clock, true));
}

#[test]
fn a_root_inside_a_root_passes_through() {
    let _serial = serial();
    let mut clock = Clock::new();
    let (outer, inner) = (Window::new(None), Window::new(None));
    let event = clock.redraw();
    let request = pass(&outer, &event, false, |shell| {
        inner.update(&event, shell, |_| {
            assert!(ask(Reason::Moved), "to the outer root");
        });
    });
    assert_eq!(
        request,
        RedrawRequest::NextFrame,
        "served by the outer root"
    );
    assert!(
        inner.frames.get().frame.is_none(),
        "the inner one keeps nothing"
    );
}

#[test]
fn outside_every_root_nothing_is_asked_and_it_is_counted() {
    let _serial = serial();
    let before = unserved_asks();
    assert!(!ask(Reason::Moved));
    assert!(!ask(Reason::Layer));
    assert_eq!(unserved_asks(), before + 2);
    // Inside a root, or a capture: served, not counted.
    let mut clock = Clock::new();
    let _ = pass(&Window::new(None), &clock.redraw(), true, |_| {});
    let ((), _) = capture(|| assert!(ask(Reason::New)));
    assert_eq!(unserved_asks(), before + 2);
}

#[test]
fn roots_side_by_side_for_one_window_are_diagnosed() {
    let _serial = serial();
    let id = window::Id::unique();
    let before = duplicate_roots();
    let mut clock = Clock::new();
    let event = clock.redraw();
    let (first, second) = (Window::new(Some(id)), Window::new(Some(id)));
    let _ = pass(&first, &event, false, |_| {});
    assert_eq!(duplicate_roots(), before, "one root: fine");
    let _ = pass(&second, &event, false, |_| {});
    assert_eq!(duplicate_roots(), before + 1, "a second, side by side");
    // Neither is taken for the other: each serves its own asks.
    let event = clock.redraw();
    assert_eq!(
        pass(&second, &event, true, |_| {}),
        RedrawRequest::NextFrame
    );
    // A root inside the window's root is no duplicate.
    let event = clock.redraw();
    let nested = Window::new(Some(id));
    let _ = pass(&first, &event, false, |shell| {
        nested.update(&event, shell, |_| {});
    });
    assert_eq!(duplicate_roots(), before + 2, "only `second` again");
    drop(second);
    let _ = pass(&first, &event, false, |_| {});
    assert_eq!(duplicate_roots(), before + 2);
}

#[test]
fn a_root_made_anew_starts_fresh_and_its_old_state_retires() {
    let _serial = serial();
    let id = window::Id::unique();
    let before = duplicate_roots();
    let mut clock = Clock::new();
    let old = Window::new(Some(id));
    assert!(frame(&old, &mut clock, true), "an ask honoured");
    // A timed request pending and a settling frame asked for: dropped
    // with the state.
    let event = clock.redraw();
    let at = clock.0 + Duration::from_millis(40);
    let _ = pass(&old, &event, true, |shell| shell.request_redraw_at(at));
    old.draw(|| {});
    drop(old);
    // Its window's root made anew (the view lost and regained it): no
    // stale request, a first frame of its own, no duplicate.
    let new = Window::new(Some(id));
    assert!(frame(&new, &mut clock, true), "a first frame");
    assert!(!frame(&new, &mut clock, true), "then settle-only");
    assert_eq!(duplicate_roots(), before);
}

#[test]
fn a_capture_collects_its_asks_apart() {
    let _serial = serial();
    let mut clock = Clock::new();
    let window = Window::new(None);
    let event = clock.redraw();
    let request = pass(&window, &event, false, |_| {
        let ((), asks) = capture(|| {
            assert!(ask(Reason::New));
        });
        assert_eq!(
            asks,
            Asks {
                new: true,
                ..Asks::default()
            }
        );
    });
    assert_eq!(request, RedrawRequest::Wait, "not passed on");
}

#[test]
fn repeated_redraw_with_same_instant_after_draw_settles_once() {
    let _serial = serial();
    let now = Instant::now();
    let same = Event::Window(window::Event::RedrawRequested(now));
    let window = Window::new(None);
    // First frame at `now`: ordinary, ask honoured.
    assert_eq!(pass(&window, &same, true, |_| {}), RedrawRequest::NextFrame);
    window.draw(|| {});
    // Next frame arrives with the exact same `Instant` (coarse clock / fast
    // simulator): must start a fresh settle-only frame rather than looping.
    assert_eq!(
        pass(&window, &same, true, |_| {}),
        RedrawRequest::Wait,
        "same Instant after draw starts a settle-only frame"
    );
    window.draw(|| {});
    assert_eq!(
        pass(&window, &same, true, |_| {}),
        RedrawRequest::Wait,
        "repeated same-Instant frames stay settle-only"
    );
    window.draw(|| {});
    // Work between same-Instant frames still makes the next frame ordinary.
    let _ = pass(&window, &moved(), false, |_| {});
    assert_eq!(
        pass(&window, &same, true, |_| {}),
        RedrawRequest::NextFrame,
        "work makes the next same-Instant frame ordinary"
    );
    window.draw(|| {});
    assert_eq!(
        pass(&window, &same, true, |_| {}),
        RedrawRequest::Wait,
        "and settles once"
    );
}

#[test]
fn multipass_redraw_with_same_instant_before_draw_shares_frame() {
    let _serial = serial();
    let now = Instant::now();
    let same = Event::Window(window::Event::RedrawRequested(now));
    let window = Window::new(None);
    // Multiple update passes before `draw()` share the same ordinary frame.
    assert_eq!(pass(&window, &same, true, |_| {}), RedrawRequest::NextFrame);
    assert_eq!(
        pass(&window, &same, true, |_| {}),
        RedrawRequest::NextFrame,
        "second pass before draw stays in the same ordinary frame"
    );
    window.draw(|| {});
    // After `draw()`, the next `RedrawRequested(now)` begins a settle-only frame
    // whose multiple passes before `draw()` also share that frame.
    assert_eq!(
        pass(&window, &same, true, request),
        RedrawRequest::NextFrame,
        "widget's own request in first pass"
    );
    assert_eq!(
        pass(&window, &same, true, |_| {}),
        RedrawRequest::Wait,
        "second pass before draw stays in the same settle-only frame and clears pass 1's request"
    );
    window.draw(|| {});
    assert_eq!(
        pass(&window, &same, true, |_| {}),
        RedrawRequest::Wait,
        "earlier pass's request was overwritten, so next frame is settle-only"
    );
}

#[test]
fn rebuilt_none_retires_previous_window_id() {
    let _serial = serial();
    let id = window::Id::unique();
    let before = duplicate_roots();
    let mut clock = Clock::new();
    let first = Window::new(Some(id));
    // Claim `id`.
    assert!(frame(&first, &mut clock, true));
    // Switching from keyed `Some(id)` to unkeyed `None` must retire `id`
    // and clear `first.id`.
    drop(first.rebuilt(None));
    assert_eq!(first.id.get(), None, "id cleared on switch to unkeyed");
    // Another root claiming `id` is not a duplicate.
    let second = Window::new(Some(id));
    assert!(frame(&second, &mut clock, true));
    assert_eq!(
        duplicate_roots(),
        before,
        "retired id does not trigger duplicate root"
    );
    // Updating `first` again does not re-claim `id`, and it starts afresh.
    assert!(
        frame(&first, &mut clock, true),
        "unkeyed root starts afresh with an ordinary frame"
    );
    assert!(!frame(&first, &mut clock, true), "then settles once");
    assert_eq!(
        duplicate_roots(),
        before,
        "unkeyed root never re-claims retired id"
    );
}

#[test]
fn message_from_another_thread_is_observed_by_ui_thread() {
    let _serial = serial();
    let mut clock = Clock::new();
    let window = Window::new(None);
    assert!(frame(&window, &mut clock, true));
    std::thread::spawn(message)
        .join()
        .expect("worker thread should succeed");
    assert!(
        frame(&window, &mut clock, true),
        "message processed on another thread is work for the UI thread's next frame"
    );
    assert!(!frame(&window, &mut clock, true), "then settles once");
}

// `iced_core` implements `Renderer for ()` only in debug builds.
#[cfg(debug_assertions)]
mod overlays {
    use super::*;

    /// An overlay that asks, requests a frame and captures as told.
    struct Probe {
        asking: bool,
        requesting: bool,
        capturing: bool,
    }

    impl overlay::Overlay<(), (), ()> for Probe {
        fn layout(&mut self, _renderer: &(), _bounds: Size) -> layout::Node {
            layout::Node::new(Size::ZERO)
        }

        fn draw(
            &self,
            _renderer: &mut (),
            _theme: &(),
            _style: &renderer::Style,
            _layout: Layout<'_>,
            _cursor: mouse::Cursor,
        ) {
        }

        fn update(
            &mut self,
            _event: &Event,
            _layout: Layout<'_>,
            _cursor: mouse::Cursor,
            _renderer: &(),
            _clipboard: &mut dyn Clipboard,
            shell: &mut Shell<'_, ()>,
        ) {
            if self.asking {
                assert!(ask(Reason::Moved), "inside the root's relay");
            }
            if self.requesting {
                shell.request_redraw();
            }
            if self.capturing {
                shell.capture_event();
            }
        }
    }

    /// The overlay's update for `event`, as iced makes it (its own shell,
    /// before the root's): the overlay shell's request and status.
    fn overlay_pass(window: &Window, event: &Event, probe: Probe) -> (RedrawRequest, bool) {
        let node = layout::Node::new(Size::ZERO);
        let mut overlay = window
            .overlay(|| Some(overlay::Element::new(Box::new(probe))))
            .expect("an overlay");
        let mut messages: Vec<()> = Vec::new();
        let mut shell = Shell::new(&mut messages);
        overlay.as_overlay_mut().update(
            event,
            Layout::new(&node),
            mouse::Cursor::Unavailable,
            &(),
            &mut iced_core::clipboard::Null,
            &mut shell,
        );
        (
            shell.redraw_request(),
            shell.event_status() == event::Status::Captured,
        )
    }

    #[test]
    fn an_overlays_asks_and_requests_reach_the_root() {
        let _serial = serial();
        let mut clock = Clock::new();
        let window = Window::new(None);
        assert!(frame(&window, &mut clock, true));
        // The settle-only frame, but an overlay asks for the next frame
        // itself (an animation in it), and asks for settling.
        let event = clock.redraw();
        let probe = Probe {
            asking: true,
            requesting: true,
            capturing: false,
        };
        let _ = overlay_pass(&window, &event, probe);
        assert_eq!(pass(&window, &event, false, |_| {}), RedrawRequest::Wait);
        window.draw(|| {});
        let event = clock.redraw();
        let probe = Probe {
            asking: true,
            requesting: false,
            capturing: false,
        };
        let _ = overlay_pass(&window, &event, probe);
        let request = pass(&window, &event, false, |_| {});
        window.draw(|| {});
        assert_eq!(
            request,
            RedrawRequest::NextFrame,
            "the overlay's request made it ordinary; its ask is served"
        );
    }

    #[test]
    fn an_overlay_capturing_the_frame_serves_its_asks() {
        let _serial = serial();
        // A captured event reaches no root: the overlay's relay serves it.
        let mut clock = Clock::new();
        let window = Window::new(None);
        let event = clock.redraw();
        let probe = Probe {
            asking: true,
            requesting: false,
            capturing: true,
        };
        let (request, captured) = overlay_pass(&window, &event, probe);
        window.draw(|| {});
        assert!(captured);
        assert_eq!(request, RedrawRequest::NextFrame);
        assert!(!frame(&window, &mut clock, true), "then settle-only");
    }

    #[test]
    fn overlay_state_is_cleared_when_finish_is_not_reached() {
        let _serial = serial();
        let mut clock = Clock::new();
        let window = Window::new(None);
        assert!(frame(&window, &mut clock, true));

        // 1. Overlay handles a redraw event without capturing and without
        //    subsequently reaching `Window::finish`, then `draw()` runs.
        let stale = clock.redraw();
        let _ = overlay_pass(
            &window,
            &stale,
            Probe {
                asking: true,
                requesting: true,
                capturing: false,
            },
        );
        window.draw(|| {});
        // Even if the next frame has the same instant and is ordinary (due to
        // work), stale overlay `asked` / `next` must NOT leak into it.
        let _ = pass(&window, &moved(), false, |_| {});
        assert_eq!(
            pass(&window, &stale, false, |_| {}),
            RedrawRequest::Wait,
            "draw cleared stale overlay ask"
        );
        window.draw(|| {});
        assert!(
            !frame(&window, &mut clock, true),
            "draw cleared stale overlay NextFrame request"
        );

        // 2. Overlay handles a redraw event without reaching `finish` OR
        //    `draw()`, then a different frame's `RedrawRequested` arrives.
        let abandoned = clock.redraw();
        let _ = overlay_pass(
            &window,
            &abandoned,
            Probe {
                asking: true,
                requesting: true,
                capturing: false,
            },
        );
        let _ = pass(&window, &moved(), false, |_| {});
        let next = clock.redraw();
        assert_eq!(
            pass(&window, &next, false, |_| {}),
            RedrawRequest::Wait,
            "stale overlay state from an earlier frame is discarded"
        );
        window.draw(|| {});
        assert!(
            !frame(&window, &mut clock, true),
            "stale overlay request from an earlier frame did not leak"
        );

        // 3. Overlay handles a non-redraw event without reaching `finish`,
        //    then `RedrawRequested` arrives without `draw()` in between.
        let _ = overlay_pass(
            &window,
            &moved(),
            Probe {
                asking: true,
                requesting: true,
                capturing: false,
            },
        );
        let next = clock.redraw();
        assert_eq!(
            pass(&window, &next, false, |_| {}),
            RedrawRequest::Wait,
            "stale non-redraw overlay state does not leak into RedrawRequested"
        );
        window.draw(|| {});

        // 4. Overlay handles a redraw event without reaching `finish` or
        //    `draw()`, then the view is rebuilt before the same-instant redraw.
        let same = clock.redraw();
        let _ = overlay_pass(
            &window,
            &same,
            Probe {
                asking: true,
                requesting: true,
                capturing: false,
            },
        );
        drop(window.rebuilt(None));
        assert_eq!(
            pass(&window, &same, false, |_| {}),
            RedrawRequest::Wait,
            "rebuilt cleared stale overlay ask"
        );
        window.draw(|| {});
        assert!(
            !frame(&window, &mut clock, true),
            "rebuilt cleared stale overlay request"
        );
    }
}
