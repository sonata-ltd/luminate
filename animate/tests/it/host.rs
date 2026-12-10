//! The host is the integration point every user runs: it must tick once per
//! `RedrawRequested` and nowhere else, through iced's real event path.

use std::time::Duration;

use iced::time::Instant;
use iced::{Element, Event, Settings, Size, window};
use iced_animate::widget::shape;
use iced_animate::{Motion, curves::QUICK, key};
use iced_test::Simulator;

fn redraw(at: Instant) -> Event {
    Event::Window(window::Event::RedrawRequested(at))
}

#[test]
fn a_host_advances_the_engine_once_per_redraw_event() {
    let motion = Motion::new();
    let start = Instant::now();
    iced_animate::testing::declare_at(&motion, Some(start));
    let key = key!();
    let _ = motion.to(key, QUICK, 40.0_f32);
    let width = motion.to(key, QUICK, 200.0_f32);

    let root: Element<'_, ()> = motion.host(shape().width(&width).height(40.0)).into();
    let mut ui: Simulator<'_, ()> =
        Simulator::with_size(Settings::default(), Size::new(400.0, 200.0), root);

    let _ = ui.simulate([redraw(start)]);
    // Exact: no time has passed since the declaration.
    assert_eq!(
        width.get(),
        40.0,
        "a frame at the declaration spends nothing"
    );

    let _ = ui.simulate([redraw(start + Duration::from_millis(16))]);
    let after_one = width.get();
    assert!(
        after_one > 40.0 && after_one < 200.0,
        "one frame in: {after_one}"
    );

    let _ = ui.simulate([redraw(start + Duration::from_millis(16))]);
    assert_eq!(
        width.get(),
        after_one,
        "a repeated timestamp advances nothing"
    );

    let _ = ui.simulate([iced::Event::Mouse(iced::mouse::Event::CursorLeft)]);
    assert_eq!(width.get(), after_one, "only redraws advance the clock");

    for frame in 2..=200_u64 {
        let _ = ui.simulate([redraw(start + Duration::from_millis(16 * frame))]);
    }
    assert_eq!(width.get(), 200.0);
    assert!(!width.is_animating());
}

// ---------------------------------------------------------------------------
// The host through `iced_runtime::UserInterface`, frame by frame: it must
// keep asking for frames while something moves, stop when everything is
// settled, relayout only for `Layout`-tier tracks and collect settled tracks
// across rebuilds.

mod frame_loop {
    use std::time::Duration;

    use iced::advanced::clipboard;
    use iced::advanced::renderer::Headless;
    use iced::advanced::widget::{Operation, operation};
    use iced::time::Instant;
    use iced::widget::container;
    use iced::{Color, Event, Font, Pixels, Size, mouse, window};
    use iced_animate::widget::shape;
    use iced_animate::{Curve, Motion, MotionKey, SpringParams, key};
    use iced_test::Selector;
    use iced_test::runtime::user_interface::{self, State, UserInterface};

    const FAST: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)));
    const SIZE: Size = Size::new(300.0, 200.0);
    const FRAME: Duration = Duration::from_millis(16);

    type Ui<'a> = UserInterface<'a, (), iced::Theme, iced::Renderer>;

    fn renderer() -> iced::Renderer {
        iced_test::futures::futures::executor::block_on(<iced::Renderer as Headless>::new(
            Font::DEFAULT,
            Pixels(16.0),
            Some("tiny-skia"),
        ))
        .expect("tiny_skia needs no GPU")
    }

    /// A box whose width follows `width_key` and whose colour follows `fill_key`.
    fn view(
        motion: &Motion,
        width_key: MotionKey,
        fill_key: MotionKey,
        width: f32,
        fill: Color,
    ) -> iced::Element<'_, ()> {
        let side = motion.to(width_key, FAST, width);
        let colour = motion.to(fill_key, FAST, fill);
        motion
            .host(container(shape().width(side).height(20.0).fill(colour)).id("box"))
            .into()
    }

    fn build<'a>(
        element: iced::Element<'a, ()>,
        cache: user_interface::Cache,
        renderer: &mut iced::Renderer,
    ) -> Ui<'a> {
        UserInterface::build(element, SIZE, cache, renderer)
    }

    /// Runs one `RedrawRequested` and reports what the interface asked for.
    fn redraw(
        ui: &mut Ui<'_>,
        renderer: &mut iced::Renderer,
        now: Instant,
    ) -> (window::RedrawRequest, bool) {
        let mut messages = Vec::new();
        let (state, _) = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut messages,
        );
        match state {
            State::Updated {
                redraw_request,
                has_layout_changed,
                ..
            } => (redraw_request, has_layout_changed),
            State::Outdated => panic!("nothing here invalidates widgets"),
        }
    }

    fn box_width(ui: &mut Ui<'_>, renderer: &iced::Renderer) -> f32 {
        let mut find = iced_test::selector::id("box").find();
        ui.operate(renderer, &mut operation::black_box(&mut find));
        match find.finish() {
            operation::Outcome::Some(Some(target)) => target.bounds().width,
            _ => panic!("the box is on screen"),
        }
    }

    #[test]
    fn the_host_asks_for_frames_until_settled_and_relayouts_only_while_the_width_moves() {
        let motion = Motion::new();
        let width_key = key!();
        let fill_key = key!();
        let mut renderer = renderer();

        // First sight: 40 wide, black, nothing animates yet.
        let first = build(
            view(&motion, width_key, fill_key, 40.0, Color::BLACK),
            user_interface::Cache::default(),
            &mut renderer,
        );
        let mut ui = build(
            view(&motion, width_key, fill_key, 120.0, Color::BLACK),
            first.into_cache(),
            &mut renderer,
        );

        let mut now = Instant::now();
        // The first frame only starts the engine's clock.
        let _ = redraw(&mut ui, &mut renderer, now);
        let mut requests = Vec::new();
        let mut relayouts = Vec::new();
        let mut widths = Vec::new();
        for _ in 0..90 {
            now += FRAME;
            let (request, relayout) = redraw(&mut ui, &mut renderer, now);
            requests.push(request);
            relayouts.push(relayout);
            widths.push(box_width(&mut ui, &renderer));
        }

        assert_eq!(
            requests[0],
            window::RedrawRequest::NextFrame,
            "moving: the host asks for the next frame"
        );
        let settled_at = requests
            .iter()
            .position(|r| *r == window::RedrawRequest::Wait)
            .expect("a 300 ms spring settles well inside 90 frames");
        assert!(
            settled_at > 3,
            "settled suspiciously early at frame {settled_at}"
        );
        assert!(
            requests[settled_at..]
                .iter()
                .all(|r| *r == window::RedrawRequest::Wait),
            "once settled the host must stay quiet: {requests:?}"
        );
        assert!(
            widths[0] > 40.0 && widths[0] < 120.0,
            "frame 1 is mid-flight: {}",
            widths[0]
        );
        assert!(
            (widths[settled_at] - 120.0).abs() < 0.5,
            "the settling frame already lays out at the target: {}",
            widths[settled_at]
        );
        assert!(
            (widths[89] - 120.0).abs() < 0.5,
            "the final width is the target: {}",
            widths[89]
        );
        assert!(relayouts[0], "a moving width costs a relayout");
        assert!(
            relayouts[settled_at],
            "the frame that lands on the target still relayouts to show it"
        );
        assert!(
            !relayouts[settled_at + 1..].iter().any(|r| *r),
            "no relayout after settling: {relayouts:?}"
        );
    }

    #[test]
    fn a_paint_only_animation_never_relayouts() {
        let motion = Motion::new();
        let width_key = key!();
        let fill_key = key!();
        let mut renderer = renderer();

        let first = build(
            view(&motion, width_key, fill_key, 40.0, Color::BLACK),
            user_interface::Cache::default(),
            &mut renderer,
        );
        let mut ui = build(
            view(&motion, width_key, fill_key, 40.0, Color::WHITE),
            first.into_cache(),
            &mut renderer,
        );

        let mut now = Instant::now();
        let _ = redraw(&mut ui, &mut renderer, now);
        now += FRAME;
        let (request, relayout) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(
            request,
            window::RedrawRequest::NextFrame,
            "the colour is moving"
        );
        assert!(!relayout, "a colour is read in draw, never in layout");
        for _ in 0..60 {
            now += FRAME;
            let (_, relayout) = redraw(&mut ui, &mut renderer, now);
            assert!(!relayout);
        }
    }

    #[test]
    fn settled_tracks_are_collected_across_rebuilds() {
        let motion = Motion::new();
        let width_key = key!();
        let fill_key = key!();
        let mut renderer = renderer();

        let mut cache = user_interface::Cache::default();
        let mut now = Instant::now();
        // Each rebuild retargets; between rebuilds the spring settles.
        for round in 0..6_u8 {
            let width = if round % 2 == 0 { 40.0 } else { 120.0 };
            let mut ui = build(
                view(&motion, width_key, fill_key, width, Color::BLACK),
                cache,
                &mut renderer,
            );
            for _ in 0..60 {
                now += FRAME;
                let _ = redraw(&mut ui, &mut renderer, now);
            }
            cache = ui.into_cache();
        }
        assert!(
            motion.track_count() <= 2,
            "two keys are ever declared, so at most two tracks may live: {}",
            motion.track_count()
        );
    }

    // -----------------------------------------------------------------------
    // Forever-repeating animations: removing the widget must stop redraws on
    // the very first frame after removal, without false positives for still-
    // mounted (even offscreen) widgets, retiring exits, or update->view
    // handoffs.

    /// A minimal widget that holds an `Anim<f32>` inside its `tree::State`
    /// (the pattern used by stateful widgets such as `PickIndicator`),
    /// creating a delayed forever-repeating animation on mount.
    struct TreeStateSpinner {
        motion: Motion,
        key: MotionKey,
        curve: Curve,
    }

    struct TreeStateSpinnerState {
        #[allow(dead_code)]
        handle: iced_animate::Anim<f32>,
    }

    impl iced::advanced::Widget<(), iced::Theme, iced::Renderer> for TreeStateSpinner {
        fn tag(&self) -> iced::advanced::widget::tree::Tag {
            iced::advanced::widget::tree::Tag::of::<TreeStateSpinnerState>()
        }

        fn state(&self) -> iced::advanced::widget::tree::State {
            let handle = self.motion.play(self.key, &self.curve, 1.0_f32, 0.35_f32);
            iced::advanced::widget::tree::State::new(TreeStateSpinnerState { handle })
        }

        fn size(&self) -> Size<iced::Length> {
            Size::new(iced::Length::Fixed(20.0), iced::Length::Fixed(20.0))
        }

        fn layout(
            &mut self,
            _tree: &mut iced::advanced::widget::Tree,
            _renderer: &iced::Renderer,
            limits: &iced::advanced::layout::Limits,
        ) -> iced::advanced::layout::Node {
            iced::advanced::layout::Node::new(limits.resolve(
                iced::Length::Fixed(20.0),
                iced::Length::Fixed(20.0),
                Size::ZERO,
            ))
        }

        fn draw(
            &self,
            tree: &iced::advanced::widget::Tree,
            _renderer: &mut iced::Renderer,
            _theme: &iced::Theme,
            _style: &iced::advanced::renderer::Style,
            _layout: iced::advanced::Layout<'_>,
            _cursor: mouse::Cursor,
            _viewport: &iced::Rectangle,
        ) {
            let state = tree.state.downcast_ref::<TreeStateSpinnerState>();
            let _ = state.handle.get();
        }
    }

    /// A minimal widget that holds an opaque `Anim<T>` handle on the widget
    /// itself (never reading it during `layout`, so it stays paint-tier).
    struct Holder<T: Clone + 'static> {
        handle: iced_animate::Anim<T>,
    }

    impl<T: Clone + 'static> iced::advanced::Widget<(), iced::Theme, iced::Renderer> for Holder<T> {
        fn size(&self) -> Size<iced::Length> {
            Size::new(iced::Length::Fixed(20.0), iced::Length::Fixed(20.0))
        }

        fn layout(
            &mut self,
            _tree: &mut iced::advanced::widget::Tree,
            _renderer: &iced::Renderer,
            limits: &iced::advanced::layout::Limits,
        ) -> iced::advanced::layout::Node {
            iced::advanced::layout::Node::new(limits.resolve(
                iced::Length::Fixed(20.0),
                iced::Length::Fixed(20.0),
                Size::ZERO,
            ))
        }

        fn draw(
            &self,
            _tree: &iced::advanced::widget::Tree,
            _renderer: &mut iced::Renderer,
            _theme: &iced::Theme,
            _style: &iced::advanced::renderer::Style,
            _layout: iced::advanced::Layout<'_>,
            _cursor: mouse::Cursor,
            _viewport: &iced::Rectangle,
        ) {
            let _ = self.handle.get();
        }
    }

    fn forever_linear(ms: u64) -> Curve {
        Curve::ease(
            iced_animate::TimingFunction::Linear,
            Duration::from_millis(ms),
        )
        .repeat(iced_animate::Repeat::forever().alternate())
    }

    /// Inert view with no animated widgets.
    ///
    /// Uses `space()` rather than a constant-size `shape()` because a freshly
    /// mounted `Shape` with `PixelSnap::Auto` legitimately requests one
    /// pixel-snap settling frame when `iced_core/crisp` is unified across the
    /// workspace.
    fn empty_view(motion: &Motion) -> iced::Element<'_, ()> {
        motion
            .host(iced::widget::space().width(10.0).height(10.0))
            .into()
    }

    #[test]
    fn removing_widget_with_forever_play_stops_redraws_on_first_frame_and_remounts_cleanly() {
        let motion = Motion::new();
        let mut renderer = renderer();
        let mut now = Instant::now();
        iced_animate::testing::declare_at(&motion, Some(now));

        let k = key!();
        let curve = forever_linear(100);

        // Start in `update()`/`new()` without keeping the handle, then bind in `view()`.
        let _ = motion.play(k, &curve, 0.0_f32, 1.0_f32);
        let view_mounted = |m: &Motion| -> iced::Element<'_, ()> {
            let progress = m.get::<f32>(k).expect("handoff track must survive");
            m.host(
                shape()
                    .width(20.0)
                    .height(20.0)
                    .fill(progress.map(|t| Color::from_rgba(t, 0.0, 1.0 - t, 1.0))),
            )
            .into()
        };

        let mut ui = build(
            view_mounted(&motion),
            user_interface::Cache::default(),
            &mut renderer,
        );

        // Mounted: keeps requesting frames across many frames with ZERO view rebuilds.
        for _ in 0..10 {
            let (request, relayout) = redraw(&mut ui, &mut renderer, now);
            assert_eq!(request, window::RedrawRequest::NextFrame);
            assert!(!relayout);
            now += FRAME;
        }
        assert!(motion.is_animating());
        let _ = motion.drain_events();

        // Single view rebuild removing the widget.
        let mut ui = build(empty_view(&motion), ui.into_cache(), &mut renderer);

        // Advance well past one iteration period so a spurious tick before GC
        // would also emit `EventKind::Iteration`.
        now += Duration::from_millis(250);
        let (request, relayout) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(
            request,
            window::RedrawRequest::Wait,
            "the very first redraw after removal must stop requesting frames"
        );
        assert!(!relayout);
        assert!(!motion.is_animating());
        assert_eq!(
            motion.track_count(),
            0,
            "orphaned forever track must be collected"
        );
        let spurious_iterations = motion
            .drain_events()
            .into_iter()
            .filter(|ev| ev.kind == iced_animate::EventKind::Iteration)
            .count();
        assert_eq!(
            spurious_iterations, 0,
            "removed forever track must not tick and emit spurious Iteration events"
        );

        // Re-mounting restarts cleanly and resumes NextFrame.
        iced_animate::testing::declare_at(&motion, Some(now));
        let _ = motion.play(k, &curve, 0.0_f32, 1.0_f32);
        let mut ui = build(view_mounted(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::NextFrame);
        assert!(motion.is_animating());
    }

    #[test]
    fn removing_widget_with_forever_animate_and_animate_with_stops_redraws_immediately() {
        let motion = Motion::new();
        let mut renderer = renderer();
        let mut now = Instant::now();
        iced_animate::testing::declare_at(&motion, Some(now));

        let k_anim = key!();
        let k_with = key!();
        let curve = forever_linear(200);
        let kf = iced_animate::Keyframes::between(0.0_f32, 1.0_f32);

        let view_mounted = |m: &Motion| -> iced::Element<'_, ()> {
            let a = m.animate(k_anim, &curve, kf.clone());
            let b = m.animate_with(
                k_with,
                &curve,
                kf.clone(),
                0.5_f32,
                iced_animate::AnimationOptions::new(),
            );
            m.host(iced::widget::column![
                iced::Element::new(Holder { handle: a }),
                iced::Element::new(Holder { handle: b }),
            ])
            .into()
        };

        let mut ui = build(
            view_mounted(&motion),
            user_interface::Cache::default(),
            &mut renderer,
        );

        for _ in 0..6 {
            let (request, _) = redraw(&mut ui, &mut renderer, now);
            assert_eq!(request, window::RedrawRequest::NextFrame);
            now += FRAME;
        }
        assert_eq!(motion.track_count(), 2);

        // Single rebuild removing both widgets.
        let mut ui = build(empty_view(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, relayout) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::Wait);
        assert!(!relayout);
        assert!(!motion.is_animating());
        assert_eq!(motion.track_count(), 0);

        // Re-mounting restarts cleanly.
        iced_animate::testing::declare_at(&motion, Some(now));
        let mut ui = build(view_mounted(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::NextFrame);
        assert_eq!(motion.track_count(), 2);
    }

    #[test]
    fn removing_widget_with_forever_composed_clock_layer_stops_redraws_immediately() {
        let motion = Motion::new();
        let mut renderer = renderer();
        let mut now = Instant::now();
        iced_animate::testing::declare_at(&motion, Some(now));

        let k_layer = key!();
        let curve = forever_linear(200);
        let kf = iced_animate::Keyframes::between(0.0_f32, 10.0_f32);

        let view_mounted = |m: &Motion| -> iced::Element<'_, ()> {
            let layer = iced_animate::AnimLayer::clock(
                m,
                k_layer,
                &curve,
                kf.clone(),
                iced_animate::AnimationOptions::new()
                    .with_composite(iced_animate::CompositeOperation::Add),
            );
            let composed = iced_animate::Anim::compose(1.0_f32, [layer]);
            m.host(iced::Element::new(Holder { handle: composed }))
                .into()
        };

        let mut ui = build(
            view_mounted(&motion),
            user_interface::Cache::default(),
            &mut renderer,
        );

        for _ in 0..6 {
            let (request, _) = redraw(&mut ui, &mut renderer, now);
            assert_eq!(request, window::RedrawRequest::NextFrame);
            now += FRAME;
        }
        assert_eq!(motion.track_count(), 1);

        // Single rebuild removing the widget.
        let mut ui = build(empty_view(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, relayout) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::Wait);
        assert!(!relayout);
        assert!(!motion.is_animating());
        assert_eq!(motion.track_count(), 0);

        // Re-mount cleanly resumes redraws.
        iced_animate::testing::declare_at(&motion, Some(now));
        let mut ui = build(view_mounted(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::NextFrame);
    }

    #[test]
    fn removing_widget_with_forever_structured_targets_stops_redraws_and_leaks_zero_tracks() {
        use iced_animate::filter::FilterList;
        use iced_animate::gradient::{Gradient, Side};
        use iced_animate::transform::TransformOrigin;
        use iced_animate::values::LengthPercentage;

        let motion = Motion::new();
        let mut renderer = renderer();
        let mut now = Instant::now();
        iced_animate::testing::declare_at(&motion, Some(now));

        let k_lp = key!();
        let k_origin = key!();
        let k_filter = key!();
        let k_grad = key!();
        let curve = forever_linear(200);

        // Seed each structured key at its initial value so `to` animates
        // forever (creating settled anchor + settled unchanged leaves + moving
        // forever leaves).
        let _ = motion.to(k_lp, &curve, LengthPercentage::px(0.0));
        let _ = motion.to(
            k_origin,
            &curve,
            TransformOrigin::new(LengthPercentage::px(0.0), LengthPercentage::px(0.0)),
        );
        let _ = motion.to(k_filter, &curve, FilterList::none().opacity(0.2));
        let _ = motion.to(
            k_grad,
            &curve,
            Gradient::linear(Side::Right)
                .stop(Color::BLACK)
                .stop(Color::WHITE),
        );

        let view_mounted = |m: &Motion| -> iced::Element<'_, ()> {
            let lp = m.to(k_lp, &curve, LengthPercentage::px(100.0));
            let origin = m.to(
                k_origin,
                &curve,
                TransformOrigin::new(LengthPercentage::px(50.0), LengthPercentage::px(0.0)),
            );
            let filter = m.to(k_filter, &curve, FilterList::none().opacity(1.0));
            let grad = m.to(
                k_grad,
                &curve,
                Gradient::linear(Side::Right)
                    .stop(Color::WHITE)
                    .stop(Color::BLACK),
            );
            m.host(iced::widget::column![
                iced::Element::new(Holder { handle: lp }),
                iced::Element::new(Holder { handle: origin }),
                iced::Element::new(Holder { handle: filter }),
                iced::Element::new(Holder { handle: grad }),
            ])
            .into()
        };

        let mut ui = build(
            view_mounted(&motion),
            user_interface::Cache::default(),
            &mut renderer,
        );

        for _ in 0..6 {
            let (request, _) = redraw(&mut ui, &mut renderer, now);
            assert_eq!(request, window::RedrawRequest::NextFrame);
            now += FRAME;
        }
        assert!(motion.track_count() > 4);

        // Single rebuild removing all structured forever widgets.
        let mut ui = build(empty_view(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, relayout) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(
            request,
            window::RedrawRequest::Wait,
            "structured forever groups must stop redraws on the first frame after removal"
        );
        assert!(!relayout);
        assert!(!motion.is_animating());
        assert_eq!(
            motion.track_count(),
            0,
            "anchors, settled sibling leaves, and forever leaves must all be cleaned up"
        );

        // Re-mounting starts cleanly and resumes redraws once retargeted.
        iced_animate::testing::declare_at(&motion, Some(now));
        let _ = motion.to(k_lp, &curve, LengthPercentage::px(0.0));
        let mut ui = build(view_mounted(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::NextFrame);
    }

    #[test]
    fn removing_widget_holding_forever_handle_in_tree_state_stops_redraws_immediately() {
        let motion = Motion::new();
        let mut renderer = renderer();
        let mut now = Instant::now();
        iced_animate::testing::declare_at(&motion, Some(now));

        // Delayed forever curve, matching `PickIndicator`'s `BREATHE` curve.
        let delayed_forever =
            forever_linear(400).with_delay(iced_animate::Delay::after(Duration::from_millis(300)));

        // Case 1: removed DURING the delay before the first cycle starts.
        let k_during_delay = key!();
        let mut ui = build(
            motion
                .host(iced::Element::new(TreeStateSpinner {
                    motion: motion.clone(),
                    key: k_during_delay,
                    curve: delayed_forever.clone(),
                }))
                .into(),
            user_interface::Cache::default(),
            &mut renderer,
        );
        for _ in 0..3 {
            let (request, _) = redraw(&mut ui, &mut renderer, now);
            assert_eq!(request, window::RedrawRequest::NextFrame);
            now += FRAME;
        }
        let mut ui = build(empty_view(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(
            request,
            window::RedrawRequest::Wait,
            "removing a delayed forever widget during its delay must stop redraws at once"
        );
        assert!(!motion.is_animating());
        assert_eq!(motion.track_count(), 0);

        // Case 2: removed AFTER the delay while actively cycling, then re-mounted.
        iced_animate::testing::declare_at(&motion, Some(now));
        let k_active = key!();
        let mut ui = build(
            motion
                .host(iced::Element::new(TreeStateSpinner {
                    motion: motion.clone(),
                    key: k_active,
                    curve: delayed_forever.clone(),
                }))
                .into(),
            ui.into_cache(),
            &mut renderer,
        );
        now += Duration::from_millis(400);
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::NextFrame);
        now += FRAME;
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::NextFrame);

        let mut ui = build(empty_view(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::Wait);
        assert!(!motion.is_animating());
        assert_eq!(motion.track_count(), 0);

        // Re-mount: resumes cleanly.
        iced_animate::testing::declare_at(&motion, Some(now));
        let mut ui = build(
            motion
                .host(iced::Element::new(TreeStateSpinner {
                    motion: motion.clone(),
                    key: k_active,
                    curve: delayed_forever,
                }))
                .into(),
            ui.into_cache(),
            &mut renderer,
        );
        now += FRAME;
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::NextFrame);
    }

    #[test]
    fn removing_layout_tier_forever_widget_does_not_emit_spurious_relayout() {
        let motion = Motion::new();
        let mut renderer = renderer();
        let mut now = Instant::now();
        iced_animate::testing::declare_at(&motion, Some(now));

        let k = key!();
        let curve = forever_linear(200);
        let _ = motion.play(k, &curve, 40.0_f32, 120.0_f32);

        let mut ui = build(
            motion
                .host(shape().width(motion.get::<f32>(k).unwrap()).height(20.0))
                .into(),
            user_interface::Cache::default(),
            &mut renderer,
        );
        let _ = redraw(&mut ui, &mut renderer, now);
        now += FRAME;
        let (request, relayout) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::NextFrame);
        assert!(
            relayout,
            "layout-tier forever track invalidates layout while mounted"
        );

        // Remove widget in a single rebuild.
        let mut ui = build(empty_view(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, relayout) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::Wait);
        assert!(
            !relayout,
            "removed layout-tier forever track must not trigger a spurious relayout"
        );
        assert_eq!(motion.track_count(), 0);
    }

    #[test]
    fn offscreen_mounted_forever_widget_keeps_animating_across_many_rebuilds() {
        let motion = Motion::new();
        let mut renderer = renderer();
        let mut now = Instant::now();
        iced_animate::testing::declare_at(&motion, Some(now));

        let k = key!();
        let curve = forever_linear(200);
        let _ = motion.play(k, &curve, 0.0_f32, 1.0_f32);

        // Place the widget far below the 200 px viewport inside a `scrollable`
        // so it is never drawn, yet remains mounted in the widget tree.
        let view_offscreen = |m: &Motion| -> iced::Element<'_, ()> {
            let handle = m.get::<f32>(k).expect("held offscreen track must survive");
            m.host(
                iced::widget::scrollable(iced::widget::column![
                    iced::widget::space().height(iced::Length::Fixed(2000.0)),
                    iced::Element::new(Holder { handle }),
                ])
                .height(iced::Length::Fill),
            )
            .into()
        };

        let mut ui = build(
            view_offscreen(&motion),
            user_interface::Cache::default(),
            &mut renderer,
        );

        // Survives many view rebuilds (> GC_IDLE_BUILDS) without ever calling `draw`.
        for _ in 0..8 {
            for _ in 0..3 {
                let (request, _) = redraw(&mut ui, &mut renderer, now);
                assert_eq!(request, window::RedrawRequest::NextFrame);
                now += FRAME;
            }
            assert_eq!(motion.track_count(), 1);
            ui = build(view_offscreen(&motion), ui.into_cache(), &mut renderer);
        }

        // Finally removing it stops redraws on the very first frame.
        let mut ui = build(empty_view(&motion), ui.into_cache(), &mut renderer);
        now += FRAME;
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::Wait);
        assert_eq!(motion.track_count(), 0);
    }

    #[test]
    fn retire_exit_animation_still_finishes_after_widget_removal() {
        let motion = Motion::new();
        let mut renderer = renderer();
        let mut now = Instant::now();
        iced_animate::testing::declare_at(&motion, Some(now));

        let k = key!();
        let _ = motion.to(k, FAST, 1.0_f32);
        let mut ui = build(
            empty_view(&motion),
            user_interface::Cache::default(),
            &mut renderer,
        );
        let _ = redraw(&mut ui, &mut renderer, now);

        // Retire `k` (handle dropped) and rebuild without any widget holding it.
        let _ = motion.retire(k, FAST, 0.0_f32);
        assert_eq!(motion.presence(k), iced_animate::Presence::Exiting);
        let mut ui = build(empty_view(&motion), ui.into_cache(), &mut renderer);

        let mut saw_next_frame = false;
        let mut settled = false;
        for _ in 0..90 {
            now += FRAME;
            let (request, _) = redraw(&mut ui, &mut renderer, now);
            if request == window::RedrawRequest::NextFrame {
                saw_next_frame = true;
            } else {
                settled = true;
                break;
            }
        }
        assert!(
            saw_next_frame,
            "retire exit animation must run to completion"
        );
        assert!(settled, "retire exit animation must settle to Wait");
        assert_eq!(motion.presence(k), iced_animate::Presence::Gone);
    }

    #[test]
    fn update_to_view_handoff_for_forever_play_survives_before_view_binds() {
        let motion = Motion::new();
        let mut renderer = renderer();
        let mut now = Instant::now();
        iced_animate::testing::declare_at(&motion, Some(now));

        // Establish build 1 first (the normal steady state of a running app).
        let mut ui = build(
            empty_view(&motion),
            user_interface::Cache::default(),
            &mut renderer,
        );
        let _ = redraw(&mut ui, &mut renderer, now);

        // Now `update()` starts a forever track and drops its handle before `view()` runs.
        let k = key!();
        let curve = forever_linear(200);
        let _ = motion.play(k, &curve, 0.0_f32, 1.0_f32);

        // Even if `collect()` runs before `view()` builds, the same-build track survives.
        motion.collect();
        assert_eq!(motion.track_count(), 1);

        // `view()` binds it via `get()` and wraps in `Host`.
        let handle = motion
            .get::<f32>(k)
            .expect("forever track started in update() must be present in view()");
        let mut ui = build(
            motion.host(iced::Element::new(Holder { handle })).into(),
            ui.into_cache(),
            &mut renderer,
        );
        now += FRAME;
        let (request, _) = redraw(&mut ui, &mut renderer, now);
        assert_eq!(request, window::RedrawRequest::NextFrame);
        assert_eq!(motion.track_count(), 1);
    }
}
