//! `Cached::transform` end to end: rotated, skewed, mirrored and nested
//! composites, their anti-aliased edges and the pointer mapped through them,
//! rendered headless and read back pixel by pixel.
//!
//! Every assertion runs on the software backend. The same assertions run on
//! wgpu in the `#[ignore]`d `gpu` module, with a parity check between the
//! two; the CI `gpu` job runs them on lavapipe, or run them locally with
//! `cargo test -p iced_texture_cache --test it -- --include-ignored transform2d::transform::`.

#![cfg(feature = "tiny-skia")]

use luminate_testkit::space as blending;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::text;
use iced::widget::{button, column, container, row};
use iced::{Color, Degrees, Event, Point, Rectangle, Size, mouse, window};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{headless_tiny_skia, resample_count};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{FilterQuality, Layer, Renderer, TextureCache};

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const FRAME: Duration = Duration::from_millis(16);
const WINDOW: Size = Size::new(100.0, 80.0);

type El<'a> = iced_texture_cache::Element<'a, Message>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Message {
    Pressed,
    Edited(String),
}

struct Harness {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    interaction: mouse::Interaction,
}

impl Harness {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            interaction: mouse::Interaction::None,
        }
    }

    /// One frame with `events` (after the frame's redraw) at `cursor`;
    /// returns the screenshot at scale 1 and the messages published.
    fn run<'a>(
        &mut self,
        root: impl Into<El<'a>>,
        cursor: mouse::Cursor,
        events: &[Event],
    ) -> (Vec<u8>, Vec<Message>) {
        self.now += FRAME;
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, Message, iced::Theme, Renderer> =
            UserInterface::build(root, WINDOW, cache, &mut self.renderer);
        let mut messages = Vec::new();
        let mut all = vec![Event::Window(window::Event::RedrawRequested(self.now))];
        all.extend_from_slice(events);
        let (state, _) = ui.update(
            &all,
            cursor,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut messages,
        );
        if let user_interface::State::Updated {
            mouse_interaction, ..
        } = state
        {
            self.interaction = mouse_interaction;
        }
        self.renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            cursor,
        );
        self.cache = Some(ui.into_cache());

        let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
        (
            self.renderer.screenshot(physical, 1.0, Color::WHITE),
            messages,
        )
    }

    fn frame<'a>(&mut self, root: impl Into<El<'a>>) -> Vec<u8> {
        self.run(root, mouse::Cursor::Unavailable, &[]).0
    }

    /// Draws `root` until it has settled, then presses and releases the
    /// left button at `at`; returns what was published.
    fn click<'a>(&mut self, root: impl Fn() -> El<'a>, at: Point) -> Vec<Message> {
        let cursor = mouse::Cursor::Available(at);
        for _ in 0..3 {
            let _ = self.run(
                root(),
                cursor,
                &[Event::Mouse(mouse::Event::CursorMoved { position: at })],
            );
        }
        let (_, mut published) = self.run(
            root(),
            cursor,
            &[Event::Mouse(mouse::Event::ButtonPressed(
                mouse::Button::Left,
            ))],
        );
        let (_, released) = self.run(
            root(),
            cursor,
            &[Event::Mouse(mouse::Event::ButtonReleased(
                mouse::Button::Left,
            ))],
        );
        published.extend(released);
        published
    }
}

fn clip_button() -> El<'static> {
    button(text(""))
        .width(40)
        .height(30)
        .on_press(Message::Pressed)
        .into()
}

#[test]
fn stack_pointer_clip_follows_the_painted_overflow() {
    let point = Point::new(55.0, 10.0);
    for clip in [false, true] {
        let cache = TextureCache::new();
        let view = || {
            iced_texture_cache::Stack::new()
                .push(
                    Layer::with_cache(cache.clone(), clip_button())
                        .translate(iced::Vector::new(50.0, 0.0)),
                )
                .width(30)
                .height(30)
                .clip(clip)
                .into()
        };
        let mut harness = Harness::new(headless_tiny_skia());
        let messages = harness.click(view, point);
        assert_eq!(messages, if clip { vec![] } else { vec![Message::Pressed] });
        assert_eq!(
            harness.interaction,
            if clip {
                mouse::Interaction::None
            } else {
                mouse::Interaction::Pointer
            }
        );
    }
}

#[test]
fn rebuilt_pages_show_new_colors_during_a_slide() {
    use iced_animate::{Curve, Motion, TimingFunction};
    use iced_texture_cache::Pager;

    for stack in [false, true] {
        let motion = Motion::new();
        let view = |current, outgoing: Color, incoming: Color| -> El<'_> {
            let pages = [outgoing, incoming].map(|color| shape().width(100).height(40).fill(color));
            let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(500));
            let pages: El<'_> = if stack {
                Pager::new(pages)
                    .fixed_layout(true)
                    .width(100)
                    .current(current)
                    .curve(curve)
                    .motion(motion.clone())
                    .into()
            } else {
                Pager::new(pages)
                    .width(100)
                    .current(current)
                    .curve(curve)
                    .motion(motion.clone())
                    .into()
            };
            motion.host(pages).into()
        };

        let mut harness = Harness::new(headless_tiny_skia());
        // Declarations on the harness's synthetic clock, never the wall clock.
        iced_animate::testing::declare_at(&motion, Some(harness.now));
        harness.frame(view(0, RED, BLUE));
        for _ in 0..5 {
            harness.frame(view(1, RED, BLUE));
        }
        let before = harness.frame(view(1, RED, BLUE));
        assert_eq!(pixel(&before, 1, 10), [255, 0, 0, 255]);
        assert_eq!(pixel(&before, 98, 10), [0, 0, 255, 255]);

        let after = harness.frame(view(1, Color::from_rgb(0.0, 1.0, 0.0), Color::BLACK));
        assert_eq!(pixel(&after, 1, 10), [0, 255, 0, 255], "stack={stack}");
        assert_eq!(pixel(&after, 98, 10), [0, 0, 0, 255], "stack={stack}");
    }
}

fn check_page_pointer_clip(content_stack: bool) {
    use iced_animate::{Curve, Motion, TimingFunction};
    use iced_texture_cache::Pager;
    let motion = Motion::new();
    let view = |current| {
        let page = || -> El<'static> {
            iced_texture_cache::Stack::new()
                .push(clip_button())
                .clip(true)
                .into()
        };
        let pages = [page(), page()];
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(2));
        let pages: El<'_> = if content_stack {
            Pager::new(pages)
                .fixed_layout(true)
                .current(current)
                .width(40)
                .curve(curve)
                .motion(motion.clone())
                .into()
        } else {
            Pager::new(pages)
                .current(current)
                .width(40)
                .curve(curve)
                .motion(motion.clone())
                .into()
        };
        motion.host(pages).into()
    };
    let mut harness = Harness::new(headless_tiny_skia());
    // Declarations on the harness's synthetic clock, never the wall clock.
    iced_animate::testing::declare_at(&motion, Some(harness.now));
    harness.frame(view(0));
    for _ in 0..3 {
        harness.frame(view(1));
    }
    assert_eq!(
        harness.click(|| view(1), Point::new(50.0, 10.0)),
        Vec::<Message>::new()
    );
    assert_eq!(harness.interaction, mouse::Interaction::None);
    assert_eq!(
        harness.click(|| view(1), Point::new(15.0, 10.0)),
        [Message::Pressed]
    );
    assert_eq!(harness.interaction, mouse::Interaction::Pointer);
    // Once page 1 is at rest its fixed layout still starts at x=40.
    // The nested clip and its input viewport must be in the same space.
    harness.now += Duration::from_secs(3);
    harness.frame(view(1));
    assert_eq!(
        harness.click(|| view(1), Point::new(15.0, 10.0)),
        [Message::Pressed]
    );
}

#[test]
fn pager_pointer_clip_during_slide() {
    check_page_pointer_clip(false);
}

#[test]
fn content_stack_pointer_clip_during_slide() {
    check_page_pointer_clip(true);
}

/// `TextInput` starts selection from the cursor but extends it from each
/// event's position. The move is delivered with an unavailable cursor,
/// as can happen during a captured drag or an event batch.
#[test]
fn dragging_a_transformed_text_selection_uses_each_event_position() {
    use iced_texture_cache::transform::scene::TransformStyle;

    let mut upright = None;
    let turn = TransformList::new().rotate(Degrees(90.0));
    let projected = TransformList::new()
        .perspective(200.0)
        .rotate_y(Degrees(-40.0))
        .rotate(Degrees(90.0));
    for (transform, style) in [
        (TransformList::new(), TransformStyle::Flat),
        (turn, TransformStyle::Flat),
        (projected.clone(), TransformStyle::Flat),
        (projected, TransformStyle::Preserve3d),
    ] {
        for touch in [false, true] {
            let mut harness = Harness::new(headless_tiny_skia());
            let outer = TextureCache::new();
            let inner = TextureCache::new();
            let view = || {
                let input = iced::widget::text_input("", "abcdefghijk")
                    .on_input(Message::Edited)
                    .size(14)
                    .width(80);
                let content = container(input).width(80).height(80);
                let layer = Layer::with_cache(inner.clone(), content).transform(transform.clone());
                Layer::with_cache(outer.clone(), layer)
                    .translate(iced::Vector::new(5.0, 0.0))
                    .transform_style(style)
            };
            let map = transform
                .to_matrix(Size::new(80.0, 80.0))
                .around([40.0, 40.0, 0.0])
                .flatten();
            let point =
                |x| map.map_point(Point::new(x, 12.0)).unwrap() + iced::Vector::new(5.0, 0.0);
            let value = drag_selection(&mut harness, view, point(8.0), point(30.0), touch);
            // Font metrics vary. The upright selection removes a proper
            // prefix, and every transformed drag must select that prefix.
            assert!(!value.is_empty() && value.len() < "abcdefghijk".len());
            assert_eq!(
                &value,
                upright.get_or_insert_with(|| value.clone()),
                "{transform:?}, {style:?}, touch={touch}"
            );
        }
    }
}

#[test]
fn captured_selection_continues_outside_its_plane() {
    use iced_texture_cache::transform::scene::TransformStyle::{Flat, Preserve3d};

    let turn = TransformList::new()
        .perspective(200.0)
        .rotate_y(Degrees(-30.0))
        .rotate(Degrees(90.0));
    for transform in [TransformList::new(), turn] {
        let size = Size::new(50.0, 30.0);
        let map = transform
            .to_matrix(size)
            .around([25.0, 15.0, 0.0])
            .flatten();
        let point = |x| map.map_point(Point::new(x, 12.0)).unwrap();
        for style in [Flat, Preserve3d] {
            for touch in [false, true] {
                let mut harness = Harness::new(headless_tiny_skia());
                let outer = TextureCache::new();
                let inner = TextureCache::new();
                let view = || {
                    let input = iced::widget::text_input("", "abcdefghij")
                        .on_input(Message::Edited)
                        .size(14)
                        .width(50);
                    let plane =
                        Layer::with_cache(inner.clone(), container(input).width(50).height(30))
                            .transform(transform.clone());
                    Layer::with_cache(outer.clone(), plane).transform_style(style)
                };
                let value = drag_selection(&mut harness, view, point(22.0), point(85.0), touch);
                assert_eq!(value, "ab", "{transform:?}, {style:?}, touch={touch}");
            }
        }
    }
}

mod pointer_capture {
    use super::*;
    use iced::touch::{Event as Touch, Finger};
    use iced_core::{Clipboard, Layout, Length, Shell, Widget, layout, widget::Tree};
    use iced_texture_cache::transform::scene::TransformStyle::Preserve3d;
    use std::cell::RefCell;

    struct Listen<'a>(&'a RefCell<Vec<Event>>);
    impl Widget<Message, iced::Theme, Renderer> for Listen<'_> {
        fn size(&self) -> Size<Length> {
            Size::new(40.into(), 30.into())
        }
        fn layout(&mut self, _: &mut Tree, _: &Renderer, limits: &layout::Limits) -> layout::Node {
            layout::Node::new(limits.resolve(40, 30, Size::ZERO))
        }
        fn update(
            &mut self,
            _: &mut Tree,
            event: &Event,
            layout: Layout<'_>,
            cursor: mouse::Cursor,
            _: &Renderer,
            _: &mut dyn Clipboard,
            shell: &mut Shell<'_, Message>,
            _: &Rectangle,
        ) {
            match event {
                Event::Touch(Touch::FingerPressed {
                    id: Finger(1 | 2), ..
                }) => shell.capture_event(),
                Event::Mouse(mouse::Event::ButtonPressed(_)) if cursor.is_over(layout.bounds()) => {
                    shell.capture_event();
                }
                Event::Touch(_)
                | Event::Keyboard(_)
                | Event::Mouse(
                    mouse::Event::ButtonReleased(_) | mouse::Event::CursorMoved { .. },
                ) => {}
                _ => return,
            }
            self.0.borrow_mut().push(event.clone());
        }
        fn draw(
            &self,
            _: &Tree,
            _: &mut Renderer,
            _: &iced::Theme,
            _: &renderer::Style,
            _: Layout<'_>,
            _: mouse::Cursor,
            _: &Rectangle,
        ) {
        }
    }

    #[test]
    fn pointer_clip_checks_touch_positions_and_preserves_drag_samples() {
        use iced_texture_cache::{Pager, Stack};
        let inside = Point::new(10.0, 10.0);
        let outside = Point::new(55.0, 10.0);
        let id = Finger(1);
        let press = |position| Event::Touch(Touch::FingerPressed { id, position });
        let movement = Event::Touch(Touch::FingerMoved {
            id,
            position: outside,
        });
        let lost = Event::Touch(Touch::FingerLost {
            id,
            position: outside,
        });
        let mouse_move = Event::Mouse(mouse::Event::CursorMoved { position: outside });
        let mouse_press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
        let mouse_release = Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left));
        let keyboard = Event::Keyboard(iced::keyboard::Event::ModifiersChanged(
            iced::keyboard::Modifiers::SHIFT,
        ));
        for kind in 0..3 {
            let log = RefCell::new(Vec::new());
            let view = || {
                let child = El::new(Listen(&log));
                match kind {
                    0 => El::from(Stack::new().push(child).width(30).clip(true)),
                    1 => Pager::new([child]).width(30).into(),
                    _ => Pager::new([child]).fixed_layout(true).width(30).into(),
                }
            };
            let mut harness = Harness::new(headless_tiny_skia());
            harness.frame(view());
            // The cursor snapshot is inside even though this finger is outside.
            harness.run(
                view(),
                mouse::Cursor::Available(inside),
                &[press(outside), movement.clone()],
            );
            assert!(log.borrow().is_empty());
            harness.run(view(), mouse::Cursor::Available(inside), &[press(inside)]);
            harness.run(
                view(),
                mouse::Cursor::Unavailable,
                &[movement.clone(), lost.clone()],
            );
            harness.run(
                view(),
                mouse::Cursor::Available(inside),
                std::slice::from_ref(&mouse_press),
            );
            harness.run(
                view(),
                mouse::Cursor::Available(outside),
                &[mouse_move.clone(), mouse_release.clone()],
            );
            harness.run(
                view(),
                mouse::Cursor::Available(outside),
                std::slice::from_ref(&mouse_move),
            );
            harness.run(
                view(),
                mouse::Cursor::Available(outside),
                std::slice::from_ref(&keyboard),
            );
            assert_eq!(
                *log.borrow(),
                [
                    press(inside),
                    movement.clone(),
                    lost.clone(),
                    mouse_press.clone(),
                    mouse_move.clone(),
                    mouse_release.clone(),
                    keyboard.clone()
                ]
            );
        }
    }

    fn siblings<'a>(logs: &'a [RefCell<Vec<Event>>; 2]) -> impl Fn() -> El<'a> {
        let outer = TextureCache::new();
        let caches = [TextureCache::new(), TextureCache::new()];
        move || {
            let planes = caches
                .iter()
                .zip(logs)
                .map(|(cache, log)| Layer::with_cache(cache.clone(), El::new(Listen(log))).into());
            Layer::with_cache(outer.clone(), row(planes))
                .transform_style(Preserve3d)
                .into()
        }
    }
    #[test]
    fn captures_follow_each_finger_across_sibling_planes_until_lift_or_loss() {
        let logs = Default::default();
        let view = siblings(&logs);
        let left = Point::new(10.0, 10.0);
        let right = Point::new(55.0, 10.0);
        let press = |id, position| Touch::FingerPressed {
            id: Finger(id),
            position,
        };
        let drag = |id, position| Touch::FingerMoved {
            id: Finger(id),
            position,
        };
        let lift = Touch::FingerLifted {
            id: Finger(1),
            position: right,
        };
        let lost = Touch::FingerLost {
            id: Finger(2),
            position: left,
        };
        let gesture = [
            press(1, left),
            press(2, right),
            drag(1, right),
            drag(2, left),
            lift,
            drag(1, right),
            drag(2, left),
            lost,
            drag(2, left),
            press(3, left),
            drag(3, right),
        ];
        let mut harness = Harness::new(headless_tiny_skia());
        harness.frame(view());
        harness.run(
            view(),
            mouse::Cursor::Unavailable,
            &gesture.map(Event::Touch),
        );
        assert_eq!(
            *logs[0].borrow(),
            [
                press(1, left),
                drag(1, right),
                lift,
                drag(2, left),
                press(3, left)
            ]
            .map(Event::Touch)
        );
        assert_eq!(
            *logs[1].borrow(),
            [
                press(2, right),
                drag(2, left),
                drag(1, right),
                drag(2, left),
                lost,
                drag(3, right)
            ]
            .map(Event::Touch)
        );
    }

    #[test]
    fn captured_mouse_releases_over_a_sibling_then_resumes_hit_testing() {
        let logs = Default::default();
        let view = siblings(&logs);
        let left = mouse::Cursor::Available(Point::new(10.0, 10.0));
        let position = Point::new(55.0, 10.0);
        let right = mouse::Cursor::Available(position);
        let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
        let movement = Event::Mouse(mouse::Event::CursorMoved { position });
        let release = Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left));
        let mut harness = Harness::new(headless_tiny_skia());
        harness.frame(view());
        harness.run(view(), left, std::slice::from_ref(&press));
        harness.run(
            view(),
            right,
            &[movement.clone(), release.clone(), movement.clone()],
        );
        assert_eq!(*logs[0].borrow(), [press, movement.clone(), release]);
        assert_eq!(*logs[1].borrow(), [movement]);
    }

    #[test]
    fn scrolled_scrollable_delivers_hover_and_touch_taps_through_clip_contacts() {
        use iced::widget::{scrollable, space};
        use iced_texture_cache::{Pager, Stack};

        let at = Point::new(20.0, 20.0);
        let scroll = Event::Mouse(mouse::Event::WheelScrolled {
            delta: mouse::ScrollDelta::Pixels { x: 0.0, y: -200.0 },
        });
        let moved = Event::Mouse(mouse::Event::CursorMoved { position: at });
        let tap = Event::Touch(Touch::FingerPressed {
            id: Finger(1),
            position: at,
        });

        for kind in 0..3 {
            let log = RefCell::new(Vec::new());
            let view = || -> El<'_> {
                let child: El<'_> = container(El::new(Listen(&log))).width(80).height(80).into();
                let clipped: El<'_> = match kind {
                    0 => Stack::new()
                        .push(child)
                        .width(80)
                        .height(80)
                        .clip(true)
                        .into(),
                    1 => Pager::new([child]).width(80).into(),
                    _ => Pager::new([child]).fixed_layout(true).width(80).into(),
                };
                scrollable(iced::widget::column![space().height(200.0), clipped])
                    .width(WINDOW.width)
                    .height(WINDOW.height)
                    .into()
            };
            let mut harness = Harness::new(headless_tiny_skia());
            harness.frame(view());
            harness.run(
                view(),
                mouse::Cursor::Available(at),
                std::slice::from_ref(&scroll),
            );
            log.borrow_mut().clear();

            harness.run(
                view(),
                mouse::Cursor::Available(at),
                std::slice::from_ref(&moved),
            );
            assert!(
                log.borrow()
                    .iter()
                    .any(|e| matches!(e, Event::Mouse(mouse::Event::CursorMoved { .. }))),
                "kind {kind}: CursorMoved inside scrolled Scrollable must reach clipped child, got {:?}",
                *log.borrow()
            );

            log.borrow_mut().clear();
            harness.run(
                view(),
                mouse::Cursor::Available(at),
                std::slice::from_ref(&tap),
            );
            assert!(
                log.borrow()
                    .iter()
                    .any(|e| matches!(e, Event::Touch(Touch::FingerPressed { .. }))),
                "kind {kind}: FingerPressed inside scrolled Scrollable must reach clipped child, got {:?}",
                *log.borrow()
            );
        }
    }

    #[test]
    fn scrolled_scrollable_delivers_hover_and_touch_taps_through_rounded_flat_and_3d_layers() {
        use iced::widget::{scrollable, space};

        let at = Point::new(20.0, 20.0);
        let scroll = Event::Mouse(mouse::Event::WheelScrolled {
            delta: mouse::ScrollDelta::Pixels { x: 0.0, y: -200.0 },
        });
        let moved = Event::Mouse(mouse::Event::CursorMoved { position: at });
        let tap = Event::Touch(Touch::FingerPressed {
            id: Finger(1),
            position: at,
        });

        for preserve_3d in [false, true] {
            let log = RefCell::new(Vec::new());
            let cache = TextureCache::new();
            let view = || -> El<'_> {
                let child = container(El::new(Listen(&log))).width(80).height(60);
                let layer = Layer::with_cache(cache.clone(), child);
                let layer = if preserve_3d {
                    layer.transform_style(Preserve3d)
                } else {
                    layer.border_radius(8.0)
                };
                scrollable(iced::widget::column![space().height(200.0), layer])
                    .width(WINDOW.width)
                    .height(WINDOW.height)
                    .into()
            };
            let mut harness = Harness::new(headless_tiny_skia());
            harness.frame(view());
            harness.run(
                view(),
                mouse::Cursor::Available(at),
                std::slice::from_ref(&scroll),
            );
            log.borrow_mut().clear();

            harness.run(
                view(),
                mouse::Cursor::Available(at),
                std::slice::from_ref(&moved),
            );
            assert!(
                log.borrow()
                    .iter()
                    .any(|e| matches!(e, Event::Mouse(mouse::Event::CursorMoved { .. }))),
                "preserve_3d={preserve_3d}: CursorMoved inside scrolled Scrollable must not turn into CursorLeft, got {:?}",
                *log.borrow()
            );

            log.borrow_mut().clear();
            harness.run(
                view(),
                mouse::Cursor::Available(at),
                std::slice::from_ref(&tap),
            );
            assert!(
                log.borrow()
                    .iter()
                    .any(|e| matches!(e, Event::Touch(Touch::FingerPressed { .. }))),
                "preserve_3d={preserve_3d}: FingerPressed inside scrolled Scrollable must not turn into CursorLeft, got {:?}",
                *log.borrow()
            );
        }
    }

    struct MouseMoveLog<'a> {
        log: &'a RefCell<Vec<Event>>,
        size: Size,
    }

    impl Widget<Message, iced::Theme, Renderer> for MouseMoveLog<'_> {
        fn size(&self) -> Size<Length> {
            Size::new(self.size.width.into(), self.size.height.into())
        }

        fn layout(&mut self, _: &mut Tree, _: &Renderer, limits: &layout::Limits) -> layout::Node {
            layout::Node::new(limits.resolve(self.size.width, self.size.height, Size::ZERO))
        }

        fn update(
            &mut self,
            _: &mut Tree,
            event: &Event,
            _: Layout<'_>,
            _: mouse::Cursor,
            _: &Renderer,
            _: &mut dyn Clipboard,
            _: &mut Shell<'_, Message>,
            _: &Rectangle,
        ) {
            if matches!(
                event,
                Event::Mouse(mouse::Event::CursorMoved { .. } | mouse::Event::CursorLeft)
            ) {
                self.log.borrow_mut().push(event.clone());
            }
        }

        fn draw(
            &self,
            _: &Tree,
            _: &mut Renderer,
            _: &iced::Theme,
            _: &renderer::Style,
            _: Layout<'_>,
            _: mouse::Cursor,
            _: &Rectangle,
        ) {
        }
    }

    #[test]
    fn batched_cursor_moved_preserves_per_event_positions_through_flat_layer() {
        let p1 = Point::new(10.0, 10.0);
        let p2 = Point::new(50.0, 10.0);
        let outside = Point::new(500.0, 10.0);
        let m1 = Event::Mouse(mouse::Event::CursorMoved { position: p1 });
        let m2 = Event::Mouse(mouse::Event::CursorMoved { position: p2 });
        let m_out = Event::Mouse(mouse::Event::CursorMoved { position: outside });
        let left = Event::Mouse(mouse::Event::CursorLeft);

        let log = RefCell::new(Vec::new());
        let cache = TextureCache::new();
        let view = || -> El<'_> {
            let child = El::new(MouseMoveLog {
                log: &log,
                size: Size::new(80.0, 40.0),
            });
            Layer::with_cache(cache.clone(), child)
                .border_radius(8.0)
                .into()
        };
        let mut harness = Harness::new(headless_tiny_skia());
        harness.frame(view());

        // Shared end-of-batch cursor at p2 must not overwrite the earlier p1 sample.
        harness.run(
            view(),
            mouse::Cursor::Available(p2),
            &[m1.clone(), m2.clone()],
        );
        assert_eq!(*log.borrow(), [m1.clone(), m2]);

        // Shared end-of-batch cursor outside bounds must not turn the earlier inside sample into CursorLeft.
        log.borrow_mut().clear();
        harness.run(
            view(),
            mouse::Cursor::Available(outside),
            &[m1.clone(), m_out],
        );
        assert_eq!(*log.borrow(), [m1, left]);
    }

    #[test]
    fn batched_cursor_moved_preserves_per_event_positions_through_preserve_3d_siblings() {
        let p_left = Point::new(10.0, 10.0);
        let p_right = Point::new(55.0, 10.0);
        let m_left = Event::Mouse(mouse::Event::CursorMoved { position: p_left });
        let m_right = Event::Mouse(mouse::Event::CursorMoved { position: p_right });
        let left_event = Event::Mouse(mouse::Event::CursorLeft);

        let logs: [RefCell<Vec<Event>>; 2] = Default::default();
        let outer = TextureCache::new();
        let caches = [TextureCache::new(), TextureCache::new()];
        let view = || -> El<'_> {
            let planes = caches.iter().zip(&logs).map(|(cache, log)| {
                let child = El::new(MouseMoveLog {
                    log,
                    size: Size::new(40.0, 30.0),
                });
                Layer::with_cache(cache.clone(), child).into()
            });
            Layer::with_cache(outer.clone(), row(planes))
                .transform_style(Preserve3d)
                .into()
        };
        let mut harness = Harness::new(headless_tiny_skia());
        harness.frame(view());

        // Shared end-of-batch cursor over the right sibling must still deliver
        // the earlier move to the left sibling and deliver the right move once.
        harness.run(
            view(),
            mouse::Cursor::Available(p_right),
            &[m_left.clone(), m_right.clone()],
        );
        assert_eq!(*logs[0].borrow(), [m_left, left_event.clone()]);
        assert_eq!(*logs[1].borrow(), [left_event, m_right]);
    }

    #[test]
    fn batched_cursor_moved_preserves_per_event_clipping_through_clip_contacts() {
        use iced_texture_cache::{Pager, Stack};

        let inside = Point::new(10.0, 10.0);
        let outside = Point::new(80.0, 10.0);
        let m_in = Event::Mouse(mouse::Event::CursorMoved { position: inside });
        let m_out = Event::Mouse(mouse::Event::CursorMoved { position: outside });
        let left = Event::Mouse(mouse::Event::CursorLeft);

        for kind in 0..3 {
            let log = RefCell::new(Vec::new());
            let view = || -> El<'_> {
                let child = El::new(MouseMoveLog {
                    log: &log,
                    size: Size::new(30.0, 30.0),
                });
                match kind {
                    0 => Stack::new()
                        .push(child)
                        .width(30)
                        .height(30)
                        .clip(true)
                        .into(),
                    1 => Pager::new([child]).width(30).into(),
                    _ => Pager::new([child]).fixed_layout(true).width(30).into(),
                }
            };
            let mut harness = Harness::new(headless_tiny_skia());
            harness.frame(view());

            // [inside, outside] with shared cursor outside: first stays CursorMoved, second turns into CursorLeft.
            harness.run(
                view(),
                mouse::Cursor::Available(outside),
                &[m_in.clone(), m_out.clone()],
            );
            assert_eq!(
                *log.borrow(),
                [m_in.clone(), left.clone()],
                "kind {kind}: [inside, outside] batch"
            );

            // [outside, inside] with shared cursor inside: first turns into CursorLeft, second stays CursorMoved.
            log.borrow_mut().clear();
            harness.run(
                view(),
                mouse::Cursor::Available(inside),
                &[m_out.clone(), m_in.clone()],
            );
            assert_eq!(
                *log.borrow(),
                [left.clone(), m_in.clone()],
                "kind {kind}: [outside, inside] batch"
            );
        }
    }

    struct DragRecorder<'a> {
        cursors: &'a RefCell<Vec<mouse::Cursor>>,
        dragging: &'a RefCell<bool>,
    }

    impl Widget<Message, iced::Theme, Renderer> for DragRecorder<'_> {
        fn size(&self) -> Size<Length> {
            Size::new(Length::Fixed(50.0), Length::Fixed(50.0))
        }

        fn layout(&mut self, _: &mut Tree, _: &Renderer, limits: &layout::Limits) -> layout::Node {
            layout::Node::new(limits.resolve(50.0, 50.0, Size::ZERO))
        }

        fn update(
            &mut self,
            _: &mut Tree,
            event: &Event,
            layout: Layout<'_>,
            cursor: mouse::Cursor,
            _: &Renderer,
            _: &mut dyn Clipboard,
            shell: &mut Shell<'_, Message>,
            _: &Rectangle,
        ) {
            match event {
                Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left))
                    if cursor.is_over(layout.bounds()) =>
                {
                    *self.dragging.borrow_mut() = true;
                    shell.capture_event();
                }
                Event::Mouse(mouse::Event::CursorMoved { .. }) if *self.dragging.borrow() => {
                    self.cursors.borrow_mut().push(cursor);
                    shell.capture_event();
                }
                Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => {
                    *self.dragging.borrow_mut() = false;
                }
                _ => {}
            }
        }

        fn mouse_interaction(
            &self,
            _: &Tree,
            _: Layout<'_>,
            cursor: mouse::Cursor,
            _: &Rectangle,
            _: &Renderer,
        ) -> mouse::Interaction {
            if *self.dragging.borrow() && cursor.land().position().is_some() {
                mouse::Interaction::Grabbing
            } else {
                mouse::Interaction::None
            }
        }

        fn draw(
            &self,
            _: &Tree,
            _: &mut Renderer,
            _: &iced::Theme,
            _: &renderer::Style,
            _: Layout<'_>,
            _: mouse::Cursor,
            _: &Rectangle,
        ) {
        }
    }

    #[test]
    fn preserve3d_active_drag_continues_under_levitating_cursor() {
        let cursors = RefCell::new(Vec::new());
        let dragging = RefCell::new(false);
        let outer = TextureCache::new();
        let inner = TextureCache::new();
        let view = || -> El<'_> {
            Layer::with_cache(
                outer.clone(),
                Layer::with_cache(
                    inner.clone(),
                    El::new(DragRecorder {
                        cursors: &cursors,
                        dragging: &dragging,
                    }),
                ),
            )
            .transform_style(Preserve3d)
            .into()
        };

        let start = Point::new(20.0, 20.0);
        let outside = Point::new(85.0, 20.0);
        let mut harness = Harness::new(headless_tiny_skia());
        harness.frame(view());
        harness.run(
            view(),
            mouse::Cursor::Available(start),
            &[Event::Mouse(mouse::Event::ButtonPressed(
                mouse::Button::Left,
            ))],
        );
        assert!(*dragging.borrow(), "drag must capture on initial press");

        harness.run(
            view(),
            mouse::Cursor::Levitating(outside),
            &[Event::Mouse(mouse::Event::CursorMoved {
                position: outside,
            })],
        );
        assert_eq!(
            *cursors.borrow(),
            [mouse::Cursor::Levitating(outside)],
            "Preserve3d active drag must forward Levitating cursor instead of Unavailable"
        );
        assert_eq!(
            harness.interaction,
            mouse::Interaction::Grabbing,
            "Preserve3d active drag must preserve mouse_interaction under Levitating cursor"
        );
    }
}

fn drag_selection<'a, W: Into<El<'a>>>(
    harness: &mut Harness,
    view: impl Fn() -> W,
    start: Point,
    end: Point,
    touch: bool,
) -> String {
    use iced::keyboard::{self, Key, key};
    use iced::touch;
    let id = touch::Finger(9);
    let (press, movement, release) = if touch {
        (
            Event::Touch(touch::Event::FingerPressed {
                id,
                position: start,
            }),
            Event::Touch(touch::Event::FingerMoved { id, position: end }),
            Event::Touch(touch::Event::FingerLifted { id, position: end }),
        )
    } else {
        (
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
            Event::Mouse(mouse::Event::CursorMoved { position: end }),
            Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
        )
    };
    let backspace = Key::Named(key::Named::Backspace);
    let delete = Event::Keyboard(keyboard::Event::KeyPressed {
        key: backspace.clone(),
        modified_key: backspace,
        physical_key: key::Physical::Code(key::Code::Backspace),
        location: keyboard::Location::Standard,
        modifiers: keyboard::Modifiers::empty(),
        text: None,
        repeat: false,
    });
    harness.frame(view());
    harness.run(view(), mouse::Cursor::Available(start), &[press]);
    let (_, messages) = harness.run(
        view(),
        mouse::Cursor::Unavailable,
        &[movement, release, delete],
    );
    let [Message::Edited(value)] = messages.as_slice() else {
        panic!("drag and Backspace should publish one edit: {messages:?}");
    };
    value.clone()
}

fn pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let start = ((y * WINDOW.width as u32 + x) * 4) as usize;
    [
        rgba[start],
        rgba[start + 1],
        rgba[start + 2],
        rgba[start + 3],
    ]
}

fn is_red(px: [u8; 4]) -> bool {
    px[0] >= 240 && px[1] <= 15 && px[2] <= 15
}

fn is_blue(px: [u8; 4]) -> bool {
    px[2] >= 240 && px[0] <= 15 && px[1] <= 15
}

fn is_white(px: [u8; 4]) -> bool {
    px[0] >= 250 && px[1] >= 250 && px[2] >= 250
}

/// `content` placed with its top-left corner at (20, 20).
fn at_20<'a>(content: impl Into<El<'a>>) -> El<'a> {
    container(content).padding(20).into()
}

fn bar(width: f32, height: f32, colour: Color) -> El<'static> {
    shape().width(width).height(height).fill(colour).into()
}

/// Red on the left, blue on the right.
fn halves(side: f32) -> El<'static> {
    row![bar(side / 2.0, side, RED), bar(side / 2.0, side, BLUE)].into()
}

// --- the assertions, each run on both backends ----------------------------

/// A 40×10 red bar at (20, 20), turned a quarter about its centre (40, 25),
/// stands upright: 10 wide from x = 35, 40 tall from y = 5.
fn assert_a_quarter_turn_stands_the_bar_up(renderer: Renderer) {
    let cache = TextureCache::new();
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(at_20(
        Layer::with_cache(cache, bar(40.0, 10.0, RED))
            .transform(TransformList::new().rotate(Degrees(90.0))),
    ));

    for (x, y) in [(40, 8), (40, 25), (40, 42), (37, 30), (43, 30)] {
        assert!(
            is_red(pixel(&shot, x, y)),
            "({x}, {y}): {:?}",
            pixel(&shot, x, y)
        );
    }
    // Where the bar was laid out, beyond its turned footprint.
    for (x, y) in [(22, 25), (58, 25), (40, 2), (40, 48)] {
        assert!(
            is_white(pixel(&shot, x, y)),
            "({x}, {y}): {:?}",
            pixel(&shot, x, y)
        );
    }
}

/// `skewX(45deg)` about the centre slides each row by its distance from
/// the centre: the top of a 40×20 bar moves left by 10, the bottom right.
fn assert_a_skew_slides_the_rows(renderer: Renderer) {
    let cache = TextureCache::new();
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(at_20(
        Layer::with_cache(cache, bar(40.0, 20.0, RED))
            .transform(TransformList::new().skew_x(Degrees(45.0))),
    ));

    // Row y = 21.5 is 8.5 above the centre (30): it spans 11.5..51.5.
    assert!(is_red(pixel(&shot, 13, 21)));
    assert!(is_white(pixel(&shot, 54, 21)));
    // Row y = 38.5 is 8.5 below: it spans 28.5..68.5.
    assert!(is_red(pixel(&shot, 66, 38)));
    assert!(is_white(pixel(&shot, 26, 38)));
}

/// `scale(-1, 1)` mirrors about the centre: red and blue swap sides.
fn assert_a_negative_scale_mirrors(renderer: Renderer) {
    let cache = TextureCache::new();
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(at_20(
        Layer::with_cache(cache, halves(40.0)).transform(TransformList::new().scale(-1.0, 1.0)),
    ));

    assert!(is_blue(pixel(&shot, 25, 40)), "{:?}", pixel(&shot, 25, 40));
    assert!(is_red(pixel(&shot, 55, 40)), "{:?}", pixel(&shot, 55, 40));
}

/// Pixels along the edges of a 40 px red square turned by 30 degrees: how
/// many are partly covered, a mix of red and white.
fn partly_covered(shot: &[u8]) -> usize {
    (0..WINDOW.height as u32)
        .flat_map(|y| (0..WINDOW.width as u32).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let px = pixel(shot, x, y);
            // A red-white mix keeps green and blue equal, within the
            // anti-aliased edge tolerance.
            px[0] >= 240
                && (20..=235).contains(&px[1])
                && px[1].abs_diff(px[2]) <= luminate_testkit::tolerance::CROSS_BACKEND.levels
        })
        .count()
}

fn turned_square(filter: FilterQuality) -> El<'static> {
    at_20(
        Layer::with_cache(TextureCache::new(), bar(40.0, 40.0, RED))
            .filter_quality(filter)
            .transform(TransformList::new().rotate(Degrees(30.0))),
    )
}

/// The turned square's edges are anti-aliased: well over one partly covered
/// pixel per step of its ~160 px perimeter's staircase, under every filter
/// that reconstructs. An explicit `Snap` reads the nearest texel off the
/// grid: the square's edge is its texture's own step from red to
/// transparent, so no pixel is partly covered.
fn assert_turned_edges_are_anti_aliased(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    for filter in [
        FilterQuality::Bilinear,
        FilterQuality::CatmullRom,
        FilterQuality::Snap,
    ] {
        let shot = harness.frame(turned_square(filter));
        let partial = partly_covered(&shot);
        if filter == FilterQuality::Snap {
            assert_eq!(partial, 0, "Snap: {partial} partly covered pixels");
        } else {
            assert!(
                partial >= 100,
                "{filter:?}: {partial} partly covered pixels"
            );
        }
        // The middle is solid.
        assert!(is_red(pixel(&shot, 40, 40)), "{filter:?}");
    }
}

/// A square with red and blue halves, turned a quarter inside a cache that
/// is itself turned a quarter, looks the same as one turned a half.
fn assert_nested_transforms_compose(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let quarter = || TransformList::new().rotate(Degrees(90.0));
    let nested = harness.frame(at_20(
        Layer::with_cache(
            TextureCache::new(),
            Layer::with_cache(TextureCache::new(), halves(40.0)).transform(quarter()),
        )
        .transform(quarter()),
    ));
    let single = harness.frame(at_20(
        Layer::with_cache(TextureCache::new(), halves(40.0))
            .transform(TransformList::new().rotate(Degrees(180.0))),
    ));

    // Half a turn puts blue on the left.
    assert!(is_blue(pixel(&single, 25, 40)));
    assert!(is_red(pixel(&single, 55, 40)));
    let worst = nested
        .iter()
        .zip(&single)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    // Two resampling paths of the same picture: filtered pixels.
    assert!(
        worst <= luminate_testkit::tolerance::CROSS_BACKEND.levels,
        "nested and single differ by up to {worst} ({})",
        luminate_testkit::tolerance::CROSS_BACKEND.reason
    );
}

/// A 60×20 button at (20, 20), turned a quarter about its centre (50, 30),
/// stands from y = 0 to 60 between x = 40 and 60. A press where it is drawn
/// presses it; a press where it was laid out does not.
fn assert_the_pointer_follows_the_turned_picture(renderer: Renderer) {
    let cache = TextureCache::new();
    let view = || {
        at_20(
            Layer::with_cache(
                cache.clone(),
                button(text(""))
                    .width(60.0)
                    .height(20.0)
                    .on_press(Message::Pressed),
            )
            .transform(TransformList::new().rotate(Degrees(90.0))),
        )
    };
    let mut harness = Harness::new(renderer);

    assert_eq!(
        harness.click(view, Point::new(50.0, 5.0)),
        vec![Message::Pressed],
        "drawn there, so pressed there"
    );
    assert_eq!(
        harness.click(view, Point::new(25.0, 30.0)),
        Vec::<Message>::new(),
        "laid out there, but no longer drawn there"
    );
}

/// The origin moves the pivot: turned about its top-left corner, the bar
/// hangs down from (20, 20) instead of standing about its centre.
fn assert_the_origin_is_the_pivot(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(at_20(
        Layer::with_cache(TextureCache::new(), bar(40.0, 10.0, RED))
            .transform(TransformList::new().rotate(Degrees(90.0)))
            .transform_origin(TransformOrigin::TOP_LEFT),
    ));
    // x from 10 to 20, y from 20 to 60.
    assert!(is_red(pixel(&shot, 15, 50)), "{:?}", pixel(&shot, 15, 50));
    assert!(is_white(pixel(&shot, 30, 25)));
}

/// The same sub-pixel composite — red and blue halves, an 8 px radius,
/// turned and merely shifted, Bilinear and Catmull-Rom — against an
/// independent reference, every pixel, in the backend's own blending space
/// (each backend blends in its own). The reference
/// (`space::resample`): the `Cached`'s texture (44 × 44, its 2 px bleed
/// transparent, the halves solid), read where each device pixel's centre
/// maps through the inverse of `translate(0.3px, 0.6px) [rotate(17deg)]`
/// about the content's centre (40, 40), with the composite's kernel, times
/// its quad's edge ramp and its rounded mask, over white, each store either
/// way.
fn assert_sub_pixel_composites_match_the_reference(renderer: fn() -> Renderer) {
    use blending::resample::{Composite, Kernel, Texture, around, invert, rotate, then, translate};
    let mut texture = Texture::new(44, 44);
    texture.fill(2, 2, 22, 42, [255, 0, 0]);
    texture.fill(22, 2, 42, 42, [0, 0, 255]);
    let cases = [
        (
            TransformList::new()
                .translate(0.3, 0.6)
                .rotate(Degrees(17.0)),
            then(translate(0.3, 0.6), rotate(17.0)),
        ),
        (
            TransformList::new().translate(0.3, 0.6),
            translate(0.3, 0.6),
        ),
    ];
    let mut failures = Vec::new();
    for (list, map) in cases {
        for (filter, kernel) in [
            (FilterQuality::Bilinear, Kernel::Bilinear),
            (FilterQuality::CatmullRom, Kernel::CatmullRom),
        ] {
            let renderer = renderer();
            let space = blending::Space::of(&renderer);
            let shot = Harness::new(renderer).frame(at_20(
                Layer::with_cache(TextureCache::new(), halves(40.0))
                    .filter_quality(filter)
                    .border_radius(8.0)
                    .transform(list.clone()),
            ));
            let composite = Composite {
                to_local: invert(around(map, 40.0, 40.0)),
                bounds: [18.0, 18.0, 44.0, 44.0],
                texture: texture.clone(),
                kernel,
                corners: Some(([20.0, 20.0, 40.0, 40.0], [8.0; 4])),
            };
            let (bad, first) = blending::resample::check(
                &shot,
                WINDOW.width as u32,
                space,
                |x, y| composite.at(space, x, y),
                6,
            );
            if bad > 0 {
                failures.push(format!(
                    "{space:?} {filter:?} {list:?}: {bad} px off, first: {}",
                    first.join("; ")
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// --- software -------------------------------------------------------------

#[test]
fn sub_pixel_composites_match_the_reference() {
    assert_sub_pixel_composites_match_the_reference(headless_tiny_skia);
}

#[test]
fn a_quarter_turn_stands_the_bar_up() {
    assert_a_quarter_turn_stands_the_bar_up(headless_tiny_skia());
}

#[test]
fn a_skew_slides_the_rows() {
    assert_a_skew_slides_the_rows(headless_tiny_skia());
}

#[test]
fn a_negative_scale_mirrors() {
    assert_a_negative_scale_mirrors(headless_tiny_skia());
}

#[test]
fn turned_edges_are_anti_aliased() {
    assert_turned_edges_are_anti_aliased(headless_tiny_skia());
}

#[test]
fn nested_transforms_compose() {
    assert_nested_transforms_compose(headless_tiny_skia());
}

#[test]
fn the_pointer_follows_the_turned_picture() {
    assert_the_pointer_follows_the_turned_picture(headless_tiny_skia());
}

#[test]
fn the_origin_is_the_pivot() {
    assert_the_origin_is_the_pivot(headless_tiny_skia());
}

#[test]
fn a_resting_turned_layer_is_resampled_once() {
    let mut harness = Harness::new(headless_tiny_skia());
    let cache = TextureCache::new();
    let view = || {
        at_20(
            Layer::with_cache(cache.clone(), bar(40.0, 10.0, RED))
                .transform(TransformList::new().rotate(Degrees(20.0))),
        )
    };
    let _ = harness.frame(view());
    let _ = harness.frame(view());
    let settled = resample_count(&harness.renderer);
    for _ in 0..4 {
        let _ = harness.frame(view());
    }
    assert_eq!(resample_count(&harness.renderer), settled);
}

#[test]
fn a_collapsed_transform_draws_nothing_and_hits_nothing() {
    let cache = TextureCache::new();
    let view = || {
        at_20(
            Layer::with_cache(
                cache.clone(),
                column![
                    button(text(""))
                        .width(60.0)
                        .height(20.0)
                        .on_press(Message::Pressed)
                ],
            )
            .transform(TransformList::new().scale(1.0, 0.0)),
        )
    };
    let mut harness = Harness::new(headless_tiny_skia());
    let shot = harness.frame(view());
    assert!(
        shot.chunks(4)
            .all(|px| is_white([px[0], px[1], px[2], px[3]]))
    );
    assert_eq!(
        harness.click(view, Point::new(50.0, 30.0)),
        Vec::<Message>::new()
    );
}

// --- wgpu -----------------------------------------------------------------

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_default()
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_quarter_turn_stands_the_bar_up() {
        assert_a_quarter_turn_stands_the_bar_up(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_skew_slides_the_rows() {
        assert_a_skew_slides_the_rows(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_negative_scale_mirrors() {
        assert_a_negative_scale_mirrors(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn turned_edges_are_anti_aliased() {
        assert_turned_edges_are_anti_aliased(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn nested_transforms_compose() {
        assert_nested_transforms_compose(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_pointer_follows_the_turned_picture() {
        assert_the_pointer_follows_the_turned_picture(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_origin_is_the_pivot() {
        assert_the_origin_is_the_pivot(headless_wgpu());
    }

    /// The sub-pixel composites, exactly, in linear light.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn sub_pixel_composites_match_the_reference() {
        assert_sub_pixel_composites_match_the_reference(headless_wgpu);
    }
}

/// Keep the same focused input while replacing the transforms around it.
fn focused_ime(
    outer: TransformList,
    inner: TransformList,
    configure: impl Fn(
        iced_texture_cache::Layer<'static, Message>,
    ) -> iced_texture_cache::Layer<'static, Message>,
) -> Option<Rectangle> {
    use iced_core::input_method::{InputMethod, Purpose};

    let mut harness = Harness::new(headless_tiny_skia());
    let outer_cache = TextureCache::new();
    let inner_cache = TextureCache::new();
    let view = |outer, inner| {
        let input = iced::widget::text_input("", "abc")
            .secure(true)
            .on_input(Message::Edited)
            .width(50);
        let inside = Layer::with_cache(inner_cache.clone(), input)
            .transform(inner)
            .backface_visibility(iced_texture_cache::transform::scene::BackfaceVisibility::Hidden);
        Layer::with_cache(outer_cache.clone(), inside).transform(outer)
    };
    harness.frame(view(TransformList::new(), TransformList::new()));
    let mouse = mouse::Cursor::Available(Point::new(5.0, 10.0));
    harness.run(
        view(TransformList::new(), TransformList::new()),
        mouse,
        &[Event::Mouse(mouse::Event::ButtonPressed(
            mouse::Button::Left,
        ))],
    );
    harness.frame(configure(view(outer.clone(), inner.clone())));
    let mut ui = UserInterface::build(
        configure(view(outer, inner)),
        WINDOW,
        harness.cache.take().unwrap(),
        &mut harness.renderer,
    );
    let (state, _) = ui.update(
        &[Event::Window(window::Event::RedrawRequested(
            harness.now + FRAME,
        ))],
        mouse,
        &mut harness.renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    match state {
        user_interface::State::Updated {
            input_method: InputMethod::Enabled {
                cursor, purpose, ..
            },
            ..
        } => {
            assert_eq!(purpose, Purpose::Secure);
            Some(cursor)
        }
        user_interface::State::Updated {
            input_method: InputMethod::Disabled,
            ..
        } => None,
        other => panic!("unexpected update {other:?}"),
    }
}

#[test]
fn ime_caret_follows_the_drawn_plane() {
    use iced_texture_cache::transform::scene::TransformStyle::Preserve3d;

    let identity = TransformList::new;
    let upright = focused_ime(identity(), identity(), |layer| layer).unwrap();
    let shift = TransformList::new().translate_x(40.0);
    assert_eq!(
        focused_ime(shift, identity(), |layer| layer),
        Some(upright + iced::Vector::new(40.0, 0.0))
    );
    for (live, offset) in [(false, 40.0), (true, 40.25)] {
        let fractional = TransformList::new().translate_x(40.25);
        assert_eq!(
            focused_ime(fractional, identity(), |layer| layer
                .pixel_snap(iced_texture_cache::PixelSnap::Always)
                .live_at_rest(live)),
            Some(upright + iced::Vector::new(offset, 0.0)),
        );
    }
    let parent = TransformList::new()
        .translate(15.0, 20.0)
        .perspective(180.0)
        .rotate_y(Degrees(25.0));
    let child = TransformList::new().translate_z(30.0).rotate(Degrees(35.0));
    // Both layers enclose the same input with the default five-pixel padding.
    let size = Size::new(50.0, upright.height + 10.0);
    let matrix = |list: &TransformList| {
        list.to_matrix(size)
            .around([size.width / 2.0, size.height / 2.0, 0.0])
    };
    let expected = (matrix(&parent) * matrix(&child))
        .flatten()
        .map_bounds(upright)
        .expect("in front of the eye");
    let actual = focused_ime(parent, child, |layer| layer.transform_style(Preserve3d)).unwrap();
    for (got, want) in [
        (actual.x, expected.x),
        (actual.y, expected.y),
        (actual.width, expected.width),
        (actual.height, expected.height),
    ] {
        assert!(
            (got - want).abs() < 0.001,
            "{actual:?} expected {expected:?}"
        );
    }
    assert_eq!(
        focused_ime(identity(), identity(), |layer| layer.opacity(0.0)),
        None
    );
    assert_eq!(
        focused_ime(identity(), identity().rotate_y(Degrees(180.0)), |layer| {
            layer.transform_style(Preserve3d)
        }),
        None
    );
    assert_eq!(
        focused_ime(identity().translate_x(120.0), identity(), |layer| layer),
        None
    );
    assert_eq!(
        focused_ime(
            TransformList::new().perspective(100.0),
            TransformList::new().translate_z(200.0),
            |layer| layer.transform_style(Preserve3d)
        ),
        None
    );
}

#[test]
fn a_native_menu_follows_its_transformed_layer_and_selects_at_its_drawn_position() {
    use iced_texture_cache::transform::scene::TransformStyle;

    let identity = TransformList::new;
    for (outer, inner, expected_x) in [
        (identity(), identity().translate_x(55.0), 55),
        (
            identity(),
            identity().translate_x(55.0).scale(-1.0, 1.0),
            55,
        ),
        (
            identity().translate_x(110.0),
            identity().translate_x(-55.0),
            55,
        ),
        (
            identity(),
            identity().translate_x(55.0).rotate(Degrees(1.0)),
            55,
        ),
        // The child's Z changes the screen translation under the parent's perspective.
        (
            identity().perspective(100.0),
            identity().translate_x(25.0).translate_z(50.0),
            50,
        ),
    ] {
        let mut h = Harness::new(headless_tiny_skia());
        let parent = TextureCache::new();
        let owner = TextureCache::new();
        let view = |outer: TransformList, inner: TransformList| {
            let pick =
                iced::widget::pick_list([1, 2], None::<u8>, |v| Message::Edited(v.to_string()))
                    .padding(2)
                    .width(34);
            let child = Layer::with_cache(owner.clone(), pick)
                .transform(inner)
                .transform_origin(TransformOrigin::TOP_LEFT);
            Layer::with_cache(parent.clone(), child)
                .transform(outer)
                .transform_origin(TransformOrigin::TOP_LEFT)
                .transform_style(TransformStyle::Preserve3d)
        };
        let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
        h.frame(view(identity(), identity()));
        h.run(
            view(identity(), identity()),
            mouse::Cursor::Available(Point::new(10.0, 10.0)),
            std::slice::from_ref(&press),
        );
        let open = h.frame(view(outer.clone(), inner.clone()));
        // Both options remain in their native 34-pixel-wide menu.
        let row = (0..100)
            .filter(|x| !is_white(pixel(&open, *x, 56)))
            .collect::<Vec<_>>();
        assert_eq!(row, (expected_x..expected_x + 34).collect::<Vec<_>>());
        let point = Point::new(expected_x as f32 + 10.0, 35.0);
        let (_, selected) = h.run(
            view(outer, inner),
            mouse::Cursor::Available(point),
            &[
                Event::Mouse(mouse::Event::CursorMoved { position: point }),
                press,
            ],
        );
        assert_eq!(selected, [Message::Edited("1".into())]);
    }
}

#[test]
fn an_open_native_menu_disappears_and_stops_receiving_input_with_its_owner() {
    let identity = TransformList::new;
    for (transform, opacity) in [
        (identity(), 0.0),
        (identity().scale(0.0, 0.0), 1.0),
        (identity().perspective(50.0).translate_z(60.0), 1.0),
        (identity().translate_x(120.0), 1.0),
        (identity().rotate_y(Degrees(90.0)), 1.0),
    ] {
        let mut h = Harness::new(headless_tiny_skia());
        let owner = TextureCache::new();
        let view = |transform, opacity| {
            Layer::with_cache(
                owner.clone(),
                iced::widget::pick_list([1, 2], None::<u8>, |v| Message::Edited(v.to_string()))
                    .width(60),
            )
            .transform(transform)
            .opacity(opacity)
        };
        let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
        h.frame(view(identity(), 1.0));
        h.run(
            view(identity(), 1.0),
            mouse::Cursor::Available(Point::new(10.0, 10.0)),
            std::slice::from_ref(&press),
        );
        let open = h.frame(view(identity(), 1.0));
        assert!(!is_white(pixel(&open, 4, 40)));
        let hidden = h.frame(view(transform.clone(), opacity));
        assert!(hidden.iter().all(|byte| *byte == 255));
        let point = Point::new(10.0, 40.0);
        let (_, selected) = h.run(
            view(transform, opacity),
            mouse::Cursor::Available(point),
            &[
                Event::Mouse(mouse::Event::CursorMoved { position: point }),
                press,
            ],
        );
        assert_eq!(selected, []);
    }
}

#[test]
fn a_clipped_member_drops_its_open_native_menu() {
    let mut h = Harness::new(headless_tiny_skia());
    let parent = TextureCache::new();
    let owner = TextureCache::new();
    let view = |x| {
        let pick = iced::widget::pick_list([1, 2], None::<u8>, |v| Message::Edited(v.to_string()))
            .width(34);
        let child = Layer::with_cache(owner.clone(), pick).translate(iced::Vector::new(x, 0.0));
        Layer::with_cache(parent.clone(), iced_texture_cache::stack![child].clip(true))
    };
    h.frame(view(0.0));
    let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
    h.run(
        view(0.0),
        mouse::Cursor::Available(Point::new(10.0, 10.0)),
        std::slice::from_ref(&press),
    );
    assert!(!is_white(pixel(&h.frame(view(0.0)), 4, 40)));
    let hidden = h.frame(view(50.0));
    assert!(hidden.iter().all(|byte| *byte == 255));
    for x in [10.0, 60.0] {
        let point = Point::new(x, 40.0);
        let (_, messages) = h.run(
            view(50.0),
            mouse::Cursor::Available(point),
            &[
                Event::Mouse(mouse::Event::CursorMoved { position: point }),
                press.clone(),
            ],
        );
        assert_eq!(messages, []);
    }
}

#[test]
fn a_native_menu_projects_the_pick_lists_offset_inside_ordinary_containers() {
    use iced_texture_cache::transform::scene::TransformStyle;

    for (outer, inner) in [
        (TransformList::new(), TransformList::new().scale(2.0, 1.0)),
        (
            TransformList::new().perspective(100.0),
            TransformList::new().translate_z(50.0),
        ),
    ] {
        let mut h = Harness::new(headless_tiny_skia());
        let parent = TextureCache::new();
        let owner = TextureCache::new();
        let view = |outer, inner| {
            let pick =
                iced::widget::pick_list([1, 2], None::<u8>, |v| Message::Edited(v.to_string()))
                    .padding(2)
                    .width(20);
            let row = iced::widget::row![iced::widget::space().width(30), pick];
            let child = Layer::with_cache(owner.clone(), iced::widget::container(row))
                .transform(inner)
                .transform_origin(TransformOrigin::TOP_LEFT);
            Layer::with_cache(parent.clone(), child)
                .transform(outer)
                .transform_origin(TransformOrigin::TOP_LEFT)
                .transform_style(TransformStyle::Preserve3d)
        };
        let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
        h.frame(view(TransformList::new(), TransformList::new()));
        h.run(
            view(TransformList::new(), TransformList::new()),
            mouse::Cursor::Available(Point::new(35.0, 10.0)),
            std::slice::from_ref(&press),
        );
        let open = h.frame(view(outer.clone(), inner.clone()));
        let row = (0..100)
            .filter(|x| !is_white(pixel(&open, *x, 56)))
            .collect::<Vec<_>>();
        assert_eq!(row, (60..80).collect::<Vec<_>>());
        let point = Point::new(65.0, 35.0);
        let (_, selected) = h.run(
            view(outer, inner),
            mouse::Cursor::Available(point),
            &[
                Event::Mouse(mouse::Event::CursorMoved { position: point }),
                press,
            ],
        );
        assert_eq!(selected, [Message::Edited("1".into())]);
    }
}

#[test]
fn a_scrolled_native_menu_projects_its_visible_owner_and_leaves_with_it() {
    use iced::widget::{pick_list, scrollable, space};
    use scrollable::{Direction, Scrollbar};

    let owner = TextureCache::new();
    let mut h = Harness::new(headless_tiny_skia());
    let view = |width, scale| {
        let pick = pick_list([1, 2], None::<u8>, |v| Message::Edited(v.to_string()))
            .padding(2)
            .width(20);
        let row = iced::widget::row![space().width(50), pick, space().width(10)];
        let scroll = scrollable(row)
            .direction(Direction::Horizontal(Scrollbar::new()))
            .anchor_right()
            .width(width)
            .height(30);
        Layer::with_cache(owner.clone(), scroll)
            .transform(TransformList::new().scale(scale, 1.0))
            .transform_origin(TransformOrigin::TOP_LEFT)
    };
    // At width 50 the scroller subtracts 30, so the owner appears at x=20.
    // Its screen anchor after doubling is x=40, and the menu is still 20px wide.
    let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
    h.frame(view(50, 1.0));
    h.run(
        view(50, 1.0),
        mouse::Cursor::Available(Point::new(25.0, 8.0)),
        &[press],
    );
    let menu = |frame: &[u8]| {
        (0..100)
            .filter(|x| !is_white(pixel(frame, *x, 56)))
            .collect::<Vec<_>>()
    };
    assert_eq!(menu(&h.frame(view(50, 2.0))), (40..60).collect::<Vec<_>>());
    // Only the trailing spacer remains in the scroll viewport.
    assert_eq!(menu(&h.frame(view(8, 2.0))), [] as [u32; 0]);
    let point = Point::new(45.0, 35.0);
    let (_, selected) = h.run(
        view(8, 2.0),
        mouse::Cursor::Available(point),
        &[
            Event::Mouse(mouse::Event::CursorMoved { position: point }),
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
        ],
    );
    assert_eq!(selected, []);
}

#[test]
fn a_pick_list_clipped_by_border_radius_hides_its_menu_and_ignores_clicks() {
    use iced::widget::{container, pick_list};

    let owner = TextureCache::new();
    let mut h = Harness::new(headless_tiny_skia());
    let view = |radius: f32| {
        let pick = pick_list([1, 2], None::<u8>, |v| Message::Edited(v.to_string()))
            .padding(0)
            .text_size(6)
            .width(8);
        let content = container(pick).width(80).height(80);
        Layer::with_cache(owner.clone(), content).border_radius(radius)
    };
    let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
    let _ = h.frame(view(0.0));
    // Click the 8×8 pick list in the top-left corner to open its menu.
    let _ = h.run(
        view(0.0),
        mouse::Cursor::Available(Point::new(4.0, 4.0)),
        &[press],
    );
    let menu_pixels = |frame: &[u8]| {
        (12..80_u32)
            .flat_map(|y| (0..20_u32).map(move |x| (x, y)))
            .filter(|&(x, y)| !is_white(pixel(frame, x, y)))
            .count()
    };
    let open_count = menu_pixels(&h.frame(view(0.0)));
    assert!(open_count > 0, "menu should paint at border_radius=0");

    // Changing border_radius to 40 completely clips the corner pick list;
    // OverlayCacheKey must invalidate and hide the menu + ignore clicks.
    let clipped_count = menu_pixels(&h.frame(view(40.0)));
    assert_eq!(
        clipped_count, 0,
        "menu must not paint once border_radius=40 clips its owner"
    );
    let click_at = Point::new(4.0, 18.0);
    let (_, selected) = h.run(
        view(40.0),
        mouse::Cursor::Available(click_at),
        &[
            Event::Mouse(mouse::Event::CursorMoved { position: click_at }),
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
        ],
    );
    assert_eq!(
        selected,
        Vec::<Message>::new(),
        "clicking where the clipped menu used to be must not select an option"
    );
}

#[test]
fn a_pick_list_hidden_by_two_opposing_rounded_masks_hides_its_menu_and_ignores_clicks() {
    use iced::border::Radius;
    use iced::widget::{container, pick_list};

    let outer = TextureCache::new();
    let inner = TextureCache::new();
    let mut h = Harness::new(headless_tiny_skia());

    // Two nested rounded layers whose corners jointly hide a 20×20 pick list
    // at (0, 0) while each layer's corner individually leaves part of it visible:
    // - Outer layer: 80×80 at (0, 0), top-left radius 40 (leaves bottom-right of [0,20]^2).
    // - Inner layer: 80×80 translated by (-60, -60), bottom-right radius 40
    //   (leaves top-left of [0,20]^2), with the pick list padded to (60, 60) inside it
    //   so in window space the pick list lands at [0, 20] × [0, 20].
    let view = |outer_tl: f32, inner_br: f32| {
        let pick = pick_list([1, 2], None::<u8>, |v| Message::Edited(v.to_string()))
            .padding(0)
            .text_size(10)
            .width(20);
        let inner_content = container(pick)
            .padding(iced::Padding {
                top: 60.0,
                left: 60.0,
                right: 0.0,
                bottom: 0.0,
            })
            .width(80)
            .height(80);
        let inner_layer = Layer::with_cache(inner.clone(), inner_content)
            .border_radius(Radius {
                top_left: 0.0,
                top_right: 0.0,
                bottom_right: inner_br,
                bottom_left: 0.0,
            })
            .transform(TransformList::new().translate(-60.0, -60.0));
        let outer_content = container(inner_layer).width(80).height(80);
        Layer::with_cache(outer.clone(), outer_content).border_radius(Radius {
            top_left: outer_tl,
            top_right: 0.0,
            bottom_right: 0.0,
            bottom_left: 0.0,
        })
    };

    let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
    let _ = h.frame(view(0.0, 0.0));
    // Click inside the 20×20 pick list to open its dropdown menu.
    let _ = h.run(
        view(0.0, 0.0),
        mouse::Cursor::Available(Point::new(10.0, 10.0)),
        &[press],
    );
    let menu_pixels = |frame: &[u8]| {
        (24..80_u32)
            .flat_map(|y| (0..40_u32).map(move |x| (x, y)))
            .filter(|&(x, y)| !is_white(pixel(frame, x, y)))
            .count()
    };
    let open_count = menu_pixels(&h.frame(view(0.0, 0.0)));
    assert!(open_count > 0, "menu should paint when both radii are 0");

    // Apply both opposing rounded corners: each individually overlaps [0,20]^2,
    // but their joint intersection with [0,20]^2 is empty, so the open menu
    // must vanish and ignore clicks.
    let hidden_count = menu_pixels(&h.frame(view(40.0, 40.0)));
    assert_eq!(
        hidden_count, 0,
        "menu must not paint once two opposing rounded masks jointly hide its owner"
    );
    let click_at = Point::new(10.0, 32.0);
    let (_, selected) = h.run(
        view(40.0, 40.0),
        mouse::Cursor::Available(click_at),
        &[
            Event::Mouse(mouse::Event::CursorMoved { position: click_at }),
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
        ],
    );
    assert_eq!(
        selected,
        Vec::<Message>::new(),
        "clicking where the jointly clipped menu used to be must not select an option"
    );
}

#[test]
fn a_native_menu_chooses_its_side_after_projecting_the_owner() {
    let owner = TextureCache::new();
    let mut h = Harness::new(headless_tiny_skia());
    let view = |scale| {
        let pick = iced::widget::pick_list([1, 2], None::<u8>, |v| Message::Edited(v.to_string()))
            .padding(2)
            .width(30);
        let column = iced::widget::column![iced::widget::space().height(20), pick];
        Layer::with_cache(owner.clone(), column)
            .transform(TransformList::new().scale(1.0, scale))
            .transform_origin(TransformOrigin::TOP_LEFT)
    };
    let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
    h.frame(view(1.0));
    h.run(
        view(1.0),
        mouse::Cursor::Available(Point::new(6.0, 25.0)),
        &[press],
    );
    // At y=20 iced opens below. The projected y=60 leaves room above.
    assert!(is_white(pixel(&h.frame(view(1.0)), 4, 16)));
    assert!(!is_white(pixel(&h.frame(view(3.0)), 4, 16)));
}

#[test]
fn preserve_3d_nested_under_flat_transformed_layer_hit_tests_without_double_inverse() {
    use iced::Vector;
    use iced_texture_cache::transform::scene::TransformStyle::Preserve3d;

    struct ResetSurfaceTiles;
    impl Drop for ResetSurfaceTiles {
        fn drop(&mut self) {
            iced_texture_cache::testing::force_surface_tiles(None);
        }
    }

    // 1. Flat translated parent around a Preserve3d context.
    // Button is 20x20 at (0, 0). Parent translates by (35, 25), so visual box is [35..55, 25..45].
    let parent = TextureCache::new();
    let ctx = TextureCache::new();
    let child = TextureCache::new();
    let view_translated = || -> El<'static> {
        let btn = Layer::with_cache(
            child.clone(),
            button(bar(20.0, 20.0, RED))
                .padding(0)
                .on_press(Message::Pressed),
        );
        let context = Layer::with_cache(ctx.clone(), btn).transform_style(Preserve3d);
        Layer::with_cache(parent.clone(), context)
            .translate(Vector::new(35.0, 25.0))
            .into()
    };
    let mut h = Harness::new(headless_tiny_skia());
    let shot = h.frame(view_translated());
    assert!(
        is_red(pixel(&shot, 45, 35)),
        "visual button must be at (45, 35)"
    );
    assert_eq!(
        h.click(view_translated, Point::new(45.0, 35.0)),
        vec![Message::Pressed],
        "clicking visual pixel inside translated flat parent -> Preserve3d must hit"
    );
    assert_eq!(
        h.click(view_translated, Point::new(10.0, 10.0)),
        vec![],
        "untransformed layout position must not hit"
    );

    // 2. Flat scaled & rotated parent around a Preserve3d context.
    // 20x20 button at (20, 20) (centre (30, 30)), parent rotates 90 deg about (30, 30) and
    // translates by (20, 10) -> visual box is [40..60, 30..50].
    let parent2 = TextureCache::new();
    let ctx2 = TextureCache::new();
    let child2 = TextureCache::new();
    let view_rot_scale = || -> El<'static> {
        let btn = Layer::with_cache(
            child2.clone(),
            button(bar(20.0, 20.0, RED))
                .padding(0)
                .on_press(Message::Pressed),
        );
        let context =
            Layer::with_cache(ctx2.clone(), container(btn).padding(20)).transform_style(Preserve3d);
        Layer::with_cache(parent2.clone(), context)
            .translate(Vector::new(20.0, 10.0))
            .transform(TransformList::new().scale(1.5, 1.5).rotate(Degrees(90.0)))
            .into()
    };
    let mut h2 = Harness::new(headless_tiny_skia());
    let shot2 = h2.frame(view_rot_scale());
    // Find a red pixel on screen and confirm clicking it hits.
    let red_px = (0..WINDOW.height as u32)
        .flat_map(|y| (0..WINDOW.width as u32).map(move |x| (x, y)))
        .find(|&(x, y)| is_red(pixel(&shot2, x, y)))
        .expect("scaled+rotated 3D button must be visible");
    assert_eq!(
        h2.click(
            view_rot_scale,
            Point::new(red_px.0 as f32 + 0.5, red_px.1 as f32 + 0.5),
        ),
        vec![Message::Pressed],
        "clicking drawn red pixel under scaled+rotated flat parent -> Preserve3d must hit"
    );

    // 3. Preserve3d inside a surface-tiled grouped layer: button sits beyond tile 0 (x=60, y=40).
    iced_texture_cache::testing::force_surface_tiles(Some(32));
    let _reset = ResetSurfaceTiles;
    let grp = TextureCache::new();
    let ctx3 = TextureCache::new();
    let child3 = TextureCache::new();
    let view_tiled = || -> El<'static> {
        let btn = Layer::with_cache(
            child3.clone(),
            button(bar(20.0, 20.0, RED))
                .padding(0)
                .on_press(Message::Pressed),
        );
        let positioned = container(btn).padding(iced::Padding {
            top: 40.0,
            right: 0.0,
            bottom: 0.0,
            left: 60.0,
        });
        let context = Layer::with_cache(ctx3.clone(), positioned).transform_style(Preserve3d);
        Layer::with_cache(grp.clone(), context).opacity(0.9).into()
    };
    let mut h3 = Harness::new(headless_tiny_skia());
    let _ = h3.frame(view_tiled());
    assert_eq!(
        h3.click(view_tiled, Point::new(70.0, 50.0)),
        vec![Message::Pressed],
        "clicking a 3D context button in a later surface tile must hit"
    );
}

#[test]
fn translated_and_scaled_layer_passes_local_viewport_to_children() {
    use iced::Vector;
    use iced::widget::scrollable;
    use iced::widget::scrollable::{Direction, Scrollbar};
    use iced_texture_cache::Stack;

    // 1. Translated Layer: inside a horizontal Scrollable (viewport [0..100]),
    // `wide_row` is laid out at 150px wide so `clipped` sits at layout x = 120..150
    // (completely outside the 100px viewport!). Translating the Layer by (-110, 10)
    // places it visually at x = 10..40, y = 10..40. Without inverse-projecting
    // `viewport`, the inner clipping Stack intersects [120..150] with [0..100] ->
    // empty and rejects every click and hover!
    let cache = TextureCache::new();
    let view_translated = || -> El<'static> {
        let btn = button(bar(30.0, 30.0, RED))
            .padding(0)
            .on_press(Message::Pressed);
        let clipped = Stack::new().push(btn).clip(true);
        let wide_row = row![bar(120.0, 30.0, Color::WHITE), clipped];
        let layer = Layer::with_cache(cache.clone(), wide_row).translate(Vector::new(-110.0, 10.0));
        scrollable(layer)
            .direction(Direction::Horizontal(Scrollbar::hidden()))
            .width(100)
            .height(80)
            .into()
    };
    let mut h = Harness::new(headless_tiny_skia());
    let shot = h.frame(view_translated());
    assert!(
        is_red(pixel(&shot, 25, 25)),
        "translated button must draw at (25, 25), got {:?}",
        pixel(&shot, 25, 25)
    );
    let _ = h.run(
        view_translated(),
        mouse::Cursor::Available(Point::new(25.0, 25.0)),
        &[Event::Mouse(mouse::Event::CursorMoved {
            position: Point::new(25.0, 25.0),
        })],
    );
    assert_eq!(
        h.interaction,
        mouse::Interaction::Pointer,
        "mouse_interaction must receive local-space viewport under translation"
    );
    assert_eq!(
        h.click(view_translated, Point::new(25.0, 25.0)),
        vec![Message::Pressed],
        "update must receive local-space viewport under translation"
    );

    // 2. Scaled Layer: layout x = 120..160 (outside 100px window viewport), scaled by 0.5 about
    // TOP_LEFT -> visual x = 60..80, y = 0..20!
    let cache2 = TextureCache::new();
    let view_scaled = || -> El<'static> {
        let btn = button(bar(40.0, 40.0, RED))
            .padding(0)
            .on_press(Message::Pressed);
        let clipped = Stack::new().push(btn).clip(true);
        let wide_row = row![bar(120.0, 40.0, Color::WHITE), clipped];
        let layer = Layer::with_cache(cache2.clone(), wide_row)
            .transform(TransformList::new().scale(0.5, 0.5))
            .transform_origin(TransformOrigin::TOP_LEFT);
        scrollable(layer)
            .direction(Direction::Horizontal(Scrollbar::hidden()))
            .width(100)
            .height(80)
            .into()
    };
    let mut h2 = Harness::new(headless_tiny_skia());
    let shot2 = h2.frame(view_scaled());
    assert!(
        is_red(pixel(&shot2, 70, 10)),
        "scaled button must draw at (70, 10), got {:?}",
        pixel(&shot2, 70, 10)
    );
    let _ = h2.run(
        view_scaled(),
        mouse::Cursor::Available(Point::new(70.0, 10.0)),
        &[Event::Mouse(mouse::Event::CursorMoved {
            position: Point::new(70.0, 10.0),
        })],
    );
    assert_eq!(
        h2.interaction,
        mouse::Interaction::Pointer,
        "mouse_interaction must receive local-space viewport under scale"
    );
    assert_eq!(
        h2.click(view_scaled, Point::new(70.0, 10.0)),
        vec![Message::Pressed],
        "update must receive local-space viewport under scale"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn flat_morphed_and_perspective_layers_maintain_drag_capture_across_crop_and_horizon() {
    use iced_core::{Clipboard, Layout, Length, Shell, Widget, layout, widget::Tree};
    use iced_texture_cache::Morph;
    use std::cell::RefCell;

    struct DragLog<'a>(&'a RefCell<Vec<Event>>);
    impl Widget<Message, iced::Theme, Renderer> for DragLog<'_> {
        fn size(&self) -> Size<Length> {
            Size::new(60.into(), 60.into())
        }
        fn layout(&mut self, _: &mut Tree, _: &Renderer, _: &layout::Limits) -> layout::Node {
            layout::Node::new(Size::new(60.0, 60.0))
        }
        fn update(
            &mut self,
            _: &mut Tree,
            event: &Event,
            layout: Layout<'_>,
            cursor: mouse::Cursor,
            _: &Renderer,
            _: &mut dyn Clipboard,
            shell: &mut Shell<'_, Message>,
            _: &Rectangle,
        ) {
            match event {
                Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left))
                    if cursor.is_over(layout.bounds()) =>
                {
                    shell.capture_event();
                    self.0.borrow_mut().push(event.clone());
                }
                Event::Mouse(
                    mouse::Event::CursorMoved { .. }
                    | mouse::Event::ButtonReleased(_)
                    | mouse::Event::CursorLeft,
                ) => {
                    self.0.borrow_mut().push(event.clone());
                }
                _ => {}
            }
        }
        fn draw(
            &self,
            _: &Tree,
            _: &mut Renderer,
            _: &iced::Theme,
            _: &renderer::Style,
            _: Layout<'_>,
            _: mouse::Cursor,
            _: &Rectangle,
        ) {
        }
    }

    // (a) Morphed flat Layer: press inside morph frame [10..40, 10..40], drag far outside crop.
    let log = RefCell::new(Vec::new());
    let cache = TextureCache::new();
    let morph = Morph {
        target: Rectangle::new(Point::new(10.0, 10.0), Size::new(30.0, 30.0)),
        radius: 0.0,
        target_radius: 0.0,
    };
    let view = || -> El<'_> {
        Layer::with_cache(cache.clone(), El::new(DragLog(&log)))
            .morph(0.0, morph)
            .into()
    };
    let mut h = Harness::new(headless_tiny_skia());
    let _ = h.frame(view());
    let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
    let outside_pos = Point::new(85.0, 70.0);
    let drag_out = Event::Mouse(mouse::Event::CursorMoved {
        position: outside_pos,
    });
    let release = Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left));
    let _ = h.run(
        view(),
        mouse::Cursor::Available(Point::new(25.0, 25.0)),
        std::slice::from_ref(&press),
    );
    log.borrow_mut().clear();
    let _ = h.run(
        view(),
        mouse::Cursor::Available(outside_pos),
        &[drag_out.clone(), release.clone()],
    );
    let events = log.borrow().clone();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Mouse(mouse::Event::CursorMoved { .. }))),
        "dragging outside morph crop must keep delivering CursorMoved: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::Mouse(mouse::Event::CursorLeft))),
        "dragging outside morph crop must never fabricate CursorLeft: {events:?}"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left))
        )),
        "release outside morph crop must still reach capturing widget: {events:?}"
    );

    // (b) Perspective flat Layer: drag past the horizon (`w <= 0`) must not fabricate CursorLeft.
    let log_p = RefCell::new(Vec::new());
    let cache_p = TextureCache::new();
    let tilt = TransformList::new()
        .perspective(40.0)
        .rotate_y(Degrees(65.0));
    let view_p = || -> El<'_> {
        Layer::with_cache(cache_p.clone(), El::new(DragLog(&log_p)))
            .transform(tilt.clone())
            .into()
    };
    let mut hp = Harness::new(headless_tiny_skia());
    let _ = hp.frame(view_p());
    let _ = hp.run(
        view_p(),
        mouse::Cursor::Available(Point::new(30.0, 30.0)),
        std::slice::from_ref(&press),
    );
    log_p.borrow_mut().clear();
    // Point far past the perspective horizon on the right.
    let past_horizon = Point::new(500.0, 30.0);
    let _ = hp.run(
        view_p(),
        mouse::Cursor::Available(past_horizon),
        &[
            Event::Mouse(mouse::Event::CursorMoved {
                position: past_horizon,
            }),
            release,
        ],
    );
    let events_p = log_p.borrow().clone();
    assert!(
        events_p
            .iter()
            .any(|e| matches!(e, Event::Mouse(mouse::Event::CursorMoved { .. }))),
        "dragging past perspective horizon must keep delivering CursorMoved: {events_p:?}"
    );
    assert!(
        !events_p
            .iter()
            .any(|e| matches!(e, Event::Mouse(mouse::Event::CursorLeft))),
        "dragging past perspective horizon must not fabricate CursorLeft: {events_p:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn context_gates_wheel_scrolled_and_button_released_to_hit_plane_and_blurs_occluded_input() {
    use iced::keyboard::{self, Key};
    use iced_core::{Clipboard, Layout, Length, Shell, Widget, layout, widget::Tree};
    use iced_texture_cache::Stack;
    use iced_texture_cache::transform::scene::TransformStyle::Preserve3d;
    use std::cell::RefCell;

    struct EventLog<'a>(&'a RefCell<Vec<Event>>);
    impl Widget<Message, iced::Theme, Renderer> for EventLog<'_> {
        fn size(&self) -> Size<Length> {
            Size::new(50.into(), 50.into())
        }
        fn layout(&mut self, _: &mut Tree, _: &Renderer, _: &layout::Limits) -> layout::Node {
            layout::Node::new(Size::new(50.0, 50.0))
        }
        fn update(
            &mut self,
            _: &mut Tree,
            event: &Event,
            _: Layout<'_>,
            _: mouse::Cursor,
            _: &Renderer,
            _: &mut dyn Clipboard,
            _: &mut Shell<'_, Message>,
            _: &Rectangle,
        ) {
            if matches!(
                event,
                Event::Mouse(mouse::Event::WheelScrolled { .. } | mouse::Event::ButtonReleased(_))
            ) {
                self.0.borrow_mut().push(event.clone());
            }
        }
        fn draw(
            &self,
            _: &Tree,
            _: &mut Renderer,
            _: &iced::Theme,
            _: &renderer::Style,
            _: Layout<'_>,
            _: mouse::Cursor,
            _: &Rectangle,
        ) {
        }
    }

    let back_log = RefCell::new(Vec::new());
    let front_log = RefCell::new(Vec::new());
    let outer = TextureCache::new();
    let back_cache = TextureCache::new();
    let front_cache = TextureCache::new();
    let view = || -> El<'_> {
        let back = Layer::with_cache(back_cache.clone(), El::new(EventLog(&back_log)))
            .transform(TransformList::new().translate_z(-20.0));
        let front = Layer::with_cache(front_cache.clone(), El::new(EventLog(&front_log)))
            .transform(TransformList::new().translate_z(20.0));
        Layer::with_cache(outer.clone(), Stack::new().push(back).push(front))
            .transform_style(Preserve3d)
            .into()
    };
    let mut h = Harness::new(headless_tiny_skia());
    let _ = h.frame(view());
    let wheel = Event::Mouse(mouse::Event::WheelScrolled {
        delta: mouse::ScrollDelta::Lines { x: 0.0, y: -1.0 },
    });
    let release = Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left));
    let _ = h.run(
        view(),
        mouse::Cursor::Available(Point::new(25.0, 25.0)),
        &[wheel.clone(), release.clone()],
    );
    assert_eq!(*front_log.borrow(), vec![wheel, release]);
    assert!(
        back_log.borrow().is_empty(),
        "occluded back plane must NOT receive WheelScrolled or ButtonReleased: {:?}",
        back_log.borrow()
    );

    // Click-outside-to-blur still works on a TextInput inside a sibling plane in a 3D context.
    let outer2 = TextureCache::new();
    let left_cache = TextureCache::new();
    let right_cache = TextureCache::new();
    let view_blur = || -> El<'static> {
        let input = iced::widget::text_input("", "abc")
            .on_input(Message::Edited)
            .size(14)
            .width(40);
        let left = Layer::with_cache(left_cache.clone(), input);
        let right = Layer::with_cache(
            right_cache.clone(),
            button(bar(40.0, 30.0, RED))
                .padding(0)
                .on_press(Message::Pressed),
        );
        Layer::with_cache(outer2.clone(), row![left, right])
            .transform_style(Preserve3d)
            .into()
    };
    let mut hb = Harness::new(headless_tiny_skia());
    let _ = hb.frame(view_blur());
    let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
    let type_x = Event::Keyboard(keyboard::Event::KeyPressed {
        key: Key::Character("x".into()),
        modified_key: Key::Character("x".into()),
        physical_key: keyboard::key::Physical::Code(keyboard::key::Code::KeyX),
        location: keyboard::Location::Standard,
        modifiers: keyboard::Modifiers::empty(),
        text: Some("x".into()),
        repeat: false,
    });
    // Focus TextInput on left plane.
    let _ = hb.run(
        view_blur(),
        mouse::Cursor::Available(Point::new(10.0, 10.0)),
        std::slice::from_ref(&press),
    );
    // Click right plane -> blurs left TextInput.
    let _ = hb.run(
        view_blur(),
        mouse::Cursor::Available(Point::new(60.0, 10.0)),
        std::slice::from_ref(&press),
    );
    let (_, edits) = hb.run(
        view_blur(),
        mouse::Cursor::Available(Point::new(60.0, 10.0)),
        std::slice::from_ref(&type_x),
    );
    assert!(
        edits.is_empty(),
        "clicking sibling 3D plane must blur TextInput: {edits:?}"
    );
}

#[test]
fn clip_contacts_blurs_focused_text_input_on_outside_click() {
    use iced::keyboard::{self, Key};
    use iced_texture_cache::{Pager, Stack};

    let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
    let type_z = Event::Keyboard(keyboard::Event::KeyPressed {
        key: Key::Character("z".into()),
        modified_key: Key::Character("z".into()),
        physical_key: keyboard::key::Physical::Code(keyboard::key::Code::KeyZ),
        location: keyboard::Location::Standard,
        modifiers: keyboard::Modifiers::empty(),
        text: Some("z".into()),
        repeat: false,
    });

    for kind in 0..3 {
        let view = || -> El<'static> {
            let input = iced::widget::text_input("", "hi")
                .on_input(Message::Edited)
                .size(14)
                .width(40);
            match kind {
                0 => Stack::new().push(input).width(40).clip(true).into(),
                1 => Pager::new([input]).width(40).into(),
                _ => Pager::new([input]).fixed_layout(true).width(40).into(),
            }
        };
        let mut h = Harness::new(headless_tiny_skia());
        let _ = h.frame(view());
        // Focus inside [0..40].
        let _ = h.run(
            view(),
            mouse::Cursor::Available(Point::new(10.0, 10.0)),
            std::slice::from_ref(&press),
        );
        // Click outside clip at x = 80 -> must blur TextInput.
        let _ = h.run(
            view(),
            mouse::Cursor::Available(Point::new(80.0, 10.0)),
            std::slice::from_ref(&press),
        );
        let (_, edits) = h.run(
            view(),
            mouse::Cursor::Available(Point::new(80.0, 10.0)),
            std::slice::from_ref(&type_z),
        );
        assert!(
            edits.is_empty(),
            "outside click on container kind={kind} must blur TextInput, got {edits:?}"
        );
    }
}
