//! `Cached::transform` end to end: rotated, skewed, mirrored and nested
//! composites, their anti-aliased edges and the pointer mapped through them,
//! rendered headless and read back pixel by pixel.
//!
//! Every assertion runs on the software backend. The same assertions run on
//! wgpu in the `#[ignore]`d `gpu` module, with a parity check between the
//! two; the CI `gpu` job runs them on lavapipe, or run them locally with
//! `cargo test -p iced_texture_cache --test transform -- --include-ignored`.

#![cfg(feature = "tiny-skia")]

#[path = "space/mod.rs"]
mod blending;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::text;
use iced::{Color, Degrees, Event, Point, Rectangle, Size, mouse, window};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{headless_tiny_skia, resample_count};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{FilterQuality, Renderer, TextureCache, cached};
use iced_texture_cache::{button, column, container, row};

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
                .push(cached(cache.clone(), clip_button()).translate(iced::Vector::new(50.0, 0.0)))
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
    use iced_animate::{Curve, Easing, Motion};
    use iced_texture_cache::{ContentStack, Pager};

    for stack in [false, true] {
        let motion = Motion::new();
        let view = |current, outgoing: Color, incoming: Color| -> El<'_> {
            let pages = [outgoing, incoming].map(|color| shape().width(100).height(40).fill(color));
            let curve = Curve::ease(Easing::Linear, Duration::from_millis(500));
            let pages: El<'_> = if stack {
                ContentStack::new(pages)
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
    use iced_animate::{Curve, Easing, Motion};
    use iced_texture_cache::{ContentStack, Pager};
    let motion = Motion::new();
    let view = |current| {
        let page = || -> El<'static> {
            iced_texture_cache::Stack::new()
                .push(clip_button())
                .clip(true)
                .into()
        };
        let pages = [page(), page()];
        let curve = Curve::ease(Easing::Linear, Duration::from_secs(2));
        let pages: El<'_> = if content_stack {
            ContentStack::new(pages)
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
    // Once page 1 is at rest its ContentStack layout still starts at x=40.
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
                let layer = cached(inner.clone(), content).transform(transform.clone());
                cached(outer.clone(), layer)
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
                    let plane = cached(inner.clone(), container(input).width(50).height(30))
                        .transform(transform.clone());
                    cached(outer.clone(), plane).transform_style(style)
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
        use iced_texture_cache::{ContentStack, Pager, Stack};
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
                    _ => ContentStack::new([child]).width(30).into(),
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
                .map(|(cache, log)| cached(cache.clone(), El::new(Listen(log))).into());
            cached(outer.clone(), row(planes))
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
}

#[test]
fn dragging_a_reported_text_selection_uses_each_event_position() {
    use iced_texture_cache::report::reported;

    let mut upright = None;
    for shift in [0.0, 40.0] {
        for touch in [false, true] {
            let mut harness = Harness::new(headless_tiny_skia());
            let view = || {
                let input = iced::widget::text_input("", "abcdefghijk")
                    .on_input(Message::Edited)
                    .size(14)
                    .width(80);
                reported(reported(input).translate(iced::Vector::new(shift / 2.0, 0.0)))
                    .clip(true)
                    .translate(iced::Vector::new(shift / 2.0, 0.0))
            };
            let value = drag_selection(
                &mut harness,
                view,
                Point::new(8.0 + shift, 12.0),
                Point::new(30.0 + shift, 12.0),
                touch,
            );
            assert!(!value.is_empty() && value.len() < "abcdefghijk".len());
            assert_eq!(
                &value,
                upright.get_or_insert_with(|| value.clone()),
                "shift={shift}, touch={touch}"
            );
        }
    }
}

#[test]
fn reported_input_caret_moves_with_its_ancestors() {
    use iced::Vector;
    use iced_core::input_method::{self, InputMethod, Purpose};
    use iced_texture_cache::report::reported;

    let caret = |outer: Vector, inner: Vector| {
        let mut renderer = headless_tiny_skia();
        let input = iced::widget::text_input("", "abc")
            .secure(true)
            .size(14)
            .width(50)
            .on_input(Message::Edited);
        let owner = reported(reported(input).translate(inner)).translate(outer);
        // This reporter updates after the focused input on the same shell.
        let sibling = reported(iced::widget::Space::new()).translate(Vector::new(40.0, 0.0));
        let mut ui: UserInterface<'_, Message, iced::Theme, Renderer> = UserInterface::build(
            column![owner, sibling],
            WINDOW,
            user_interface::Cache::default(),
            &mut renderer,
        );
        let (state, _) = ui.update(
            &[
                Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
                Event::InputMethod(input_method::Event::Preedit("abc".into(), Some(1..2))),
                Event::Window(window::Event::RedrawRequested(Instant::now())),
            ],
            mouse::Cursor::Available(Point::new(5.0, 10.0) + inner + outer),
            &mut renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        let user_interface::State::Updated {
            input_method:
                InputMethod::Enabled {
                    cursor,
                    purpose,
                    preedit: Some(preedit),
                },
            ..
        } = state
        else {
            panic!("expected a focused input with an active preedit, got {state:?}");
        };
        assert_eq!(purpose, Purpose::Secure);
        assert_eq!(preedit.content, "abc");
        assert_eq!(preedit.selection, Some(1..2));
        assert_eq!(preedit.text_size, Some(iced::Pixels(14.0)));
        cursor
    };
    let base = caret(Vector::ZERO, Vector::ZERO);
    assert_eq!(base.x, 5.0);
    let outer = Vector::new(15.5, -1.0);
    let inner = Vector::new(9.5, 3.0);
    assert_eq!(caret(outer, inner), base + inner + outer);
}

#[test]
fn reported_clips_the_viewport_before_translating_it_to_the_child() {
    use iced_texture_cache::report::reported;

    for (clip, shift, visible) in [
        (false, 40.0, true),
        (true, 40.0, false),
        (true, 5.0, true),
        (false, 120.0, false),
    ] {
        let sensor = iced::widget::sensor(iced::widget::Space::new().width(20).height(20))
            .on_show(|_| Message::Pressed);
        let view = reported(reported(sensor).translate(iced::Vector::new(shift / 2.0, 0.0)))
            .clip(clip)
            .translate(iced::Vector::new(shift / 2.0, 0.0));
        let mut harness = Harness::new(headless_tiny_skia());
        let (_, messages) = harness.run(view, mouse::Cursor::Unavailable, &[]);
        assert_eq!(
            messages.contains(&Message::Pressed),
            visible,
            "clip={clip}, shift={shift}"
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
        cached(cache, bar(40.0, 10.0, RED)).transform(TransformList::new().rotate(Degrees(90.0))),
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
        cached(cache, bar(40.0, 20.0, RED)).transform(TransformList::new().skew_x(Degrees(45.0))),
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
        cached(cache, halves(40.0)).transform(TransformList::new().scale(-1.0, 1.0)),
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
            px[0] >= 240 && (20..=235).contains(&px[1]) && px[1].abs_diff(px[2]) <= 8
        })
        .count()
}

fn turned_square(filter: FilterQuality) -> El<'static> {
    at_20(
        cached(TextureCache::new(), bar(40.0, 40.0, RED))
            .filter_quality(filter)
            .transform(TransformList::new().rotate(Degrees(30.0))),
    )
}

/// The turned square's edges are anti-aliased: well over one partly covered
/// pixel per step of its ~160 px perimeter's staircase, under every filter
/// that reconstructs. An explicit `Snap` reads the nearest texel off the
/// grid (D45, D54): the square's edge is its texture's own step from red to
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
        cached(
            TextureCache::new(),
            cached(TextureCache::new(), halves(40.0)).transform(quarter()),
        )
        .transform(quarter()),
    ));
    let single = harness.frame(at_20(
        cached(TextureCache::new(), halves(40.0))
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
    assert!(worst <= 8, "nested and single differ by up to {worst}");
}

/// A 60×20 button at (20, 20), turned a quarter about its centre (50, 30),
/// stands from y = 0 to 60 between x = 40 and 60. A press where it is drawn
/// presses it; a press where it was laid out does not.
fn assert_the_pointer_follows_the_turned_picture(renderer: Renderer) {
    let cache = TextureCache::new();
    let view = || {
        at_20(
            cached(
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
        cached(TextureCache::new(), bar(40.0, 10.0, RED))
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
/// (D62; takeover 36: replaces `gpu::the_backends_agree_on_sub_pixel_composites`,
/// CPU vs GPU within 6, which the spaces broke by 74). The reference
/// (`space::resample`): the `Cached`'s texture (44 × 44, its 2 px bleed
/// transparent, the halves solid), read where each device pixel's centre
/// maps through the inverse of `translate(0.3px, 0.6px) [rotate(17deg)]`
/// about the content's centre (40, 40), with the composite's kernel, times
/// its quad's edge ramp and its rounded mask, over white, each store either
/// way.
fn assert_sub_pixel_composites_match_the_reference(renderer: fn() -> Renderer) {
    use blending::resample::{Composite, Kernel, Texture, around, invert, rotate, then, translate};
    iced_texture_cache::testing::composition_runs(true);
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
                cached(TextureCache::new(), halves(40.0))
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
            // Finish pass RUNSON (D77/D93, runs on): exact area of the
            // rounded box under the map (`coverage_reference`) × D83's one
            // centre sample; the model was the centre ramps (`at`), which
            // left a pixel the turned box touches by a sliver white.
            let (bad, first) = blending::resample::check_exact_area(
                &shot,
                WINDOW.width as u32,
                space,
                &composite,
                around(map, 40.0, 40.0),
                [20.0, 20.0, 40.0, 40.0],
                8.0,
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
            cached(cache.clone(), bar(40.0, 10.0, RED))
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
            cached(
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
    use iced::Pixels;

    fn headless_wgpu() -> Renderer {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("a GPU adapter is available")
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

    /// The sub-pixel composites, exactly, in linear light (takeover 36).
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
        let inside = cached(inner_cache.clone(), input)
            .transform(inner)
            .backface_visibility(iced_texture_cache::transform::scene::BackfaceVisibility::Hidden);
        cached(outer_cache.clone(), inside).transform(outer)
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
        .bounds_of(upright);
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
            let child = cached(owner.clone(), pick)
                .transform(inner)
                .transform_origin(TransformOrigin::TOP_LEFT);
            cached(parent.clone(), child)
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
            cached(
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
        let child = cached(owner.clone(), pick).translate(iced::Vector::new(x, 0.0));
        cached(
            parent.clone(),
            iced_texture_cache::report::reported(child).clip(true),
        )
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
            let child = cached(owner.clone(), iced::widget::container(row))
                .transform(inner)
                .transform_origin(TransformOrigin::TOP_LEFT);
            cached(parent.clone(), child)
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
        cached(owner.clone(), scroll)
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
    assert_eq!(menu(&h.frame(view(8, 2.0))), []);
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
fn a_native_menu_chooses_its_side_after_projecting_the_owner() {
    let owner = TextureCache::new();
    let mut h = Harness::new(headless_tiny_skia());
    let view = |scale| {
        let pick = iced::widget::pick_list([1, 2], None::<u8>, |v| Message::Edited(v.to_string()))
            .padding(2)
            .width(30);
        let column = iced::widget::column![iced::widget::space().height(20), pick];
        cached(owner.clone(), column)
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
