//! Dropdown: opening, picking, the virtualized menu, search and keyboard.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use iced_luminate::iced::keyboard::{self, Key, Modifiers, key::Named};
use iced_luminate::iced::time::Instant;
use iced_luminate::iced::widget::{column, text};
use iced_luminate::iced::{Event, Point, Settings, Size, mouse, window};
use iced_luminate::widget::dropdown::dropdown;
use iced_luminate::{Element, Luminate, Renderer, Theme};
use iced_test::Simulator;

#[derive(Debug, Clone, PartialEq)]
enum Msg {
    Select(String),
    Search(String),
    Opened,
    Closed,
}

fn sim(root: Element<'_, Msg>) -> Simulator<'_, Msg, Theme, Renderer> {
    Simulator::with_size(Settings::default(), Size::new(500.0, 600.0), root)
}

thread_local! {
    static NOW: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

/// A redraw 16 ms after the previous one, on a synthetic per-thread clock:
/// glides advance by the event's instant, so no test waits on the wall
/// clock and none depends on how the scheduler spaces its frames.
fn frame() -> Event {
    let now = NOW.with(|now| {
        let next = now
            .get()
            .map_or_else(Instant::now, |at| at + Duration::from_millis(16));
        now.set(Some(next));
        next
    });
    Event::Window(window::Event::RedrawRequested(now))
}

fn options(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("Option {i}")).collect()
}

fn page<'a>(field: impl Into<Element<'a, Msg>>) -> Element<'a, Msg> {
    column![text("top").height(40), field.into()].into()
}

fn open(ui: &mut Simulator<'_, Msg, Theme, Renderer>) {
    ui.point_at(Point::new(100.0, 55.0));
    let _ = ui.simulate(iced_test::simulator::click());
    let _ = ui.simulate([frame()]);
}

fn frames_until(ui: &mut Simulator<'_, Msg, Theme, Renderer>, label: &str) -> bool {
    for _ in 0..240 {
        let _ = ui.simulate([frame()]);
        if ui.find(label).is_ok() {
            return true;
        }
    }
    false
}

#[test]
fn a_click_opens_the_menu_and_a_click_on_an_item_selects_it() {
    let options = options(5);
    let view = dropdown(&options, None::<&String>, Msg::Select)
        .placeholder("Pick one")
        .on_open(Msg::Opened)
        .on_close(Msg::Closed);
    let mut ui = sim(page(view));

    assert!(ui.find("Pick one").is_ok());
    assert!(ui.find("Option 2").is_err(), "the menu is closed");

    open(&mut ui);
    ui.click("Option 2").unwrap();

    assert_eq!(
        ui.into_messages().collect::<Vec<_>>(),
        vec![Msg::Opened, Msg::Select("Option 2".into()), Msg::Closed]
    );
}

#[test]
fn the_menu_builds_only_visible_items() {
    static BUILT: AtomicUsize = AtomicUsize::new(0);

    let options = options(10_000);
    let view = dropdown(&options, None::<&String>, Msg::Select).item(|option: &String| {
        BUILT.fetch_add(1, Ordering::Relaxed);
        text(option.as_str()).into()
    });
    let mut ui = sim(page(view));

    open(&mut ui);
    let _ = ui.simulate([frame()]);

    BUILT.store(0, Ordering::Relaxed);
    let _ = ui.simulate([frame()]);
    let per_frame = BUILT.load(Ordering::Relaxed);
    assert!(
        per_frame < 40,
        "built {per_frame} items out of 10 000 in a frame"
    );

    assert!(ui.find("Option 0").is_ok());
    assert!(ui.find("Option 5000").is_err());
}

#[test]
fn end_reaches_the_last_item_and_enter_selects_it() {
    let options = options(10_000);
    let view = dropdown(&options, None::<&String>, Msg::Select);
    let mut ui = sim(page(view));

    open(&mut ui);
    let _ = ui.tap_key(Key::Named(Named::End));
    assert!(
        frames_until(&mut ui, "Option 9999"),
        "the last item must scroll into view"
    );

    let _ = ui.tap_key(Key::Named(Named::Enter));
    assert_eq!(
        ui.into_messages().collect::<Vec<_>>(),
        vec![Msg::Select("Option 9999".into())]
    );
}

#[test]
fn opening_reveals_the_selected_item() {
    let options = options(10_000);
    let selected = options[5000].clone();
    let view = dropdown(&options, Some(&selected), Msg::Select);
    let mut ui = sim(page(view));

    open(&mut ui);
    assert!(frames_until(&mut ui, "Option 5000"));
}

#[test]
fn search_filters_non_ascii_and_clears_the_query_after_a_pick() {
    let options: Vec<String> = ["Berlin", "Zürich", "Madrid"].map(String::from).to_vec();
    let view = dropdown(&options, None::<&String>, Msg::Select).search("ZÜR", Msg::Search);
    let mut ui = sim(page(view));

    open(&mut ui);
    assert!(ui.find("Zürich").is_ok());
    assert!(ui.find("Madrid").is_err(), "does not match the query");

    ui.click("Zürich").unwrap();
    assert_eq!(
        ui.into_messages().collect::<Vec<_>>(),
        vec![Msg::Select("Zürich".into()), Msg::Search(String::new())]
    );
}

#[test]
fn nothing_found_shows_the_empty_text() {
    let options = options(5);
    let view = dropdown(&options, None::<&String>, Msg::Select)
        .search("zzz", Msg::Search)
        .empty("Nothing found");
    let mut ui = sim(page(view));

    open(&mut ui);
    assert!(ui.find("Nothing found").is_ok());
}

#[test]
fn enter_selects_exact_search_keys_with_configurable_case_matching() {
    let options = vec![String::from("Zürich"), String::from("Berlin")];
    for (query, enabled, case_sensitive, filter, expected) in [
        ("ZÜRICH", true, false, true, true),
        ("Zürich", true, true, true, true),
        ("ZÜRICH", true, true, true, false),
        ("ZÜRICH", true, true, false, false),
        ("Zürich", false, false, true, false),
        ("Zür", true, false, true, false),
        ("unknown", true, false, true, false),
        ("", true, false, true, false),
    ] {
        let view = dropdown(&options, None::<&String>, Msg::Select)
            .search(query, Msg::Search)
            .select_on_exact_match(enabled)
            .search_case_sensitive(case_sensitive)
            .filter(filter)
            .on_close(Msg::Closed);
        let mut ui = sim(page(view));
        open(&mut ui);
        let _ = ui.tap_key(Key::Named(Named::Enter));
        let messages = ui.into_messages().collect::<Vec<_>>();
        if expected {
            assert_eq!(
                messages,
                vec![
                    Msg::Select("Zürich".into()),
                    Msg::Search(String::new()),
                    Msg::Closed
                ]
            );
        } else {
            assert!(messages.is_empty(), "unexpected selection for {query:?}");
        }
    }

    let view = dropdown(&options, None::<&String>, Msg::Select)
        .search_key(|option| format!("City: {option}"))
        .search("City: Berlin", Msg::Search)
        .on_close(Msg::Closed);
    let mut ui = sim(page(view));
    open(&mut ui);
    let _ = ui.tap_key(Key::Named(Named::Enter));
    assert_eq!(
        ui.into_messages().collect::<Vec<_>>(),
        vec![
            Msg::Select("Berlin".into()),
            Msg::Search(String::new()),
            Msg::Closed
        ]
    );
}

#[test]
fn dismissing_search_clears_the_query_without_changing_the_selection() {
    for dismissal in ["escape", "outside", "tab", "window"] {
        let options = options(5);
        let selected = options[1].clone();
        let view = dropdown(&options, Some(&selected), Msg::Select)
            .search("unfinished", Msg::Search)
            .on_close(Msg::Closed);
        let mut ui = sim(page(view));
        open(&mut ui);

        match dismissal {
            "escape" => {
                let _ = ui.tap_key(Key::Named(Named::Escape));
            }
            "tab" => {
                let _ = ui.tap_key(Key::Named(Named::Tab));
            }
            "outside" => {
                ui.point_at(Point::new(450.0, 580.0));
                let _ = ui.simulate(iced_test::simulator::click());
            }
            "window" => {
                let _ = ui.simulate([Event::Window(window::Event::Unfocused)]);
            }
            _ => unreachable!(),
        }

        assert_eq!(
            ui.into_messages().collect::<Vec<_>>(),
            vec![Msg::Search(String::new()), Msg::Closed],
            "{dismissal} must discard the query without selecting an option",
        );
    }
}

#[test]
fn filtering_an_open_menu_discards_the_previous_highlight_before_enter() {
    use iced_luminate::texture::testing::headless_tiny_skia;
    use iced_test::runtime::user_interface::{Cache, UserInterface};

    let options = options(10_000);
    let selected = &options[4999];
    let view = |query| {
        page(
            dropdown(&options, Some(selected), Msg::Select)
                .search(query, Msg::Search)
                .select_on_exact_match(false),
        )
    };
    let mut renderer = headless_tiny_skia();
    let size = Size::new(500.0, 600.0);
    let mut clipboard = iced_luminate::iced::advanced::clipboard::Null;
    let mut messages = Vec::new();
    let mut ui = UserInterface::build(view(""), size, Cache::default(), &mut renderer);
    let _ = ui.update(
        &iced_test::simulator::click().collect::<Vec<_>>(),
        mouse::Cursor::Available(Point::new(100.0, 55.0)),
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );

    // Preserve the open menu and its old highlight, as an application rebuild does.
    // A single result which excludes the previously selected option.
    let mut ui = UserInterface::build(view("Option 9999"), size, ui.into_cache(), &mut renderer);
    let _ = ui.update(
        &iced_test::simulator::tap_key(Key::Named(Named::Enter), None).collect::<Vec<_>>(),
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert!(messages.is_empty(), "Enter must not use the old highlight");

    let events = [Named::ArrowDown, Named::Enter]
        .into_iter()
        .flat_map(|key| iced_test::simulator::tap_key(Key::Named(key), None))
        .collect::<Vec<_>>();
    let _ = ui.update(
        &events,
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert_eq!(
        messages,
        vec![
            Msg::Select("Option 9999".into()),
            Msg::Search(String::new())
        ]
    );
}

#[test]
fn a_click_outside_and_escape_close_the_menu() {
    let options = options(5);

    let view = dropdown(&options, None::<&String>, Msg::Select).on_close(Msg::Closed);
    let mut ui = sim(page(view));
    open(&mut ui);
    ui.point_at(Point::new(450.0, 580.0));
    let _ = ui.simulate(iced_test::simulator::click());
    assert_eq!(ui.into_messages().collect::<Vec<_>>(), vec![Msg::Closed]);

    let view = dropdown(&options, None::<&String>, Msg::Select).on_close(Msg::Closed);
    let mut ui = sim(page(view));
    open(&mut ui);
    let _ = ui.tap_key(Key::Named(Named::Escape));
    assert_eq!(ui.into_messages().collect::<Vec<_>>(), vec![Msg::Closed]);
}

#[test]
fn ctrl_wheel_cycles_like_pick_list() {
    let options = options(5);
    let selected = options[1].clone();
    let view = dropdown(&options, Some(&selected), Msg::Select);
    let mut ui = sim(page(view));

    ui.point_at(Point::new(100.0, 55.0));
    let _ = ui.simulate([
        Event::Keyboard(keyboard::Event::ModifiersChanged(Modifiers::COMMAND)),
        Event::Mouse(mouse::Event::WheelScrolled {
            delta: mouse::ScrollDelta::Lines { x: 0.0, y: -1.0 },
        }),
    ]);

    assert_eq!(
        ui.into_messages().collect::<Vec<_>>(),
        vec![Msg::Select("Option 2".into())]
    );
}

#[test]
fn a_disabled_dropdown_does_not_open() {
    let options = options(5);
    let view =
        dropdown(&options, None::<&String>, Msg::Select).on_select_maybe(None::<fn(String) -> Msg>);
    let mut ui = sim(page(view));

    open(&mut ui);
    assert!(ui.find("Option 1").is_err());
}

#[test]
fn the_kit_wrapper_keeps_the_menu_working() {
    let kit = Luminate::with_theme(Theme::LIGHT);
    let options = options(5);
    let view = kit
        .dropdown(&options, None::<&String>, Msg::Select)
        .label("City")
        .hint("Where the trip starts")
        .error(Some("Not selected"));
    let mut ui = sim(view.into());

    assert!(ui.find("City").is_ok());
    assert!(ui.find("Where the trip starts").is_ok());

    let field_y = ui.find("City").unwrap().visible_bounds().unwrap().y + 40.0;
    ui.point_at(Point::new(100.0, field_y));
    let _ = ui.simulate(iced_test::simulator::click());
    let _ = ui.simulate([frame()]);

    ui.click("Option 3").unwrap();
    assert_eq!(
        ui.into_messages().collect::<Vec<_>>(),
        vec![Msg::Select("Option 3".into())]
    );
}

#[test]
fn space_picks_the_highlighted_item_without_search() {
    let options = options(5);
    let view = dropdown(&options, None::<&String>, Msg::Select);
    let mut ui = sim(page(view));

    open(&mut ui);
    let _ = ui.tap_key(Key::Named(Named::ArrowDown));
    let _ = ui.tap_key(Key::Named(Named::ArrowDown));
    let _ = ui.tap_key(Key::Named(Named::Space));

    assert_eq!(
        ui.into_messages().collect::<Vec<_>>(),
        vec![Msg::Select("Option 1".into())]
    );
}

#[test]
fn reordered_options_refresh_the_search_matches() {
    use iced_luminate::texture::testing::headless_tiny_skia;
    use iced_test::runtime::user_interface::{Cache, UserInterface};

    fn view(options: &[String]) -> Element<'_, Msg> {
        page(
            dropdown(options, None::<&String>, Msg::Select)
                .search("App", Msg::Search)
                .select_on_exact_match(false),
        )
    }

    let before = vec![String::from("Apple"), String::from("Banana")];
    let after = vec![String::from("Banana"), String::from("Apple")];
    let mut renderer = headless_tiny_skia();
    let size = Size::new(500.0, 600.0);
    let mut clipboard = iced_luminate::iced::advanced::clipboard::Null;
    let mut messages = Vec::new();
    let mut ui = UserInterface::build(view(&before), size, Cache::default(), &mut renderer);
    let _ = ui.update(
        &iced_test::simulator::click().collect::<Vec<_>>(),
        mouse::Cursor::Available(Point::new(100.0, 55.0)),
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );

    // Same count, new order: the cached matchers must not be reused.
    let mut ui = UserInterface::build(view(&after), size, ui.into_cache(), &mut renderer);
    let events = [Named::ArrowDown, Named::Enter]
        .into_iter()
        .flat_map(|key| iced_test::simulator::tap_key(Key::Named(key), None))
        .collect::<Vec<_>>();
    let _ = ui.update(
        &events,
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert_eq!(
        messages,
        vec![Msg::Select("Apple".into()), Msg::Search(String::new())]
    );
}

#[test]
fn a_touch_drag_scrolls_the_menu_and_a_tap_picks() {
    use iced_luminate::iced::touch::{Event as T, Finger};

    fn finger(ui: &mut Simulator<'_, Msg, Theme, Renderer>, y: f32, event: fn(Finger, Point) -> T) {
        let at = Point::new(100.0, y);
        ui.point_at(at);
        let _ = ui.simulate([Event::Touch(event(Finger(0), at))]);
    }

    let options = options(50);
    let view = dropdown(&options, None::<&String>, Msg::Select).on_close(Msg::Closed);
    let mut ui = sim(page(view));
    open(&mut ui);
    assert!(ui.find("Option 0").is_ok());

    for _ in 0..3 {
        finger(&mut ui, 260.0, |id, position| T::FingerPressed {
            id,
            position,
        });
        for y in [250.0, 180.0, 100.0] {
            finger(&mut ui, y, |id, position| T::FingerMoved { id, position });
        }
        finger(&mut ui, 100.0, |id, position| T::FingerLifted {
            id,
            position,
        });
        for _ in 0..30 {
            let _ = ui.simulate([frame()]);
        }
    }
    // The menu must still be open, scrolled past its first options.
    assert!(
        ui.find("Option 0").is_err(),
        "the drag must scroll the menu"
    );
    assert!(
        ui.find("Option 20").is_ok(),
        "the drag must not close the menu"
    );

    finger(&mut ui, 150.0, |id, position| T::FingerPressed {
        id,
        position,
    });
    finger(&mut ui, 150.0, |id, position| T::FingerLifted {
        id,
        position,
    });
    let messages = ui.into_messages().collect::<Vec<_>>();
    assert!(
        matches!(messages.as_slice(), [Msg::Select(_), Msg::Closed]),
        "only the tap picks: {messages:?}"
    );
}

#[test]
fn non_positive_and_non_finite_item_heights_do_not_overflow_keyboard_paging() {
    let options = options(30);
    for height in [0.0, -5.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let view = dropdown(&options, None::<&String>, Msg::Select)
            .item_height(height)
            .item_padding(0.0)
            .text_size(0.0);
        let mut ui = sim(page(view));

        open(&mut ui);
        for key in [
            Named::ArrowDown,
            Named::PageDown,
            Named::PageDown,
            Named::PageUp,
            Named::ArrowUp,
            Named::End,
            Named::PageDown,
            Named::Home,
            Named::PageUp,
            Named::Enter,
        ] {
            let _ = ui.tap_key(Key::Named(key));
        }

        assert_eq!(
            ui.into_messages().collect::<Vec<_>>(),
            vec![Msg::Select("Option 0".into())],
            "item_height={height:?} must navigate cleanly without overflow"
        );
    }
}

#[test]
fn repeated_search_keystrokes_reuse_cached_keys_and_return_exact_matches() {
    use std::sync::Arc;

    use iced_luminate::texture::testing::headless_tiny_skia;
    use iced_test::runtime::user_interface::{Cache, UserInterface};

    fn build_view<'a>(
        query: &'a str,
        slice: &'a [String],
        revision: Option<u64>,
        calls: &Arc<AtomicUsize>,
    ) -> Element<'a, Msg> {
        let calls = Arc::clone(calls);
        let mut d = dropdown(slice, None::<&String>, Msg::Select)
            .search(query, Msg::Search)
            .search_key(move |option: &String| {
                calls.fetch_add(1, Ordering::Relaxed);
                option.clone()
            })
            .select_on_exact_match(false);
        if let Some(rev) = revision {
            d = d.options_revision(rev);
        }
        page(d)
    }

    let options = options(1_000);
    let key_calls = Arc::new(AtomicUsize::new(0));

    let mut renderer = headless_tiny_skia();
    let size = Size::new(500.0, 600.0);
    let mut clipboard = iced_luminate::iced::advanced::clipboard::Null;
    let mut messages = Vec::new();

    // Open the menu with the first query.
    let mut ui = UserInterface::build(
        build_view("Option", &options, Some(1), &key_calls),
        size,
        Cache::default(),
        &mut renderer,
    );
    let _ = ui.update(
        &iced_test::simulator::click().collect::<Vec<_>>(),
        mouse::Cursor::Available(Point::new(100.0, 55.0)),
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    let _ = ui.update(
        &[frame()],
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    let after_first = key_calls.load(Ordering::Relaxed);
    assert_eq!(
        after_first,
        options.len(),
        "initial filter must compute each option key exactly once"
    );

    // Narrow the query across several keystrokes without changing `options`.
    for query in ["Option 4", "Option 42", "Option 420"] {
        ui = UserInterface::build(
            build_view(query, &options, Some(1), &key_calls),
            size,
            ui.into_cache(),
            &mut renderer,
        );
        let _ = ui.update(
            &[frame()],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard,
            &mut messages,
        );
    }
    assert_eq!(
        key_calls.load(Ordering::Relaxed),
        after_first,
        "repeated keystrokes must not recompute option keys"
    );

    // Confirm the filtered list actually narrowed to "Option 420".
    let events = [Named::ArrowDown, Named::Enter]
        .into_iter()
        .flat_map(|key| iced_test::simulator::tap_key(Key::Named(key), None))
        .collect::<Vec<_>>();
    let _ = ui.update(
        &events,
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert_eq!(
        messages,
        vec![Msg::Select("Option 420".into()), Msg::Search(String::new())]
    );
}

#[test]
fn options_revision_refreshes_in_place_mutated_options() {
    use iced_luminate::texture::testing::headless_tiny_skia;
    use iced_test::runtime::user_interface::{Cache, UserInterface};

    let mut items = vec![String::from("Apple"), String::from("Banana")];
    let mut renderer = headless_tiny_skia();
    let size = Size::new(500.0, 600.0);
    let mut clipboard = iced_luminate::iced::advanced::clipboard::Null;
    let mut messages = Vec::new();

    let mut ui = UserInterface::build(
        page(
            dropdown(&items, None::<&String>, Msg::Select)
                .search("App", Msg::Search)
                .options_revision(1)
                .select_on_exact_match(false),
        ),
        size,
        Cache::default(),
        &mut renderer,
    );
    let _ = ui.update(
        &iced_test::simulator::click().collect::<Vec<_>>(),
        mouse::Cursor::Available(Point::new(100.0, 55.0)),
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );

    // Mutate in place (same pointer and length), bump revision.
    let cache = ui.into_cache();
    items.swap(0, 1);

    let mut ui = UserInterface::build(
        page(
            dropdown(&items, None::<&String>, Msg::Select)
                .search("App", Msg::Search)
                .options_revision(2)
                .select_on_exact_match(false),
        ),
        size,
        cache,
        &mut renderer,
    );
    let events = [Named::ArrowDown, Named::Enter]
        .into_iter()
        .flat_map(|key| iced_test::simulator::tap_key(Key::Named(key), None))
        .collect::<Vec<_>>();
    let _ = ui.update(
        &events,
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert_eq!(
        messages,
        vec![Msg::Select("Apple".into()), Msg::Search(String::new())]
    );
}

fn custom_key_view<'a>(
    items: &'a [String],
    query: &'a str,
    target_option: &'static str,
    revision: Option<u64>,
    calls: &std::sync::Arc<AtomicUsize>,
) -> Element<'a, Msg> {
    let calls = std::sync::Arc::clone(calls);
    let mut widget = dropdown(items, None::<&String>, Msg::Select)
        .search(query, Msg::Search)
        .search_key(move |option: &String| {
            calls.fetch_add(1, Ordering::Relaxed);
            if option == target_option {
                String::from("target")
            } else {
                String::from("other")
            }
        })
        .select_on_exact_match(false);
    if let Some(revision) = revision {
        widget = widget.options_revision(revision);
    }
    page(widget)
}

#[test]
fn swapping_search_key_without_options_revision_refreshes_matches() {
    use std::sync::Arc;

    use iced_luminate::texture::testing::headless_tiny_skia;
    use iced_test::runtime::user_interface::{Cache, UserInterface};

    let items = vec![String::from("Apple"), String::from("Banana")];
    let key_calls = Arc::new(AtomicUsize::new(0));
    let mut renderer = headless_tiny_skia();
    let size = Size::new(500.0, 600.0);
    let mut clipboard = iced_luminate::iced::advanced::clipboard::Null;
    let mut messages = Vec::new();

    let mut ui = UserInterface::build(
        custom_key_view(&items, "target", "Apple", None, &key_calls),
        size,
        Cache::default(),
        &mut renderer,
    );
    let _ = ui.update(
        &iced_test::simulator::click().collect::<Vec<_>>(),
        mouse::Cursor::Available(Point::new(100.0, 55.0)),
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    let _ = ui.update(
        &[frame()],
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert_eq!(
        key_calls.load(Ordering::Relaxed),
        items.len(),
        "opening and rendering a single build must evaluate custom keys once per option"
    );

    // Same options slice, same query, no options_revision, swapped search_key closure.
    let mut ui = UserInterface::build(
        custom_key_view(&items, "target", "Banana", None, &key_calls),
        size,
        ui.into_cache(),
        &mut renderer,
    );
    let events = [Named::ArrowDown, Named::Enter]
        .into_iter()
        .flat_map(|key| iced_test::simulator::tap_key(Key::Named(key), None))
        .collect::<Vec<_>>();
    let _ = ui.update(
        &events,
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert_eq!(
        messages,
        vec![Msg::Select("Banana".into()), Msg::Search(String::new())]
    );
}

#[test]
fn options_revision_caches_and_refreshes_swapped_search_key() {
    use std::sync::Arc;

    use iced_luminate::texture::testing::headless_tiny_skia;
    use iced_test::runtime::user_interface::{Cache, UserInterface};

    let items = vec![String::from("Apple"), String::from("Banana")];
    let key_calls = Arc::new(AtomicUsize::new(0));
    let mut renderer = headless_tiny_skia();
    let size = Size::new(500.0, 600.0);
    let mut clipboard = iced_luminate::iced::advanced::clipboard::Null;
    let mut messages = Vec::new();

    let mut ui = UserInterface::build(
        custom_key_view(&items, "tar", "Apple", Some(1), &key_calls),
        size,
        Cache::default(),
        &mut renderer,
    );
    let _ = ui.update(
        &iced_test::simulator::click().collect::<Vec<_>>(),
        mouse::Cursor::Available(Point::new(100.0, 55.0)),
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    let _ = ui.update(
        &[frame()],
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert_eq!(key_calls.load(Ordering::Relaxed), items.len());

    // Same options_revision(1) across keystrokes reuses cached custom keys.
    for query in ["targ", "target"] {
        ui = UserInterface::build(
            custom_key_view(&items, query, "Apple", Some(1), &key_calls),
            size,
            ui.into_cache(),
            &mut renderer,
        );
        let _ = ui.update(
            &[frame()],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard,
            &mut messages,
        );
    }
    assert_eq!(
        key_calls.load(Ordering::Relaxed),
        items.len(),
        "stable options_revision must reuse cached custom keys with zero redundant calls"
    );

    // Bumping options_revision(2) refreshes keys immediately for the swapped callback.
    let mut ui = UserInterface::build(
        custom_key_view(&items, "target", "Banana", Some(2), &key_calls),
        size,
        ui.into_cache(),
        &mut renderer,
    );
    let events = [Named::ArrowDown, Named::Enter]
        .into_iter()
        .flat_map(|key| iced_test::simulator::tap_key(Key::Named(key), None))
        .collect::<Vec<_>>();
    let _ = ui.update(
        &events,
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert_eq!(
        key_calls.load(Ordering::Relaxed),
        items.len() * 2,
        "bumping options_revision must recompute custom keys once per option"
    );
    assert_eq!(
        messages,
        vec![Msg::Select("Banana".into()), Msg::Search(String::new())]
    );
}

#[test]
fn in_place_swapped_options_without_options_revision_refresh_default_search_keys() {
    use iced_luminate::texture::testing::headless_tiny_skia;
    use iced_test::runtime::user_interface::{Cache, UserInterface};

    for highlight_before_swap in [true, false] {
        let mut items = vec![String::from("Apple"), String::from("Banana")];
        let ptr_before = items.as_ptr();
        let len_before = items.len();
        let mut renderer = headless_tiny_skia();
        let size = Size::new(500.0, 600.0);
        let mut clipboard = iced_luminate::iced::advanced::clipboard::Null;
        let mut messages = Vec::new();

        // Open dropdown with query "App", default Display search key, no options_revision.
        let mut ui = UserInterface::build(
            page(dropdown(&items, None::<&String>, Msg::Select).search("App", Msg::Search)),
            size,
            Cache::default(),
            &mut renderer,
        );
        let _ = ui.update(
            &iced_test::simulator::click().collect::<Vec<_>>(),
            mouse::Cursor::Available(Point::new(100.0, 55.0)),
            &mut renderer,
            &mut clipboard,
            &mut messages,
        );
        if highlight_before_swap {
            let _ = ui.update(
                &iced_test::simulator::tap_key(Key::Named(Named::ArrowDown), None)
                    .collect::<Vec<_>>(),
                mouse::Cursor::Unavailable,
                &mut renderer,
                &mut clipboard,
                &mut messages,
            );
        }

        // Swap in place so `(ptr, len)` is guaranteed identical without allocator luck.
        let cache = ui.into_cache();
        items.swap(0, 1);
        assert_eq!(items.as_ptr(), ptr_before);
        assert_eq!(items.len(), len_before);
        assert_eq!(items[1], "Apple");

        // Rebuild with the swapped slice (default search key, no options_revision).
        let mut ui = UserInterface::build(
            page(dropdown(&items, None::<&String>, Msg::Select).search("App", Msg::Search)),
            size,
            cache,
            &mut renderer,
        );
        let events: Vec<_> = if highlight_before_swap {
            iced_test::simulator::tap_key(Key::Named(Named::Enter), None).collect()
        } else {
            [Named::ArrowDown, Named::Enter]
                .into_iter()
                .flat_map(|key| iced_test::simulator::tap_key(Key::Named(key), None))
                .collect()
        };
        let _ = ui.update(
            &events,
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard,
            &mut messages,
        );
        assert_eq!(
            messages,
            vec![Msg::Select("Apple".into()), Msg::Search(String::new())],
            "swapped unversioned options must select Apple (index 1), not stale Banana (index 0) (highlight_before_swap={highlight_before_swap})"
        );
    }
}

#[test]
fn unversioned_default_keys_reuse_cache_within_build_and_versioned_cache_across_rebuilds() {
    use std::fmt;
    use std::sync::Arc;

    use iced_luminate::texture::testing::headless_tiny_skia;
    use iced_test::runtime::user_interface::{Cache, UserInterface};

    #[derive(Clone)]
    struct CountedOption {
        label: &'static str,
        display_calls: Arc<AtomicUsize>,
    }

    impl PartialEq for CountedOption {
        fn eq(&self, other: &Self) -> bool {
            self.label == other.label
        }
    }

    impl fmt::Display for CountedOption {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.display_calls.fetch_add(1, Ordering::Relaxed);
            f.write_str(self.label)
        }
    }

    let display_calls = Arc::new(AtomicUsize::new(0));
    let items = vec![
        CountedOption {
            label: "Apple",
            display_calls: Arc::clone(&display_calls),
        },
        CountedOption {
            label: "Banana",
            display_calls: Arc::clone(&display_calls),
        },
    ];

    let view = |query: &'static str, revision: Option<u64>| {
        let mut d = dropdown(&items, None::<&CountedOption>, |option: CountedOption| {
            Msg::Select(option.label.to_owned())
        })
        .item(|option: &CountedOption| text(option.label).into())
        .search(query, Msg::Search);
        if let Some(rev) = revision {
            d = d.options_revision(rev);
        }
        page(d)
    };

    let mut renderer = headless_tiny_skia();
    let size = Size::new(500.0, 600.0);
    let mut clipboard = iced_luminate::iced::advanced::clipboard::Null;
    let mut messages = Vec::new();

    // Unversioned: opening and drawing in the same build evaluates each option key once.
    let mut ui = UserInterface::build(view("App", None), size, Cache::default(), &mut renderer);
    let _ = ui.update(
        &iced_test::simulator::click().collect::<Vec<_>>(),
        mouse::Cursor::Available(Point::new(100.0, 55.0)),
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    let _ = ui.update(
        &[frame()],
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert_eq!(
        display_calls.load(Ordering::Relaxed),
        items.len(),
        "opening and rendering a single unversioned build must compute default keys once per option"
    );

    // Versioned: passing options_revision caches default Display keys across rebuilds.
    display_calls.store(0, Ordering::Relaxed);
    let mut ui = UserInterface::build(view("A", Some(1)), size, Cache::default(), &mut renderer);
    let _ = ui.update(
        &iced_test::simulator::click().collect::<Vec<_>>(),
        mouse::Cursor::Available(Point::new(100.0, 55.0)),
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    let _ = ui.update(
        &[frame()],
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    assert_eq!(display_calls.load(Ordering::Relaxed), items.len());

    for query in ["Ap", "App"] {
        ui = UserInterface::build(view(query, Some(1)), size, ui.into_cache(), &mut renderer);
        let _ = ui.update(
            &[frame()],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard,
            &mut messages,
        );
    }
    assert_eq!(
        display_calls.load(Ordering::Relaxed),
        items.len(),
        "stable options_revision must reuse cached default Display keys across rebuilds"
    );
}

#[test]
fn page_down_and_page_up_step_by_clamped_visible_menu_height() {
    let options = options(20);
    let build = || -> Element<'_, Msg> {
        // 100 px window, 20 px field at y = 0, 4 px gap -> 76 px room below.
        // With 30 px items and menu_height(400.0), only 2 full rows fit (floor(76 / 30) = 2),
        // whereas using menu_height(400.0) would jump 13 rows.
        dropdown(&options, None::<&String>, Msg::Select)
            .height(20.0)
            .item_padding([4.0, 8.0])
            .item_height(30.0)
            .menu_height(400.0)
            .menu_padding(0.0)
            .into()
    };

    // PageDown from Home must advance by the visible page (2), not 13.
    let mut ui = Simulator::with_size(Settings::default(), Size::new(500.0, 100.0), build());
    ui.point_at(Point::new(100.0, 10.0));
    let _ = ui.simulate(iced_test::simulator::click());
    let _ = ui.simulate([frame()]);
    let _ = ui.tap_key(Key::Named(Named::Home));
    let _ = ui.tap_key(Key::Named(Named::PageDown));
    let _ = ui.tap_key(Key::Named(Named::Enter));
    assert_eq!(
        ui.into_messages().collect::<Vec<_>>(),
        vec![Msg::Select("Option 2".into())],
        "PageDown in a 100 px window must step by the clamped visible page (2), not max_height (13)"
    );

    // PageUp from End must step back by the visible page (19 - 2 = 17), not 13 (6).
    let mut ui = Simulator::with_size(Settings::default(), Size::new(500.0, 100.0), build());
    ui.point_at(Point::new(100.0, 10.0));
    let _ = ui.simulate(iced_test::simulator::click());
    let _ = ui.simulate([frame()]);
    let _ = ui.tap_key(Key::Named(Named::End));
    let _ = ui.tap_key(Key::Named(Named::PageUp));
    let _ = ui.tap_key(Key::Named(Named::Enter));
    assert_eq!(
        ui.into_messages().collect::<Vec<_>>(),
        vec![Msg::Select("Option 17".into())],
        "PageUp in a 100 px window must step back by the clamped visible page (2), not max_height (13)"
    );
}

#[test]
fn tab_closes_a_menu_without_search() {
    let options = options(5);
    let view = dropdown(&options, None::<&String>, Msg::Select).on_close(Msg::Closed);
    let mut ui = sim(page(view));

    open(&mut ui);
    assert!(ui.find("Option 1").is_ok(), "the menu is open");
    let _ = ui.tap_key(Key::Named(Named::Tab));
    let _ = ui.simulate([frame()]);

    assert!(ui.find("Option 1").is_err(), "Tab leaves the menu");
    assert_eq!(ui.into_messages().collect::<Vec<_>>(), vec![Msg::Closed]);
}

#[test]
fn home_and_end_belong_to_the_search_field_of_a_searchable_menu() {
    let options = options(10_000);
    let view = dropdown(&options, None::<&String>, Msg::Select).search("Option", Msg::Search);
    let mut ui = sim(page(view));

    open(&mut ui);
    let _ = ui.tap_key(Key::Named(Named::End));
    // Exact: the highlight either jumped to the last option or it did not.
    assert!(
        !frames_until(&mut ui, "Option 9999"),
        "End moves the caret in the query, not the menu's highlight"
    );
}

#[test]
fn a_disabled_searchable_dropdown_ignores_typing() {
    let options = options(5);
    let view = dropdown(&options, None::<&String>, Msg::Select)
        .on_select_maybe(None::<fn(String) -> Msg>)
        .search("", Msg::Search);
    let mut ui = sim(page(view));

    open(&mut ui);
    let _ = ui.typewrite("abc");
    assert_eq!(
        ui.into_messages().collect::<Vec<_>>(),
        Vec::<Msg>::new(),
        "a disabled field publishes no query"
    );
}

#[test]
fn hovered_item_highlight_survives_view_rebuild_while_open() {
    use iced_luminate::iced::advanced::Renderer as _;
    use iced_luminate::iced::advanced::renderer::{self, Headless};
    use iced_luminate::iced::{Background, Color, Rectangle};
    use iced_luminate::texture::testing::headless_tiny_skia;
    use iced_luminate::widget::dropdown::{Catalog as DropdownCatalog, Status};
    use iced_test::runtime::user_interface::{Cache, UserInterface};

    let options: Vec<String> = ["Alpha", "Beta", "Gamma"].map(String::from).to_vec();
    let menu_bg = Color::from_rgb8(240, 240, 240);
    let hovered_bg = Color::from_rgb8(20, 200, 80);

    let view = || -> Element<'_, Msg> {
        dropdown(&options, None::<&String>, Msg::Select)
            .width(200.0)
            .height(30.0)
            .item_height(30.0)
            .item_padding(0.0)
            .menu_padding(0.0)
            .style(move |theme: &Theme, status: Status| {
                let mut style = <Theme as DropdownCatalog>::style(
                    theme,
                    &<Theme as DropdownCatalog>::default(),
                    status,
                );
                style.menu_background = Background::Color(menu_bg);
                style.item_hovered = Background::Color(hovered_bg);
                style.item_radius = 0.0;
                style
            })
            .into()
    };

    let mut renderer = headless_tiny_skia();
    let size = Size::new(200.0, 200.0);
    let mut clipboard = iced_luminate::iced::advanced::clipboard::Null;
    let mut messages = Vec::new();
    let click: Vec<_> = iced_test::simulator::click().collect();
    let nav: Vec<_> = [Named::ArrowDown, Named::ArrowDown]
        .into_iter()
        .flat_map(|key| iced_test::simulator::tap_key(Key::Named(key), None))
        .collect();

    // Open the dropdown and press ArrowDown twice to highlight "Beta" (row index 1).
    let mut ui = UserInterface::build(view(), size, Cache::default(), &mut renderer);
    let _ = ui.update(
        &click,
        mouse::Cursor::Available(Point::new(100.0, 15.0)),
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    let _ = ui.update(
        &[frame()],
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );
    let _ = ui.update(
        &nav,
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );

    // Rebuild the view with identical options/query while preserving widget tree/state.
    let mut ui = UserInterface::build(view(), size, ui.into_cache(), &mut renderer);
    let _ = ui.update(
        &[frame()],
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard,
        &mut messages,
    );

    renderer.reset(Rectangle::with_size(size));
    ui.draw(
        &mut renderer,
        &Theme::LIGHT,
        &renderer::Style {
            text_color: Color::BLACK,
        },
        mouse::Cursor::Unavailable,
    );
    let pixels = renderer.screenshot(
        Size::new(size.width as u32, size.height as u32),
        1.0,
        Color::TRANSPARENT,
    );
    let pixel = |x: usize, y: usize| -> [u8; 4] {
        let width = size.width as usize;
        pixels[(y * width + x) * 4..(y * width + x + 1) * 4]
            .try_into()
            .unwrap()
    };

    // Field is 30 px tall + 4 px gap -> menu starts at y = 34.
    // Row 0 ("Alpha"): y in [34, 64), Row 1 ("Beta"): y in [64, 94).
    assert_eq!(pixel(180, 49), menu_bg.into_rgba8());
    assert_eq!(
        pixel(180, 79),
        hovered_bg.into_rgba8(),
        "Beta (row 1) must still render with item_hovered after view() rebuild"
    );
}
