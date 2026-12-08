//! A `preserve-3d` layer with a backdrop filter other than
//! `none` — an identity such as `invert(0)` or `blur(0)` included — has a
//! used `transform-style` of `flat`, as Chromium draws it (an
//! interoperability decision: `backdrop-filter` is not in CSS Transforms 2
//! §7.1's grouping list, fxtf-drafts#357). Its members are drawn into its
//! plane in paint order; it still takes part, as one plane, in the 3D
//! context its parent establishes; `none` keeps it 3D.
//!
//! The scenes: a layer (`perspective(500px)`) holding a green square
//! brought 40 px towards the viewer and, painted after it, a magenta square
//! at depth 0 overlapping it. In 3D the green one is in front where they
//! overlap; flattened, the magenta one (painted last) is. Each case is
//! checked against the same layer authored `flat` (byte for byte) and
//! against the colours it must show, worked out independently: an opaque
//! square shows its colour; the backdrop, the background `c` everywhere,
//! shows `255 − c` under `invert(1)` and `c` under an identity or a blur of
//! that solid colour.
//!
//! Finding 9 (a 3D root keeps its own backdrop): the `preserve-3d` layer
//! with the backdrop filter is itself the root, so the inverted backdrop
//! around its members is checked.
//!
//! The scenes are drawn four frames each; every frame must equal the first.
//! The transitions are animated (`Motion`) both ways, `none` → `invert(1)`
//! → `none`: every frame must equal a fresh renderer drawing the frame's
//! value, flat exactly while the value is not `none`.
//!
//! The same holds for CSS `filter`. Any value other than `none`, identities
//! included, forces a used `flat` (CSS Transforms 2 §7.1 lists `filter`
//! "other than none"; Chromium and Firefox draw `filter: invert(0)` flat).
//! Each scene runs once with the list as the layer's `backdrop_filter` and
//! once as its `filter`; under `filter` the squares themselves are
//! filtered and the backdrop is the background, unfiltered.
#![cfg(feature = "tiny-skia")]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless as _;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::widget::container;
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_animate::Anim;
use iced_animate::filter::{Filter, FilterList};
use iced_animate::transform::scene::TransformStyle;
use iced_animate::values::Length;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::{FilterQuality, Renderer, layer, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const SIZE: Size = Size::new(200.0, 160.0);
const WIDTH: u32 = 200;
/// The opaque background the backdrops read.
const BACKGROUND: [u8; 3] = [200, 40, 20];
const GREEN: [u8; 3] = [20, 160, 60];
const MAGENTA: [u8; 3] = [200, 0, 200];
const BLUE: [u8; 3] = [30, 60, 220];

/// A window drawn frame by frame, 16 ms apart, its widget tree kept.
struct Window {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, SIZE, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(SIZE));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        self.renderer
            .screenshot(Size::new(WIDTH, SIZE.height as u32), 1.0, Color::WHITE)
    }
}

/// `root` drawn four frames running in one window: the last frame, after
/// checking every frame equals the first.
fn picture(
    renderer: fn() -> Renderer,
    name: &str,
    root: &dyn Fn() -> El<'static>,
    failures: &mut Vec<String>,
) -> Vec<u8> {
    let mut window = Window::new(renderer());
    let shots: Vec<Vec<u8>> = (0..4).map(|_| window.frame(root())).collect();
    for (frame, shot) in shots.iter().enumerate().skip(1) {
        let (diff, pixels, first) = worst(&shots[0], shot);
        if diff != 0 {
            failures.push(format!(
                "{name}: frame {frame} differs from the first by {diff} at {pixels} px, first at {first:?}"
            ));
        }
    }
    shots.last().cloned().unwrap_or_default()
}

fn pixel(shot: &[u8], x: u32, y: u32) -> [u8; 3] {
    let at = ((y * WIDTH + x) * 4) as usize;
    [shot[at], shot[at + 1], shot[at + 2]]
}

/// The worst channel difference between two pictures, how many pixels
/// differ, and the first such pixel.
fn worst(a: &[u8], b: &[u8]) -> (u8, usize, Option<(u32, u32)>) {
    let mut most = (0, 0, None);
    for (index, (pa, pb)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
        let diff = pa.iter().zip(pb).map(|(a, b)| a.abs_diff(*b)).max();
        let diff = diff.unwrap_or(0);
        if diff > 0 {
            most.1 += 1;
            if most.2.is_none() {
                most.2 = Some((index as u32 % WIDTH, index as u32 / WIDTH));
            }
        }
        most.0 = most.0.max(diff);
    }
    most
}

fn rgb([r, g, b]: [u8; 3]) -> Color {
    Color::from_rgb8(r, g, b)
}

fn block(width: f32, height: f32, color: Color) -> El<'static> {
    shape().width(width).height(height).fill(color).into()
}

/// `content` placed at `(x, y)`.
fn at(x: f32, y: f32, content: impl Into<El<'static>>) -> El<'static> {
    container(content)
        .padding(iced::Padding {
            top: y,
            left: x,
            right: 0.0,
            bottom: 0.0,
        })
        .into()
}

/// The window filled with [`BACKGROUND`].
fn background() -> El<'static> {
    block(SIZE.width, SIZE.height, rgb(BACKGROUND))
}

fn none() -> FilterList {
    FilterList::none()
}

fn invert(amount: f32) -> FilterList {
    FilterList::new([Filter::Invert(amount)])
}

fn blur(sigma: f32) -> FilterList {
    FilterList::new([Filter::Blur(Length::px(sigma))])
}

/// Which of the layer's properties holds the list: `backdrop-filter` or
/// `filter`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Property {
    BackdropFilter,
    Filter,
}

const PROPERTIES: [Property; 2] = [Property::BackdropFilter, Property::Filter];

/// The layer under test, 130 × 130: the green square (60 × 60 at (10, 10),
/// 40 px towards the viewer) and, painted after it, the magenta one
/// (80 × 80 at (40, 40), at depth 0). Seen through `perspective(500px)`
/// about its centre, the green one spans about (5.2, 5.2)–(70.4, 70.4).
fn squares(
    style: TransformStyle,
    filter: Anim<FilterList>,
    property: Property,
) -> iced_texture_cache::Layer<'static, (), iced::Theme, Renderer> {
    let near = layer(block(60.0, 60.0, rgb(GREEN)))
        .filter_quality(FilterQuality::Bilinear)
        .transform(TransformList::new().translate_z(40.0));
    let far = layer(block(80.0, 80.0, rgb(MAGENTA))).filter_quality(FilterQuality::Bilinear);
    let squares = layer(stack![
        block(130.0, 130.0, Color::TRANSPARENT),
        at(10.0, 10.0, near),
        at(40.0, 40.0, far),
    ])
    .filter_quality(FilterQuality::Bilinear)
    .perspective(500.0)
    .transform_style(style);
    match property {
        Property::BackdropFilter => squares.backdrop_filter(filter),
        Property::Filter => squares.filter(filter),
    }
}

/// The layer under test as the outermost 3D root, at (20, 10) over the
/// background.
fn root_scene(style: TransformStyle, filter: Anim<FilterList>, property: Property) -> El<'static> {
    layer(stack![
        background(),
        at(20.0, 10.0, squares(style, filter, property))
    ])
    .filter_quality(FilterQuality::Bilinear)
    .into()
}

/// Where [`root_scene`] is checked, in window pixels, and what each point
/// must show: the squares' overlap, each square alone, the layer's
/// backdrop alone (inside its box, off both squares), and outside it.
struct Points {
    overlap: (u32, u32),
    near: (u32, u32),
    far: (u32, u32),
    backdrop: (u32, u32),
    outside: (u32, u32),
}

const ROOT_POINTS: Points = Points {
    overlap: (75, 65),
    near: (40, 30),
    far: (120, 110),
    backdrop: (130, 25),
    outside: (5, 5),
};

/// What `filter` makes of an opaque colour where it is uniform; `None`
/// where that is not worked out here (a blur under `filter`, whose squares
/// are not uniform within its reach: only the equality with the layer
/// authored flat checks it).
fn filtered(filter: &FilterList, colour: [u8; 3]) -> Option<[u8; 3]> {
    if filter.is_identity() {
        return Some(colour);
    }
    match filter.filters() {
        [Filter::Invert(amount)] if (*amount - 1.0).abs() < f32::EPSILON => {
            Some(colour.map(|c| 255 - c))
        }
        [Filter::Blur(_)] => None,
        other => unreachable!("not modelled: {other:?}"),
    }
}

/// What a backdrop point shows: the background through the backdrop
/// filter, or as it is under `filter` (which filters the layer, not what
/// lies behind it).
fn backdrop_of(filter: &FilterList, property: Property) -> [u8; 3] {
    match property {
        // A blur of one solid colour is that colour.
        Property::BackdropFilter => filtered(filter, BACKGROUND).unwrap_or(BACKGROUND),
        Property::Filter => BACKGROUND,
    }
}

/// A square's colour as shown: through `filter` under `filter`, as it is
/// under a backdrop filter.
fn square(filter: &FilterList, property: Property, colour: [u8; 3]) -> Option<[u8; 3]> {
    match property {
        Property::BackdropFilter => Some(colour),
        Property::Filter => filtered(filter, colour),
    }
}

/// The colours a [`root_scene`] shows: flattened (the magenta square over
/// the green one) or in 3D (the green one in front).
fn check_root_colours(
    name: &str,
    shot: &[u8],
    (filter, property): (&FilterList, Property),
    flattened: bool,
    failures: &mut Vec<String>,
) {
    let points = &ROOT_POINTS;
    let front = if flattened { MAGENTA } else { GREEN };
    for (what, (x, y), want) in [
        ("overlap", points.overlap, square(filter, property, front)),
        ("near square", points.near, square(filter, property, GREEN)),
        ("far square", points.far, square(filter, property, MAGENTA)),
        (
            "backdrop (finding 9)",
            points.backdrop,
            Some(backdrop_of(filter, property)),
        ),
        ("outside", points.outside, Some(BACKGROUND)),
    ] {
        let Some(want) = want else {
            continue;
        };
        let got = pixel(shot, x, y);
        if got != want {
            failures.push(format!(
                "{name}: {what} at ({x}, {y}) is {got:?}, want {want:?}"
            ));
        }
    }
}

/// The backdrop filters that flatten a `preserve-3d` layer: identities and
/// real filters.
fn flattening() -> Vec<(&'static str, FilterList)> {
    vec![
        ("invert(1)", invert(1.0)),
        ("invert(0)", invert(0.0)),
        ("blur(0)", blur(0.0)),
        ("blur(4)", blur(4.0)),
    ]
}

/// The context root: each non-none backdrop filter flattens it (equal to
/// the same layer authored flat, the overlap magenta, its backdrop drawn);
/// `none` keeps it 3D (the control: the overlap green, unlike flat).
fn assert_a_root_flattens(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    for property in PROPERTIES {
        assert_a_root_flattens_under(renderer, property, &mut failures);
    }
    for failure in &failures {
        println!("{failure}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

fn assert_a_root_flattens_under(
    renderer: fn() -> Renderer,
    property: Property,
    failures: &mut Vec<String>,
) {
    for (label, filter) in flattening() {
        let name = format!("root, {property:?} {label}");
        let three_d = picture(
            renderer,
            &name,
            &|| root_scene(TransformStyle::Preserve3d, filter.clone().into(), property),
            failures,
        );
        let flat = picture(
            renderer,
            &name,
            &|| root_scene(TransformStyle::Flat, filter.clone().into(), property),
            failures,
        );
        let (diff, pixels, first) = worst(&three_d, &flat);
        println!(
            "{name}: preserve-3d differs from flat by {diff} at {pixels} px (first {first:?})"
        );
        if diff != 0 {
            failures.push(format!(
                "{name}: preserve-3d differs from flat by {diff} at {pixels} px, first at {first:?}"
            ));
        }
        check_root_colours(&name, &three_d, (&filter, property), true, failures);
        check_root_colours(
            &format!("{name} (flat)"),
            &flat,
            (&filter, property),
            true,
            failures,
        );
    }
    // The control: `none` keeps the context.
    let name = format!("root, {property:?} none");
    let three_d = picture(
        renderer,
        &name,
        &|| root_scene(TransformStyle::Preserve3d, none().into(), property),
        failures,
    );
    let flat = picture(
        renderer,
        &name,
        &|| root_scene(TransformStyle::Flat, none().into(), property),
        failures,
    );
    let (diff, pixels, _) = worst(&three_d, &flat);
    println!("{name}: preserve-3d differs from flat by {diff} at {pixels} px");
    if diff == 0 {
        failures.push(format!("{name}: preserve-3d draws as flat"));
    }
    check_root_colours(&name, &three_d, (&none(), property), false, failures);
    check_root_colours(
        &format!("{name} (flat)"),
        &flat,
        (&none(), property),
        true,
        failures,
    );
}

/// A context (`perspective(400px)`, `outer`) holding the layer under test,
/// 30 px towards the viewer with its own style and backdrop filter, and,
/// painted after it, a blue square at depth 0 at (110, 60) of the context.
/// The layer's magenta square reaches over the blue one (about x 110–124,
/// y 72–120 of the context): in the context's 3D order the layer is in
/// front there; drawn flat, the blue square (painted last) is.
fn nested_scene(
    outer: TransformStyle,
    inner: TransformStyle,
    filter: FilterList,
    property: Property,
) -> El<'static> {
    let inner =
        squares(inner, filter.into(), property).transform(TransformList::new().translate_z(30.0));
    let sibling = layer(block(60.0, 60.0, rgb(BLUE))).filter_quality(FilterQuality::Bilinear);
    let context = layer(stack![
        block(180.0, 150.0, Color::TRANSPARENT),
        inner,
        at(110.0, 60.0, sibling),
    ])
    .filter_quality(FilterQuality::Bilinear)
    .perspective(400.0)
    .transform_style(outer);
    layer(stack![background(), at(10.0, 5.0, context)])
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

/// Where the inner layer's magenta square and the blue square overlap, in
/// window pixels.
const NESTED_OVERLAP: (u32, u32) = (127, 100);

/// A layer inside a context: each non-none backdrop filter flattens its
/// members (equal to it authored flat) while it stays a plane of the
/// context (in front of the blue square, unlike the context drawn flat);
/// `none` keeps its members in the context (the control).
fn assert_a_nested_layer_flattens(renderer: fn() -> Renderer) {
    use TransformStyle::{Flat, Preserve3d};
    let mut failures = Vec::new();
    let mut shot = |name: &str, outer, inner, filter: &FilterList, property| {
        let filter = filter.clone();
        picture(
            renderer,
            name,
            &move || nested_scene(outer, inner, filter.clone(), property),
            &mut failures,
        )
    };
    let mut outcomes = Vec::new();
    for property in PROPERTIES {
        for (label, filter) in flattening().into_iter().chain([("none", none())]) {
            let name = format!("nested, {property:?} {label}");
            let three_d = shot(&name, Preserve3d, Preserve3d, &filter, property);
            let authored_flat = shot(&name, Preserve3d, Flat, &filter, property);
            let context_flat = shot(&name, Flat, Flat, &filter, property);
            outcomes.push((name, filter, property, three_d, authored_flat, context_flat));
        }
    }
    for (name, filter, property, three_d, authored_flat, context_flat) in outcomes {
        let (diff, pixels, first) = worst(&three_d, &authored_flat);
        println!(
            "{name}: inner preserve-3d differs from inner flat by {diff} at {pixels} px (first {first:?})"
        );
        if filter.is_none() {
            if diff == 0 {
                failures.push(format!("{name}: the inner context draws as flat"));
            }
        } else if diff != 0 {
            failures.push(format!(
                "{name}: inner preserve-3d differs from inner flat by {diff} at {pixels} px, first at {first:?}"
            ));
        }
        let (x, y) = NESTED_OVERLAP;
        for (what, shot, want) in [
            (
                "in the context",
                &three_d,
                square(&filter, property, MAGENTA),
            ),
            ("the context flat", &context_flat, Some(BLUE)),
        ] {
            let Some(want) = want else {
                continue;
            };
            let got = pixel(shot, x, y);
            if got != want {
                failures.push(format!(
                    "{name}, {what}: ({x}, {y}) is {got:?}, want {want:?}"
                ));
            }
        }
    }
    for failure in &failures {
        println!("{failure}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

/// The transitions, animated: `none` for 3 frames, then `invert(1)` (a
/// spring) for 30, then `none` again for 40. Each frame equals a fresh
/// renderer drawing the frame's value (read after it), and shows the
/// squares flattened exactly while that value is not `none`. Both
/// switches must be seen: a value other than `none` on the way in (on its
/// first moving frame), and `none` again once the spring rests (an
/// identity at rest is removed).
/// Under `filter` the squares are filtered by the frame's value, so the
/// overlap's colour is checked only at `none` (green, in 3D); the flatness
/// is checked, for both properties, by the frame equalling a fresh renderer
/// drawing the value with the layer authored `flat` exactly while the value
/// is not `none`.
fn assert_transitions_rebuild_the_context(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    for property in PROPERTIES {
        assert_transitions_under(renderer, property, &mut failures);
    }
    for failure in &failures {
        println!("{failure}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

fn assert_transitions_under(
    renderer: fn() -> Renderer,
    property: Property,
    failures: &mut Vec<String>,
) {
    let motion = iced_animate::Motion::new();
    let mut window = Window::new(renderer());
    let mut seen = Vec::new();
    for frame in 0..73 {
        let target = if (3..33).contains(&frame) {
            invert(1.0)
        } else {
            none()
        };
        let anim = motion.to(iced_animate::key!(), iced_animate::curves::QUICK, target);
        let shot = window.frame(
            motion
                .host(root_scene(
                    TransformStyle::Preserve3d,
                    anim.clone(),
                    property,
                ))
                .into(),
        );
        let value = anim.get();
        let fresh = Window::new(renderer()).frame(root_scene(
            TransformStyle::Preserve3d,
            value.clone().into(),
            property,
        ));
        let name = format!("{property:?} frame {frame} ({value:?})");
        let (diff, pixels, first) = worst(&shot, &fresh);
        if diff != 0 {
            failures.push(format!(
                "{name}: differs from a fresh renderer by {diff} at {pixels} px, first at {first:?}"
            ));
        }
        let flat = Window::new(renderer()).frame(root_scene(
            TransformStyle::Flat,
            value.clone().into(),
            property,
        ));
        let (diff, pixels, _) = worst(&shot, &flat);
        if value.is_none() == (diff == 0) {
            failures.push(format!(
                "{name}: differs from the layer authored flat by {diff} at {pixels} px"
            ));
        }
        let (x, y) = ROOT_POINTS.overlap;
        let want = if value.is_none() {
            Some(GREEN)
        } else if property == Property::BackdropFilter {
            Some(MAGENTA)
        } else {
            None
        };
        let got = pixel(&shot, x, y);
        if let Some(want) = want
            && got != want
        {
            failures.push(format!("{name}: overlap is {got:?}, want {want:?}"));
        }
        seen.push(value);
    }
    let first_on = seen.iter().position(|value| !value.is_none());
    let last_on = seen.iter().rposition(|value| !value.is_none());
    println!("{property:?} transitions: filtered from frame {first_on:?} to {last_on:?}");
    // Animation time is real time: the frame that declares `invert(1)`
    // (frame 3) has moved by however long it took when its value is read,
    // which may be nothing yet; the next frame has moved in any case.
    let entered = seen[2].is_none() && matches!(first_on, Some(3 | 4));
    if !entered {
        failures.push(format!(
            "{property:?} transition in: first filtered frame {first_on:?}, value {:?}",
            first_on.map(|i| &seen[i])
        ));
    }
    if !last_on.is_some_and(|last| (33..72).contains(&last)) {
        failures.push(format!(
            "{property:?} transition out: last filtered frame {last_on:?} (none again by frame 72)"
        ));
    }
    if !seen
        .iter()
        .any(|value| matches!(value.filters(), [Filter::Invert(a)] if *a > 0.0 && *a < 1.0))
    {
        failures.push(format!(
            "{property:?}: no frame between invert(0) and invert(1)"
        ));
    }
}

fn assert_identity_bounds_child_backdrop(renderer: fn() -> Renderer) {
    for (style, property) in [TransformStyle::Flat, TransformStyle::Preserve3d]
        .into_iter()
        .flat_map(|style| PROPERTIES.map(|property| (style, property)))
    {
        let mut window = Window::new(renderer());
        // Keep the tree across both switches so the pane's cached backdrop
        // must follow its new root each time.
        for filter in [none(), blur(0.0), none(), invert(0.0), none()] {
            let expected = if filter.is_none() { [255; 3] } else { [0; 3] };
            let pane = layer(block(40.0, 40.0, Color::TRANSPARENT)).backdrop_filter(invert(1.0));
            let parent = layer(stack![
                block(40.0, 40.0, Color::TRANSPARENT),
                block(10.0, 40.0, rgb(GREEN)),
                pane
            ]);
            let parent = match property {
                Property::BackdropFilter => parent.backdrop_filter(filter),
                Property::Filter => parent.filter(filter),
            };
            let scene =
                layer(stack![block(100.0, 60.0, Color::BLACK), parent]).transform_style(style);
            let shot = window.frame(scene.into());
            assert_eq!(pixel(&shot, 20, 20), expected, "{style:?} {property:?}");
            assert_eq!(pixel(&shot, 5, 20), GREEN.map(|c| 255 - c));
        }
    }
}

fn assert_alternating_filter_restores_3d(renderer: fn() -> Renderer) {
    let curve = iced_animate::Curve::ease(iced_animate::TimingFunction::Linear, Duration::from_millis(100))
        .repeat(iced_animate::Repeat::times(2).alternate());
    for property in PROPERTIES {
        let mut window = Window::new(renderer());
        let motion = iced_animate::Motion::new();
        let mut clock = iced_animate::testing::FrameClock::new(&motion);
        let key = iced_animate::key!();
        let _ = motion.to(key, &curve, none());
        let handle = motion.to(key, &curve, invert(0.0));
        for (frames, expected) in [(0, GREEN), (3, MAGENTA), (20, GREEN)] {
            let _ = clock.run(frames);
            let shot = window.frame(root_scene(
                TransformStyle::Preserve3d,
                handle.clone(),
                property,
            ));
            let (x, y) = ROOT_POINTS.overlap;
            assert_eq!(
                pixel(&shot, x, y),
                expected,
                "{property:?} after {frames} frames"
            );
        }
    }
}

#[test]
fn alternating_identity_filter_restores_the_preserve_3d_context() {
    assert_alternating_filter_restores_3d(headless_tiny_skia);
}

#[test]
fn an_authored_identity_bounds_its_childs_backdrop() {
    assert_identity_bounds_child_backdrop(headless_tiny_skia);
}

#[test]
fn an_authored_identity_bounds_the_captured_backdrop_prefix() {
    assert_identity_bounds_child_backdrop(headless_tiny_skia);
}

#[test]
fn a_root_with_a_backdrop_filter_is_flattened() {
    assert_a_root_flattens(headless_tiny_skia);
}

#[test]
fn a_nested_layer_with_a_backdrop_filter_is_flattened() {
    assert_a_nested_layer_flattens(headless_tiny_skia);
}

#[test]
fn switching_the_backdrop_filter_rebuilds_the_context() {
    assert_transitions_rebuild_the_context(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    /// Tests here whose GPU renderer uses more than the default video memory.
    const GPU_MIB: &[(&str, u64)] = &[];

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 160, || {
            iced_test::futures::futures::executor::block_on(
                <Renderer as iced::advanced::renderer::Headless>::new(
                    iced::Font::DEFAULT,
                    iced::Pixels(16.0),
                    Some("wgpu"),
                ),
            )
        })
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_alternating_identity_filter_restores_the_preserve_3d_context() {
        assert_alternating_filter_restores_3d(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_an_authored_identity_bounds_its_childs_backdrop() {
        assert_identity_bounds_child_backdrop(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_a_root_with_a_backdrop_filter_is_flattened() {
        assert_a_root_flattens(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_a_nested_layer_with_a_backdrop_filter_is_flattened() {
        assert_a_nested_layer_flattens(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_switching_the_backdrop_filter_rebuilds_the_context() {
        assert_transitions_rebuild_the_context(headless_wgpu);
    }
}
