//! Culled traversal (round P): a layer whose content reports how it draws
//! finds its members without drawing what is out of view, and draws exactly
//! what a full traversal draws — first frame, scrolling, transformed
//! overflow, members joining and leaving — on both backends. Pixels are
//! compared with the same scene drawn with culling off
//! (`testing::cull_members(false)`); the work is counted (canvas
//! generations, text draws, widget draws, culled passes, fallbacks).
//!
//! The counters and settings are the drawing thread's (see `testing`), so
//! the tests run in parallel.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

mod digest;

use std::cell::RefCell;
use std::time::Duration;

use iced::advanced::layout::{self, Layout};
use iced::advanced::renderer::{self, Headless};
use iced::advanced::widget::{Operation, Tree};
use iced::advanced::{Clipboard, Renderer as _, Shell, Widget, clipboard};
use iced::time::Instant;
use iced::widget::{canvas, space, text};
use iced::{Color, Degrees, Event, Length, Padding, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::report::{self, ChildReport, DrawReport, DrawReporting};
use iced_texture_cache::testing::{
    DiscoveryCounts, cull_members, derived_textures, discovery_counts, force_tiles,
    headless_tiny_skia, holds_texture, reset_discovery_counts, snapshot_counts,
};
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::{Renderer, TextureCache, stack};

/// A layer whose content is trusted to report how it draws: culled
/// discovery allowed (`Layer::culled_discovery`), as every layer in these
/// tests is.
fn layer<'a>(content: impl Into<El<'a>>) -> iced_texture_cache::Layer<'a, ()> {
    iced_texture_cache::layer(content).culled_discovery(true)
}

type El<'a> = iced_texture_cache::Element<'a, ()>;

thread_local! {
    /// Geometry generations on this test's thread.
    static GENERATED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const GREEN: Color = Color::from_rgb(0.0, 0.8, 0.0);
const ORANGE: Color = Color::from_rgb(1.0, 0.6, 0.0);
const SIZE: Size = Size::new(200.0, 100.0);

fn set_up() {
    force_tiles(false);
    cull_members(true);
}

/// A canvas that counts its geometry's generation.
struct Generated(Color);

impl canvas::Program<(), iced::Theme, Renderer> for Generated {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        GENERATED.with(|count| count.set(count.get() + 1));
        let mut frame = canvas::Frame::new(renderer, bounds.size());
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), self.0);
        vec![frame.into_geometry()]
    }
}

fn generated() -> usize {
    GENERATED.with(|count| count.replace(0))
}

fn solid(colour: Color, width: f32, height: f32) -> El<'static> {
    iced_texture_cache::container(space())
        .width(width)
        .height(height)
        .style(move |_| iced::widget::container::Style::default().background(colour))
        .into()
}

/// Row `i` of a tall list: a box and a line of text, 50 px — content a
/// display list keeps, so a live layer stays live.
fn cell(i: usize) -> El<'static> {
    iced_texture_cache::row![
        solid(if i.is_multiple_of(2) { RED } else { BLUE }, 100.0, 50.0),
        text(format!("row {i}")).size(10),
    ]
    .into()
}

/// Row `i` with a counted canvas instead of the box: content only a texture
/// holds (a tiled layer here).
fn canvas_cell(i: usize) -> El<'static> {
    iced_texture_cache::row![
        canvas(Generated(if i.is_multiple_of(2) { RED } else { BLUE }))
            .width(100.0)
            .height(50.0),
        text(format!("row {i}")).size(10),
    ]
    .into()
}

fn hidden() -> iced_texture_cache::scrollable::Direction {
    iced_texture_cache::scrollable::Direction::Vertical(
        iced_texture_cache::scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0),
    )
}

/// A window drawing frames headlessly, with events.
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
        self.frame_with(root, &[], mouse::Cursor::Unavailable)
    }

    fn frame_with(&mut self, root: El<'_>, events: &[Event], cursor: mouse::Cursor) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, SIZE, cache, &mut self.renderer);
        let mut all = events.to_vec();
        all.push(Event::Window(window::Event::RedrawRequested(self.now)));
        let _ = ui.update(
            &all,
            cursor,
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
            cursor,
        );
        self.cache = Some(ui.into_cache());
        crate::digest::note(self.renderer.screenshot(
            Size::new(SIZE.width as u32, SIZE.height as u32),
            1.0,
            Color::WHITE,
        ))
    }
}

fn headless_wgpu() -> Renderer {
    iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
        iced::Font::DEFAULT,
        iced::Pixels(16.0),
        Some("wgpu"),
    ))
    .expect("a GPU adapter is available")
}

fn pixel(shot: &[u8], x: usize, y: usize) -> [u8; 3] {
    let at = (y * SIZE.width as usize + x) * 4;
    [shot[at], shot[at + 1], shot[at + 2]]
}

fn is(colour: [u8; 3], want: Color) -> bool {
    let want = [want.r, want.g, want.b].map(|c| (c * 255.0).round() as u8);
    colour.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 40)
}

/// The bounds of the pixels that differ: (x0, y0, x1, y1).
fn where_differing(a: &[u8], b: &[u8]) -> Option<(usize, usize, usize, usize)> {
    let width = SIZE.width as usize;
    a.chunks(4)
        .zip(b.chunks(4))
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| (i % width, i / width))
        .fold(None, |bounds, (x, y)| match bounds {
            None => Some((x, y, x, y)),
            Some((x0, y0, x1, y1)) => Some((x0.min(x), y0.min(y), x1.max(x), y1.max(y))),
        })
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count()
}

/// One frame's work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Work {
    canvases: usize,
    counts: DiscoveryCounts,
}

/// Draws `frames` of `scene` (frame `i` gets the events of `events(i)`),
/// culling on or off; the shots and each frame's work.
fn run(
    renderer: fn() -> Renderer,
    culling: bool,
    frames: usize,
    scene: &dyn Fn(usize) -> El<'static>,
    events: &dyn Fn(usize) -> (Vec<Event>, mouse::Cursor),
) -> (Vec<Vec<u8>>, Vec<Work>) {
    cull_members(culling);
    let mut window = Window::new(renderer());
    let mut shots = Vec::new();
    let mut work = Vec::new();
    for i in 0..frames {
        let (events, cursor) = events(i);
        let _ = generated();
        reset_discovery_counts();
        shots.push(window.frame_with(scene(i), &events, cursor));
        work.push(Work {
            canvases: generated(),
            counts: discovery_counts(),
        });
    }
    cull_members(true);
    (shots, work)
}

fn no_events(_: usize) -> (Vec<Event>, mouse::Cursor) {
    (Vec::new(), mouse::Cursor::Unavailable)
}

/// Culled and full runs of `scene`: every frame equal; the work of each.
fn compare(
    name: &str,
    renderer: fn() -> Renderer,
    frames: usize,
    scene: &dyn Fn(usize) -> El<'static>,
    events: &dyn Fn(usize) -> (Vec<Event>, mouse::Cursor),
) -> (Vec<Vec<u8>>, Vec<Work>, Vec<Work>) {
    let (culled, culled_work) = run(renderer, true, frames, scene, events);
    let (full, full_work) = run(renderer, false, frames, scene, events);
    for (frame, (a, b)) in culled.iter().zip(&full).enumerate() {
        assert_eq!(
            differing(a, b),
            0,
            "{name}: frame {frame} differs from a full traversal (culled {:?}, full {:?})",
            culled_work[frame],
            full_work[frame]
        );
    }
    (culled, culled_work, full_work)
}

/// Forty rows in a column, 2 000 px tall, in a layer inside a scrollable
/// 100 px tall, in a layer: the shape of `review.rs`'s culling case, built
/// from luminate's containers.
fn tall(live: bool, member: Option<(usize, Vector)>) -> El<'static> {
    let mut rows: Vec<El<'static>> = (0..40)
        .map(|i| if live { cell(i) } else { canvas_cell(i) })
        .collect();
    if let Some((at, by)) = member {
        rows[at] = iced_texture_cache::row![
            layer(solid(ORANGE, 60.0, 40.0)).translate(by),
            text(format!("row {at}")).size(10),
        ]
        .height(50.0)
        .into();
    }
    let column = iced_texture_cache::column(rows);
    layer(stack![
        solid(GREEN, 200.0, 100.0),
        iced_texture_cache::scrollable(layer(column).live_at_rest(live))
            .direction(hidden())
            .height(100.0),
    ])
    .into()
}

// 1. An eligible path draws nothing out of view on its first frame.

fn assert_an_eligible_path_draws_nothing_out_of_view(renderer: fn() -> Renderer) {
    set_up();
    // Live: the content kept as a display list, captured for what is in
    // view. Three rows touch the 100 px in view (grown by its margin).
    let (_, culled, full) = compare("live", renderer, 4, &|_| tall(true, None), &no_events);
    eprintln!(
        "CULLING live: first frame culled {} text draws, full {}; at rest {:?}",
        culled[0].counts.text_draws,
        full[0].counts.text_draws,
        culled[1..]
            .iter()
            .map(|w| w.counts.text_draws)
            .collect::<Vec<_>>()
    );
    assert!(culled[0].counts.text_draws <= 4, "live: {:?}", culled[0]);
    assert!(full[0].counts.text_draws >= 40, "live, full: {:?}", full[0]);
    assert!(culled[0].counts.culled_passes >= 1, "live: {:?}", culled[0]);
    assert_eq!(culled[0].counts.fallbacks, 0, "live: {:?}", culled[0]);
    assert_eq!(culled[0].counts.unknown, 0, "live: {:?}", culled[0]);
    assert!(
        culled[1..].iter().all(|w| w.counts.text_draws == 0),
        "live: at rest"
    );
    // Tiled: canvases, which only a texture holds. The pass that finds the
    // members draws three rows; the tiles in view are recorded whole (a
    // tile is 1 024 texels: rows 0 to 20).
    force_tiles(true);
    let (_, culled, full) = compare("tiled", renderer, 4, &|_| tall(false, None), &no_events);
    force_tiles(false);
    eprintln!(
        "CULLING tiled: first frame culled {} canvases, full {}; at rest {:?}",
        culled[0].canvases,
        full[0].canvases,
        culled[1..].iter().map(|w| w.canvases).collect::<Vec<_>>()
    );
    let membership = full[0].canvases - culled[0].canvases;
    assert!(
        membership >= 37,
        "tiled: the culled first frame saved {membership} canvases"
    );
    assert!(
        culled[0].counts.culled_passes >= 1,
        "tiled: {:?}",
        culled[0]
    );
    assert_eq!(culled[0].counts.fallbacks, 0, "tiled: {:?}", culled[0]);
    assert!(
        culled[1..].iter().all(|w| w.canvases == 0),
        "tiled: at rest"
    );
}

// 2. A member laid out out of view and moved into view by its transform is
// drawn; the cost of a member far from where it shows.

fn assert_an_offscreen_member_moved_into_view_is_drawn(renderer: fn() -> Renderer) {
    set_up();
    let mut costs = Vec::new();
    for at in [4_usize, 20, 36] {
        let by = Vector::new(10.0, -(at as f32) * 50.0 + 10.0);
        let (shots, culled, full) = compare(
            "offscreen member",
            renderer,
            3,
            &|_| tall(true, Some((at, by))),
            &no_events,
        );
        let shown = pixel(&shots[0], 30, 25);
        assert!(is(shown, ORANGE), "row {at}: the member shows {shown:?}");
        assert_eq!(culled[0].counts.fallbacks, 0);
        costs.push((at, culled[0].counts.text_draws, full[0].counts.text_draws));
    }
    // The way to a member far from where it shows widens the pass by every
    // row between: the cost approaches a full traversal's.
    eprintln!("CULLING far member (row, text draws culled, text draws full): {costs:?}");
    assert!(costs[0].1 < costs[2].1, "{costs:?}");
    assert!(costs[2].1 * 10 >= costs[2].2 * 8, "{costs:?}");
}

// 3. Transformed overflow beneath each unknown wrapper: a full traversal,
// counted, and pixels equal to it.

/// A wrapper that hides itself — tree, state and `operate` forwarded to its
/// content, as iced's `pin` and `themer` do — and clips its content with a
/// plain layer: invisible to any walk, caught by the check.
struct Hidden<'a>(El<'a>);

impl Widget<(), iced::Theme, Renderer> for Hidden<'_> {
    fn tag(&self) -> iced::advanced::widget::tree::Tag {
        self.0.as_widget().tag()
    }
    fn state(&self) -> iced::advanced::widget::tree::State {
        self.0.as_widget().state()
    }
    fn children(&self) -> Vec<Tree> {
        self.0.as_widget().children()
    }
    fn diff(&self, tree: &mut Tree) {
        self.0.as_widget().diff(tree);
    }
    fn size(&self) -> Size<Length> {
        self.0.as_widget().size()
    }
    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        self.0.as_widget_mut().layout(tree, renderer, limits)
    }
    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        self.0
            .as_widget_mut()
            .operate(tree, layout, renderer, operation);
    }
    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &iced::Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        renderer.with_layer(layout.bounds(), |renderer| {
            self.0
                .as_widget()
                .draw(tree, renderer, theme, style, layout, cursor, viewport);
        });
    }
}

/// A member turned and pushed past the box it is laid out in.
fn turned_member() -> El<'static> {
    layer(solid(ORANGE, 30.0, 30.0))
        .transform(
            TransformList::new()
                .translate(40.0, 30.0)
                .rotate(Degrees(30.0)),
        )
        .into()
}

/// The rows above, then `wrapper` around the turned member, in a tall list
/// in a live layer in a scrollable.
fn under(wrapper: &dyn Fn(El<'static>) -> El<'static>) -> El<'static> {
    let mut rows: Vec<El<'static>> = (0..10).map(cell).collect();
    rows.insert(
        1,
        iced_texture_cache::container(wrapper(turned_member()))
            .width(60.0)
            .height(40.0)
            .into(),
    );
    layer(stack![
        solid(GREEN, 200.0, 100.0),
        iced_texture_cache::scrollable(layer(iced_texture_cache::column(rows)).live_at_rest(true))
            .direction(hidden())
            .height(100.0),
    ])
    .into()
}

type Wrap = fn(El<'static>) -> El<'static>;

#[allow(clippy::too_many_lines)] // one wrapper after another
fn assert_unknown_wrappers_fall_back(renderer: fn() -> Renderer) {
    set_up();
    let stock: [(&str, Wrap); 9] = [
        ("stock column", |c| iced::widget::column![c].into()),
        ("stock row", |c| iced::widget::row![c].into()),
        ("stock container", |c| iced::widget::container(c).into()),
        ("stock scrollable", |c| iced::widget::scrollable(c).into()),
        ("stock button", |c| {
            iced::widget::button(c).clip(true).into()
        }),
        ("stock stack", |c| iced::widget::stack![space(), c].into()),
        ("stock keyed column", |c| {
            iced::widget::keyed_column([(0, c)]).into()
        }),
        ("stock tooltip", |c| {
            iced::widget::tooltip(c, text("tip"), iced::widget::tooltip::Position::Top).into()
        }),
        ("stock grid", |c| iced::widget::grid([c]).into()),
    ];
    for (name, wrap) in stock {
        let (_, culled, _) = compare(name, renderer, 3, &|_| under(&wrap), &no_events);
        assert!(culled[0].counts.unknown >= 1, "{name}: {:?}", culled[0]);
        assert_eq!(culled[0].counts.culled_passes, 0, "{name}: {:?}", culled[0]);
    }
    // A pane grid (one pane holding the member): unknown too.
    let state: &'static iced::widget::pane_grid::State<()> =
        Box::leak(Box::new(iced::widget::pane_grid::State::new(()).0));
    let (_, culled, _) = compare(
        "stock pane grid",
        renderer,
        3,
        &|_| {
            under(&|c| {
                let member = RefCell::new(Some(c));
                iced::widget::pane_grid(state, move |_, (), _| {
                    iced::widget::pane_grid::Content::new(
                        member.borrow_mut().take().unwrap_or_else(|| space().into()),
                    )
                })
                .into()
            })
        },
        &no_events,
    );
    assert!(culled[0].counts.unknown >= 1, "pane grid: {:?}", culled[0]);
    assert_eq!(
        culled[0].counts.culled_passes, 0,
        "pane grid: {:?}",
        culled[0]
    );
    // Invisible to the walk: the check finds the clip at the member.
    let (_, culled, _) = compare(
        "hidden clipping wrapper",
        renderer,
        3,
        &|_| under(&|c| El::new(Hidden(c))),
        &no_events,
    );
    assert!(culled[0].counts.fallbacks >= 1, "hidden: {:?}", culled[0]);
    // A hidden wrapper that does nothing is nothing: culled, sound.
    let (_, culled, _) = compare(
        "mouse area",
        renderer,
        3,
        &|_| under(&|c| iced::widget::mouse_area(c).into()),
        &no_events,
    );
    assert!(
        culled[0].counts.culled_passes >= 1,
        "mouse area: {:?}",
        culled[0]
    );
    assert_eq!(culled[0].counts.fallbacks, 0, "mouse area: {:?}", culled[0]);
    // iced's `hover` and `float` are hidden too (they hand `operate` to
    // their children, no traversal of their own): at rest neither opens a
    // layer nor translates around the member, so the pass is sound. (`hover`
    // opens a plain layer around its top while hovered, which the check
    // would find; `float` floats in an overlay, outside any layer's pass.)
    let hidden_stock: [(&str, Wrap); 2] = [
        ("hover", |c| iced::widget::hover(c, text("top"))),
        ("float", |c| iced::widget::float(c).into()),
    ];
    for (name, wrap) in hidden_stock {
        let (_, culled, _) = compare(name, renderer, 3, &|_| under(&wrap), &no_events);
        assert_eq!(culled[0].counts.fallbacks, 0, "{name}: {:?}", culled[0]);
        assert_eq!(culled[0].counts.unknown, 0, "{name}: {:?}", culled[0]);
    }
    // Luminate's own containers around the same member: culled, sound.
    let own: [(&str, Wrap); 6] = [
        ("column", |c| iced_texture_cache::column![c].into()),
        ("container clip", |c| {
            iced_texture_cache::container(c).clip(true).into()
        }),
        ("button clip", |c| {
            iced_texture_cache::button(c).clip(true).into()
        }),
        ("scrollable", |c| iced_texture_cache::scrollable(c).into()),
        ("grid", |c| iced_texture_cache::grid([c]).into()),
        ("keyed column", |c| {
            iced_texture_cache::keyed::column([(0, c)]).into()
        }),
    ];
    for (name, wrap) in own {
        let (_, culled, _) = compare(name, renderer, 3, &|_| under(&wrap), &no_events);
        assert!(
            culled[0].counts.culled_passes >= 1,
            "{name}: {:?}",
            culled[0]
        );
        assert_eq!(culled[0].counts.fallbacks, 0, "{name}: {:?}", culled[0]);
        assert_eq!(culled[0].counts.unknown, 0, "{name}: {:?}", culled[0]);
    }
}

// 4. A custom widget that opts in through the trait, and the wrapper.

/// A custom container: one child, its viewport cut to its bounds, through
/// the trait when `reports`.
struct Panel<'a> {
    content: El<'a>,
    reports: bool,
}

impl DrawReporting<Renderer> for Panel<'_> {
    fn draw_report(&self, _tree: &Tree, layout: Layout<'_>) -> DrawReport {
        DrawReport::new().child(ChildReport::new().narrowed_to(layout.bounds()))
    }

    fn operate_child(
        &mut self,
        _index: usize,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        self.content
            .as_widget_mut()
            .operate(&mut tree.children[0], layout, renderer, operation);
    }
}

impl Widget<(), iced::Theme, Renderer> for Panel<'_> {
    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }
    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(std::slice::from_ref(&self.content));
    }
    fn size(&self) -> Size<Length> {
        self.content.as_widget().size()
    }
    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        self.content
            .as_widget_mut()
            .layout(&mut tree.children[0], renderer, limits)
    }
    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        if self.reports {
            report::operate(self, tree, layout, renderer, operation);
        } else {
            operation.container(None, layout.bounds());
            operation.traverse(&mut |operation| {
                self.content.as_widget_mut().operate(
                    &mut tree.children[0],
                    layout,
                    renderer,
                    operation,
                );
            });
        }
    }
    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &iced::Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        report::hand(
            renderer,
            viewport,
            |viewport| bounds.intersection(viewport),
            |renderer, viewport| {
                self.content.as_widget().draw(
                    &tree.children[0],
                    renderer,
                    theme,
                    style,
                    layout,
                    cursor,
                    viewport,
                );
            },
        );
    }
}

fn panel_list(reports: bool) -> El<'static> {
    let column = iced_texture_cache::column((0..40).map(cell));
    layer(stack![
        solid(GREEN, 200.0, 100.0),
        iced_texture_cache::scrollable(
            layer(El::new(Panel {
                content: column.into(),
                reports,
            }))
            .live_at_rest(true)
        )
        .direction(hidden())
        .height(100.0),
    ])
    .into()
}

fn assert_custom_widgets_opt_in(renderer: fn() -> Renderer) {
    set_up();
    let (_, opted, _) = compare(
        "panel reporting",
        renderer,
        3,
        &|_| panel_list(true),
        &no_events,
    );
    let (_, unknown, _) = compare(
        "panel silent",
        renderer,
        3,
        &|_| panel_list(false),
        &no_events,
    );
    eprintln!(
        "CULLING custom panel: reporting {} text draws, silent {}",
        opted[0].counts.text_draws, unknown[0].counts.text_draws
    );
    assert!(
        opted[0].counts.culled_passes >= 1 && opted[0].counts.fallbacks == 0,
        "{:?}",
        opted[0]
    );
    assert!(
        opted[0].counts.text_draws + 30 <= unknown[0].counts.text_draws,
        "{opted:?} {unknown:?}"
    );
    assert!(unknown[0].counts.unknown >= 1, "{:?}", unknown[0]);
    // The wrapper, each behaviour it reports.
    let wrapped: [(&str, Wrap); 3] = [
        ("reported clip", |c| report::reported(c).clip(true).into()),
        ("reported translate", |c| {
            report::reported(c).translate(Vector::new(5.0, 3.0)).into()
        }),
        ("reported unchanged", |c| {
            report::reported(c).forwards_unchanged().into()
        }),
    ];
    for (name, wrap) in wrapped {
        let (_, culled, _) = compare(name, renderer, 3, &|_| under(&wrap), &no_events);
        assert!(
            culled[0].counts.culled_passes >= 1,
            "{name}: {:?}",
            culled[0]
        );
        assert_eq!(culled[0].counts.fallbacks, 0, "{name}: {:?}", culled[0]);
        assert_eq!(culled[0].counts.unknown, 0, "{name}: {:?}", culled[0]);
    }
}

// 5. Layout, structure, scroll and the explicit hook: found again, equal to
// a full traversal frame by frame.

#[allow(clippy::too_many_lines)] // one case after another, read top to bottom
fn assert_changes_are_found_again(renderer: fn() -> Renderer) {
    set_up();
    // Layout: the member's row moves up into view at frame 2.
    let (shots, _, _) = compare(
        "layout",
        renderer,
        4,
        &|frame| {
            tall(
                true,
                Some((if frame < 2 { 30 } else { 1 }, Vector::new(10.0, 0.0))),
            )
        },
        &no_events,
    );
    assert!(
        is(pixel(&shots[3], 30, 70), ORANGE),
        "layout: {:?}",
        pixel(&shots[3], 30, 70)
    );
    // Structure: a member joins in view at frame 2, and leaves at frame 3.
    let (shots, _, _) = compare(
        "structure",
        renderer,
        5,
        &|frame| {
            tall(
                true,
                (frame == 2 || frame == 4).then_some((0, Vector::new(10.0, 5.0))),
            )
        },
        &no_events,
    );
    assert!(is(pixel(&shots[2], 30, 25), ORANGE), "structure: joins");
    assert!(!is(pixel(&shots[3], 30, 25), ORANGE), "structure: leaves");
    // Scroll: the wheel brings row 10 (the member) into view.
    let cursor = mouse::Cursor::Available(Point::new(50.0, 50.0));
    let (shots, culled, _) = compare(
        "scroll",
        renderer,
        4,
        &|_| tall(true, Some((10, Vector::new(10.0, 0.0)))),
        &|frame| {
            if frame == 1 {
                (
                    vec![Event::Mouse(mouse::Event::WheelScrolled {
                        delta: mouse::ScrollDelta::Pixels { x: 0.0, y: -500.0 },
                    })],
                    cursor,
                )
            } else {
                (Vec::new(), cursor)
            }
        },
    );
    assert!(
        is(pixel(&shots[3], 30, 25), ORANGE),
        "scroll: {:?}",
        pixel(&shots[3], 30, 25)
    );
    assert!(
        culled[1..].iter().any(|w| w.counts.culled_passes >= 1),
        "scroll: {culled:?}"
    );
    // The view moves past what a live layer captured (an outer scroll, which
    // invalidates nothing inside): its content is captured again.
    let outer = || -> El<'static> {
        layer(
            iced_texture_cache::scrollable(
                layer(iced_texture_cache::column((0..40).map(cell))).live_at_rest(true),
            )
            .direction(hidden())
            .height(100.0),
        )
        .into()
    };
    let cursor = mouse::Cursor::Available(Point::new(50.0, 50.0));
    let (shots, _, _) = compare("outer scroll", renderer, 4, &|_| outer(), &|frame| {
        if frame == 1 {
            (
                vec![Event::Mouse(mouse::Event::WheelScrolled {
                    delta: mouse::ScrollDelta::Pixels { x: 0.0, y: -300.0 },
                })],
                cursor,
            )
        } else {
            (Vec::new(), cursor)
        }
    });
    // Row 7 (blue) at 350–400 now shows at 50–100.
    assert!(
        is(pixel(&shots[3], 20, 75), BLUE),
        "outer scroll: {:?}",
        pixel(&shots[3], 20, 75)
    );
    // The hook: a generation change alone finds the members again.
    let (_, culled, _) = compare(
        "generation",
        renderer,
        4,
        &|frame| {
            let rows = iced_texture_cache::column((0..40).map(cell));
            layer(stack![
                solid(GREEN, 200.0, 100.0),
                iced_texture_cache::scrollable(
                    layer(report::reported(rows).generation(u64::from(frame >= 2)))
                        .live_at_rest(true)
                )
                .direction(hidden())
                .height(100.0),
            ])
            .into()
        },
        &no_events,
    );
    assert_eq!(
        culled[1].counts.culled_passes, 0,
        "generation: at rest {:?}",
        culled[1]
    );
    assert!(
        culled[2].counts.culled_passes >= 1,
        "generation: bumped {:?}",
        culled[2]
    );
}

// 5b. Changes nothing but the refresh catches, at frame 3 (after the
// first frames' own strategy changes): a culled, retained window against a
// fresh build drawn in full, frame by frame.

/// Each frame of `scene` from a retained window with culling on, against
/// a fresh window (new caches) drawn with culling off: the scene alone when
/// it needs no events, else every frame so far replayed (scroll state comes
/// from the events). The reference is built with `scene(frame, true)`: a
/// scene whose layers ignore events for the retained window lets them
/// react in the reference, so that the reference is the full, correct
/// picture.
fn compare_fresh(
    name: &str,
    renderer: fn() -> Renderer,
    frames: usize,
    scene: &dyn Fn(usize, bool) -> El<'static>,
    events: &dyn Fn(usize) -> (Vec<Event>, mouse::Cursor),
    replay: bool,
) -> (Vec<Vec<u8>>, Vec<Work>) {
    cull_members(true);
    let mut window = Window::new(renderer());
    let mut shots = Vec::new();
    let mut work = Vec::new();
    for frame in 0..frames {
        let (now, cursor) = events(frame);
        reset_discovery_counts();
        let shot = window.frame_with(scene(frame, false), &now, cursor);
        work.push(Work {
            canvases: generated(),
            counts: discovery_counts(),
        });
        cull_members(false);
        let mut fresh = Window::new(renderer());
        let mut reference = Vec::new();
        for earlier in if replay { 0..=frame } else { frame..=frame } {
            let (then, cursor) = events(earlier);
            let then = if replay { then } else { Vec::new() };
            reference = fresh.frame_with(scene(earlier, true), &then, cursor);
        }
        cull_members(true);
        if let Ok(dir) = std::env::var("CULLING_DUMP")
            && differing(&shot, &reference) != 0
        {
            let _ = std::fs::write(format!("{dir}/{name}-{frame}-culled.rgba"), &shot);
            let _ = std::fs::write(format!("{dir}/{name}-{frame}-fresh.rgba"), &reference);
        }
        assert_eq!(
            differing(&shot, &reference),
            0,
            "{name}: frame {frame} differs from a fresh build drawn in full, in {:?} ({:?})",
            where_differing(&shot, &reference),
            work[frame]
        );
        shots.push(shot);
    }
    (shots, work)
}

/// A tall live list (a layer in a scrollable 100 px tall, in a root layer
/// that does not invalidate itself on events, so that no older mechanism
/// redraws the list), `content` at its top: the list draws culled.
fn live_list(top: El<'static>, rows_from: usize, reference: bool) -> El<'static> {
    let mut rows = vec![top];
    rows.extend((rows_from..40).map(cell));
    layer(
        iced_texture_cache::scrollable(
            layer(iced_texture_cache::column(rows).height(2000.0))
                .live_at_rest(true)
                .auto_invalidate(reference),
        )
        .direction(hidden())
        .height(100.0),
    )
    .auto_invalidate(reference)
    .into()
}

fn wheel_at(at: usize, y: f32, cursor: Point) -> impl Fn(usize) -> (Vec<Event>, mouse::Cursor) {
    move |frame| {
        let cursor = mouse::Cursor::Available(cursor);
        if frame == at {
            (
                vec![Event::Mouse(mouse::Event::WheelScrolled {
                    delta: mouse::ScrollDelta::Pixels { x: 0.0, y },
                })],
                cursor,
            )
        } else {
            (Vec::new(), cursor)
        }
    }
}

fn assert_refresh_layout(renderer: fn() -> Renderer) {
    set_up();
    // Layout: row 0 grows at frame 3; the rows below and a member move down
    // 30 px. No widget is new, no member's composite or size changes, and
    // nothing is invalidated: only the walk sees the layout change.
    let (shots, work) = compare_fresh(
        "layout",
        renderer,
        6,
        &|frame, reference| {
            let top: El<'static> = iced_texture_cache::column![
                solid(GREEN, 100.0, if frame < 3 { 20.0 } else { 50.0 }),
                layer(solid(ORANGE, 40.0, 20.0)),
            ]
            .into();
            live_list(top, 1, reference)
        },
        &no_events,
        false,
    );
    assert!(
        is(pixel(&shots[5], 20, 60), ORANGE),
        "layout: {:?}",
        pixel(&shots[5], 20, 60)
    );
    assert!(work[3].counts.culled_passes >= 1, "layout: {:?}", work[3]);
}

fn assert_refresh_scroll(renderer: fn() -> Renderer) {
    set_up();
    // Scroll: a scrollable inside a live layer jumps to its end at frame 3
    // (anchored at the bottom: no event, nothing invalidated); only the
    // scroll offset it reports tells the layer.
    let (shots, work) = compare_fresh(
        "scroll",
        renderer,
        6,
        &|frame, reference| {
            let inner = iced_texture_cache::scrollable(iced_texture_cache::column(
                (0..20).map(|i| cell(i + 1)),
            ))
            .direction(hidden())
            .height(80.0);
            let inner = if frame < 3 {
                inner
            } else {
                inner.anchor_bottom()
            };
            live_list(inner.into(), 3, reference)
        },
        &no_events,
        false,
    );
    // The inner list moved: its end shows (equal to the fresh build, above).
    assert!(differing(&shots[2], &shots[5]) > 0, "scroll: nothing moved");
    assert!(work[3].counts.culled_passes >= 1, "scroll: {:?}", work[3]);
}

fn assert_refresh_outer_scroll(renderer: fn() -> Renderer) {
    set_up();
    // Outer scroll: the scrollable in the root layer scrolls at frame 3 (the
    // root does not invalidate itself on events): only the root's walk sees
    // the offset, and finds the live list again where it now is.
    let (shots, work) = compare_fresh(
        "outer scroll",
        renderer,
        6,
        &|_, reference| -> El<'static> {
            layer(
                iced_texture_cache::scrollable(
                    layer(iced_texture_cache::column((0..40).map(cell))).live_at_rest(true),
                )
                .direction(hidden())
                .height(100.0),
            )
            .auto_invalidate(reference)
            .into()
        },
        &wheel_at(3, -300.0, Point::new(50.0, 50.0)),
        true,
    );
    assert!(
        is(pixel(&shots[5], 20, 75), BLUE),
        "outer scroll: {:?}",
        pixel(&shots[5], 20, 75)
    );
    assert!(
        work[3].counts.culled_passes >= 1,
        "outer scroll: {:?}",
        work[3]
    );
}

fn assert_refresh_coverage(renderer: fn() -> Renderer) {
    set_up();
    // Coverage: the root layer is moved up 300 px at frame 3, which brings
    // rows 6–8 of a live member into view. Nothing is drawn again (a move
    // re-composites): only the visible region leaving what the member's
    // list covered tells it to capture again.
    let (shots, work) = compare_fresh(
        "coverage",
        renderer,
        6,
        &|frame, _| -> El<'static> {
            // In a scrollable, so that the layers' boxes are the list's
            // 2 000 px, not the window's 100.
            let root =
                layer(layer(iced_texture_cache::column((0..40).map(cell))).live_at_rest(true))
                    .translate(Vector::new(0.0, if frame < 3 { 0.0 } else { -300.0 }));
            iced_texture_cache::scrollable(root)
                .direction(hidden())
                .height(100.0)
                .into()
        },
        &no_events,
        false,
    );
    assert!(
        is(pixel(&shots[5], 20, 75), BLUE),
        "coverage: {:?}",
        pixel(&shots[5], 20, 75)
    );
    assert!(work[3].counts.culled_passes >= 1, "coverage: {:?}", work[3]);
}

// A layer that never joins (its container culls it: it lies past the
// layer around's box) asks to be reached once, not every frame: at rest,
// nothing is drawn again. (Asking every frame redrew the layer around, and
// with it a live member, each frame: found by the differential test.)

fn assert_an_unreached_member_asks_once(renderer: fn() -> Renderer) {
    set_up();
    let scene = |_: usize, _: bool| -> El<'static> {
        layer(iced_texture_cache::column![
            solid(GREEN, 100.0, 150.0),
            layer(solid(ORANGE, 20.0, 20.0)),
        ])
        .into()
    };
    let (_, work) = compare_fresh("unreached", renderer, 6, &scene, &no_events, false);
    let at_rest: u64 = work[2..]
        .iter()
        .map(|w| w.counts.culled_passes + w.counts.full_passes + w.counts.texture_records)
        .sum();
    assert_eq!(at_rest, 0, "passes at rest: {work:?}");
}

// A member removed from the tree during a culled refresh lets its texture
// go: at the first frame boundary (a present, or a headless screenshot)
// after its last handle is dropped — `TextureCache`'s documented contract.
// The control: a member that only moves out of view stays a valid member.

/// A live list (culled) whose row 0 holds a member drawn into `cache`,
/// moved by `by`, or no member at all.
fn list_with_member(member: Option<(TextureCache, Vector)>) -> El<'static> {
    let top: El<'static> = match member {
        Some((cache, by)) => {
            iced_texture_cache::row![layer(solid(ORANGE, 40.0, 40.0)).cache(cache).translate(by)]
                .height(50.0)
                .into()
        }
        None => iced_texture_cache::row![space().width(40.0)]
            .height(50.0)
            .into(),
    };
    live_list(top, 1, true)
}

fn fresh_shot(renderer: fn() -> Renderer, scene: El<'static>) -> Vec<u8> {
    cull_members(false);
    let shot = Window::new(renderer()).frame(scene);
    cull_members(true);
    shot
}

fn assert_a_removed_member_lets_its_texture_go(renderer: fn() -> Renderer) {
    set_up();
    let mut handle = Some(TextureCache::new());
    let id = handle.as_ref().map(TextureCache::id).expect("set above");
    let mut window = Window::new(renderer());
    for frame in 0..3 {
        let cache = handle.clone().expect("held until removed");
        let shot = window.frame(list_with_member(Some((cache.clone(), Vector::ZERO))));
        let reference = fresh_shot(
            renderer,
            list_with_member(Some((TextureCache::new(), Vector::ZERO))),
        );
        assert_eq!(differing(&shot, &reference), 0, "frame {frame}");
    }
    assert!(
        holds_texture(&window.renderer, id),
        "the member's texture was recorded"
    );
    // Frame 3: the member leaves the tree; its parent finds its members
    // again, culled.
    reset_discovery_counts();
    let shot = window.frame(list_with_member(None));
    let work = discovery_counts();
    assert_eq!(
        differing(&shot, &fresh_shot(renderer, list_with_member(None))),
        0,
        "frame 3"
    );
    assert!(
        work.culled_passes >= 1,
        "the refresh was not culled: {work:?}"
    );
    assert_eq!(work.fallbacks, 0, "{work:?}");
    // The last external handle goes; the next frame boundary frees it.
    handle = None;
    let _ = handle;
    let _ = window.frame(list_with_member(None));
    assert!(
        !holds_texture(&window.renderer, id),
        "the removed member's texture is still held one frame boundary after its last handle"
    );
}

fn assert_a_member_out_of_view_stays_valid(renderer: fn() -> Renderer) {
    set_up();
    let cache = TextureCache::new();
    let mut window = Window::new(renderer());
    // In view, then moved 1 500 px down (out of view) at frame 3, then back
    // at frame 6: the same member, drawn as a fresh build draws it.
    for frame in 0..8 {
        let by = if (3..6).contains(&frame) {
            Vector::new(0.0, 1500.0)
        } else {
            Vector::ZERO
        };
        reset_discovery_counts();
        let shot = window.frame(list_with_member(Some((cache.clone(), by))));
        let work = discovery_counts();
        let reference = fresh_shot(renderer, list_with_member(Some((TextureCache::new(), by))));
        assert_eq!(differing(&shot, &reference), 0, "frame {frame}: {work:?}");
        assert_eq!(work.fallbacks, 0, "frame {frame}: {work:?}");
        // Its box stays in row 0, in view: every pass reaches it, it stays a
        // member and keeps its texture while drawn out of view.
        assert!(
            holds_texture(&window.renderer, cache.id()),
            "frame {frame}: a member the pass reaches keeps its texture"
        );
    }
    assert!(
        holds_texture(&window.renderer, cache.id()),
        "back in view, drawn from its texture"
    );
}

// The other side: what happens to a member's texture when culled passes of
// the layer around stop reaching it. The rule (`TextureCache`, *Memory*): a
// dropped member's textures are freed at the first frame boundary ending a
// whole frame in which nothing used them; dropping never erases a use; a
// member is selected by where it is attached now, so a jump out of view
// drops it in the frame of the jump; and a handle back in view records
// again before it is drawn.

/// Left to right: a pane of glass over `cache` (when `glass`), and in a root
/// layer (not invalidating itself on events) a live list scrolled by the
/// wheel whose row 0 holds a member drawn into `cache`.
fn list_with_released(cache: TextureCache, glass: bool, reference: bool) -> El<'static> {
    let top: El<'static> =
        iced_texture_cache::row![layer(solid(ORANGE, 40.0, 40.0)).cache(cache.clone())]
            .height(50.0)
            .into();
    let mut rows = vec![top];
    rows.extend((1..40).map(cell));
    let list =
        iced_texture_cache::scrollable(layer(iced_texture_cache::column(rows)).live_at_rest(true))
            .direction(hidden())
            .height(100.0);
    let pane: El<'static> = if glass {
        iced_texture_cache::frosted(cache)
            .radius(2.0)
            .width(30.0)
            .height(30.0)
            .into()
    } else {
        space().width(30.0).into()
    };
    // The pane outside the root layer: drawn, and reading, every frame.
    iced_texture_cache::row![pane, layer(list).auto_invalidate(reference)].into()
}

/// Opt-in diagnostic owners only; byte materialization is deferred until the
/// sequence ends or an existing pixel assertion is about to report a failure.
#[derive(Default)]
struct CullingTrace {
    frames: Vec<PublicationFrame>,
}

struct PublicationFrame {
    frame: usize,
    actual: Option<iced_texture_cache::testing::HeldSnapshotVersion>,
    reference: Option<iced_texture_cache::testing::HeldSnapshotVersion>,
}

impl CullingTrace {
    fn capture(
        &mut self,
        frame: usize,
        actual: (&Renderer, &TextureCache),
        reference: (&Renderer, &TextureCache),
        shots: (&[u8], &[u8]),
    ) {
        use iced_texture_cache::testing::{hold_snapshot_version, snapshot_version};
        if std::env::var_os("LUMINATE_TRACE_CULLING_PUBLICATION").is_none() {
            return;
        }
        eprintln!(
            "culling frame={frame} raw={:?} versions={:?} screen_diff={} bounds={:?} first={:?}",
            (
                holds_texture(actual.0, actual.1.id()),
                holds_texture(reference.0, reference.1.id())
            ),
            (
                snapshot_version(actual.0, actual.1),
                snapshot_version(reference.0, reference.1)
            ),
            differing(shots.0, shots.1),
            where_differing(shots.0, shots.1),
            shots
                .0
                .as_chunks::<4>()
                .0
                .iter()
                .zip(shots.1.as_chunks::<4>().0)
                .enumerate()
                .find(|(_, (a, b))| a != b)
                .map(|(index, (a, b))| (index % 200, index / 200, *a, *b)),
        );
        self.frames.push(PublicationFrame {
            frame,
            actual: hold_snapshot_version(actual.0, actual.1),
            reference: hold_snapshot_version(reference.0, reference.1),
        });
    }

    fn dump(&self, actual: &mut Renderer, reference: &mut Renderer) {
        use iced_texture_cache::testing::{
            held_snapshot_geometry_equal, held_snapshot_level_bytes, held_snapshot_level0_layout,
        };
        let mut previous_actual = None;
        let mut previous_reference = None;
        for (
            index,
            PublicationFrame {
                frame,
                actual: a,
                reference: b,
            },
        ) in self.frames.iter().enumerate()
        {
            let a_bytes = a
                .as_ref()
                .and_then(|held| held_snapshot_level_bytes(actual, held, 0));
            let b_bytes = b
                .as_ref()
                .and_then(|held| held_snapshot_level_bytes(reference, held, 0));
            let pair_geometry = a
                .as_ref()
                .zip(b.as_ref())
                .map(|(a, b)| held_snapshot_geometry_equal(a, b));
            let prior_geometry = index.checked_sub(1).map(|previous| {
                let PublicationFrame {
                    actual: previous_a,
                    reference: previous_b,
                    ..
                } = &self.frames[previous];
                (
                    a.as_ref()
                        .zip(previous_a.as_ref())
                        .map(|(a, previous)| held_snapshot_geometry_equal(a, previous)),
                    b.as_ref()
                        .zip(previous_b.as_ref())
                        .map(|(b, previous)| held_snapshot_geometry_equal(b, previous)),
                )
            });
            eprintln!(
                "culling native frame={frame} sizes={:?} exact_pair={:?} exact_prior={:?} geometry_pair={pair_geometry:?} geometry_prior={prior_geometry:?} layouts={:?}",
                (
                    a_bytes.as_ref().map(|(size, _)| size),
                    b_bytes.as_ref().map(|(size, _)| size)
                ),
                a_bytes.as_ref().zip(b_bytes.as_ref()).map(|(a, b)| a == b),
                (
                    a_bytes
                        .as_ref()
                        .zip(previous_actual.as_ref())
                        .map(|(a, p)| a == p),
                    b_bytes
                        .as_ref()
                        .zip(previous_reference.as_ref())
                        .map(|(b, p)| b == p)
                ),
                (
                    a.as_ref().map(held_snapshot_level0_layout),
                    b.as_ref().map(held_snapshot_level0_layout)
                ),
            );
            previous_actual = a_bytes;
            previous_reference = b_bytes;
        }
    }
}

/// Frames of `scene` (built around a cache) with `events`, each compared
/// with a window drawn in full given the same events (around a cache of its
/// own); the texture of the cache held after each frame.
fn held_after_each_frame(
    renderer: fn() -> Renderer,
    frames: usize,
    cache: &TextureCache,
    scene: &dyn Fn(TextureCache, usize, bool) -> El<'static>,
    events: &dyn Fn(usize) -> Vec<Event>,
) -> Vec<bool> {
    held_after_each_frame_with_native_lifetime(renderer, frames, cache, scene, events, false)
}

fn held_after_each_frame_with_native_lifetime(
    renderer: fn() -> Renderer,
    frames: usize,
    cache: &TextureCache,
    scene: &dyn Fn(TextureCache, usize, bool) -> El<'static>,
    events: &dyn Fn(usize) -> Vec<Event>,
    require_native_lifetime: bool,
) -> Vec<bool> {
    use iced_texture_cache::testing::hold_snapshot_version;

    let mut native = Vec::new();
    let kept_in_full = TextureCache::new();
    let mut window = Window::new(renderer());
    let mut fresh = Window::new(renderer());
    let cursor = mouse::Cursor::Available(Point::new(100.0, 50.0));
    let mut held = Vec::new();
    let mut trace = CullingTrace::default();
    for frame in 0..frames {
        let events = events(frame);
        reset_discovery_counts();
        let shot = window.frame_with(scene(cache.clone(), frame, false), &events, cursor);
        let work = discovery_counts();
        cull_members(false);
        let reference = fresh.frame_with(scene(kept_in_full.clone(), frame, true), &events, cursor);
        cull_members(true);
        trace.capture(
            frame,
            (&window.renderer, cache),
            (&fresh.renderer, &kept_in_full),
            (&shot, &reference),
        );
        if differing(&shot, &reference) != 0 {
            trace.dump(&mut window.renderer, &mut fresh.renderer);
        }
        assert_eq!(differing(&shot, &reference), 0, "frame {frame}: {work:?}");
        assert_eq!(work.fallbacks, 0, "frame {frame}: {work:?}");
        held.push(holds_texture(&window.renderer, cache.id()));
        if require_native_lifetime {
            native.push(PublicationFrame {
                frame,
                actual: hold_snapshot_version(&window.renderer, cache),
                reference: hold_snapshot_version(&fresh.renderer, &kept_in_full),
            });
        }
    }
    trace.dump(&mut window.renderer, &mut fresh.renderer);
    if require_native_lifetime {
        assert_native_survives_raw_drop(&native, &mut window.renderer, &mut fresh.renderer);
    }
    held
}

/// The source selected before the scroll survives independently of raw
/// storage. Materialize bytes only after the original six-frame schedule.
fn assert_native_survives_raw_drop(
    frames: &[PublicationFrame],
    actual: &mut Renderer,
    reference: &mut Renderer,
) {
    use iced_texture_cache::testing::{held_snapshot_geometry_equal, held_snapshot_level_bytes};

    assert_eq!(frames.len(), 6);
    let before = frames[2]
        .actual
        .as_ref()
        .expect("native source before scroll");
    let dropped = frames[3]
        .actual
        .as_ref()
        .expect("native source in drop frame");
    let expected = frames[3]
        .reference
        .as_ref()
        .expect("full traversal native source");
    assert!(held_snapshot_geometry_equal(before, dropped));
    assert!(held_snapshot_geometry_equal(dropped, expected));
    let before = held_snapshot_level_bytes(actual, before, 0).expect("complete prior native bytes");
    let dropped =
        held_snapshot_level_bytes(actual, dropped, 0).expect("complete drop-frame native bytes");
    let expected =
        held_snapshot_level_bytes(reference, expected, 0).expect("complete reference native bytes");
    assert_eq!(
        dropped, before,
        "raw release preserves the complete selected source"
    );
    assert_eq!(dropped, expected, "native source matches full traversal");
    assert!(
        frames[5].actual.is_none(),
        "publication closes at original frame 5"
    );
    assert!(
        frames[5].reference.is_none(),
        "reference publication closes at frame 5"
    );
}

/// The wheel: 1 000 px down at frame 3, back up at frame 7.
fn away_and_back(frame: usize) -> Vec<Event> {
    match frame {
        3 => vec![wheel(-1000.0)],
        7 => vec![wheel(1000.0)],
        _ => Vec::new(),
    }
}

fn assert_a_member_culled_away_is_released(renderer: fn() -> Renderer) {
    set_up();
    // Last used in frame 2; the culled pass of frame 3 (after the scroll)
    // does not reach it, and nothing uses it in frame 3: freed at that
    // frame's boundary, its handle still held. Back in view at frame 7, it
    // records into the same cache again.
    let held = held_after_each_frame(
        renderer,
        10,
        &TextureCache::new(),
        &|cache, _, reference| list_with_released(cache, false, reference),
        &away_and_back,
    );
    assert_eq!(
        held,
        [
            true, true, true, false, false, false, false, true, true, true
        ],
        "texture held after each frame"
    );
}

fn assert_a_member_used_in_the_frame_it_is_dropped_stays_for_it(renderer: fn() -> Renderer) {
    set_up();
    // D19 reads the previous completed immutable source in frame 3, not
    // the culled raw cache. Raw storage can be reclaimed at that boundary;
    // the selected native source must still match the complete reference,
    // and its publication closes after the original no-reader interval.
    let held = held_after_each_frame_with_native_lifetime(
        renderer,
        6,
        &TextureCache::new(),
        &|cache, frame, reference| list_with_released(cache, frame <= 3, reference),
        &away_and_back,
        true,
    );
    assert_eq!(
        &held[..3],
        &[true; 3],
        "raw source is available while in view"
    );
    assert_eq!(
        &held[4..],
        &[false; 2],
        "raw source is reclaimed by the original frame-4 bound"
    );
    // Frame 3 may retain raw storage or release it: the independent native
    // bytes/geometry proof above is mandatory on both backends either way.
}

/// A live list whose row 30 (1 500 px down) holds a member drawn into
/// `cache`, moved up by `lift`: 1 500 shows it at the top.
fn lifted_member(cache: TextureCache, lift: f32, reference: bool) -> El<'static> {
    lifted_by(
        cache,
        iced_animate::Anim::from(Vector::new(60.0, -lift)),
        reference,
    )
}

/// [`lifted_member`] moved by `offset`, which may be animated.
fn lifted_by(
    cache: TextureCache,
    offset: iced_animate::Anim<Vector>,
    reference: bool,
) -> El<'static> {
    let mut rows: Vec<El<'static>> = (0..40).map(cell).collect();
    rows[30] = iced_texture_cache::row![
        layer(solid(ORANGE, 40.0, 40.0))
            .cache(cache)
            .translate(offset)
    ]
    .height(50.0)
    .into();
    layer(
        iced_texture_cache::scrollable(
            layer(iced_texture_cache::column(rows))
                .live_at_rest(true)
                .auto_invalidate(reference),
        )
        .direction(hidden())
        .height(100.0),
    )
    .auto_invalidate(reference)
    .into()
}

fn assert_a_visible_transformed_member_stays_selected(renderer: fn() -> Renderer) {
    set_up();
    // Its layout box far out of view, its transform shows it at the top:
    // every pass reaches it (by its transformed footprint), and it stays a
    // member with its texture, recorded once.
    let cache = TextureCache::new();
    let held = held_after_each_frame(
        renderer,
        6,
        &cache,
        &|cache, _, reference| lifted_member(cache, 1500.0, reference),
        &|_| Vec::new(),
    );
    assert_eq!(held, [true; 6], "texture held after each frame");
    assert_eq!(cache.record_count(), 1, "recorded once, then kept");
}

fn assert_a_member_moved_away_by_its_transform_is_released_that_frame(renderer: fn() -> Renderer) {
    set_up();
    // Shown at the top by its transform for frames 0–2; at frame 3 the
    // transform (standing still, so the walk can say where it shows) takes
    // it back to its box, 1 500 px down: the walk sees it leave the view,
    // the pass of frame 3 does not reach it, and nothing uses it in frame 3:
    // freed at that frame's boundary. Back at frame 7, recorded again.
    let held = held_after_each_frame(
        renderer,
        10,
        &TextureCache::new(),
        &|cache, frame, reference| {
            let lift = if (3..7).contains(&frame) { 0.0 } else { 1500.0 };
            lifted_member(cache, lift, reference)
        },
        &|_| Vec::new(),
    );
    assert_eq!(
        held,
        [
            true, true, true, false, false, false, false, true, true, true
        ],
        "texture held after each frame"
    );
}

fn assert_a_stale_selection_expires_after_the_refresh(renderer: fn() -> Renderer) {
    set_up();
    // Shown at the top by its transform; from frame 3 it moves (a spring,
    // 200 ms) back to its box, 1 500 px down. While it moves the walk cannot
    // say where it shows (it is sampled when drawn), so it stays selected
    // where it was last drawn and keeps its texture; once it stands still
    // the walk sees it out of view, the pass after drops it, and its texture
    // goes at the boundary of the first frame nothing used it in.
    let curve = iced_animate::Curve::spring(iced_animate::SpringParams::new(
        0.0,
        Duration::from_millis(200),
    ));
    let cache = TextureCache::new();
    let kept_in_full = TextureCache::new();
    let (motion, motion_in_full) = (iced_animate::Motion::new(), iced_animate::Motion::new());
    let mut window = Window::new(renderer());
    let mut fresh = Window::new(renderer());
    let target = |frame: usize| {
        let lift = if frame < 3 { 1500.0 } else { 0.0 };
        Vector::new(60.0, -lift)
    };
    let mut held = Vec::new();
    let mut moving = Vec::new();
    for frame in 0..30 {
        let offset = motion.to(iced_animate::key!(), curve, target(frame));
        let shot = window.frame(
            motion
                .host(lifted_by(cache.clone(), offset.clone(), false))
                .into(),
        );
        // Still moving once this frame's tick is done.
        moving.push(offset.is_animating());
        let offset = motion_in_full.to(iced_animate::key!(), curve, target(frame));
        cull_members(false);
        let reference = fresh.frame(
            motion_in_full
                .host(lifted_by(kept_in_full.clone(), offset, true))
                .into(),
        );
        cull_members(true);
        assert_eq!(differing(&shot, &reference), 0, "frame {frame}");
        held.push(holds_texture(&window.renderer, cache.id()));
    }
    let settled = moving
        .iter()
        .rposition(|moving| *moving)
        .map_or(0, |last| last + 1);
    assert!(
        (4..28).contains(&settled),
        "the motion settles in the run: {moving:?}"
    );
    assert!(
        held[..settled].iter().all(|held| *held),
        "kept while moving: {held:?}"
    );
    // `settled`: the first frame whose tick left it standing still; the
    // walk of the next frame sees it out of view and its pass drops it, with
    // nothing using it that frame: freed at its boundary.
    assert!(
        held[settled + 1..].iter().all(|held| !held),
        "released once it stands still and a pass ran: {held:?} (settled at {settled})"
    );
}

/// A 1 100 px tiled member and a pane reading its completed native snapshot.
/// The pane can follow the source placement or sample fixed source-local coordinates.
fn list_with_tiled(
    cache: TextureCache,
    glass: bool,
    reference: bool,
    fixed_mapping: bool,
) -> El<'static> {
    let top: El<'static> =
        iced_texture_cache::row![layer(solid(ORANGE, 40.0, 1100.0)).cache(cache.clone())].into();
    let mut rows = vec![top];
    rows.extend((1..40).map(cell));
    let list =
        iced_texture_cache::scrollable(layer(iced_texture_cache::column(rows)).live_at_rest(true))
            .direction(hidden())
            .height(100.0);
    let pane: El<'static> = if glass {
        let pane = iced_texture_cache::frosted(cache);
        let pane = if fixed_mapping {
            pane.with_mapping(
                iced_texture_cache::effect::Mapping::new(
                    iced_animate::transform::Homography::IDENTITY,
                )
                .expect("the identity is a valid mapping"),
            )
        } else {
            pane
        };
        pane.radius(2.0).width(30.0).height(30.0).into()
    } else {
        space().width(30.0).into()
    };
    iced_texture_cache::row![pane, layer(list).auto_invalidate(reference)].into()
}

/// The visible pane samples rows 1050..1080 of its source: authored content
/// far outside the screen's 100-pixel viewport, with no filter edge support.
fn far_source_pane_scene(cache: &TextureCache, color: Color) -> El<'static> {
    let top: El<'static> = layer(solid(color, 40.0, 1100.0))
        .cache(cache.clone())
        .into();
    let mut rows = vec![top];
    rows.extend((1..40).map(cell));
    let list =
        iced_texture_cache::scrollable(layer(iced_texture_cache::column(rows)).live_at_rest(true))
            .direction(hidden())
            .height(100.0);
    let pane = iced_texture_cache::frosted(cache.clone())
        .radius(0.0)
        .filter(iced_animate::filter::Filter::Brightness(1.0))
        .with_mapping(iced_texture_cache::effect::Mapping::with_translation(
            Vector::new(0.0, -1050.0),
        ))
        .width(30.0)
        .height(30.0);
    iced_texture_cache::row![pane, layer(list).auto_invalidate(true)].into()
}

fn assert_a_pane_mapping_retains_offscreen_source_content(renderer: fn() -> Renderer) {
    use iced_texture_cache::testing::{held_snapshot_level_bytes, hold_snapshot_version};

    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            force_tiles(false);
            cull_members(true);
        }
    }
    set_up();
    let _restore = Restore;
    force_tiles(true);
    cull_members(false);
    let source = TextureCache::new();
    let mut window = Window::new(renderer());
    let cursor = mouse::Cursor::Available(Point::new(100.0, 50.0));
    let mut shots = Vec::new();
    let mut versions = Vec::new();
    for frame in 0..6 {
        let events = match frame {
            2 => vec![wheel(-2500.0)],
            4 => vec![wheel(2500.0)],
            _ => Vec::new(),
        };
        if frame == 4 {
            source.invalidate();
        }
        let color = if frame < 4 { RED } else { BLUE };
        shots.push(window.frame_with(far_source_pane_scene(&source, color), &events, cursor));
        versions.push(hold_snapshot_version(&window.renderer, &source));
    }
    // Preserve all six boundaries before any diagnostic native readback.
    // In frame 4 the source really repaints blue; only frame 5 may select it.
    for (frame, shot) in shots.iter().enumerate() {
        let expected = match frame {
            0 => [255; 4],
            5 => [0, 0, 255, 255],
            _ => [255, 0, 0, 255],
        };
        for y in 0..30 {
            for x in 0..30 {
                let at = (y * SIZE.width as usize + x) * 4;
                assert_eq!(
                    &shot[at..at + 4],
                    &expected,
                    "frame {frame} pane ({x}, {y})"
                );
            }
        }
    }
    let mut native = |frame: usize| {
        held_snapshot_level_bytes(
            &mut window.renderer,
            versions[frame].as_ref().expect("completed source version"),
            0,
        )
        .expect("complete native source bytes")
    };
    let before = native(1);
    assert_eq!(
        native(3),
        before,
        "viewport tile eviction is not source damage"
    );
    assert_ne!(
        native(5),
        before,
        "the actual blue repaint changes the source"
    );
}

fn assert_a_dropped_members_derived_textures_follow_the_rule(renderer: fn() -> Renderer) {
    for fixed_mapping in [false, true] {
        tiled_reader_lifetime(renderer, fixed_mapping);
    }
}

fn tiled_reader_lifetime(renderer: fn() -> Renderer, fixed_mapping: bool) {
    use iced_texture_cache::testing::{held_snapshot_level_bytes, hold_snapshot_version};

    set_up();
    force_tiles(true);
    let cache = TextureCache::new();
    let kept_in_full = TextureCache::new();
    let mut window = Window::new(renderer());
    let mut fresh = Window::new(renderer());
    let cursor = mouse::Cursor::Available(Point::new(100.0, 50.0));
    let mut returning_source = None;
    let mut panes = Vec::new();
    let mut work = Vec::new();
    let mut derived = Vec::new();
    let mut trace = CullingTrace::default();
    for frame in 0..11 {
        let glass = !(5..7).contains(&frame);
        let events = match frame {
            3 => vec![wheel(-2500.0)],
            9 => vec![wheel(2500.0)],
            _ => Vec::new(),
        };
        let shot = window.frame_with(
            list_with_tiled(cache.clone(), glass, false, fixed_mapping),
            &events,
            cursor,
        );
        if frame == 7 {
            returning_source = hold_snapshot_version(&window.renderer, &cache);
        }
        work.push(snapshot_counts(&window.renderer));
        derived.push(derived_textures(&window.renderer, &cache).1);
        cull_members(false);
        let reference = fresh.frame_with(
            list_with_tiled(kept_in_full.clone(), glass, true, fixed_mapping),
            &events,
            cursor,
        );
        cull_members(true);
        trace.capture(
            frame,
            (&window.renderer, &cache),
            (&fresh.renderer, &kept_in_full),
            (&shot, &reference),
        );
        if differing(&shot, &reference) != 0 {
            trace.dump(&mut window.renderer, &mut fresh.renderer);
        }
        assert_eq!(
            differing(&shot, &reference),
            0,
            "frame {frame}, fixed mapping {fixed_mapping}"
        );
        let pane: Vec<_> = shot
            .as_chunks::<{ SIZE.width as usize * 4 }>()
            .0
            .iter()
            .take(30)
            .flat_map(|row| row[..30 * 4].iter().copied())
            .collect();
        panes.push(pane);
    }
    trace.dump(&mut window.renderer, &mut fresh.renderer);
    force_tiles(false);

    // No test owner kept the old publication alive through the idle interval.
    // Compare the complete reacquired native source, including the rows far
    // beyond the pane, with the independently rerasterized in-view source.
    let visible = hold_snapshot_version(&window.renderer, &cache).expect("visible source");
    let native = |renderer: &mut Renderer, version| {
        held_snapshot_level_bytes(renderer, version, 0).expect("complete native parts")
    };
    let returning = native(
        &mut window.renderer,
        returning_source.as_ref().expect("returning source"),
    );
    let visible = native(&mut window.renderer, &visible);
    assert_eq!(returning.0, visible.0);
    assert_eq!(
        differing(&returning.1, &visible.1),
        0,
        "native pixels after idle"
    );

    assert_tiled_pane_frames(&panes, fixed_mapping);
    assert!(
        derived[2] >= 2,
        "visible source has viewport tiles: {derived:?}"
    );
    assert!(
        derived[3..9].iter().all(|&held| held == 0),
        "offscreen viewport tiles released: {derived:?}"
    );
    assert!(
        derived[9] >= 2,
        "viewport tiles rebuilt on return: {derived:?}"
    );
    assert!(work[1].1 > 0);
    assert_eq!(work[6].0, 0, "last reader released its publication");
    assert_eq!(work[7].0, 1, "returning reader reacquired its source");
    assert!(
        work[2..=9].iter().all(|row| row.1 == work[1].1),
        "scroll placement, idle and reacquisition reuse completed source pixels: {work:?}"
    );
}

fn assert_tiled_pane_frames(panes: &[Vec<u8>], fixed_mapping: bool) {
    // With a fixed source-local mapping the orange picture remains visible when
    // the reader returns offscreen. AsDrawn instead follows the previous
    // completed scroll placement, one boundary after each wheel event.
    let white = vec![255; 30 * 30 * 4];
    assert!(panes[1] != white, "the source contributes visible colour");
    for (frame, pane) in panes.iter().enumerate() {
        let reads_orange =
            matches!(frame, 1..=3 | 10) || (fixed_mapping && matches!(frame, 4 | 7..=9));
        assert_eq!(
            differing(pane, if reads_orange { &panes[1] } else { &white }),
            0,
            "pane frame {frame}, fixed mapping {fixed_mapping}"
        );
    }
}

fn wheel(y: f32) -> Event {
    Event::Mouse(mouse::Event::WheelScrolled {
        delta: mouse::ScrollDelta::Pixels { x: 0.0, y },
    })
}

// 6. Scrolling: a member joined under a culled viewport, in a scrollable
// reaching past it, is cut by the scrollable's clip as a full traversal
// opens it — not by the culled viewport — when the view moves on.

fn scrolled_clip() -> El<'static> {
    // The member's box is 60–90; it is drawn 38 px lower (98–128), past
    // the 100 px in view when it joins: the culled viewport holds its box
    // and what is in view, so a clip cut to that viewport would end at 101.
    let inner = iced_texture_cache::scrollable(iced_texture_cache::column![
        layer(solid(ORANGE, 40.0, 30.0)).translate(Vector::new(0.0, 38.0)),
        space().height(200.0),
    ])
    .direction(hidden())
    .height(100.0);
    let content = iced_texture_cache::column![
        solid(GREEN, 100.0, 60.0),
        inner,
        iced_texture_cache::column((0..20).map(canvas_cell)),
    ];
    layer(
        iced_texture_cache::scrollable(layer(content))
            .direction(hidden())
            .height(100.0),
    )
    .into()
}

fn assert_a_scrolled_member_keeps_its_full_clip(renderer: fn() -> Renderer) {
    set_up();
    force_tiles(true);
    // Over the outer scrollable, above the inner one.
    let cursor = mouse::Cursor::Available(Point::new(50.0, 30.0));
    let (shots, culled, _) = compare(
        "scrolled clip",
        renderer,
        5,
        &|_| scrolled_clip(),
        &|frame| {
            if frame == 2 {
                (
                    vec![Event::Mouse(mouse::Event::WheelScrolled {
                        delta: mouse::ScrollDelta::Pixels { x: 0.0, y: -50.0 },
                    })],
                    cursor,
                )
            } else {
                (Vec::new(), cursor)
            }
        },
    );
    force_tiles(false);
    // After the scroll the member's lower part, past what was in view when
    // it joined, shows: layout y 120, on screen 70.
    let shown = pixel(&shots[4], 20, 70);
    assert!(
        is(shown, ORANGE),
        "the member below the old view: {shown:?}"
    );
    assert!(
        culled.iter().any(|w| w.counts.culled_passes >= 1),
        "{culled:?}"
    );
    assert!(culled.iter().all(|w| w.counts.fallbacks == 0), "{culled:?}");
}

// 7. Buttons, modelled exactly (`button.rs:395`–`396`).

fn buttons(case: usize, frame: usize) -> El<'static> {
    let member =
        |by: Vector| -> El<'static> { layer(solid(ORANGE, 30.0, 30.0)).translate(by).into() };
    let mut rows: Vec<El<'static>> = (0..30).map(cell).collect();
    match case {
        // Transformed and overflowing the button it is in.
        0 => {
            rows[0] = iced_texture_cache::button(turned_member())
                .clip(true)
                .height(50.0)
                .into();
        }
        // Inside an ancestor clip (a scrollable 40 px tall), overflowing.
        1 => {
            rows[0] = iced_texture_cache::scrollable(
                iced_texture_cache::button(member(Vector::new(20.0, 25.0))).clip(true),
            )
            .height(40.0)
            .into();
        }
        // Laid out out of view; its member moved into view at frame 1.
        2 => {
            let by = if frame >= 1 {
                Vector::new(0.0, -1200.0)
            } else {
                Vector::ZERO
            };
            rows[25] = iced_texture_cache::button(member(by))
                .clip(true)
                .padding(Padding::ZERO)
                .into();
        }
        _ => {}
    }
    if case == 3 {
        return off_view_button(frame);
    }
    layer(stack![
        solid(GREEN, 200.0, 100.0),
        iced_texture_cache::scrollable(layer(iced_texture_cache::column(rows)).live_at_rest(true))
            .direction(hidden())
            .height(100.0),
    ])
    .into()
}

/// A clipping button laid out above what is in view (the scrollable around
/// the layer is scrolled 300 px from frame 1), whose content is drawn 60 px
/// lower and 150 px right, into view and clear of the rows: a full traversal hands the content the button's bounds
/// (so its column culls itself, and nothing shows); an off-view button hands
/// the viewport *whole*, which a culled pass, cut to what a full traversal
/// hands, must not let through.
fn off_view_button(frame: usize) -> El<'static> {
    let content = report::reported(iced_texture_cache::column![
        solid(ORANGE, 40.0, 10.0),
        solid(ORANGE, 40.0, 10.0),
    ])
    .translate(Vector::new(150.0, 60.0));
    // A keyed column culls nothing: the button is drawn though its bounds
    // miss what is in view.
    let content_layer = layer(iced_texture_cache::keyed::column([
        (0, solid(GREEN, 200.0, 250.0)),
        (
            1,
            iced_texture_cache::button(content)
                .clip(true)
                .padding(Padding::ZERO)
                .height(20.0)
                .into(),
        ),
        (2, iced_texture_cache::column((0..10).map(cell)).into()),
    ]))
    .live_at_rest(true);
    let _ = frame;
    iced_texture_cache::scrollable(content_layer)
        .direction(hidden())
        .height(100.0)
        .into()
}

fn assert_buttons_are_modelled_exactly(renderer: fn() -> Renderer) {
    set_up();
    let cursor = mouse::Cursor::Available(Point::new(50.0, 50.0));
    for case in 0..4 {
        let (_, culled, _) = compare(
            &format!("button case {case}"),
            renderer,
            4,
            &|frame| buttons(case, frame),
            &|frame| {
                if case == 3 && frame == 1 {
                    (
                        vec![Event::Mouse(mouse::Event::WheelScrolled {
                            delta: mouse::ScrollDelta::Pixels { x: 0.0, y: -300.0 },
                        })],
                        cursor,
                    )
                } else {
                    (Vec::new(), cursor)
                }
            },
        );
        assert!(
            culled
                .iter()
                .all(|w| w.counts.fallbacks == 0 && w.counts.unknown == 0),
            "button case {case}: {culled:?}"
        );
        assert!(
            culled[0].counts.culled_passes >= 1,
            "button case {case}: {:?}",
            culled[0]
        );
    }
}

// The iced behaviour the model rests on, pinned: a stock widget hands its
// content the same viewports as luminate's, drawn directly.

thread_local! {
    static SEEN: RefCell<Vec<Rectangle>> = const { RefCell::new(Vec::new()) };
}

/// A leaf that records the viewport it is drawn with.
struct Probe;

impl Widget<(), iced::Theme, Renderer> for Probe {
    fn size(&self) -> Size<Length> {
        Size::new(Length::Fixed(10.0), Length::Fixed(10.0))
    }
    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        layout::atomic(limits, 10.0, 10.0)
    }
    fn draw(
        &self,
        _tree: &Tree,
        _renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        SEEN.with(|seen| seen.borrow_mut().push(*viewport));
    }
}

fn probe() -> El<'static> {
    El::new(Probe)
}

fn viewports(root: El<'static>) -> Vec<Rectangle> {
    SEEN.with(|seen| seen.borrow_mut().clear());
    let mut window = Window::new(headless_tiny_skia());
    let _ = window.frame(root);
    SEEN.with(|seen| seen.borrow().clone())
}

fn assert_iced_behaviour_is_pinned() {
    set_up();
    // The viewport a parent hands: away from the widgets (laid out at the
    // origin), or over them.
    let away = Rectangle::new(Point::new(100.0, 50.0), Size::new(50.0, 50.0));
    let near = Rectangle::new(Point::new(4.0, 4.0), Size::new(50.0, 50.0));
    let cases: [(&str, Rectangle, Wrap, Wrap); 7] = [
        // button.rs:395–396: cut to its bounds where they meet the
        // viewport; the viewport whole where they do not.
        (
            "button clip, viewport meeting it",
            near,
            |c| iced::widget::button(c).clip(true).into(),
            |c| iced_texture_cache::button(c).clip(true).into(),
        ),
        (
            "button clip, viewport away",
            away,
            |c| iced::widget::button(c).clip(true).into(),
            |c| iced_texture_cache::button(c).clip(true).into(),
        ),
        (
            "button, no clip",
            near,
            |c| iced::widget::button(c).into(),
            |c| iced_texture_cache::button(c).into(),
        ),
        // container.rs:351: nothing drawn where its bounds miss the viewport.
        (
            "container, viewport away",
            away,
            |c| iced::widget::container(c).into(),
            |c| iced_texture_cache::container(c).into(),
        ),
        (
            "container clip",
            near,
            |c| iced::widget::container(c).padding(5).clip(true).into(),
            |c| {
                iced_texture_cache::container(c)
                    .padding(5)
                    .clip(true)
                    .into()
            },
        ),
        // column.rs: the column, and each child, culled by its bounds.
        (
            "column",
            near,
            |c| iced::widget::column![c, space().height(200.0), probe()].into(),
            |c| iced_texture_cache::column![c, space().height(200.0), probe()].into(),
        ),
        // scrollable.rs:1152, 1188: the content's viewport is the visible
        // bounds moved by the offset.
        (
            "scrollable",
            near,
            |c| {
                iced::widget::scrollable(iced::widget::column![
                    space().height(30.0),
                    c,
                    space().height(300.0)
                ])
                .height(50.0)
                .into()
            },
            |c| {
                iced_texture_cache::scrollable(iced_texture_cache::column![
                    space().height(30.0),
                    c,
                    space().height(300.0)
                ])
                .height(50.0)
                .into()
            },
        ),
    ];
    for (name, viewport, stock, own) in cases {
        let stock = viewports(El::new(Viewported(stock(probe()), viewport)));
        let own = viewports(El::new(Viewported(own(probe()), viewport)));
        eprintln!("PINNED {name}: {stock:?}");
        assert_eq!(stock, own, "{name}: iced's viewports, then luminate's");
        if name == "button clip, viewport away" {
            assert_eq!(stock, vec![away], "{name}: handed the viewport whole");
        }
        if name == "container, viewport away" {
            assert!(stock.is_empty(), "{name}: {stock:?}");
        }
    }
}

/// Draws its content with a fixed viewport.
struct Viewported(El<'static>, Rectangle);

impl Widget<(), iced::Theme, Renderer> for Viewported {
    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.0)]
    }
    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(std::slice::from_ref(&self.0));
    }
    fn size(&self) -> Size<Length> {
        Size::new(Length::Shrink, Length::Shrink)
    }
    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        self.0
            .as_widget_mut()
            .layout(&mut tree.children[0], renderer, limits)
    }
    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &iced::Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
        self.0.as_widget().draw(
            &tree.children[0],
            renderer,
            theme,
            style,
            layout,
            cursor,
            &self.1,
        );
    }
    fn update(
        &mut self,
        _tree: &mut Tree,
        _event: &Event,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        _shell: &mut Shell<'_, ()>,
        _viewport: &Rectangle,
    ) {
    }
}

#[test]
fn iced_behaviour_is_pinned() {
    assert_iced_behaviour_is_pinned();
}

macro_rules! both {
    ($($name:ident => $assert:ident;)*) => {
        $(
            #[test]
            fn $name() {
                $assert(headless_tiny_skia);
            }
        )*
        mod gpu {
            use super::*;
            $(
                #[test]
                #[ignore = "needs a GPU adapter"]
                fn $name() {
                    $assert(headless_wgpu);
                }
            )*
        }
    };
}

both! {
    returning_reader_sees_repaint_completed_during_idle =>
        assert_returning_reader_sees_repaint_completed_during_idle;
    an_eligible_path_draws_nothing_out_of_view => assert_an_eligible_path_draws_nothing_out_of_view;
    an_offscreen_member_moved_into_view_is_drawn =>
        assert_an_offscreen_member_moved_into_view_is_drawn;
    unknown_wrappers_fall_back => assert_unknown_wrappers_fall_back;
    custom_widgets_opt_in => assert_custom_widgets_opt_in;
    changes_are_found_again => assert_changes_are_found_again;
    buttons_are_modelled_exactly => assert_buttons_are_modelled_exactly;
    a_scrolled_member_keeps_its_full_clip => assert_a_scrolled_member_keeps_its_full_clip;
    refresh_layout => assert_refresh_layout;
    refresh_scroll => assert_refresh_scroll;
    refresh_outer_scroll => assert_refresh_outer_scroll;
    refresh_coverage => assert_refresh_coverage;
    an_unreached_member_asks_once => assert_an_unreached_member_asks_once;
    a_removed_member_lets_its_texture_go => assert_a_removed_member_lets_its_texture_go;
    a_member_out_of_view_stays_valid => assert_a_member_out_of_view_stays_valid;
    a_member_culled_away_is_released => assert_a_member_culled_away_is_released;
    a_member_used_in_the_frame_it_is_dropped_stays_for_it =>
        assert_a_member_used_in_the_frame_it_is_dropped_stays_for_it;
    a_pane_mapping_retains_offscreen_source_content =>
        assert_a_pane_mapping_retains_offscreen_source_content;
    a_dropped_members_derived_textures_follow_the_rule =>
        assert_a_dropped_members_derived_textures_follow_the_rule;
    a_visible_transformed_member_stays_selected =>
        assert_a_visible_transformed_member_stays_selected;
    a_stale_selection_expires_after_the_refresh =>
        assert_a_stale_selection_expires_after_the_refresh;
    a_member_moved_away_by_its_transform_is_released_that_frame =>
        assert_a_member_moved_away_by_its_transform_is_released_that_frame;
}

// A reader that returns on frame 6 samples frame 5, including the row 550 px
// below the viewport repainted during its absence. Frame 6 has new pixels.
fn assert_returning_reader_sees_repaint_completed_during_idle(renderer: fn() -> Renderer) {
    set_up();
    let cache = TextureCache::new();
    let mut window = Window::new(renderer());
    for frame in 0..8 {
        let color = match frame {
            0..4 => RED,
            4..6 => BLUE,
            _ => GREEN,
        };
        let pane: El<'static> = if (2..6).contains(&frame) {
            space().width(30.0).height(30.0).into()
        } else {
            iced_texture_cache::frosted(cache.clone())
                .filter(iced_animate::filter::Filter::Brightness(1.0))
                .with_mapping(iced_texture_cache::effect::Mapping::with_translation(
                    Vector::new(0.0, -550.0),
                ))
                .width(30.0)
                .height(30.0)
                .into()
        };
        if matches!(frame, 4 | 6) {
            cache.invalidate();
        }
        let rows = (0..16).map(|_| solid(color, 80.0, 50.0));
        let source = layer(iced_texture_cache::column(rows))
            .cache(cache.clone())
            .live_at_rest(true);
        let list = layer(
            iced_texture_cache::scrollable(source)
                .direction(hidden())
                .height(100.0),
        );
        let shot = window.frame(iced_texture_cache::row![pane, list].into());
        match frame {
            1 => assert!(is(pixel(&shot, 15, 15), RED)),
            6 => assert!(is(pixel(&shot, 15, 15), BLUE), "first read after idle"),
            7 => assert!(is(pixel(&shot, 15, 15), GREEN)),
            _ => {}
        }
    }
}
