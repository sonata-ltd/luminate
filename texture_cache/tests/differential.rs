//! Retained rendering against a from-scratch build, frame by frame: over
//! random sequences of mutations — strategy switches (live at rest, content
//! crossing the tile threshold), whole and region invalidations (some from
//! another thread), content stack pages, morphs, explicit and turned clips,
//! overflowing members, group opacity (of the parent, and of `A` itself, so
//! groups tile with their overflow), preserve-3d on and off, glass panes
//! added, moved and removed, members added and removed — the retained
//! window's frame must equal, byte for byte, the same state built afresh
//! (new caches) and rendered once with every layer traversing its content
//! in full (`testing::cull_members(false)`), on both backends: retained,
//! culled output against a full traversal. The scene's containers switch
//! between luminate's (which report how they draw, so layers draw culled)
//! and iced's (which make them traverse in full), and a clipping button
//! wraps an overflowing member or lies out of view with its member moved
//! into view. Gradient fills in `A`'s own plane are added, swapped and
//! repainted, telling their layer only their own region. No extra frames:
//! an idle interface shows what it should.
//!
//! Seeds: 1 to 32, `DIFFERENTIAL_SEED` for one, or `DIFFERENTIAL_SEEDS=a..b`
//! for a sweep; `DIFFERENTIAL_FRAMES` sets the frames per seed (default 24;
//! `DIFFERENTIAL_LONG=1` runs 200). Tiles are forced, so content past 1 024 texels tiles.
//! The seeds run in parallel, each on a thread of its own (the test hooks'
//! settings and counters are a thread's): `DIFFERENTIAL_WORKERS` at a time,
//! by default the machine's parallelism.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

mod digest;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{canvas, column, container, row, scrollable, space};
use iced::{Color, Degrees, Event, Padding, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{exact_sampling, force_tiles, headless_tiny_skia};
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::transform::scene::TransformStyle;
use iced_texture_cache::{Morph, Renderer, TextureCache, content_stack, frosted};

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory (`headless_wgpu`): none.
const GPU_MIB: &[(&str, u64)] = &[];

/// Every layer in the scene is trusted to report how its content draws
/// (`Layer::culled_discovery`): culled discovery is what is under test.
fn layer<'a>(content: impl Into<El<'a>>) -> iced_texture_cache::Layer<'a, ()> {
    iced_texture_cache::layer(content).culled_discovery(true)
}

fn cached<'a>(
    cache: TextureCache,
    content: impl Into<El<'a>>,
) -> iced_texture_cache::Layer<'a, ()> {
    iced_texture_cache::cached(cache, content).culled_discovery(true)
}

thread_local! {
    /// The retained windows' culled passes, full passes, fallbacks,
    /// unknown contents and texture records, in frames without `D` and with
    /// it.
    static RETAINED: std::cell::RefCell<[[u64; 6]; 2]> =
        const { std::cell::RefCell::new([[0; 6]; 2]) };
}

type El<'a> = iced_texture_cache::Element<'a, ()>;

const SIZE: Size = Size::new(160.0, 120.0);

const PALETTE: [Color; 5] = [
    Color::from_rgb(0.9, 0.1, 0.1),
    Color::from_rgb(0.1, 0.6, 0.1),
    Color::from_rgb(0.1, 0.2, 0.9),
    Color::from_rgb(0.9, 0.8, 0.1),
    Color::from_rgb(0.5, 0.1, 0.6),
];

/// Where `A`'s patch is, in its own box.
const PATCH: Rectangle = Rectangle {
    x: 10.0,
    y: 10.0,
    width: 30.0,
    height: 20.0,
};

/// Everything a frame shows.
#[derive(Debug, Clone, Copy, PartialEq)]
struct State {
    /// `A`'s background and patch colours (palette indices).
    a_colour: usize,
    a_patch: usize,
    /// `A` wide enough to tile (tiles are forced past 1 024 texels).
    a_large: bool,
    a_live: bool,
    a_morph: bool,
    /// `B`, a member of `A`, translated out of `A`'s box.
    b_overflow: bool,
    /// `A` a group (its own opacity): in tiles too when large, its surface
    /// holding `B`'s overflow.
    a_group: bool,
    /// `A`'s content in a scrollable exactly its size: an explicit clip
    /// equal to the viewport its content is drawn for, which cuts `B`'s
    /// overflow.
    a_scroll: bool,
    /// `B` keeps its own member in 3D (preserve-3d): under `A`'s group
    /// opacity its overflow still shows.
    b_preserve: bool,
    /// `A` keeps its members in 3D.
    a_preserve: bool,
    /// A member of `A` 3 000 px away: `A`'s flattened surface with its
    /// overflow is past one texture.
    far: bool,
    /// A live layer out of view, not inside another layer, whose member is
    /// in view.
    offscreen: bool,
    /// The content stack built with `Element::new` rather than `.into()`.
    page_new: bool,
    /// Small 3D contexts in the root, created and removed.
    contexts: usize,
    /// `A`'s content in a stock iced `Stack` rather than luminate's: its
    /// layer clips `B`'s overflow.
    stock_stack: bool,
    /// The root's group opacity.
    opacity: bool,
    preserve: bool,
    /// The clipped member turned inside its clip.
    clip_turn: bool,
    page: usize,
    extra: usize,
    glass: Option<(f32, f32)>,
    /// Luminate's containers (which report how they draw) rather than
    /// iced's (which do not) on every path: layers then draw their content
    /// culled, where iced's make them traverse it in full.
    own: bool,
    /// A clipping button: 1 around `B` in `A`'s content (`B` overflowing it,
    /// turned); 2 laid out out of view, its member moved into view; 0 none.
    button: usize,
    /// `D`, a 2 000 px list of 40 rows in a 70 px scrollable, holding a
    /// member: 0 none; 1 live, a member of the root; 2 tiled, a member of
    /// the root; 3 live, a layer of its own (culled every frame).
    d: usize,
    /// `D`'s scrollable anchored at its end.
    d_end: bool,
    /// The row `D`'s member is laid out in (2, 15 or 30), and whether it is
    /// moved up from there into view.
    d_row: usize,
    d_lift: bool,
    /// `D`'s member turned.
    d_turn: bool,
    /// A gradient fill in `A`'s own plane (baked into its texture, tiles or
    /// live list): 0 none, 1 linear with a hint, 2 repeating radial, 3
    /// conic in Oklch; its paint changes (`fill_paint`) by its own region
    /// invalidation, nothing else telling the layer.
    fill: usize,
    fill_paint: usize,
    /// Where the fill is, between it and `A`'s plane: 0 directly; 1 at the
    /// end of a bottom-anchored scrollable (iced's, or luminate's with
    /// `own`), scrolled 160 px; 2 inside a turned member layer.
    fill_place: usize,
    /// `A` watches its content for changes (`Layer::auto_invalidate`); off,
    /// only what tells `A` reaches it: a fill's own region, scrolls and
    /// maps included, is all a fill's change or removal gets.
    a_auto: bool,
}

const START: State = State {
    a_colour: 0,
    a_patch: 1,
    a_large: false,
    a_live: false,
    a_morph: false,
    b_overflow: false,
    a_group: false,
    a_scroll: false,
    b_preserve: false,
    a_preserve: false,
    far: false,
    offscreen: false,
    page_new: false,
    contexts: 0,
    stock_stack: false,
    opacity: false,
    preserve: false,
    clip_turn: false,
    page: 0,
    extra: 0,
    glass: None,
    own: true,
    button: 0,
    d: 1,
    d_end: false,
    d_row: 2,
    d_lift: false,
    d_turn: false,
    fill: 0,
    fill_paint: 0,
    fill_place: 0,
    a_auto: true,
};

thread_local! {
    /// The scene being built uses luminate's containers.
    static OWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn own() -> bool {
    OWN.with(std::cell::Cell::get)
}

fn columned(children: Vec<El<'static>>, spacing: f32) -> El<'static> {
    if own() {
        iced_texture_cache::column(children).spacing(spacing).into()
    } else {
        column(children).spacing(spacing).into()
    }
}

fn rowed(children: Vec<El<'static>>, spacing: f32) -> El<'static> {
    if own() {
        iced_texture_cache::row(children).spacing(spacing).into()
    } else {
        row(children).spacing(spacing).into()
    }
}

fn clip_button(content: El<'static>) -> El<'static> {
    if own() {
        iced_texture_cache::button(content)
            .clip(true)
            .padding(2)
            .into()
    } else {
        iced::widget::button(content).clip(true).padding(2).into()
    }
}

#[derive(Debug, Clone)]
struct Caches {
    root: TextureCache,
    a: TextureCache,
}

impl Caches {
    fn new() -> Self {
        Self {
            root: TextureCache::new(),
            a: TextureCache::new(),
        }
    }
}

/// `A`'s content: a background with a patch.
#[derive(Debug, Clone, Copy)]
struct Patch(Color, Color);

impl canvas::Program<(), iced::Theme, Renderer> for Patch {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        let mut frame = canvas::Frame::new(renderer, bounds.size());
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), self.0);
        frame.fill_rectangle(PATCH.position(), PATCH.size(), self.1);
        // A stripe every 7 px: detail resampling would show.
        let mut x = 3.0;
        while x < bounds.width {
            frame.fill_rectangle(
                Point::new(x, 0.0),
                Size::new(1.0, bounds.height),
                Color::BLACK,
            );
            x += 7.0;
        }
        vec![frame.into_geometry()]
    }
}

fn solid(colour: Color, width: f32, height: f32) -> El<'static> {
    let style = move |_: &iced::Theme| container::Style::default().background(colour);
    if own() {
        iced_texture_cache::container(space())
            .width(width)
            .height(height)
            .style(style)
            .into()
    } else {
        container(space())
            .width(width)
            .height(height)
            .style(style)
            .into()
    }
}

fn at(content: impl Into<El<'static>>, x: f32, y: f32) -> El<'static> {
    let padding = Padding::default().left(x).top(y);
    if own() {
        iced_texture_cache::container(content)
            .padding(padding)
            .into()
    } else {
        container(content).padding(padding).into()
    }
}

fn scrolled(
    content: impl Into<El<'static>>,
    direction: scrollable::Direction,
    own_direction: iced_texture_cache::scrollable::Direction,
    width: f32,
    height: Option<f32>,
) -> El<'static> {
    if own() {
        let mut s = iced_texture_cache::scrollable(content)
            .direction(own_direction)
            .width(width);
        if let Some(height) = height {
            s = s.height(height);
        }
        s.into()
    } else {
        let mut s = scrollable(content).direction(direction).width(width);
        if let Some(height) = height {
            s = s.height(height);
        }
        s.into()
    }
}

fn hidden_both() -> (
    scrollable::Direction,
    iced_texture_cache::scrollable::Direction,
) {
    let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
    let own = || {
        iced_texture_cache::scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0)
    };
    (
        scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        },
        iced_texture_cache::scrollable::Direction::Both {
            vertical: own(),
            horizontal: own(),
        },
    )
}

/// `D`: see [`State::d`].
fn list_d(state: State) -> El<'static> {
    let member = || -> El<'static> {
        layer(solid(PALETTE[4], 30.0, 30.0))
            .translate(if state.d_lift {
                Vector::new(40.0, -(state.d_row as f32) * 50.0 + 5.0)
            } else {
                Vector::new(40.0, 5.0)
            })
            .transform(if state.d_turn {
                TransformList::new().rotate(Degrees(20.0))
            } else {
                TransformList::new()
            })
            .into()
    };
    let rows = (0..40)
        .map(|i| {
            let cell = solid(PALETTE[i % 5], 100.0, 50.0);
            if i == state.d_row {
                rowed(vec![cell, member()], 0.0)
            } else {
                cell
            }
        })
        .collect();
    let list = layer(columned(rows, 0.0)).live_at_rest(state.d != 2);
    if own() {
        let s = iced_texture_cache::scrollable(list)
            .direction(iced_texture_cache::scrollable::Direction::Vertical(
                iced_texture_cache::scrollable::Scrollbar::hidden(),
            ))
            .width(140.0)
            .height(70.0);
        if state.d_end { s.anchor_bottom() } else { s }.into()
    } else {
        let s = scrollable(list)
            .direction(scrollable::Direction::Vertical(
                scrollable::Scrollbar::hidden(),
            ))
            .width(140.0)
            .height(70.0);
        if state.d_end { s.anchor_bottom() } else { s }.into()
    }
}

/// A gradient leaf: one of three kinds, in one of three paints.
fn fill(kind: usize, paint: usize) -> El<'static> {
    use iced_texture_cache::iced_animate::gradient::{
        CircleSize, Extent, Gradient, HueMethod, Interpolation, LineOffset, PolarSpace, Position,
        RadialShape,
    };
    let (a, b) = (
        PALETTE[paint % PALETTE.len()],
        PALETTE[(paint + 2) % PALETTE.len()],
    );
    let g = match kind {
        1 => Gradient::linear(Degrees(25.0 + 40.0 * paint as f32))
            .stop(a)
            .hint(LineOffset::fraction(0.3))
            .stop(b),
        2 => Gradient::radial(RadialShape::circle(CircleSize::Extent(Extent::ClosestSide)))
            .stop_at(a, LineOffset::amount(0.0))
            .stop_at(b, LineOffset::amount(3.0 + paint as f32))
            .with_repeating(true),
        _ => Gradient::conic(Degrees(10.0 * paint as f32), Position::center())
            .stop(a)
            .stop(b)
            .stop(a)
            .with_interpolation(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer)),
    };
    iced_texture_cache::gradient(g)
        .border_radius(6.5)
        .width(37.5)
        .height(29.0)
        .into()
}

#[allow(clippy::too_many_lines)] // one scene, every mutation's part of it
fn scene(state: State, caches: &Caches) -> El<'static> {
    OWN.with(|own| own.set(state.own));
    let width = if state.a_large { 1400.0 } else { 90.0 };
    let b = layer(stack![
        solid(PALETTE[3], 24.0, 24.0),
        layer(solid(PALETTE[1], 8.0, 8.0)).translate(Vector::new(4.0, 4.0)),
    ])
    .transform_style(if state.b_preserve {
        TransformStyle::Preserve3d
    } else {
        TransformStyle::Flat
    })
    .translate(if state.b_overflow {
        Vector::new(70.0, 40.0)
    } else {
        Vector::new(20.0, 20.0)
    });
    let b: El<'static> = if state.button == 1 {
        clip_button(
            b.transform(TransformList::new().rotate(Degrees(20.0)))
                .into(),
        )
    } else {
        b.into()
    };
    let mut a_members: Vec<El<'static>> = vec![
        canvas(Patch(PALETTE[state.a_colour], PALETTE[state.a_patch]))
            .width(width)
            .height(50.0)
            .into(),
        b,
    ];
    if state.fill > 0 {
        let leaf = fill(state.fill, state.fill_paint);
        a_members.push(match state.fill_place {
            1 => {
                let content = iced::widget::column![space().width(40.0).height(160.0), leaf];
                if own() {
                    iced_texture_cache::scrollable(content)
                        .direction(iced_texture_cache::scrollable::Direction::Vertical(
                            iced_texture_cache::scrollable::Scrollbar::hidden(),
                        ))
                        .anchor_bottom()
                        .width(45.0)
                        .height(35.0)
                        .into()
                } else {
                    scrollable(content)
                        .direction(scrollable::Direction::Vertical(
                            scrollable::Scrollbar::new().width(0).scroller_width(0),
                        ))
                        .anchor_bottom()
                        .width(45.0)
                        .height(35.0)
                        .into()
                }
            }
            2 => layer(container(leaf).padding(3.0))
                .transform(TransformList::new().rotate(Degrees(15.0)))
                .translate(Vector::new(30.0, 5.0))
                .into(),
            _ => leaf,
        });
    }
    if state.far {
        a_members.push(
            layer(solid(PALETTE[2], 10.0, 10.0))
                .translate(Vector::new(3000.0, 0.0))
                .into(),
        );
    }
    let a_content: El<'static> = if state.stock_stack {
        iced::widget::stack(a_members).into()
    } else {
        stack(a_members).into()
    };
    let a_content: El<'static> = if state.a_scroll {
        let (stock, own) = hidden_both();
        let padded: El<'static> = if self::own() {
            iced_texture_cache::container(a_content)
                .padding(Padding::default().right(1).bottom(1))
                .into()
        } else {
            container(a_content)
                .padding(Padding::default().right(1).bottom(1))
                .into()
        };
        scrolled(padded, stock, own, width, Some(50.0))
    } else {
        a_content
    };
    let mut a = cached(caches.a.clone(), a_content)
        .auto_invalidate(state.a_auto)
        .live_at_rest(state.a_live)
        .transform_style(if state.a_preserve {
            TransformStyle::Preserve3d
        } else {
            TransformStyle::Flat
        });
    if state.a_group {
        a = a.opacity(0.7);
    }
    if state.a_morph {
        a = a.morph(
            0.5,
            Morph {
                target: Rectangle::new(Point::new(100.0, 70.0), Size::new(40.0, 30.0)),
                radius: 4.0,
                target_radius: 2.0,
            },
        );
    }
    let a: El<'static> = scrolled(
        a,
        scrollable::Direction::Horizontal(scrollable::Scrollbar::new().width(0).scroller_width(0)),
        iced_texture_cache::scrollable::Direction::Horizontal(
            iced_texture_cache::scrollable::Scrollbar::new()
                .with_width(0)
                .with_scroller_width(0),
        ),
        120.0,
        None,
    );
    let turned = layer(solid(PALETTE[4], 30.0, 30.0)).transform(if state.clip_turn {
        TransformList::new().rotate(Degrees(30.0))
    } else {
        TransformList::new()
    });
    let clipped: El<'static> = if state.own {
        iced_texture_cache::container(at(turned, 5.0, 5.0))
            .width(30.0)
            .height(30.0)
            .clip(true)
            .into()
    } else {
        container(at(turned, 5.0, 5.0))
            .width(30.0)
            .height(30.0)
            .clip(true)
            .into()
    };
    let pages = content_stack([solid(PALETTE[1], 30.0, 20.0), solid(PALETTE[2], 30.0, 20.0)])
        .current(state.page)
        .width(30.0);
    let pages: El<'static> = if state.page_new {
        El::new(pages)
    } else {
        pages.into()
    };
    let contexts = rowed(
        (0..state.contexts)
            .map(|i| {
                layer(stack![
                    solid(PALETTE[(i + 2) % 5], 12.0, 12.0),
                    layer(solid(PALETTE[(i + 3) % 5], 6.0, 6.0)).translate(Vector::new(3.0, 3.0)),
                ])
                .transform_style(TransformStyle::Preserve3d)
                .transform(TransformList::new().rotate_y(Degrees(25.0)))
                .into()
            })
            .collect(),
        2.0,
    );
    let extras = rowed(
        (0..state.extra)
            .map(|i| layer(solid(PALETTE[i % 5], 10.0, 10.0)).into())
            .collect(),
        4.0,
    );
    let mut rows = vec![a, rowed(vec![clipped, pages, extras, contexts], 6.0)];
    if state.button == 2 {
        // Laid out below the window; its member moved up into view.
        rows.push(at(
            clip_button(
                layer(solid(PALETTE[0], 14.0, 14.0))
                    .translate(Vector::new(0.0, -70.0))
                    .into(),
            ),
            90.0,
            60.0,
        ));
    }
    if matches!(state.d, 1 | 2) {
        rows.push(list_d(state));
    }
    let content = stack![
        solid(Color::WHITE, SIZE.width, SIZE.height),
        columned(rows, 4.0),
    ];
    let mut root = cached(caches.root.clone(), content);
    if state.opacity {
        root = root.opacity(0.6);
    }
    if state.preserve {
        root = root.transform_style(TransformStyle::Preserve3d);
    }
    let mut layers = vec![El::from(root)];
    if state.offscreen {
        layers.push(at(
            layer(stack![
                solid(PALETTE[1], 20.0, 20.0),
                layer(solid(PALETTE[2], 15.0, 15.0)).translate(Vector::new(60.0, 0.0)),
            ])
            .translate(Vector::new(-40.0, 0.0))
            .live_at_rest(true),
            0.0,
            100.0,
        ));
    }
    if state.d == 3 {
        layers.push(at(list_d(state), 10.0, 40.0));
    }
    if let Some((x, y)) = state.glass {
        layers.push(at(
            frosted(caches.a.clone())
                .radius(3.0)
                .width(40.0)
                .height(30.0),
            x,
            y,
        ));
    }
    stack(layers).into()
}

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
        crate::digest::note(self.renderer.screenshot(
            Size::new(SIZE.width as u32, SIZE.height as u32),
            1.0,
            Color::WHITE,
        ))
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// One random change of `state`, invalidating what an application would
/// (sometimes from another thread). Returns its name.
#[allow(clippy::too_many_lines)] // one arm per mutation
fn mutate(state: &mut State, caches: &Caches, random: &mut Random) -> &'static str {
    let invalidate = |random: &mut Random, f: Box<dyn FnOnce() + Send>| {
        if random.below(3) == 0 {
            std::thread::spawn(f)
                .join()
                .expect("the invalidating thread");
        } else {
            f();
        }
    };
    match random.below(30) {
        28 => {
            // Added, replaced or removed, a fill tells its layer itself (its
            // own region): no application invalidation.
            state.fill = (state.fill + 1 + random.below(3) as usize) % 4;
            if random.below(2) == 0 {
                state.fill_place = random.below(3) as usize;
            }
            "a gradient fill in A's plane (directly, scrolled, or in a turned member): none, linear, repeating radial or conic"
        }
        29 => {
            state.fill_paint = (state.fill_paint + 1) % 3;
            if random.below(3) == 0 {
                state.a_auto = !state.a_auto;
            }
            "the gradient fill's paint changes (A's own watching on or off)"
        }
        24 => {
            state.d = (state.d + 1 + random.below(3) as usize) % 4;
            "D: none, live member, tiled member or a live layer of its own"
        }
        25 => {
            // What the root draws changes (D's list moves in its
            // scrollable): an application invalidates it, as for any change
            // of what a layer draws.
            state.d_end = !state.d_end;
            let root = caches.root.clone();
            invalidate(random, Box::new(move || root.invalidate()));
            "D anchored at its end or its start"
        }
        26 => {
            state.d_row = [2, 15, 30][random.below(3) as usize];
            state.d_lift = random.below(2) == 0;
            "D's member laid out in another row, moved into view or not"
        }
        27 => {
            state.d_turn = !state.d_turn;
            "D's member turned"
        }
        23 => {
            state.own = !state.own;
            "luminate's containers or iced's (culled or full traversal)"
        }
        22 => {
            // A button draws a background in A's or the root's own plane:
            // an application invalidates what it changed, as for any change
            // of what a layer draws.
            state.button = (state.button + 1 + random.below(2) as usize) % 3;
            let (a, root) = (caches.a.clone(), caches.root.clone());
            invalidate(
                random,
                Box::new(move || {
                    a.invalidate();
                    root.invalidate();
                }),
            );
            "a clipping button around B, or out of view"
        }
        21 => {
            // The content's drawing is the same; a stock stack's layer
            // clips the overflowing member, which the scene notices itself.
            state.stock_stack = !state.stock_stack;
            "A's content in a stock or a luminate stack"
        }
        20 => {
            // Glass over B's overflow out of A, A's flattened picture too
            // large for one texture: read in parts.
            state.b_overflow = true;
            state.far = true;
            state.glass = Some((60.0, 40.0));
            "glass over A's overflow, A oversized"
        }
        14 => {
            state.b_preserve = !state.b_preserve;
            "B preserve-3d"
        }
        15 => {
            state.a_preserve = !state.a_preserve;
            "A preserve-3d"
        }
        16 => {
            state.far = !state.far;
            "a distant member of A"
        }
        17 => {
            state.offscreen = !state.offscreen;
            "an offscreen live layer"
        }
        18 => {
            state.page_new = !state.page_new;
            "the content stack built with Element::new"
        }
        19 => {
            state.contexts = (state.contexts + 1 + random.below(3) as usize) % 4;
            "3D contexts added or removed"
        }
        13 => {
            // A's content changes shape at the same size: an application
            // invalidates it, as for any change of what it draws.
            state.a_scroll = !state.a_scroll;
            let a = caches.a.clone();
            invalidate(random, Box::new(move || a.invalidate()));
            "A in a scrollable its size"
        }
        12 => {
            state.a_group = !state.a_group;
            "A a group"
        }
        0 => {
            state.a_colour = (state.a_colour + 1 + random.below(4) as usize) % 5;
            let a = caches.a.clone();
            invalidate(random, Box::new(move || a.invalidate()));
            "invalidate A"
        }
        1 => {
            state.a_patch = (state.a_patch + 1 + random.below(4) as usize) % 5;
            let a = caches.a.clone();
            invalidate(
                random,
                Box::new(move || a.invalidate_region(PATCH + Vector::new(0.0, 0.0))),
            );
            "invalidate A's patch region"
        }
        2 => {
            state.a_large = !state.a_large;
            "A crosses the tile threshold"
        }
        3 => {
            state.a_live = !state.a_live;
            "A live at rest"
        }
        4 => {
            state.a_morph = !state.a_morph;
            "A's morph"
        }
        5 => {
            state.b_overflow = !state.b_overflow;
            "B overflows A"
        }
        6 => {
            state.opacity = !state.opacity;
            "group opacity"
        }
        7 => {
            state.preserve = !state.preserve;
            "preserve-3d"
        }
        8 => {
            state.clip_turn = !state.clip_turn;
            "the clipped member turns"
        }
        9 => {
            state.page = 1 - state.page;
            "content stack page"
        }
        10 => {
            state.extra = random.below(3) as usize;
            "members added or removed"
        }
        _ => {
            state.glass = match random.below(3) {
                0 => None,
                _ => Some((random.below(100) as f32, random.below(80) as f32)),
            };
            "glass added, moved or removed"
        }
    }
}

/// A frame of `state` from a fresh window and fresh caches, every layer
/// traversing its content in full (no culled pass): the reference.
fn fresh(renderer: fn() -> Renderer, state: State) -> Vec<u8> {
    iced_texture_cache::testing::cull_members(false);
    let mut window = Window::new(renderer());
    let shot = window.frame(scene(state, &Caches::new()));
    iced_texture_cache::testing::cull_members(true);
    shot
}

fn worst(a: &[u8], b: &[u8]) -> (u8, usize) {
    let worst = a
        .iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    let pixels = a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count();
    (worst, pixels)
}

/// Runs `seed` for `frames`; `Err` with the first frame that differed.
#[allow(clippy::too_many_lines)] // the run and its closing checks
fn run(renderer: fn() -> Renderer, seed: u64, frames: usize) -> Result<(), String> {
    let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let caches = Caches::new();
    let mut window = Window::new(renderer());
    let mut state = START;
    let mut history = Vec::new();
    for frame in 0..frames {
        if frame > 0 {
            history.push(mutate(&mut state, &caches, &mut random));
        }
        if std::env::var("DIFFERENTIAL_TRACE").is_ok() {
            eprintln!("TRACE {frame}: {:?} -> {state:?}", history.last());
        }
        let before = iced_texture_cache::testing::discovery_counts();
        let retained = window.frame(scene(state, &caches));
        let after = iced_texture_cache::testing::discovery_counts();
        RETAINED.with(|totals| {
            let mut totals = totals.borrow_mut();
            let at = usize::from(state.d != 0);
            totals[at][0] += after.culled_passes - before.culled_passes;
            totals[at][1] += after.full_passes - before.full_passes;
            totals[at][2] += after.fallbacks - before.fallbacks;
            totals[at][3] += after.unknown - before.unknown;
            totals[at][4] += after.texture_records - before.texture_records;
            totals[at][5] += after.whole_in_view - before.whole_in_view;
        });
        let reference = fresh(renderer, state);
        let (difference, pixels) = worst(&retained, &reference);
        if difference != 0 {
            let w = SIZE.width as usize;
            let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
            for (index, (a, b)) in retained.chunks(4).zip(reference.chunks(4)).enumerate() {
                if a != b {
                    let (x, y) = (index % w, index / w);
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                }
            }
            if let Ok(dir) = std::env::var("DIFFERENTIAL_DUMP") {
                for (name, shot) in [("retained", &retained), ("fresh", &reference)] {
                    let mut ppm = format!("P6 {} {} 255\n", SIZE.width, SIZE.height).into_bytes();
                    for pixel in shot.chunks(4) {
                        ppm.extend_from_slice(&pixel[..3]);
                    }
                    let _ = std::fs::write(format!("{dir}/seed{seed}-{name}.ppm"), ppm);
                }
            }
            return Err(format!(
                "seed {seed}, frame {frame}: {pixels} px differ by up to {difference}, \
                 in x {x0}..={x1}, y {y0}..={y1}; state {state:?}; after {:?}",
                &history[history.len().saturating_sub(4)..]
            ));
        }
    }
    // At rest, nothing is recorded or blurred again: glass over a static
    // source (in a context or not) is cached. Two frames settle first: an
    // invalidation is taken in the frame's update and re-recorded as it is
    // drawn, and glass over the layer catches up the frame after.
    for _ in 0..2 {
        let _ = window.frame(scene(state, &caches));
    }
    let blurs = iced_texture_cache::testing::blur_count(&window.renderer);
    let glass = iced_texture_cache::testing::glass_records();
    let records = (caches.a.record_count(), caches.root.record_count());
    for _ in 0..3 {
        let _ = window.frame(scene(state, &caches));
    }
    let at_rest = (
        iced_texture_cache::testing::blur_count(&window.renderer) - blurs,
        iced_texture_cache::testing::glass_records() - glass,
        (caches.a.record_count(), caches.root.record_count()),
    );
    if at_rest != (0, 0, records) {
        return Err(format!(
            "seed {seed}: at rest, (blurs, glass records, A's and the root's records) went \
             {:?} from {records:?}; state {state:?}; after {:?}",
            at_rest,
            &history[history.len().saturating_sub(4)..]
        ));
    }
    // Back at the start, the resources held are a fresh window's: removed
    // contexts and members, surfaces no longer drawn and textures no way
    // of drawing uses any more are freed; clips are held by what carries
    // them alone.
    for _ in 0..5 {
        let _ = window.frame(scene(START, &caches));
    }
    let settled = iced_texture_cache::testing::texture_count(&window.renderer);
    for _ in 0..10 {
        let _ = window.frame(scene(START, &caches));
    }
    let held = iced_texture_cache::testing::texture_count(&window.renderer);
    // A fresh window's: culled, it finds the members in view; drawn in
    // full, every member. A retained, culled window holds no fewer textures
    // than the first and no more than the second: a member it found earlier,
    // now out of view, keeps its texture as a full traversal would, and
    // nothing else is held.
    let fresh_holds = |culled: bool| {
        iced_texture_cache::testing::cull_members(culled);
        let caches = Caches::new();
        let mut window = Window::new(renderer());
        for _ in 0..5 {
            let _ = window.frame(scene(START, &caches));
        }
        iced_texture_cache::testing::cull_members(true);
        iced_texture_cache::testing::texture_count(&window.renderer)
    };
    let (least, most) = (fresh_holds(true), fresh_holds(false));
    let clips = iced_texture_cache::testing::live_clips();
    if held != settled || held < least || held > most || clips > 64 {
        return Err(format!(
            "seed {seed}: back at the start, {settled} then {held} textures held (a fresh \
             window holds {least} culled, {most} in full), {clips} clips alive; after {:?}",
            &history[history.len().saturating_sub(6)..]
        ));
    }
    Ok(())
}

fn seeds() -> Vec<u64> {
    if let Some(seed) = std::env::var("DIFFERENTIAL_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        return vec![seed];
    }
    // A wider sweep: `DIFFERENTIAL_SEEDS=33..128`.
    if let Some((from, to)) = std::env::var("DIFFERENTIAL_SEEDS").ok().and_then(|range| {
        let (from, to) = range.split_once("..")?;
        Some((from.parse::<u64>().ok()?, to.parse::<u64>().ok()?))
    }) {
        return (from..=to).collect();
    }
    (1..=32).collect()
}

fn frames() -> usize {
    std::env::var("DIFFERENTIAL_FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if std::env::var("DIFFERENTIAL_LONG").is_ok() {
            200
        } else {
            24
        })
}

/// A seed's failure, if any, and its retained windows' discovery totals.
type SeedResult = (Result<(), String>, [[u64; 6]; 2]);

/// One seed, on a thread of its own named after the test and the seed (the
/// settings and counters are a thread's: see `testing`): its failure, if
/// any, and its retained windows' discovery totals.
fn one_seed(renderer: fn() -> Renderer, seed: u64) -> SeedResult {
    exact_sampling(true);
    force_tiles(true);
    iced_texture_cache::testing::reset_discovery_counts();
    let result = run(renderer, seed, frames());
    force_tiles(false);
    (
        result,
        RETAINED.with(|totals| std::mem::take(&mut *totals.borrow_mut())),
    )
}

/// The seeds, run in parallel — `DIFFERENTIAL_WORKERS` at a time (default:
/// the machine's parallelism, at most `most`; `1` runs them one after
/// another) — each on a thread of its own; the failures and totals in seed
/// order, whatever the order they ran in.
fn assert_retained_equals_fresh(renderer: fn() -> Renderer, most: usize) {
    let seeds = seeds();
    let test = std::thread::current()
        .name()
        .unwrap_or("differential")
        .to_owned();
    let workers = std::env::var("DIFFERENTIAL_WORKERS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(most)
        })
        .clamp(1, seeds.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<(u64, SeedResult)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    while let Some(&seed) =
                        seeds.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        let (result, totals) = std::thread::Builder::new()
                            .name(format!("{test} seed {seed}"))
                            .spawn(move || one_seed(renderer, seed))
                            .expect("a thread for the seed")
                            .join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                        done.push((seed, (result, totals)));
                    }
                    done
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    results.sort_by_key(|(seed, _)| *seed);
    let mut totals = [[0_u64; 6]; 2];
    for (_, (_, seed_totals)) in &results {
        for (total, seed_total) in totals.iter_mut().zip(seed_totals) {
            for (total, seed_total) in total.iter_mut().zip(seed_total) {
                *total += seed_total;
            }
        }
    }
    let failures: Vec<String> = results
        .into_iter()
        .filter_map(|(_, (result, _))| result.err())
        .collect();
    // How much of the retained windows' drawing was culled (the references
    // never are), and how often a culled pass was found unsound: in frames
    // without `D`, and in frames with it.
    let [without, with] = totals;
    for (name, [culled, full, fallbacks, unknown, records, whole]) in
        [("without D", without), ("with D", with)]
    {
        eprintln!(
            "DIFFERENTIAL retained frames {name}: culled passes {culled}, full passes {full}, \
             fallbacks {fallbacks}, unknown {unknown}, texture records {records}, full passes \
             wholly in view {whole}"
        );
    }
    assert!(
        seeds.len() < 8 || with[0] > 0,
        "no layer ever drew culled: {with:?}"
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn retained_equals_fresh() {
    assert_retained_equals_fresh(headless_tiny_skia, usize::MAX);
}

mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 128, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn retained_equals_fresh() {
        // Eight seeds at a time: each holds up to two devices (the retained
        // window's and a fresh one's), and a 4 GB GPU (RTX 3050 laptop)
        // holds about sixty headless renderers at once.
        assert_retained_equals_fresh(headless_wgpu, 8);
    }
}
