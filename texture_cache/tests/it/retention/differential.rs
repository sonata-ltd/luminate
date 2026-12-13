//! Retained rendering against a from-scratch build, frame by frame: over
//! random sequences of mutations — strategy switches (live at rest, content
//! crossing the tile threshold), whole and region invalidations (some from
//! another thread), content stack pages, morphs, explicit and turned clips,
//! overflowing members, group opacity (of the parent, and of `A` itself, so
//! groups tile with their overflow), preserve-3d on and off, glass panes
//! added, moved and removed, members added and removed — the retained
//! window's frame must equal, byte for byte, the same state built afresh
//! (new caches) and rendered once with every layer traversing its content
//! in full (`testing::cull_members(false)`). Named reads use the preceding
//! full pass's source pictures. On both backends this compares retained,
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

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{canvas, column, container, row, scrollable, space};

use iced::{Color, Degrees, Event, Padding, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{force_tiles, headless_tiny_skia};
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::transform::scene::TransformStyle;
use iced_texture_cache::{Morph, Renderer, TextureCache, frosted, pager};
use luminate_testkit::rng::Xorshift64 as Random;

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
    iced_texture_cache::Layer::with_cache(cache, content).culled_discovery(true)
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
    /// A CSS filter on `A` (item 4): 0 none; 1 blur and saturate; 2 a
    /// drop shadow; 3 hue-rotate and contrast.
    a_filter: usize,
    /// A pane with a backdrop filter among `A`'s members: 0 none; 1 the
    /// backdrop root's, mirrored (blur, invert); 2 the root's, read past
    /// the pane (hue-rotate); 3 a named source (`Backdrop::of` B's cache,
    /// blurred, mirrored at the pane); 4 the same source read past the
    /// pane, the pane a translucent group with a member, turned and on a
    /// fractional place; 5 the root's read past the pane by a drop
    /// shadow cast to the right (its input lies left of the pane: review r1
    /// finding 5) under a filter of the pane's own (backdrop and content
    /// one group: finding 7); 6 two overlapping panes inverting, the
    /// second reading the first as drawn (finding 6); 7 no pane: `A`'s own
    /// backdrop filter (finding 9). With `a_preserve` each is a plane of
    /// `A`'s 3D context (3 and 4: named sources on planes, finding 8).
    pane: usize,
    /// The pane painted before `B` rather than after it.
    pane_first: bool,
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
    a_filter: 0,
    pane: 0,
    pane_first: false,
};

fn columned(children: Vec<El<'static>>, spacing: f32) -> El<'static> {
    column(children).spacing(spacing).into()
}

fn rowed(children: Vec<El<'static>>, spacing: f32) -> El<'static> {
    row(children).spacing(spacing).into()
}

fn clip_button(content: El<'static>) -> El<'static> {
    iced::widget::button(content).clip(true).padding(2).into()
}

#[derive(Debug, Clone)]
struct Caches {
    root: TextureCache,
    a: TextureCache,
    b: TextureCache,
}

impl Caches {
    fn new() -> Self {
        Self {
            root: TextureCache::new(),
            a: TextureCache::new(),
            b: TextureCache::new(),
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
    container(space())
        .width(width)
        .height(height)
        .style(style)
        .into()
}

fn at(content: impl Into<El<'static>>, x: f32, y: f32) -> El<'static> {
    let padding = Padding::default().left(x).top(y);
    container(content).padding(padding).into()
}

fn scrolled(
    content: impl Into<El<'static>>,
    direction: scrollable::Direction,
    width: f32,
    height: Option<f32>,
) -> El<'static> {
    let mut s = scrollable(content).direction(direction).width(width);
    if let Some(height) = height {
        s = s.height(height);
    }
    s.into()
}

fn hidden_both() -> scrollable::Direction {
    let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
    scrollable::Direction::Both {
        vertical: hidden(),
        horizontal: hidden(),
    }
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
    let s = scrollable(list)
        .direction(scrollable::Direction::Vertical(
            scrollable::Scrollbar::hidden(),
        ))
        .width(140.0)
        .height(70.0);
    if state.d_end { s.anchor_bottom() } else { s }.into()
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
            .stop_at(a, LineOffset::px(0.0))
            .stop_at(b, LineOffset::px(3.0 + paint as f32))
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

/// The pane of `State::pane` 4: a translucent group, turned, on a
/// fractional place, with a member over its own translucent plane.
fn pane_group(
    list: iced_animate::filter::FilterList,
    backdrop: iced_texture_cache::effect::Backdrop,
) -> El<'static> {
    layer(stack![
        solid(Color::from_rgba(0.9, 0.2, 0.1, 0.5), 30.0, 24.0),
        layer(solid(Color::from_rgba(0.1, 0.3, 0.9, 0.6), 12.0, 10.0))
            .translate(Vector::new(14.0, 9.0)),
    ])
    .backdrop_filter(list)
    .backdrop(backdrop)
    .opacity(0.7)
    .transform(TransformList::new().rotate(Degrees(17.0)))
    .translate(Vector::new(10.5, 12.25))
    .into()
}

fn scene(state: State, caches: &Caches) -> El<'static> {
    scene_with_named_inputs(state, caches, &caches.a, &caches.b)
}

#[allow(clippy::too_many_lines)] // one scene, every mutation's part of it
fn scene_with_named_inputs(
    state: State,
    caches: &Caches,
    glass_source: &TextureCache,
    named_source: &TextureCache,
) -> El<'static> {
    let _ = state.own;
    let width = if state.a_large { 1400.0 } else { 90.0 };
    let b = cached(
        caches.b.clone(),
        stack![
            solid(PALETTE[3], 24.0, 24.0),
            layer(solid(PALETTE[1], 8.0, 8.0)).translate(Vector::new(4.0, 4.0)),
        ],
    )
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
    ];
    // A backdrop-filtered pane, before or after `B` in paint order.
    let pane: Option<El<'static>> = (state.pane > 0 && state.pane != 7).then(|| {
        use iced_animate::filter::{DropShadow, Filter, FilterList};
        use iced_animate::values::Length;
        use iced_texture_cache::effect::{Backdrop, BackdropEdge};
        let invert = || FilterList::new([Filter::Invert(1.0)]);
        if state.pane == 5 {
            return layer(solid(Color::from_rgba(0.1, 0.3, 0.9, 0.3), 30.0, 24.0))
                .backdrop_filter(FilterList::new([Filter::DropShadow(DropShadow::new(
                    Vector::new(14.0, 0.0),
                    Color::from_rgba(0.0, 0.0, 0.4, 0.7),
                ))]))
                .backdrop(Backdrop::root().edge(BackdropEdge::Surrounding))
                .filter(invert())
                .translate(Vector::new(30.0, 12.0))
                .into();
        }
        if state.pane == 6 {
            return stack![
                layer(solid(Color::TRANSPARENT, 30.0, 24.0))
                    .backdrop_filter(invert())
                    .translate(Vector::new(10.0, 12.0)),
                layer(solid(Color::TRANSPARENT, 30.0, 24.0))
                    .backdrop_filter(invert())
                    .translate(Vector::new(24.0, 20.0)),
            ]
            .into();
        }
        let (list, backdrop): (FilterList, Backdrop) = match state.pane {
            1 => (
                FilterList::new([Filter::Blur(Length::px(3.0)), Filter::Invert(1.0)]),
                Backdrop::root().into(),
            ),
            2 => (
                FilterList::new([Filter::HueRotate(Degrees(120.0))]),
                Backdrop::root().edge(BackdropEdge::Surrounding).into(),
            ),
            3 => (
                FilterList::new([Filter::Blur(Length::px(2.0))]),
                Backdrop::of(named_source.clone())
                    .edge(BackdropEdge::Mirror)
                    .into(),
            ),
            _ => (
                FilterList::new([Filter::Blur(Length::px(2.0)), Filter::Invert(0.8)]),
                Backdrop::of(named_source.clone()).into(),
            ),
        };
        if state.pane == 4 {
            return pane_group(list, backdrop);
        }
        layer(solid(Color::TRANSPARENT, 30.0, 24.0))
            .backdrop_filter(list)
            .backdrop(backdrop)
            .translate(Vector::new(10.0, 12.0))
            .into()
    });
    if state.pane_first {
        a_members.extend(pane);
        a_members.push(b);
    } else {
        a_members.push(b);
        a_members.extend(pane);
    }
    if state.fill > 0 {
        let leaf = fill(state.fill, state.fill_paint);
        a_members.push(match state.fill_place {
            1 => {
                let content = iced::widget::column![space().width(40.0).height(160.0), leaf];
                scrollable(content)
                    .direction(scrollable::Direction::Vertical(
                        scrollable::Scrollbar::new().width(0).scroller_width(0),
                    ))
                    .anchor_bottom()
                    .width(45.0)
                    .height(35.0)
                    .into()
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
        let padded: El<'static> = container(a_content)
            .padding(Padding::default().right(1).bottom(1))
            .into();
        scrolled(padded, hidden_both(), width, Some(50.0))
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
    if state.pane == 7 {
        use iced_animate::filter::{Filter, FilterList};
        a = a.backdrop_filter(FilterList::new([Filter::Invert(1.0)]));
    }
    if state.a_filter > 0 {
        use iced_animate::filter::{DropShadow, Filter, FilterList};
        use iced_animate::values::Length;
        a = a.filter(match state.a_filter {
            1 => FilterList::new([Filter::Blur(Length::px(2.5)), Filter::Saturate(2.0)]),
            2 => FilterList::new([Filter::DropShadow(
                DropShadow::new(Vector::new(6.0, 4.0), Color::from_rgba(0.0, 0.0, 0.4, 0.7))
                    .with_blur(Length::px(3.0)),
            )]),
            _ => FilterList::new([Filter::HueRotate(Degrees(90.0)), Filter::Contrast(1.6)]),
        });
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
        120.0,
        None,
    );
    let turned = layer(solid(PALETTE[4], 30.0, 30.0)).transform(if state.clip_turn {
        TransformList::new().rotate(Degrees(30.0))
    } else {
        TransformList::new()
    });
    let clipped: El<'static> = container(at(turned, 5.0, 5.0))
        .width(30.0)
        .height(30.0)
        .clip(true)
        .into();
    let pages = pager([solid(PALETTE[1], 30.0, 20.0), solid(PALETTE[2], 30.0, 20.0)])
        .fixed_layout(true)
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
            frosted(glass_source.clone())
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
    /// Whether the last frame's update asked for another frame.
    asked: bool,
}

impl Window {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            asked: false,
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.frame_over(root, Color::WHITE)
    }

    /// Rebuild every widget and cache. Named readers point to the source
    /// drawn by the preceding full pass, including any reads it contained.
    fn fresh_frame(&mut self, state: State, previous: &mut Option<Caches>) -> Vec<u8> {
        // Keep the previous owners alive through current update and reset,
        // when new readers register interest and the renderer publishes.
        let _previous_tree = self.cache.replace(user_interface::Cache::default());
        let current = Caches::new();
        let sources = previous.as_ref().unwrap_or(&current);
        iced_texture_cache::testing::cull_members(false);
        let shot = self.frame(scene_with_named_inputs(
            state, &current, &sources.a, &sources.b,
        ));
        iced_texture_cache::testing::cull_members(true);
        *previous = Some(current);
        shot
    }

    fn frame_over(&mut self, root: El<'_>, clear: Color) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, SIZE, cache, &mut self.renderer);
        let (state, _) = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.asked = matches!(
            state,
            user_interface::State::Updated {
                redraw_request: window::RedrawRequest::NextFrame,
                ..
            }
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
            clear,
        ))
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
    match random.below(33) {
        30 => {
            // A filter set, changed or removed: no application invalidation.
            state.a_filter = (state.a_filter + 1 + random.below(3) as usize) % 4;
            "A's CSS filter: none, blur and saturate, a drop shadow, hue-rotate and contrast"
        }
        31 => {
            state.pane = (state.pane + 1 + random.below(7) as usize) % 8;
            "a backdrop-filtered pane in A: none, mirrored, read past, a named source \
             mirrored, a named source in a translucent group, a shadow read past under \
             a filter, two overlapping, A's own"
        }
        32 => {
            state.pane_first = !state.pane_first;
            "the pane painted before or after B"
        }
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

/// A fresh current scene, with only B carrying the prior source state a
/// backdrop read selects (the previous completed snapshot). The prime uses different root/A caches, so current ordinary
/// content is still built fresh instead of inheriting the tested history.
fn fresh_with_previous_b(
    renderer: fn() -> Renderer,
    state: State,
    previous: Option<State>,
) -> Vec<u8> {
    use iced_texture_cache::TextureRenderer as _;

    let Some(previous) = previous.filter(|_| matches!(state.pane, 3 | 4)) else {
        return fresh(renderer, state);
    };
    iced_texture_cache::testing::cull_members(false);
    let current = Caches::new();
    let prime = Caches {
        b: current.b.clone(),
        ..Caches::new()
    };
    let mut window = Window::new(renderer());
    let before = named_reference_filter_runs();
    let primed = window.frame(
        stack![
            scene(previous, &prime),
            // A visible reader requests B. This first frame has no prior
            // publication, so the pane samples transparent input.
            frosted(current.b.clone())
                .radius(2.0)
                .width(1.0)
                .height(1.0),
        ]
        .into(),
    );
    let prime_runs = named_reference_filter_runs() - before;
    assert!(
        iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &current.b).is_none()
    );
    // Publish while the actual prior UI owners still exist. Current root/A
    // state is then rebuilt fresh after the immutable input was selected.
    let target =
        iced_texture_cache::FrameTarget::new(Size::new(SIZE.width as u32, SIZE.height as u32), 1.0)
            .expect("the original scale-one reference target");
    window.renderer.begin_frame(target).expect("not recording");
    let prior = iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &current.b)
        .expect("public begin selected prior B before its ancestors are replaced");
    let shot = window.frame(scene(state, &current));
    assert_primed_b_native(&mut window.renderer, &current.b, &prior);
    iced_texture_cache::testing::cull_members(true);
    let before = named_reference_filter_runs();
    let original_prime = fresh(renderer, previous);
    assert_eq!(
        primed, original_prime,
        "source interest adds no authored pixels to the prime"
    );
    assert_eq!(
        prime_runs,
        named_reference_filter_runs() - before,
        "the missing-source companion preserves the original filter work"
    );
    shot
}

fn named_reference_filter_runs() -> u64 {
    iced_texture_cache::testing::canonical_software_backdrop_filter_runs()
        + iced_texture_cache::testing::canonical_gpu_backdrop_filter_runs()
}

/// B's authored native picture is a 24x24 opaque yellow own plane with an
/// opaque green 8x8 member at (4,4), surrounded by the two-texel transparent
/// source gutter. Ancestor filters, placement and previous panes do not
/// change this source-local material. No observed tested bytes define it.
fn assert_primed_b_native(
    renderer: &mut Renderer,
    source: &TextureCache,
    prior: &iced_texture_cache::testing::HeldSnapshotVersion,
) {
    use iced_texture_cache::testing;

    let held = testing::hold_snapshot_version(renderer, source)
        .expect("the completed prime supplies a real immutable B publication");
    assert!(
        testing::held_snapshot_geometry_equal(prior, &held),
        "current ancestors cannot rewrite the selected prior source placement"
    );
    let (size, native) = testing::held_snapshot_level_bytes(renderer, &held, 0)
        .expect("all native B pixels remain owned after current scene drawing");
    assert_eq!(
        testing::held_snapshot_level_bytes(renderer, prior, 0),
        Some((size, native.clone())),
        "prior native pixels stay immutable through current drawing"
    );
    assert_eq!(
        size,
        Size::new(28, 28),
        "B's source extent including its native gutter"
    );
    let mut expected = Vec::with_capacity(28 * 28 * 4);
    for y in 0..28 {
        for x in 0..28 {
            let pixel = if !(2..26).contains(&x) || !(2..26).contains(&y) {
                [0, 0, 0, 0]
            } else if (6..14).contains(&x) && (6..14).contains(&y) {
                [26, 153, 26, 255]
            } else {
                [230, 204, 26, 255]
            };
            expected.extend_from_slice(&pixel);
        }
    }
    // The authored colours sit on 8-bit ties: 0.9 and 0.1 (f32) are 229.49999
    // and 25.500000 steps, so a GPU's unorm store may round either way
    // (llvmpipe stores 229 where Intel stores 230; every B pixel the same).
    // Tolerance: GPU_VS_REFERENCE (GPU against an exact reference), <= 2 levels.
    let differing: Vec<_> = native
        .chunks(4)
        .zip(expected.chunks(4))
        .enumerate()
        .filter(|(_, (got, want))| {
            got.iter()
                .zip(*want)
                .any(|(g, w)| g.abs_diff(*w) > luminate_testkit::tolerance::GPU_VS_REFERENCE.levels)
        })
        .map(|(at, (got, want))| ((at % 28, at / 28), got.to_vec(), want.to_vec()))
        .collect();
    assert!(
        differing.is_empty(),
        "complete immutable B differs from its authored raw own/member picture at {} px: {:?}",
        differing.len(),
        &differing[..differing.len().min(8)]
    );
}

/// No-prior control independent of the temporal-reference helper: the
/// current source is painted, but no prior publication exists. Logical F on
/// transparent input is compared against a never-recorded source handle.
fn assert_named_source_starts_missing(renderer: fn() -> Renderer, state: State) {
    use iced_texture_cache::testing;

    assert!(matches!(state.pane, 3 | 4));
    testing::cull_members(false);
    let caches = Caches::new();
    let mut window = Window::new(renderer());
    let before = named_reference_filter_runs();
    let missing = window.frame(scene(state, &caches));
    let missing_runs = named_reference_filter_runs() - before;
    assert!(testing::hold_snapshot_version(&window.renderer, &caches.b).is_none());
    let orphan = TextureCache::new();
    let mut absent_window = Window::new(renderer());
    let before = named_reference_filter_runs();
    let absent_caches = Caches::new();
    let absent = absent_window.frame(scene_with_named_inputs(
        state,
        &absent_caches,
        &absent_caches.a,
        &orphan,
    ));
    assert!(testing::hold_snapshot_version(&absent_window.renderer, &orphan).is_none());
    assert!(!testing::holds_texture(
        &absent_window.renderer,
        orphan.id()
    ));
    assert_eq!(
        missing, absent,
        "only named input differs: painted B is unavailable as a prior source"
    );
    assert_eq!(
        missing_runs,
        named_reference_filter_runs() - before,
        "missing publication has the transparent-input F work, without sampling actual B"
    );
    testing::cull_members(true);
    assert_eq!(
        missing,
        fresh_with_previous_b(renderer, state, None),
        "the first-window reference must remain unprimed"
    );
}

/// Where `a` and `b` differ: the bounding box and the worst pixel with
/// both values, for failure messages.
fn where_worst(a: &[u8], b: &[u8]) -> String {
    let width = SIZE.width as usize;
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    let mut most = (0, 0);
    for (index, (pa, pb)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
        let diff = pa
            .iter()
            .zip(pb)
            .map(|(p, q)| p.abs_diff(*q))
            .max()
            .unwrap_or(0);
        if diff > 0 {
            let (x, y) = (index % width, index / width);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
        if diff > most.0 {
            most = (diff, index);
        }
    }
    let at = most.1;
    format!(
        "in x {x0}..={x1}, y {y0}..={y1}; worst at ({}, {}): {:?} vs {:?}",
        at % width,
        at / width,
        &a[at * 4..at * 4 + 4],
        &b[at * 4..at * 4 + 4]
    )
}

/// How many pixels of `got` lie further than `levels` from `want` and also
/// outside, by more than `levels`, the range each channel takes in `want`'s
/// 3×3 neighbourhood: what a drift of at most 1 px of an edge cannot
/// explain. In a flat region the range is the pixel itself, so this is a
/// plain `levels` tolerance there.
fn beyond_edge_drift(got: &[u8], want: &[u8], levels: u8) -> usize {
    let (width, height) = (SIZE.width as usize, SIZE.height as usize);
    (0..width * height)
        .filter(|&index| {
            let (x, y) = (index % width, index / width);
            (0..4).any(|channel| {
                let value = got[index * 4 + channel];
                if value.abs_diff(want[index * 4 + channel]) <= levels {
                    return false;
                }
                let mut range = (u8::MAX, u8::MIN);
                for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                    for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                        let near = want[(ny * width + nx) * 4 + channel];
                        range = (range.0.min(near), range.1.max(near));
                    }
                }
                value < range.0.saturating_sub(levels) || value > range.1.saturating_add(levels)
            })
        })
        .count()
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
    let mut reference_window = Window::new(renderer());
    let mut previous_sources = None;
    let mut state = START;
    let mut history = Vec::new();
    for frame in 0..frames {
        if frame > 0 {
            history.push(mutate(&mut state, &caches, &mut random));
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
        let reference = reference_window.fresh_frame(state, &mut previous_sources);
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
    drop(previous_sources);
    drop(reference_window);
    // At rest, nothing is recorded again, and every resting frame costs
    // the same backdrop filter runs: a named backdrop over a static source
    // (in a context or not) is cached, and a root backdrop is filtered again
    // on each drawn frame (GLASS-2: root backdrops are not cached). Two
    // frames settle first: an invalidation is taken in the frame's update
    // and re-recorded as it is drawn, and glass over the layer catches up
    // the frame after.
    for _ in 0..2 {
        let _ = window.frame(scene(state, &caches));
    }
    let records = (caches.a.record_count(), caches.root.record_count());
    let runs: Vec<u64> = (0..3)
        .map(|_| {
            let before = named_reference_filter_runs();
            let _ = window.frame(scene(state, &caches));
            named_reference_filter_runs() - before
        })
        .collect();
    let at_rest = (caches.a.record_count(), caches.root.record_count());
    if at_rest != records || runs.iter().any(|frame| *frame != runs[0]) {
        return Err(format!(
            "seed {seed}: at rest, (A's and the root's records) went {at_rest:?} from \
             {records:?}, backdrop filter runs per frame {runs:?}; state {state:?}; after {:?}",
            &history[history.len().saturating_sub(4)..]
        ));
    }
    // Back at the start, the resources held are a fresh window's: removed
    // contexts and members, surfaces no longer drawn and textures no way
    // of drawing uses any more are freed; clips are held by what carries
    // them alone.
    // A final capture can still read the previous picture on the first
    // boundary. Let its graph entry expire and the store trim its texture
    // on the following boundary before comparing steady-state counts.
    let settle_frames = iced_texture_cache::testing::GLASS_CACHE_IDLE_FRAMES + 2;
    for _ in 0..settle_frames {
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
        for _ in 0..settle_frames {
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
    // How much of the retained windows' drawing was culled with `D` (the
    // references never are).
    let [_, with] = totals;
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

/// Seed 12: a named source loses its reader while tiled, then shrinks.
#[test]
fn shrinking_a_dormant_tiled_source_releases_its_snapshot_parts() {
    force_tiles(true);
    let caches = Caches::new();
    let mut window = Window::new(headless_tiny_skia());
    let tiled = State {
        a_large: true,
        ..START
    };
    let read = State {
        glass: Some((60.0, 40.0)),
        ..tiled
    };
    for state in [START, read, read] {
        let _ = window.frame(scene(state, &caches));
    }
    // Keep only identities so the test cannot extend the publication's lifetime.
    let parts: Vec<_> = iced_texture_cache::testing::hold_snapshot(&window.renderer, &caches.a)
        .iter()
        .map(TextureCache::id)
        .collect();
    assert!(parts.len() > 1);
    for _ in 0..3 {
        let _ = window.frame(scene(tiled, &caches));
    }
    assert!(iced_texture_cache::testing::snapshot_version(&window.renderer, &caches.a).is_none());
    for _ in 0..iced_texture_cache::testing::GLASS_CACHE_IDLE_FRAMES + 2 {
        let _ = window.frame(scene(START, &caches));
    }
    assert!(
        parts
            .iter()
            .all(|&id| !iced_texture_cache::testing::holds_texture(&window.renderer, id))
    );
    assert!(
        (7..=8).contains(&iced_texture_cache::testing::texture_count(
            &window.renderer
        ))
    );
    force_tiles(false);
}

/// Replay the parent at `begin_frame` before requesting the child at reset.
/// Both captures must see the child's original window placement.
fn assert_parent_capture_preserves_child_placement(renderer: fn() -> Renderer) {
    use iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::TextureRenderer as _;
    use iced_texture_cache::effect::{Backdrop, BackdropEdge};

    let parent = TextureCache::new();
    let child = TextureCache::new();
    let scene = |read_child: bool| {
        let mut members: Vec<El<'static>> = vec![
            cached(
                parent.clone(),
                stack![
                    space().width(80.0).height(48.0),
                    cached(
                        child.clone(),
                        solid(Color::from_rgb(1.0, 0.0, 0.0), 24.0, 24.0)
                    )
                    .translate(Vector::new(20.0, 12.0))
                ],
            )
            .into(),
            frosted(parent.clone())
                .radius(2.0)
                .width(1.0)
                .height(1.0)
                .into(),
        ];
        if read_child {
            members.push(
                layer(solid(Color::TRANSPARENT, 16.0, 16.0))
                    .translate(Vector::new(24.0, 16.0))
                    .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
                    .backdrop(Backdrop::of(child.clone()).edge(BackdropEdge::Mirror))
                    .into(),
            );
        }
        stack(members).into()
    };
    let mut window = Window::new(renderer());
    let probe = (22 * SIZE.width as usize + 30) * 4;
    let first = window.frame(scene(false));
    assert_eq!(&first[probe..probe + 4], &[255, 0, 0, 255]);
    let target =
        iced_texture_cache::FrameTarget::new(Size::new(SIZE.width as u32, SIZE.height as u32), 1.0)
            .unwrap();
    window.renderer.begin_frame(target).unwrap();
    assert!(
        iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &parent).is_some()
    );
    let second = window.frame(scene(true));
    assert_eq!(&second[probe..probe + 4], &[0, 255, 255, 255]);
}

#[test]
fn parent_capture_preserves_child_placement() {
    assert_parent_capture_preserves_child_placement(headless_tiny_skia);
}

/// A pane first appears as its source changes from red to green, then
/// reads that green on the frame the actual source changes to blue.
fn assert_fresh_glass_reads_previous_colour(renderer: fn() -> Renderer) {
    let mut reference = Window::new(renderer());
    let mut previous = None;
    let mut retained = Window::new(renderer());
    let caches = Caches::new();
    let first = reference.fresh_frame(START, &mut previous);
    assert_eq!(first, retained.frame(scene(START, &caches)));

    for (prior_channel, current_channel) in [(0, 1), (1, 2)] {
        let current = State {
            a_colour: current_channel,
            glass: Some((45.0, 8.0)),
            ..START
        };
        caches.a.invalidate();
        let expected = retained.frame(scene(current, &caches));
        let actual = reference.fresh_frame(current, &mut previous);
        assert_eq!(actual, expected);

        // The interior of the pane is over A's opaque striped background.
        // Its dominant channel follows the authored previous colour. Just
        // below the pane A visibly draws the current colour in the same shot.
        let dominant = |y| {
            let index = (y * SIZE.width as usize + 65) * 4;
            let rgb = &actual[index..index + 3];
            (0..3).max_by_key(|&channel| rgb[channel]).unwrap()
        };
        assert_eq!(dominant(20), prior_channel);
        assert_eq!(dominant(43), current_channel);
    }
}

#[test]
fn fresh_glass_reads_previous_colour() {
    assert_fresh_glass_reads_previous_colour(headless_tiny_skia);
}

/// Draws `states` one frame each in one retained window, then the last one
/// `settle` frames more; `Err` with the first frame that differs from a
/// fresh window's.
/// Panes over a named source in their own scene (mirrored; or a
/// translucent turned group with a member) follow the source and the
/// scene, retained as fresh: the source moved, the pane
/// painted before it, A a group, A in tiles, A filtered.
fn assert_named_backdrops_follow_their_sources(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    for pane in [3, 4] {
        for pane_first in [false, true] {
            let base = State {
                pane,
                pane_first,
                ..START
            };
            assert_named_source_starts_missing(renderer, base);
            let states = [
                START,
                base,
                State {
                    b_overflow: true,
                    ..base
                },
                State {
                    a_group: true,
                    ..base
                },
                State {
                    a_large: true,
                    ..base
                },
                State {
                    a_filter: 1,
                    ..base
                },
                base,
            ];
            if let Err(error) = replay(renderer, &states, 2) {
                failures.push(format!("pane {pane}, first {pane_first}: {error}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A pane with a backdrop filter (here the root's, variant 1), replaced in
/// its slot among A's members by a layer with a member of its own (the
/// group pane), draws the new layer's own plane. Found by takeover 6 (775
/// px by up to 80 steps); the cause was not of backdrops: a layer kept its
/// texture when its content's widget tree changed shape
/// (`a_layer_whose_content_changes_shape_records_it`).
#[test]
fn a_backdrop_pane_replaced_by_a_layer_with_members_draws_it() {
    let caches = Caches::new();
    let mut window = Window::new(headless_tiny_skia());
    let mut failures = Vec::new();
    let mut previous = None;
    assert_named_source_starts_missing(headless_tiny_skia, State { pane: 4, ..START });
    for state in [State { pane: 1, ..START }, State { pane: 4, ..START }] {
        let retained = window.frame(scene(state, &caches));
        let reference = fresh_with_previous_b(headless_tiny_skia, state, previous);
        let (difference, pixels) = worst(&retained, &reference);
        if difference != 0 {
            failures.push(format!("pane {}: {pixels} px by {difference}", state.pane));
        }
        previous = Some(state);
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

#[test]
fn named_backdrops_follow_their_sources() {
    assert_named_backdrops_follow_their_sources(headless_tiny_skia);
}

/// Every backdrop pane as a plane of `A`'s 3D context (review r1 findings
/// 5–9: the paths `context_with_backdrops` resolves piece by piece) follows
/// the scene, retained as fresh: `B` moved, the pane painted before it, `B`
/// a context of its own, `A`'s plane repainted, `A` made a group (flat)
/// and back, the pane changed.
fn assert_three_d_backdrops_follow_their_scene(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    for pane in 1..=7 {
        let base = State {
            pane,
            a_preserve: true,
            ..START
        };
        if matches!(pane, 3 | 4) {
            assert_named_source_starts_missing(renderer, base);
        }
        let states = [
            State {
                a_preserve: true,
                ..START
            },
            base,
            State {
                b_overflow: true,
                ..base
            },
            State {
                pane_first: true,
                ..base
            },
            State {
                b_preserve: true,
                ..base
            },
            // A's plane repainted by a fill that tells it itself (a colour
            // change would need the application's invalidation).
            State { fill: 1, ..base },
            State {
                fill: 1,
                fill_paint: 1,
                ..base
            },
            State {
                a_group: true,
                ..base
            },
            State {
                pane: pane % 7 + 1,
                ..base
            },
            base,
        ];
        if let Err(error) = replay(renderer, &states, 2) {
            failures.push(format!("pane {pane}: {error}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn three_d_backdrops_follow_their_scene() {
    assert_three_d_backdrops_follow_their_scene(headless_tiny_skia);
}

fn replay(renderer: fn() -> Renderer, states: &[State], settle: usize) -> Result<(), String> {
    force_tiles(true);
    let caches = Caches::new();
    let mut window = Window::new(renderer());
    let last = *states.last().expect("a state");
    let frames = states
        .iter()
        .copied()
        .chain(std::iter::repeat_n(last, settle));
    let mut result = Ok(());
    let mut previous = None;
    for (frame, state) in frames.enumerate() {
        let retained = window.frame(scene(state, &caches));
        let reference = fresh_with_previous_b(renderer, state, previous);
        let (difference, pixels) = worst(&retained, &reference);
        if difference != 0 {
            result = Err(format!(
                "frame {frame}: {pixels} px differ by up to {difference} ({}); state {state:?}",
                where_worst(&retained, &reference)
            ));
            break;
        }
        previous = Some(state);
    }
    force_tiles(false);
    result
}

/// `DIFFERENTIAL_LONG` seeds 8, 12, 18 and 25, minimised: a backdrop pane
/// in a tiled group whose morph turns on, then off. Under the morph the
/// pane's backdrop is made while the group's own tiles behind it are not
/// all recorded; once they are, the group's surface tiles holding the pane
/// must be recorded again (their stamp covers the backdrop's inputs, the
/// generations of the tiles it reads), or the pane stays stale.
fn assert_backdrop_follows_the_tiles_behind_it(renderer: fn() -> Renderer) {
    let failures: Vec<String> = [1, 2]
        .into_iter()
        .filter_map(|pane| {
            let at_rest = State {
                a_large: true,
                a_group: true,
                pane,
                ..START
            };
            let morphed = State {
                a_morph: true,
                ..at_rest
            };
            // A turned large and grouped under the morph (its tiles first
            // recorded then), or at rest first.
            [
                vec![START, morphed, at_rest],
                vec![START, at_rest, morphed, at_rest],
            ]
            .into_iter()
            .find_map(|states| replay(renderer, &states, 3).err())
            .map(|error| format!("pane {pane}: {error}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A filtered `A` (and a pane's backdrop over it) whose fill's paint
/// changes by its own region invalidation alone (no new version): the
/// filtered picture, the backdrop and the surfaces holding them follow the
/// texture re-recorded.
fn assert_filters_follow_a_region_invalidation(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    for a_filter in 0..4 {
        for (a_large, a_group, pane) in [
            (false, false, 0),
            (false, true, 1),
            (true, false, 0),
            (true, true, 2),
        ] {
            if a_filter == 0 && pane == 0 {
                continue;
            }
            let before = State {
                a_filter,
                a_large,
                a_group,
                pane,
                fill: 1,
                a_auto: false,
                ..START
            };
            let after = State {
                fill_paint: 1,
                ..before
            };
            if let Err(error) = replay(renderer, &[START, before, after], 2) {
                failures.push(format!(
                    "filter {a_filter}, large {a_large}, group {a_group}, pane {pane}: {error}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn filters_follow_a_region_invalidation() {
    assert_filters_follow_a_region_invalidation(headless_tiny_skia);
}

#[test]
fn a_backdrop_pane_in_a_tiled_group_follows_the_tiles_behind_it() {
    assert_backdrop_follows_the_tiles_behind_it(headless_tiny_skia);
}

/// A named source's content: an opaque block with a translucent patch over
/// it and transparent space around both. Keep the patch farther than the
/// blur reach from the transparent edge, so the filtered alpha over the
/// patch is one and only the block colour lies under the fading edge.
fn source_content(colour: Color) -> El<'static> {
    stack![
        space().width(90.0).height(60.0),
        solid(colour, 64.0, 42.0),
        // Record the patch with the block so Root and the publication have
        // the same stored input before the fractional translation.
        at(
            solid(Color::from_rgba(0.1, 0.8, 0.2, 0.4), 22.0, 15.0),
            30.0,
            16.0
        ),
    ]
    .into()
}

/// The pane of the named-source references: plain (memberless, transparent), or
/// a translucent group with a member; turned, on a fractional place,
/// blurred and inverted.
fn reference_pane(
    backdrop: Option<iced_texture_cache::effect::Backdrop>,
    group: bool,
    at: Vector,
) -> El<'static> {
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::values::Length;
    let content: El<'static> = if group {
        stack![
            solid(Color::from_rgba(0.9, 0.2, 0.1, 0.5), 34.0, 22.0),
            layer(solid(Color::from_rgba(0.1, 0.3, 0.9, 0.6), 12.0, 10.0))
                .translate(Vector::new(15.0, 8.0)),
        ]
        .into()
    } else {
        solid(Color::TRANSPARENT, 34.0, 22.0)
    };
    let mut pane = layer(content);
    if let Some(backdrop) = backdrop {
        pane = pane
            .backdrop_filter(FilterList::new([
                Filter::Blur(Length::px(2.5)),
                Filter::Invert(0.7),
            ]))
            .backdrop(backdrop);
    }
    pane.opacity(if group { 0.6 } else { 1.0 })
        .transform(TransformList::new().rotate(Degrees(13.0)))
        .translate(at)
        .into()
}

/// The mirrored filter sees the same picture from a Root and from
/// a published named snapshot. The root scene's layer is a passive
/// backdrop root (an identity filter that is not `none`), so its pane reads
/// the source over transparent, as the snapshot holds it. Both root and
/// named backdrops composite their filtered picture `F` `source-over` the
/// destination per W3C Filter Effects Level 2 §2.1 Step 7, so translucent `F`
/// over the opaque painted block keeps the block intact regardless of the
/// window clear colour (matching `colour` or white).
fn assert_named_mirror_matches_the_root(renderer: fn() -> Renderer) {
    use iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::effect::{Backdrop, BackdropEdge};
    let colour = Color::from_rgb(0.85, 0.75, 0.2);
    let place = Vector::new(10.25, 8.5);
    let inner = Vector::new(40.5, 24.75);
    let mut failures = Vec::new();
    for tiles in [false, true] {
        force_tiles(tiles);
        for group in [false, true] {
            let root_scene = || -> El<'static> {
                layer(
                    cached(
                        TextureCache::new(),
                        stack(vec![
                            source_content(colour),
                            reference_pane(Some(Backdrop::root().into()), group, inner),
                        ]),
                    )
                    // A passive backdrop root (an identity filter, not `none`:
                    // Filter Effects 2 §3): the pane reads only this layer's
                    // picture, as the named snapshot holds it.
                    .filter(FilterList::new([Filter::Invert(0.0)]))
                    .translate(place),
                )
                .into()
            };
            let published = Window::new(renderer()).frame_over(root_scene(), colour);
            let white_root = Window::new(renderer()).frame(root_scene());
            // (73,49) is inside the opaque block and the turned pane. Its
            // blur reads transparent neighbours, so its F is translucent;
            // source-over keeps the opaque block intact on either clear.
            let probe = (49 * SIZE.width as usize + 73) * 4;
            let probe = probe..probe + 4;
            assert_eq!(published[probe.clone()], white_root[probe.clone()]);
            for same_scene in [false, true] {
                let named = TextureCache::new();
                let named_scene = |backdrop| -> El<'static> {
                    let members: Vec<El<'static>> = vec![
                        cached(named.clone(), source_content(colour))
                            .translate(place)
                            .into(),
                        reference_pane(backdrop, group, place + inner),
                    ];
                    if same_scene {
                        layer(stack(members)).into()
                    } else {
                        iced::widget::stack(members).into()
                    }
                };
                // Before the first publication the reader draws just
                // its own content, for either scene arrangement.
                let unread = Window::new(renderer()).frame_over(named_scene(None), colour);
                assert_ne!(worst(&unread, &published).0, 0);
                let read = || {
                    Some(
                        Backdrop::of(named.clone())
                            .edge(BackdropEdge::Mirror)
                            .into(),
                    )
                };
                let mut window = Window::new(renderer());
                for (frame, want) in [&unread, &published].into_iter().enumerate() {
                    let got = window.frame_over(named_scene(read()), colour);
                    let (difference, pixels) = worst(&got, want);
                    let drifted = beyond_edge_drift(
                        &got,
                        want,
                        luminate_testkit::tolerance::GPU_VS_REFERENCE.levels,
                    );
                    println!(
                        "named mirror: tiles {tiles}, group {group}, same scene {same_scene}, \
                         frame {frame}: {pixels} px differ by up to {difference}, \
                         {drifted} past a 1 px edge drift"
                    );
                    // Frame 0 is one pipeline (the unpublished read draws the
                    // pane alone): exact but for one level of rounding
                    // (ROUNDING).
                    // Frame 1 compares two pipelines. The Root reader lies in
                    // a layer at a fractional translation, so its pane (and
                    // member) are rasterised in the layer's lattice and the
                    // layer is then resampled; the named reader's pane is
                    // rasterised in the window's lattice. Measured: every
                    // difference above 2 levels lies within 1.5 px of the
                    // pane's or the member's edge (up to 28 levels there, the
                    // anti-aliased edge resampled once more), and the
                    // interior is within 2. Tolerance: GPU_VS_REFERENCE (<= 2
                    // levels), and <= GEOMETRIC_DRIFT_PX (1 px) of drift on edges.
                    if (frame == 0 && difference > luminate_testkit::tolerance::ROUNDING.levels)
                        || (frame == 1 && drifted > 0)
                    {
                        failures.push(format!(
                            "tiles {tiles}, group {group}, same scene {same_scene}, \
                             frame {frame}: {pixels} px by {difference}; {}",
                            where_worst(&got, want)
                        ));
                    }
                }
                let white_named = window.frame(named_scene(read()));
                let probe_diff = white_named[probe.clone()]
                    .iter()
                    .zip(&published[probe.clone()])
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap_or(0);
                // The same pane read twice, each through one 8-bit store:
                // ROUNDING.
                assert!(
                    probe_diff <= luminate_testkit::tolerance::ROUNDING.levels,
                    "probe differs by {probe_diff} (one store's rounding): {:?} vs {:?}",
                    &white_named[probe.clone()],
                    &published[probe.clone()]
                );
            }
        }
    }
    force_tiles(false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_named_mirror_matches_the_root() {
    assert_named_mirror_matches_the_root(headless_tiny_skia);
}

/// A pane inside the source it reads sees the source's previous frame.
/// Its first frame: a transparent backdrop, its own content drawn — the
/// same as the pane with no backdrop filter. Its second: the source's
/// first frame under it — the same as the pane reading its backdrop root
/// over a plain copy of its own first-frame self; the filter (inverting an
/// opaque picture) makes the backdrop opaque, so the copy is hidden.
fn assert_feedback_reads_the_previous_frame(renderer: fn() -> Renderer) {
    use iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::effect::{Backdrop, BackdropEdge};
    let colour = Color::from_rgb(0.85, 0.75, 0.2);
    let blue = Color::from_rgba(0.1, 0.3, 0.9, 0.5);
    let at = Vector::new(12.0, 10.0);
    let pane = |backdrop: Option<Backdrop>| -> El<'static> {
        let pane = layer(solid(blue, 30.0, 20.0)).translate(at);
        match backdrop {
            Some(backdrop) => pane
                .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
                .backdrop(backdrop)
                .into(),
            None => pane.into(),
        }
    };
    let scene = |source: &TextureCache, members: Vec<El<'static>>| -> El<'static> {
        let mut all = vec![solid(colour, 64.0, 42.0)];
        all.extend(members);
        cached(source.clone(), stack(all))
            .translate(Vector::new(6.0, 5.0))
            .into()
    };
    let source = TextureCache::new();
    let mut window = Window::new(renderer());
    let feedback = || {
        pane(Some(
            Backdrop::of(source.clone())
                .edge(BackdropEdge::Mirror)
                .into(),
        ))
    };
    let first = window.frame(scene(&source, vec![feedback()]));
    let asked_first = window.asked;
    let second = window.frame(scene(&source, vec![feedback()]));
    let plain = TextureCache::new();
    let want_first = Window::new(renderer()).frame(scene(&plain, vec![pane(None)]));
    let reference = TextureCache::new();
    let want_second = Window::new(renderer()).frame(scene(
        &reference,
        vec![pane(None), pane(Some(Backdrop::root().into()))],
    ));
    let (d1, p1) = worst(&first, &want_first);
    let (d2, p2) = worst(&second, &want_second);
    println!("feedback: first frame {p1} px by {d1}; second {p2} px by {d2}; asked {asked_first}");
    assert_eq!(
        (d1, d2),
        (0, 0),
        "first {p1} px by {d1}, second {p2} px by {d2}"
    );
    assert!(asked_first, "the first frame asks for the next");
}

#[test]
fn feedback_reads_the_previous_frame() {
    assert_feedback_reads_the_previous_frame(headless_tiny_skia);
}

/// Feedback runs on its own while its source changes and stops once it
/// settles (a halving brightness over a translucent pane converges); a
/// change of the source's content starts it again.
/// A feedback side: `source` holds a plain `colour` rectangle and a
/// translucent pane whose backdrop is `reads` (mirrored, at half
/// brightness), placed at `x`.
fn feedback_side(
    source: &TextureCache,
    reads: &TextureCache,
    colour: Color,
    x: f32,
) -> El<'static> {
    use iced_animate::filter::Filter;
    let blue = Color::from_rgba(0.1, 0.3, 0.9, 0.5);
    feedback_side_with(
        source,
        reads,
        None,
        colour,
        x,
        Filter::Brightness(0.5),
        blue,
    )
}

/// [`feedback_side`] with an explicit cache handle for its feedback pane.
fn feedback_side_cached(
    source: &TextureCache,
    reads: &TextureCache,
    pane_cache: &TextureCache,
    colour: Color,
    x: f32,
) -> El<'static> {
    use iced_animate::filter::Filter;
    let blue = Color::from_rgba(0.1, 0.3, 0.9, 0.5);
    feedback_side_with(
        source,
        reads,
        Some(pane_cache),
        colour,
        x,
        Filter::Brightness(0.5),
        blue,
    )
}

/// [`feedback_side`] with another backdrop filter and pane colour.
fn feedback_side_with(
    source: &TextureCache,
    reads: &TextureCache,
    pane_cache: Option<&TextureCache>,
    colour: Color,
    x: f32,
    filter: iced_animate::filter::Filter,
    pane: Color,
) -> El<'static> {
    use iced_animate::filter::FilterList;
    use iced_texture_cache::effect::{Backdrop, BackdropEdge};
    let mut pane_layer = layer(solid(pane, 30.0, 20.0))
        .backdrop_filter(FilterList::new([filter]))
        .backdrop(Backdrop::of(reads.clone()).edge(BackdropEdge::Mirror))
        .translate(Vector::new(12.0, 10.0));
    if let Some(cache) = pane_cache {
        pane_layer = pane_layer.cache(cache.clone());
    }
    cached(
        source.clone(),
        stack![solid(colour, 64.0, 42.0), pane_layer],
    )
    .translate(Vector::new(x, 5.0))
    .into()
}

/// Feedback that never reaches a fixed point is not stopped. A pane
/// with no colour of its own inverting its own previous frame flips every
/// frame: it asks for every next frame, and consecutive frames differ.
fn assert_oscillating_feedback_runs_on(renderer: fn() -> Renderer) {
    use iced_animate::filter::Filter;
    let source = TextureCache::new();
    let mut window = Window::new(renderer());
    let colour = Color::from_rgb(0.85, 0.75, 0.2);
    let side = || {
        feedback_side_with(
            &source,
            &source,
            None,
            colour,
            6.0,
            Filter::Invert(1.0),
            Color::TRANSPARENT,
        )
    };
    let mut last = window.frame(side());
    for frame in 1..40 {
        assert!(window.asked, "frame {frame}: still running");
        let next = window.frame(side());
        if frame > 2 {
            assert_ne!(worst(&last, &next).0, 0, "frame {frame}: it flips");
        }
        last = next;
    }
}

#[test]
fn oscillating_feedback_runs_on() {
    assert_oscillating_feedback_runs_on(headless_tiny_skia);
}

/// Two windows' feedback reads on one thread are each published by their
/// own window's frame boundaries only. Found earlier: one
/// window's boundary published (and compared) the other's panes with its
/// own renderer and frame count. Each of two windows drawn in turn, one a
/// frame behind the other, draws what it draws alone, and settles alike.
fn assert_feedback_windows_are_independent(renderer: fn() -> Renderer) {
    let colour = Color::from_rgb(0.85, 0.75, 0.2);
    let alone = {
        let source = TextureCache::new();
        let mut window = Window::new(renderer());
        (0..14)
            .map(|_| window.frame(feedback_side(&source, &source, colour, 6.0)))
            .collect::<Vec<_>>()
    };
    let (a, b) = (TextureCache::new(), TextureCache::new());
    let (mut first, mut second) = (Window::new(renderer()), Window::new(renderer()));
    let _ = first.frame(feedback_side(&a, &a, colour, 6.0));
    for frame in 0..13 {
        let x = first.frame(feedback_side(&a, &a, colour, 6.0));
        let y = second.frame(feedback_side(&b, &b, colour, 6.0));
        let (dx, px) = worst(&x, &alone[frame + 1]);
        let (dy, py) = worst(&y, &alone[frame]);
        assert_eq!(
            (dx, dy),
            (0, 0),
            "frame {frame}: first {px} px off, second {py} px off"
        );
    }
}

#[test]
fn feedback_windows_are_independent() {
    assert_feedback_windows_are_independent(headless_tiny_skia);
}

/// The stop is a true fixed point, not a freeze: the settled picture
/// is the one a window drawing every frame (asked or not) and publishing
/// every capture (`testing::feedback_never_same`) reaches after 60.
fn assert_feedback_settles(renderer: fn() -> Renderer) {
    let side = feedback_side_cached;
    // One source reading itself: runs, settles, runs again on a change.
    let source = TextureCache::new();
    let pane = TextureCache::new();
    let mut window = Window::new(renderer());
    let reference = TextureCache::new();
    let reference_pane = TextureCache::new();
    let mut always = Window::new(renderer());
    let mut colour = Color::from_rgb(0.85, 0.75, 0.2);
    let mut runs = Vec::new();
    for change in 0..2 {
        if change == 1 {
            colour = Color::from_rgb(0.2, 0.7, 0.8);
            source.invalidate();
            reference.invalidate();
        }
        // The reference runs every frame and publishes every capture,
        // whatever the change detection says.
        iced_texture_cache::testing::feedback_never_same(true);
        let mut want = Vec::new();
        for _ in 0..60 {
            want = always.frame(side(&reference, &reference, &reference_pane, colour, 6.0));
        }
        iced_texture_cache::testing::feedback_never_same(false);
        let mut last = window.frame(side(&source, &source, &pane, colour, 6.0));
        let mut run = 1;
        while window.asked && run < 60 {
            last = window.frame(side(&source, &source, &pane, colour, 6.0));
            run += 1;
        }
        let again = window.frame(side(&source, &source, &pane, colour, 6.0));
        assert_eq!(worst(&last, &again).0, 0, "settled after {run} frames");
        let (difference, pixels) = worst(&last, &want);
        assert_eq!(
            difference, 0,
            "change {change}: settled {pixels} px away from the fixed point"
        );
        assert!(run < 60, "feedback settles (change {change})");
        assert!(
            run > 2,
            "feedback ran on its own (change {change}: {run} frames)"
        );
        runs.push(run);
    }
    println!("feedback settled after {runs:?} frames");
}

#[test]
fn feedback_settles() {
    assert_feedback_settles(headless_tiny_skia);
}

/// A cycle through two sources (A's pane reads B, B's pane reads A)
/// draws the same frames whichever of the two is drawn first.
fn assert_feedback_ignores_draw_order(renderer: fn() -> Renderer) {
    let side = feedback_side;
    // Each window its own caches: what one renderer notes of a cache is not
    // the other's.
    let (a, b) = (TextureCache::new(), TextureCache::new());
    let (a2, b2) = (TextureCache::new(), TextureCache::new());
    let (ca, cb) = (
        Color::from_rgb(0.85, 0.75, 0.2),
        Color::from_rgb(0.3, 0.6, 0.9),
    );
    let mut ab = Window::new(renderer());
    let mut ba = Window::new(renderer());
    for frame in 0..6 {
        let first: El<'static> =
            iced::widget::stack![side(&a, &b, ca, 4.0), side(&b, &a, cb, 80.0)].into();
        let second: El<'static> =
            iced::widget::stack![side(&b2, &a2, cb, 80.0), side(&a2, &b2, ca, 4.0)].into();
        let (x, y) = (ab.frame(first), ba.frame(second));
        let (difference, pixels) = worst(&x, &y);
        assert_eq!(
            difference, 0,
            "frame {frame}: {pixels} px differ by the draw order"
        );
    }
}

#[test]
fn feedback_ignores_draw_order() {
    assert_feedback_ignores_draw_order(headless_tiny_skia);
}

/// A layer replaced in its slot by a layer of other content (the same
/// widget, so iced keeps its state and texture) records the new content:
/// the content's widget tree changed shape. Found through the harness's
/// group pane (`a_backdrop_pane_replaced_by_a_layer_with_members_draws_it`);
/// at HEAD 2504116 too (600 px with a member, 720 without, by 25 steps).
/// A paint change within the same shape (a new colour) must still be told
/// (`TextureCache::invalidate`), as the layer's documentation says; not
/// asserted here.
#[test]
fn a_layer_whose_content_changes_shape_records_it() {
    use iced_animate::filter::{Filter, FilterList};
    let pane = |filtered: bool| -> El<'static> {
        let pane = layer(solid(Color::TRANSPARENT, 30.0, 24.0));
        let pane = if filtered {
            pane.backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
        } else {
            pane
        };
        pane.translate(Vector::new(10.0, 12.0)).into()
    };
    let group = |member: bool| -> El<'static> {
        let mut members = vec![solid(Color::from_rgb(0.9, 0.2, 0.1), 30.0, 24.0)];
        if member {
            members.push(
                layer(solid(Color::from_rgb(0.1, 0.3, 0.9), 12.0, 10.0))
                    .translate(Vector::new(14.0, 9.0))
                    .into(),
            );
        }
        layer(stack(members))
            .translate(Vector::new(10.0, 12.0))
            .into()
    };
    let scene = |cache: &TextureCache, slot: El<'static>| -> El<'static> {
        cached(
            cache.clone(),
            stack(vec![solid(PALETTE[0], 90.0, 50.0), slot]),
        )
        .into()
    };
    let mut failures = Vec::new();
    for filtered in [true, false] {
        for member in [true, false] {
            let cache = TextureCache::new();
            let mut window = Window::new(headless_tiny_skia());
            let _ = window.frame(scene(&cache, pane(filtered)));
            for frame in 0..2 {
                let got = window.frame(scene(&cache, group(member)));
                let want = Window::new(headless_tiny_skia())
                    .frame(scene(&TextureCache::new(), group(member)));
                let (difference, pixels) = worst(&got, &want);
                println!(
                    "replaced slot: filtered {filtered}, member {member}, frame {frame}: \
                     {pixels} px by {difference}"
                );
                if difference != 0 {
                    failures.push(format!(
                        "filtered {filtered}, member {member}, frame {frame}: {pixels} px by {difference}"
                    ));
                }
            }
        }
    }
    // Back: the plain pane again.
    let cache = TextureCache::new();
    let mut window = Window::new(headless_tiny_skia());
    let _ = window.frame(scene(&cache, group(true)));
    let got = window.frame(scene(&cache, pane(false)));
    let want = Window::new(headless_tiny_skia()).frame(scene(&TextureCache::new(), pane(false)));
    let (difference, pixels) = worst(&got, &want);
    if difference != 0 {
        failures.push(format!("group to pane: {pixels} px by {difference}"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_for(GPU_MIB, 128)
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn parent_capture_preserves_child_placement() {
        assert_parent_capture_preserves_child_placement(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn pending_run_preserves_stacking_layer_overflow() {
        let mut window = Window::new(headless_wgpu());
        let blue = Color::from_rgb(0.0, 0.0, 1.0);
        let red = Color::from_rgb(1.0, 0.0, 0.0);
        let scene = || {
            stack![
                space().width(SIZE.width).height(SIZE.height),
                layer(solid(red, 12.0, 12.0)).translate(Vector::new(90.0, 40.0)),
                at(
                    layer(stack![
                        solid(Color::BLACK, 20.0, 20.0),
                        layer(solid(blue, 15.0, 15.0)).translate(Vector::new(60.0, 0.0)),
                    ])
                    .translate(Vector::new(-40.0, 0.0))
                    .live_at_rest(true),
                    0.0,
                    100.0,
                ),
            ]
            .into()
        };
        // The first draw warms the member tree. On the next frame the
        // visible child uses the attachment found by a single traversal.
        let _ = window.frame(scene());
        let shot = window.frame(scene());
        // The narrow stacking layer flushes the pending red square. Its
        // parent is offscreen, but the blue member overflows into view.
        assert_eq!(shot.len(), SIZE.width as usize * SIZE.height as usize * 4);
        for (index, &pixel) in shot.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (index % SIZE.width as usize, index / SIZE.width as usize);
            let expected = if (90..102).contains(&x) && (40..52).contains(&y) {
                [255, 0, 0, 255]
            } else if (20..35).contains(&x) && (100..115).contains(&y) {
                [0, 0, 255, 255]
            } else {
                [255; 4]
            };
            assert_eq!(pixel, expected, "pixel ({x}, {y})");
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn grouped_root_composites_the_picture_over_the_filtered_prefix() {
        use iced_texture_cache::effect::{Backdrop, BackdropEdge};

        let colour = Color::from_rgb(0.85, 0.75, 0.2);
        let place = Vector::new(10.25, 8.5);
        let inner = Vector::new(40.5, 24.75);
        let named = TextureCache::new();
        let named_scene = || {
            iced::widget::stack![
                cached(named.clone(), source_content(colour)).translate(place),
                reference_pane(
                    Some(
                        Backdrop::of(named.clone())
                            .edge(BackdropEdge::Mirror)
                            .into(),
                    ),
                    true,
                    place + inner,
                ),
            ]
            .into()
        };
        let mut window = Window::new(headless_wgpu());
        let _ = window.frame_over(named_scene(), colour);
        let published = window.frame_over(named_scene(), colour);
        let root_scene = cached(
            TextureCache::new(),
            stack(vec![
                source_content(colour),
                reference_pane(Some(Backdrop::root().into()), true, inner),
            ]),
        )
        .translate(place)
        .into();
        let root = Window::new(headless_wgpu()).frame_over(root_scene, colour);
        let pixel = (40 * SIZE.width as usize + 65) * 4;
        // This pixel lies wholly inside the pane with an opaque filtered
        // backdrop F=[92,102,158] and destination D=[217,191,51]. In linear
        // light (`Rgba8UnormSrgb`), premultiplied P=[168,35,15,128] gives
        // 0.6*(P + (1-128/255)*F) + 0.4*D -> [195, 139, 97, 255]. In encoded
        // sRGB (`web-colors`), premultiplied P=[115,26,12,128] gives
        // [184, 122, 75, 255]. Tolerance (GPU_VS_REFERENCE, GPU against an f64
        // reference): <= 2 levels per channel; each path stores F, P and the
        // result in 8 bits on its own route.
        let expected = if iced_texture_cache::CACHE_FORMAT.is_srgb() {
            [195_u8, 139, 97, 255]
        } else {
            [184_u8, 122, 75, 255]
        };
        let near = |got: &[u8]| {
            got.iter().zip(expected).all(|(got, want)| {
                got.abs_diff(want) <= luminate_testkit::tolerance::GPU_VS_REFERENCE.levels
            })
        };
        assert!(
            near(&published[pixel..pixel + 4]),
            "{:?}",
            &published[pixel..pixel + 4]
        );
        assert!(
            near(&root[pixel..pixel + 4]),
            "{:?}",
            &root[pixel..pixel + 4]
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn fresh_glass_reads_previous_colour() {
        assert_fresh_glass_reads_previous_colour(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn retained_equals_fresh() {
        // Eight seeds at a time: each holds up to two devices (the retained
        // window's and a fresh one's), and a 4 GB GPU (RTX 3050 laptop)
        // holds about sixty headless renderers at once.
        assert_retained_equals_fresh(headless_wgpu, 8);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_backdrop_pane_in_a_tiled_group_follows_the_tiles_behind_it() {
        assert_backdrop_follows_the_tiles_behind_it(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn three_d_backdrops_follow_their_scene() {
        assert_three_d_backdrops_follow_their_scene(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn feedback_reads_the_previous_frame() {
        assert_feedback_reads_the_previous_frame(headless_wgpu);
    }

    /// Per-window publication on wgpu: settles through the GPU's change reduction, its answers
    /// arriving frames later.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn feedback_settles() {
        assert_feedback_settles(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn oscillating_feedback_runs_on() {
        assert_oscillating_feedback_runs_on(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn feedback_windows_are_independent() {
        assert_feedback_windows_are_independent(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn feedback_ignores_draw_order() {
        assert_feedback_ignores_draw_order(headless_wgpu);
    }
}
