//! The embedded gutter ([`Scrollbar::with_spacing`]): the settled layout
//! is a function of the content, the limits and the settings, not of how
//! the scrollable got there (D36, D37), and [`Gutter::Always`] reserves it
//! whatever the content. The four cases are analysed in
//! `Scrollable::layout`.

use super::*;

/// The available length along the scrolling axis.
const MAIN: f32 = 100.0;
/// The available length across it.
const CROSS: f32 = 200.0;
/// What the gutter takes across: width 10, margin 0, spacing 5.
const GUTTER: f32 = 15.0;

/// How content's length along the scrolling axis follows the length it is
/// given across it.
#[derive(Debug, Clone, Copy)]
enum Flow {
    /// `area / cross`: text that re-wraps, longer when narrower.
    Wrap(f32),
    /// `cross * ratio`: a kept aspect ratio, shorter when narrower.
    Aspect(f32),
}

impl Flow {
    fn along(self, cross: f32) -> f32 {
        match self {
            Flow::Wrap(area) => area / cross,
            Flow::Aspect(ratio) => cross * ratio,
        }
    }
}

/// Content that fills the cross axis and is as long as its [`Flow`] says.
struct Content {
    flow: Flow,
    vertical: bool,
}

impl Widget<(), iced_core::Theme, crate::Renderer> for Content {
    fn size(&self) -> Size<Length> {
        if self.vertical {
            Size::new(Length::Fill, Length::Shrink)
        } else {
            Size::new(Length::Shrink, Length::Fill)
        }
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &crate::Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        let size = if self.vertical {
            let cross = limits.max().width;
            Size::new(cross, self.flow.along(cross))
        } else {
            let cross = limits.max().height;
            Size::new(self.flow.along(cross), cross)
        };
        layout::Node::new(size)
    }

    fn draw(
        &self,
        _tree: &Tree,
        _renderer: &mut crate::Renderer,
        _theme: &iced_core::Theme,
        _style: &renderer::Style,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
    }
}

type TestScrollable = Scrollable<'static, (), iced_core::Theme, crate::Renderer>;

/// The embedded scrollbar of these tests (spacing alone: [`Gutter::Auto`]).
fn embedded() -> Scrollbar {
    Scrollbar::new().with_spacing(5.0)
}

fn scrollable_of(flow: Flow, vertical: bool, bar: Scrollbar) -> TestScrollable {
    let direction = if vertical {
        Direction::Vertical(bar)
    } else {
        Direction::Horizontal(bar)
    };
    Scrollable::with_direction(Element::new(Content { flow, vertical }), direction)
        .width(Length::Fill)
        .height(Length::Fill)
}

/// What a layout decided: the scrollable's size and its content's bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Settled {
    size: Size,
    content: Rectangle,
    vertical: bool,
}

impl Settled {
    fn gutter(self) -> bool {
        if self.vertical {
            self.content.width < self.size.width
        } else {
            self.content.height < self.size.height
        }
    }
}

/// One scrollable's widget tree, relaid out the way a window relays out.
struct Window {
    renderer: crate::Renderer,
    tree: Tree,
    vertical: bool,
    bar: Scrollbar,
}

impl Window {
    /// A fresh window showing `flow` with the [`embedded`] scrollbar.
    fn new(flow: Flow, vertical: bool) -> Self {
        Self::with_bar(flow, vertical, embedded())
    }

    fn with_bar(flow: Flow, vertical: bool, bar: Scrollbar) -> Self {
        let scrollable = scrollable_of(flow, vertical, bar);
        Self {
            renderer: crate::testing::headless_tiny_skia(),
            tree: Tree::new(&scrollable as &dyn Widget<(), iced_core::Theme, crate::Renderer>),
            vertical,
            bar,
        }
    }

    /// Rebuilds the view with `flow` and lays it out with `cross` across
    /// the scrolling axis and [`MAIN`] along it.
    fn layout(&mut self, flow: Flow, cross: f32) -> Settled {
        let mut scrollable = scrollable_of(flow, self.vertical, self.bar);
        scrollable.diff(&mut self.tree);
        let max = if self.vertical {
            Size::new(cross, MAIN)
        } else {
            Size::new(MAIN, cross)
        };
        let node = scrollable.layout(
            &mut self.tree,
            &self.renderer,
            &layout::Limits::new(Size::ZERO, max),
        );
        Settled {
            size: node.size(),
            content: node.children()[0].bounds(),
            vertical: self.vertical,
        }
    }

    /// Lays out at the new inputs, then again with nothing changed: the
    /// first layout must already be the settled one, and every later one
    /// must repeat it (no oscillation).
    fn settle(&mut self, flow: Flow, cross: f32) -> Settled {
        let first = self.layout(flow, cross);
        for again in 1..=4 {
            let next = self.layout(flow, cross);
            assert_eq!(
                next, first,
                "{flow:?} at {cross}: layout {again} after arriving differs from the first"
            );
        }
        first
    }
}

/// One way of arriving at the target: a layout at other inputs first.
#[derive(Debug, Clone, Copy)]
struct Prior {
    name: &'static str,
    flow: Flow,
    cross: f32,
}

/// The settled layout of `target` at [`CROSS`] after each history: a fresh
/// window, and each prior layout followed by the target. Checks that the
/// priors left both gutter states behind, so both arrival directions are
/// exercised.
fn histories(target: Flow, vertical: bool, priors: &[Prior]) -> Vec<(&'static str, Settled)> {
    let mut out = vec![("fresh", Window::new(target, vertical).settle(target, CROSS))];
    let mut before = Vec::new();
    for prior in priors {
        let mut window = Window::new(prior.flow, vertical);
        before.push(window.settle(prior.flow, prior.cross).gutter());
        out.push((prior.name, window.settle(target, CROSS)));
    }
    assert!(
        before.contains(&true) && before.contains(&false),
        "{target:?}: the priors must arrive from both gutter states: {before:?}"
    );
    out
}

fn assert_history_free(target: Flow, vertical: bool, priors: &[Prior]) -> Settled {
    let all = histories(target, vertical, priors);
    let (_, fresh) = all[0];
    for (name, settled) in &all {
        assert_eq!(
            *settled, fresh,
            "{target:?}: arriving {name} settles differently from a fresh window"
        );
    }
    fresh
}

/// Resizing (from wider and from narrower) and changing the content (from
/// less and from more) for [`Flow::Wrap`] targets.
fn wrap_priors(area: f32) -> [Prior; 4] {
    [
        Prior {
            name: "resized from wider",
            flow: Flow::Wrap(area),
            cross: 2.0 * CROSS,
        },
        Prior {
            name: "resized from narrower",
            flow: Flow::Wrap(area),
            cross: CROSS / 2.0,
        },
        Prior {
            name: "content added",
            flow: Flow::Wrap(5_000.0),
            cross: CROSS,
        },
        Prior {
            name: "content removed",
            flow: Flow::Wrap(60_000.0),
            cross: CROSS,
        },
    ]
}

fn aspect_priors(ratio: f32) -> [Prior; 4] {
    [
        Prior {
            name: "resized from wider",
            flow: Flow::Aspect(ratio),
            cross: 2.0 * CROSS,
        },
        Prior {
            name: "resized from narrower",
            flow: Flow::Aspect(ratio),
            cross: CROSS / 2.0,
        },
        Prior {
            name: "content added",
            flow: Flow::Aspect(0.1),
            cross: CROSS,
        },
        Prior {
            name: "content removed",
            flow: Flow::Aspect(1.0),
            cross: CROSS,
        },
    ]
}

/// Case 1: fits with and without the gutter. 15 000 / 200 = 75 and
/// 15 000 / 185 = 81: no gutter, from every history.
#[test]
fn content_that_fits_either_way_settles_without_the_gutter() {
    let flow = Flow::Wrap(15_000.0);
    assert!(flow.along(CROSS) <= MAIN && flow.along(CROSS - GUTTER) <= MAIN);
    let settled = assert_history_free(flow, true, &wrap_priors(15_000.0));
    assert!(!settled.gutter(), "{settled:?}");
}

/// Case 2: overflows with and without the gutter: the gutter, from every
/// history.
#[test]
fn content_that_overflows_either_way_settles_with_the_gutter() {
    let flow = Flow::Wrap(30_000.0);
    assert!(flow.along(CROSS) > MAIN && flow.along(CROSS - GUTTER) > MAIN);
    let settled = assert_history_free(flow, true, &wrap_priors(30_000.0));
    assert!(settled.gutter(), "{settled:?}");
}

/// Case 4: overflows only without the gutter (narrower content is shorter:
/// 200 × 0.52 = 104 > 100, 185 × 0.52 = 96.2). Neither state is
/// self-consistent; the gutter is the only one where the scrollbar does not
/// cover the content, from every history, without oscillating.
#[test]
fn content_that_overflows_only_without_the_gutter_settles_with_it() {
    let flow = Flow::Aspect(0.52);
    assert!(flow.along(CROSS) > MAIN && flow.along(CROSS - GUTTER) <= MAIN);
    let settled = assert_history_free(flow, true, &aspect_priors(0.52));
    assert!(settled.gutter(), "{settled:?}");
}

/// Case 4 on a horizontal scrollable: the same rule, the axes swapped.
#[test]
fn a_horizontal_scrollable_follows_the_same_rule() {
    let flow = Flow::Aspect(0.52);
    let settled = assert_history_free(flow, false, &aspect_priors(0.52));
    assert!(settled.gutter(), "{settled:?}");
    assert_eq!(settled.content.height, CROSS - GUTTER);
}

/// Case 3: overflows only with the gutter (19 000 / 200 = 95,
/// 19 000 / 185 = 102.7). Both states are self-consistent; D37 decided:
/// the gutter-less layout fits, so no gutter, from every history.
#[test]
fn content_that_overflows_only_with_the_gutter_settles_without_it() {
    let flow = Flow::Wrap(19_000.0);
    assert!(flow.along(CROSS) <= MAIN && flow.along(CROSS - GUTTER) > MAIN);
    let settled = assert_history_free(flow, true, &wrap_priors(19_000.0));
    assert!(!settled.gutter(), "{settled:?}");
}

/// Setting spacing alone embeds the bar with [`Gutter::Auto`]: the
/// content that fits gets the whole width.
#[test]
fn spacing_alone_does_not_always_reserve() {
    assert_eq!(embedded().gutter(), Gutter::Auto);
    let settled = Window::new(Flow::Wrap(15_000.0), true).settle(Flow::Wrap(15_000.0), CROSS);
    assert_eq!(settled.content.width, CROSS);
}

/// [`Gutter::Always`]: one content width in all four cases, in both
/// directions of every change, on both axes.
#[test]
fn always_keeps_one_content_width_whatever_the_content() {
    let bar = embedded().with_gutter(Gutter::Always);
    let cases = [
        Flow::Wrap(15_000.0),
        Flow::Wrap(19_000.0),
        Flow::Wrap(30_000.0),
        Flow::Aspect(0.52),
    ];
    for vertical in [true, false] {
        let across = |settled: Settled| {
            if vertical {
                settled.content.width
            } else {
                settled.content.height
            }
        };
        // One window walked through every case and back, resized between.
        let mut window = Window::with_bar(cases[0], vertical, bar);
        for flow in cases.iter().chain(cases.iter().rev()) {
            let _ = window.settle(*flow, CROSS / 2.0);
            let settled = window.settle(*flow, CROSS);
            assert!(settled.gutter(), "{flow:?}: {settled:?}");
            assert_eq!(across(settled), CROSS - GUTTER, "{flow:?}");
            let fresh = Window::with_bar(*flow, vertical, bar).settle(*flow, CROSS);
            assert_eq!(settled, fresh, "{flow:?}: differs from a fresh window");
        }
    }
}

/// [`Gutter::Always`] without spacing: a floating bar takes no space.
#[test]
fn always_on_a_floating_scrollbar_reserves_nothing() {
    let bar = Scrollbar::new().with_gutter(Gutter::Always);
    let flow = Flow::Wrap(30_000.0);
    let settled = Window::with_bar(flow, true, bar).settle(flow, CROSS);
    assert_eq!(settled.content.width, CROSS);
}
