//! D6 (item 4): a backdrop filter over a named source (`Backdrop::of`) on a
//! layer that is a group, under clips that are no rectangle, against a
//! reference composed independently of every backdrop path.
//!
//! The scene: a named source `S` (opaque, translucent and transparent
//! regions, drawn at the device's origin) and, beside it in paint order, a
//! layer `W` holding a clipping container that cuts a pane `P`. `P` reads
//! `S` mirrored at its box, inverted; its content is a translucent
//! rectangle and a translucent member layer, overlapping each other and the
//! backdrop; `P` has its own `filter` (grayscale) and a fractional opacity.
//! The clip is rotated (`W` turned, at a fractional place), skewed (`W`
//! skewed), or upright with `P` turned inside it, so in `P`'s own space it
//! is no rectangle in every case; `S` and `W` are in one scene (a layer
//! around both) or in two.
//!
//! The reference is composed in `f64` from `S`'s own pixels — the colours
//! and regions it is built from, checked against `S` drawn alone — by
//! Filter Effects 2 §2.1's steps as written: the backdrop under each point
//! (`S` there: nothing in `S` moves), its filter (`filter_reference`'s
//! pointwise functions), the clip to the border box, the content and the
//! member drawn over it, `P`'s filter and opacity once, the clip, and
//! source-over onto the page. It shares no code with the renderer's
//! capture, grid, group or clip.
//!
//! What is compared, and why it is exact enough to be meaningful:
//! - **Interior pixels** (every point within `REACH` of the pixel's centre
//!   in the same region of every shape): the renderer stores 8-bit
//!   premultiplied values between steps. Each stored step rounds to one of
//!   the two 8-bit values around it, so the reference carries an interval
//!   per channel through every step that may be stored (`S`'s texture, the
//!   capture, the filtered backdrop, the group surface after each draw, the
//!   member's texture, `P`'s filtered picture, the frame), propagated
//!   through each function's monotonicity. The pixel must lie in it. The
//!   un-rounded `f64` value is reported too.
//! - **Edge pixels** (near an edge of a shape, of the clip or of `S`'s
//!   regions): bilinear resampling and coverage blend values found within
//!   their reach, so the pixel must lie in the union of the intervals over
//!   that reach. `REACH` is the sum of what a pixel can read: the capture
//!   into `P`'s grid and `P`'s surface onto the device each read texels up
//!   to √2 away (bilinear, `FilterQuality::Bilinear` everywhere), and the
//!   pixel's own square reaches √2/2 (coverage) — plus the sampling grid's
//!   spacing, by which a region within the disc can be missed.
//!
//! Every scene is drawn three frames; each must equal the first (what is
//! kept draws what a fresh frame draws). `NAMED_GROUP_DUMP=<dir>` writes
//! each scene's picture and the exact reference there as PPM files.
//!
//! **Each backend in its own space** (D62; takeover 36, which made the
//! reference per backend): every value is carried premultiplied in the
//! backend's blending space — encoded sRGB on tiny-skia, linear light on
//! wgpu — so source-over, opacity and the coverage blends at edges happen
//! there; a store rounds the value as the backend STORES it (tiny-skia the
//! encoded premultiplied byte; wgpu's sRGB caches `encode(c·a)`; alpha
//! linear in both). A filter works on the straight ENCODED colour (D62:
//! filters on stored bytes; D64 (a): the executor converts at its
//! boundaries on wgpu), so it unpremultiplies in the space, encodes,
//! applies the function, decodes and premultiplies again. Until D64 is
//! built, wgpu's executor reads `encode(c·a)` as if it were `encode(c)·a`,
//! so translucent values through a filter are expected off on wgpu (owner:
//! the FILTERS agent); opaque ones are not.
#![cfg(feature = "tiny-skia")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

#[path = "../../texture_cache/tests/space/mod.rs"]
mod blending;

use blending::Space;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless as _;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::widget::container;
use iced::widget::space;
use iced::{Color, Degrees, Event, Rectangle, Size, Vector, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::{Backdrop, BackdropEdge};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::{FilterQuality, Layer, Renderer, TextureCache, layer, stack};

use filter_reference::Function;

type El<'a> = iced_texture_cache::Element<'a, ()>;

const SIZE: Size = Size::new(240.0, 180.0);
const WIDTH: u32 = 240;
const HEIGHT: u32 = 180;

/// `S`'s opaque region (x < 120) and translucent one (120 ≤ x < 170,
/// y < 110), in straight 8-bit colour and alpha; transparent elsewhere.
const OPAQUE: [u8; 3] = [250, 120, 30];
const TRANSLUCENT: [u8; 3] = [40, 200, 160];
const TRANSLUCENT_ALPHA: f32 = 0.6;
/// `P`'s content rectangle and member, straight colour and alpha.
const CONTENT: [u8; 3] = [230, 40, 60];
const CONTENT_ALPHA: f32 = 0.5;
const MEMBER: [u8; 3] = [30, 90, 220];
const MEMBER_ALPHA: f32 = 0.7;
const GRAYSCALE: f32 = 0.7;
const OPACITY: f32 = 0.55;

/// The clip container in `W`'s space; `P`'s box (laid out at the clip's
/// corner and translated here, past the clip's far edges), its content's
/// and its member's, in `W`'s space before `P`'s own transform.
const CLIP: [f64; 4] = [0.0, 0.0, 120.0, 80.0];
const PANE: [f64; 4] = [24.0, 18.0, 134.0, 98.0];
const CONTENT_BOX: [f64; 4] = [32.0, 28.0, 90.0, 70.0];
const MEMBER_BOX: [f64; 4] = [70.0, 50.0, 124.0, 90.0];
/// Where `W`'s box lies on the device (before its `translate`).
const W_AT: (f64, f64) = (50.0, 40.0);

/// The sampling grid's spacing over a pixel's reach.
const STEP: f64 = 0.5;
/// What a pixel may read (see the module docs): two bilinear reads and the
/// pixel's own coverage, plus the sampling grid's spacing.
const REACH: f64 = 2.5 * std::f64::consts::SQRT_2 + STEP;

/// One scene of the matrix.
#[derive(Clone, Copy, Debug)]
struct Case {
    name: &'static str,
    /// `W`'s linear map (about its box's centre) and translation.
    w: [[f64; 2]; 2],
    w_translate: (f64, f64),
    /// `P`'s own linear map (about its box's centre), in `W`'s space.
    p: [[f64; 2]; 2],
    w_list: fn() -> TransformList,
    p_list: fn() -> TransformList,
}

fn rotation(degrees: f64) -> [[f64; 2]; 2] {
    let (sin, cos) = degrees.to_radians().sin_cos();
    // CSS `rotate()`, y pointing down: clockwise on screen.
    [[cos, -sin], [sin, cos]]
}

fn skew(x_degrees: f64, y_degrees: f64) -> [[f64; 2]; 2] {
    [
        [1.0, x_degrees.to_radians().tan()],
        [y_degrees.to_radians().tan(), 1.0],
    ]
}

const IDENTITY: [[f64; 2]; 2] = [[1.0, 0.0], [0.0, 1.0]];

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "W rotated 17deg at (0.25, 0.5)",
            w: rotation(17.0),
            w_translate: (0.25, 0.5),
            p: IDENTITY,
            w_list: || TransformList::new().rotate(Degrees(17.0)),
            p_list: TransformList::new,
        },
        Case {
            name: "W skewed (18deg, -7deg)",
            w: skew(18.0, -7.0),
            w_translate: (0.0, 0.0),
            p: IDENTITY,
            w_list: || TransformList::new().skew(Degrees(18.0), Degrees(-7.0)),
            p_list: TransformList::new,
        },
        Case {
            name: "P rotated -21deg in an upright clip",
            w: IDENTITY,
            w_translate: (0.0, 0.0),
            p: rotation(-21.0),
            w_list: TransformList::new,
            p_list: || TransformList::new().rotate(Degrees(-21.0)),
        },
    ]
}

fn invert(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        [m[1][1] / det, -m[0][1] / det],
        [-m[1][0] / det, m[0][0] / det],
    ]
}

fn apply(m: [[f64; 2]; 2], (x, y): (f64, f64)) -> (f64, f64) {
    (m[0][0] * x + m[0][1] * y, m[1][0] * x + m[1][1] * y)
}

fn inside(r: [f64; 4], (x, y): (f64, f64)) -> bool {
    r[0] <= x && x < r[2] && r[1] <= y && y < r[3]
}

/// Which region of every shape a device point lies in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Signature {
    opaque: bool,
    translucent: bool,
    clip: bool,
    pane: bool,
    content: bool,
    member: bool,
}

impl Case {
    fn signature(&self, q: (f64, f64)) -> Signature {
        // Device to W's space: W's box at W_AT + translate, its map about
        // its centre.
        let centre = ((CLIP[2] - CLIP[0]) / 2.0, (CLIP[3] - CLIP[1]) / 2.0);
        let d = (
            q.0 - W_AT.0 - self.w_translate.0 - centre.0,
            q.1 - W_AT.1 - self.w_translate.1 - centre.1,
        );
        let u = apply(invert(self.w), d);
        let u = (u.0 + centre.0, u.1 + centre.1);
        // W's space to P's (P's box at PANE, its map about its centre).
        let pc = (
            f64::midpoint(PANE[0], PANE[2]),
            f64::midpoint(PANE[1], PANE[3]),
        );
        let v = apply(invert(self.p), (u.0 - pc.0, u.1 - pc.1));
        let v = (v.0 + pc.0, v.1 + pc.1);
        Signature {
            opaque: q.0 < 120.0,
            translucent: (120.0..170.0).contains(&q.0) && q.1 < 110.0,
            clip: inside(CLIP, u),
            pane: inside(PANE, v),
            content: inside(CONTENT_BOX, v),
            member: inside(MEMBER_BOX, v),
        }
    }
}

// ---- the reference -------------------------------------------------------

/// A premultiplied pixel, channels in [0, 1].
type Px = [f64; 4];

/// Every value a channel may hold after the steps so far.
#[derive(Clone, Copy, Debug)]
struct Iv {
    lo: Px,
    hi: Px,
}

std::thread_local! {
    /// The space the reference is composed in: the backend's under test.
    static SPACE: std::cell::Cell<Space> = const { std::cell::Cell::new(Space::Encoded) };
}

fn in_space() -> Space {
    SPACE.with(std::cell::Cell::get)
}

fn premultiplied(rgb: [u8; 3], alpha: f32) -> Px {
    let a = f64::from(alpha);
    let c = |v: u8| in_space().of_encoded(f64::from(v) / 255.0) * a;
    [c(rgb[0]), c(rgb[1]), c(rgb[2]), a]
}

/// A colour channel of the space as the 8-bit value it is stored as
/// (`0..=255`, exact), and back.
fn to_byte(v: f64) -> f64 {
    in_space().to_encoded(v.clamp(0.0, 1.0)) * 255.0
}

fn from_byte(b: f64) -> f64 {
    in_space().of_encoded(b / 255.0)
}

impl Iv {
    fn exact(p: Px) -> Self {
        Self { lo: p, hi: p }
    }

    /// Stored in 8 bits: rounded to either 8-bit value around the stored
    /// form (the colour as the backend stores it, alpha linear). (A value
    /// within 1e-9 of one is that value: `f64` noise, not a choice.)
    fn store(self) -> Self {
        let down = |v: f64| (v + 1e-9).floor().clamp(0.0, 255.0);
        let up = |v: f64| (v - 1e-9).ceil().clamp(0.0, 255.0);
        let mut out = self;
        for c in 0..3 {
            out.lo[c] = from_byte(down(to_byte(self.lo[c])));
            out.hi[c] = from_byte(up(to_byte(self.hi[c])));
        }
        out.lo[3] = down(self.lo[3] * 255.0) / 255.0;
        out.hi[3] = up(self.hi[3] * 255.0) / 255.0;
        out
    }

    fn union(self, other: Self) -> Self {
        let mut out = self;
        for c in 0..4 {
            out.lo[c] = out.lo[c].min(other.lo[c]);
            out.hi[c] = out.hi[c].max(other.hi[c]);
        }
        out
    }

    /// `self` drawn source-over onto `dst`.
    fn over(self, dst: Self) -> Self {
        let mut out = self;
        for c in 0..4 {
            out.lo[c] = self.lo[c] + dst.lo[c] * (1.0 - self.hi[3]);
            out.hi[c] = self.hi[c] + dst.hi[c] * (1.0 - self.lo[3]);
        }
        out
    }

    fn times(self, k: f64) -> Self {
        Self {
            lo: self.lo.map(|v| v * k),
            hi: self.hi.map(|v| v * k),
        }
    }

    /// A pointwise filter function: unpremultiplied, applied, clamped,
    /// premultiplied (Filter Effects 1 §13.1). `invert(1)` falls as each
    /// channel rises; `grayscale`'s matrix has no negative entry, so it
    /// rises. The straight colour lies in `[lo/a_hi, hi/a_lo]`.
    fn filtered(self, function: Function) -> Self {
        let (a0, a1) = (self.lo[3], self.hi[3]);
        let straight = |p: f64, a: f64| {
            if a > 0.0 {
                (p / a).clamp(0.0, 1.0)
            } else {
                1.0
            }
        };
        let c_lo: [f64; 3] = std::array::from_fn(|i| {
            if a1 > 0.0 {
                (self.lo[i] / a1).min(1.0)
            } else {
                0.0
            }
        });
        let c_hi: [f64; 3] = std::array::from_fn(|i| straight(self.hi[i], a0));
        // The straight colour as the filter sees it: encoded (both
        // monotonic, so the interval maps end to end).
        let encode = |c: [f64; 3]| c.map(|v| in_space().to_encoded(v.clamp(0.0, 1.0)));
        let decode = |c: [f64; 3]| c.map(|v| in_space().of_encoded(v.clamp(0.0, 1.0)));
        let (c_lo, c_hi) = (encode(c_lo), encode(c_hi));
        let (s_lo, s_hi) = match function {
            Function::Invert(amount) => {
                assert!((amount - 1.0).abs() < 1e-12, "only invert(1) is modelled");
                (c_hi.map(|v| 1.0 - v), c_lo.map(|v| 1.0 - v))
            }
            Function::Grayscale(g) => (grayscale(g, c_lo), grayscale(g, c_hi)),
            other => unreachable!("not modelled: {other:?}"),
        };
        let (s_lo, s_hi) = (decode(s_lo), decode(s_hi));
        let mut out = self;
        for i in 0..3 {
            out.lo[i] = s_lo[i].clamp(0.0, 1.0) * a0;
            out.hi[i] = s_hi[i].clamp(0.0, 1.0) * a1;
        }
        out
    }
}

/// Filter Effects 1 §13.1's grayscale matrix, typed from the text.
fn grayscale(g: f64, c: [f64; 3]) -> [f64; 3] {
    let s = 1.0 - g;
    let m = [
        [
            0.2126 + 0.7874 * s,
            0.7152 - 0.7152 * s,
            0.0722 - 0.0722 * s,
        ],
        [
            0.2126 - 0.2126 * s,
            0.7152 + 0.2848 * s,
            0.0722 - 0.0722 * s,
        ],
        [
            0.2126 - 0.2126 * s,
            0.7152 - 0.7152 * s,
            0.0722 + 0.9278 * s,
        ],
    ];
    std::array::from_fn(|r| m[r][0] * c[0] + m[r][1] * c[1] + m[r][2] * c[2])
}

/// One step that may be stored: rounded only when `stored`.
fn st(iv: Iv, stored: bool) -> Iv {
    if stored { iv.store() } else { iv }
}

/// `S`'s own pixel under a point.
fn source(sig: Signature) -> Px {
    if sig.opaque {
        premultiplied(OPAQUE, 1.0)
    } else if sig.translucent {
        premultiplied(TRANSLUCENT, TRANSLUCENT_ALPHA)
    } else {
        [0.0; 4]
    }
}

/// The reference at a point of the given signature (Filter Effects 2 §2.1),
/// with every step that may be stored rounded either way (`stored`), or
/// exact. Also checks the interval model's functions against
/// `filter_reference`'s at the exact value.
fn reference(sig: Signature, stored: bool) -> Iv {
    let page = page(sig, stored);
    match picture(sig, stored) {
        Some(picture) => onto(picture, page, stored),
        None => page,
    }
}

/// What lies under `P`: `S` over the white page.
fn page(sig: Signature, stored: bool) -> Iv {
    let white = Iv::exact([1.0; 4]);
    let s = st(Iv::exact(source(sig)), stored);
    st(s.over(white), stored)
}

/// `P`'s picture composited: its opacity once, source-over the page.
fn onto(picture: Iv, page: Iv, stored: bool) -> Iv {
    st(picture.times(f64::from(OPACITY)).over(page), stored)
}

/// `P`'s filtered group picture at a point inside the clip and its box;
/// `None` elsewhere (nothing of `P` is drawn there).
fn picture(sig: Signature, stored: bool) -> Option<Iv> {
    if !(sig.clip && sig.pane) {
        return None;
    }
    let s = st(Iv::exact(source(sig)), stored);
    // The backdrop: S under the point, captured into P's grid, filtered.
    let backdrop = st(s, stored);
    let filtered = st(backdrop.filtered(Function::Invert(1.0)), stored);
    // (The cross-check against `filter_reference`, whose pixels are
    // encoded-premultiplied, in the encoded space; the linear one differs
    // only by the monotonic conversions around the same functions.)
    if !stored && in_space() == Space::Encoded {
        let want =
            filter_reference::pointwise(&Function::Invert(1.0), backdrop.lo).expect("pointwise");
        assert_close(filtered.lo, want, "invert");
    }
    // P's group: the backdrop, the content over it, the member over both.
    let mut group = filtered;
    if sig.content {
        group = st(
            Iv::exact(premultiplied(CONTENT, CONTENT_ALPHA)).over(group),
            stored,
        );
    }
    if sig.member {
        let member = st(Iv::exact(premultiplied(MEMBER, MEMBER_ALPHA)), stored);
        group = st(member.over(group), stored);
    }
    // P's own filter, then its opacity, once; onto the page.
    let gray = Function::Grayscale(f64::from(GRAYSCALE));
    let picture = st(group.filtered(gray), stored);
    if !stored && in_space() == Space::Encoded {
        let want = filter_reference::pointwise(&gray, group.lo).expect("pointwise");
        assert_close(picture.lo, want, "grayscale");
    }
    Some(picture)
}

fn assert_close(got: Px, want: Px, what: &str) {
    for c in 0..4 {
        assert!(
            (got[c] - want[c]).abs() < 1e-12,
            "{what}: the interval model {got:?} is not filter_reference's {want:?}"
        );
    }
}

/// The reference for a pixel: whether every point within `REACH` of its
/// centre shares the centre's signature (an interior pixel, bounded by the
/// centre's interval), else the bound of an edge pixel; and the exact value
/// at the centre.
///
/// An edge pixel blends what each stage reads within that stage's reach:
/// `P`'s picture (two bilinear reads and the clip's coverage: `REACH`;
/// transparent where `P` is not drawn) and the page (`S` is drawn
/// untransformed with its edges on whole pixels, so the page reads the
/// pixel's own square only). So its bound is the page's union over its
/// square, and `P`'s union over `REACH` composited onto it, joined with the
/// page alone (a coverage between none and all).
fn reach(case: &Case, x: u32, y: u32) -> (bool, Iv, Iv) {
    let centre = (f64::from(x) + 0.5, f64::from(y) + 0.5);
    let sig = case.signature(centre);
    let exact = reference(sig, false);
    let mut uniform = true;
    let mut drawn: Option<Iv> = None;
    let mut transparent = false;
    let mut under = page(sig, true);
    let n = (REACH / STEP).ceil() as i32;
    for i in -n..=n {
        for j in -n..=n {
            let (dx, dy) = (f64::from(i) * STEP, f64::from(j) * STEP);
            if dx * dx + dy * dy > REACH * REACH {
                continue;
            }
            let other = case.signature((centre.0 + dx, centre.1 + dy));
            uniform &= other == sig;
            match picture(other, true) {
                Some(p) => drawn = Some(drawn.map_or(p, |d| d.union(p))),
                None => transparent = true,
            }
            if dx.abs() <= 0.5 && dy.abs() <= 0.5 {
                under = under.union(page(other, true));
            }
        }
    }
    if uniform {
        return (true, reference(sig, true), exact);
    }
    let mut bound = under;
    if let Some(mut p) = drawn {
        if transparent {
            p = p.union(Iv::exact([0.0; 4]));
        }
        bound = bound.union(onto(p, under, true));
    }
    (false, bound, exact)
}

// ---- the renderer --------------------------------------------------------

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
            .screenshot(Size::new(WIDTH, HEIGHT), 1.0, Color::WHITE)
    }
}

fn colour(rgb: [u8; 3], alpha: f32) -> Color {
    let mut c = Color::from_rgb8(rgb[0], rgb[1], rgb[2]);
    c.a = alpha;
    c
}

fn block(width: f64, height: f64, color: Color) -> El<'static> {
    shape()
        .width(width as f32)
        .height(height as f32)
        .fill(color)
        .into()
}

/// `content` placed at `(x, y)`.
fn at(x: f64, y: f64, content: impl Into<El<'static>>) -> El<'static> {
    container(content)
        .padding(iced::Padding {
            top: y as f32,
            left: x as f32,
            right: 0.0,
            bottom: 0.0,
        })
        .into()
}

/// `S`: its regions over the whole window.
fn source_content() -> El<'static> {
    stack![
        space().width(SIZE.width).height(SIZE.height),
        block(120.0, f64::from(HEIGHT), colour(OPAQUE, 1.0)),
        at(
            120.0,
            0.0,
            block(50.0, 110.0, colour(TRANSLUCENT, TRANSLUCENT_ALPHA))
        ),
    ]
    .into()
}

/// `W`, holding the clip and `P` reading `named`.
fn clipped_pane(case: &Case, named: &TextureCache) -> El<'static> {
    let size = |r: [f64; 4]| (r[2] - r[0], r[3] - r[1]);
    let (pw, ph) = size(PANE);
    let (cw, ch) = size(CONTENT_BOX);
    let (mw, mh) = size(MEMBER_BOX);
    let member =
        layer(block(mw, mh, colour(MEMBER, MEMBER_ALPHA))).filter_quality(FilterQuality::Bilinear);
    let pane = layer(stack![
        space().width(pw as f32).height(ph as f32),
        at(
            CONTENT_BOX[0] - PANE[0],
            CONTENT_BOX[1] - PANE[1],
            block(cw, ch, colour(CONTENT, CONTENT_ALPHA)),
        ),
        at(MEMBER_BOX[0] - PANE[0], MEMBER_BOX[1] - PANE[1], member),
    ])
    .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
    .backdrop(Backdrop::of(named.clone()).edge(BackdropEdge::Mirror))
    .filter(FilterList::new([Filter::Grayscale(GRAYSCALE)]))
    .opacity(OPACITY)
    .transform((case.p_list)())
    // Laid out at the clip's corner (inside it, so layout does not shrink
    // it) and moved past its far edges, as a `translate` moves it: the
    // clip cuts it.
    .translate(Vector::new(PANE[0] as f32, PANE[1] as f32))
    .filter_quality(FilterQuality::Bilinear);
    let (clip_w, clip_h) = size(CLIP);
    // The container narrows the viewport to its bounds (as iced's does: no
    // renderer clip); the clipping stack opens a clip over that viewport
    // for every layer but its first (as iced's does), so `P` is its second;
    // the first, the clip's size, is the size the others are laid out in.
    let base = space().width(clip_w as f32).height(clip_h as f32);
    let clip = container(stack![base, pane].clip(true))
        .width(clip_w as f32)
        .height(clip_h as f32)
        .clip(true);
    let w = layer(clip)
        .transform((case.w_list)())
        .translate(Vector::new(
            case.w_translate.0 as f32,
            case.w_translate.1 as f32,
        ))
        .filter_quality(FilterQuality::Bilinear);
    at(W_AT.0, W_AT.1, w)
}

/// `S` and the pane reading `reads` (`S` itself, or a source never drawn).
fn scene(case: &Case, named: &TextureCache, reads: &TextureCache, same_scene: bool) -> El<'static> {
    let members: Vec<El<'static>> = vec![
        Layer::with_cache(named.clone(), source_content())
            .filter_quality(FilterQuality::Bilinear)
            .into(),
        clipped_pane(case, reads),
    ];
    if same_scene {
        layer(stack(members))
            .filter_quality(FilterQuality::Bilinear)
            .into()
    } else {
        stack(members).into()
    }
}

/// `S` drawn alone matches the colours the reference composes from (its
/// interior; nothing of `S` is resampled, so its edges are exact too).
fn check_source(renderer: fn() -> Renderer, failures: &mut Vec<String>) {
    let named = TextureCache::new();
    let shot = Window::new(renderer()).frame(Layer::with_cache(named, source_content()).into());
    let case = cases()[0];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let mut sig = case.signature((f64::from(x) + 0.5, f64::from(y) + 0.5));
            sig.clip = false;
            let want = reference(sig, true);
            let at = ((y * WIDTH + x) * 4) as usize;
            for c in 0..3 {
                let got = f64::from(shot[at + c]);
                if got < to_byte(want.lo[c]) - 1e-6 || got > to_byte(want.hi[c]) + 1e-6 {
                    failures.push(format!("S alone at ({x}, {y}) channel {c}: {got}"));
                    return;
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)] // every pixel classed, checked and reported, in order
fn assert_named_groups_match_the_reference(renderer: fn() -> Renderer) {
    SPACE.with(|space| space.set(Space::of(&renderer())));
    let mut failures = Vec::new();
    check_source(renderer, &mut failures);
    for case in cases() {
        for same_scene in [false, true] {
            let named = TextureCache::new();
            let mut window = Window::new(renderer());
            let shots: Vec<Vec<u8>> = (0..3)
                .map(|_| window.frame(scene(&case, &named, &named, same_scene)))
                .collect();
            let label = format!("{}, same scene {same_scene}", case.name);
            // In either scene arrangement D19 supplies a transparent
            // backdrop until the source has a completed publication.
            let settled = 1;
            let unread = Window::new(renderer()).frame(scene(
                &case,
                &named,
                &TextureCache::new(),
                same_scene,
            ));
            if shots[0] != unread {
                failures.push(format!(
                    "{label}: frame 0 is not the pane over nothing (no snapshot yet)"
                ));
            }
            for (frame, shot) in shots.iter().enumerate().skip(settled + 1) {
                if shot != &shots[settled] {
                    failures.push(format!(
                        "{label}: frame {frame} differs from frame {settled}"
                    ));
                }
            }
            let shot = &shots[settled];
            let (mut interior, mut edge, mut pane_px) = (0_usize, 0_usize, 0_usize);
            let mut off = 0.0_f64;
            let mut bad = Vec::new();
            let mut classes = std::collections::BTreeMap::new();
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let (uniform, bound, exact) = reach(&case, x, y);
                    let sig = case.signature((f64::from(x) + 0.5, f64::from(y) + 0.5));
                    if uniform {
                        interior += 1;
                        if sig.clip && sig.pane {
                            pane_px += 1;
                        }
                    } else {
                        edge += 1;
                    }
                    let at = ((y * WIDTH + x) * 4) as usize;
                    for c in 0..3 {
                        let got = f64::from(shot[at + c]);
                        if uniform {
                            off = off.max((got - to_byte(exact.lo[c])).abs());
                        }
                        if got < to_byte(bound.lo[c]) - 1e-6 || got > to_byte(bound.hi[c]) + 1e-6 {
                            if uniform {
                                let entry = classes
                                    .entry(format!("{sig:?}"))
                                    .or_insert((0, 0.0, 0.0, [0.0; 3]));
                                entry.0 += 1;
                                entry.1 = f64::max(entry.1, (got - to_byte(exact.lo[c])).abs());
                                entry.2 = to_byte(exact.lo[c]);
                                entry.3 = [
                                    f64::from(shot[at]),
                                    f64::from(shot[at + 1]),
                                    f64::from(shot[at + 2]),
                                ];
                            }
                            bad.push(format!(
                                "({x}, {y}) c{c} {} {got} not in [{:.2}, {:.2}] {sig:?}",
                                if uniform { "interior" } else { "edge" },
                                to_byte(bound.lo[c]),
                                to_byte(bound.hi[c])
                            ));
                        }
                    }
                }
            }
            println!(
                "{label}: {interior} interior px ({pane_px} in the clipped pane), {edge} edge px; \
                 interior within {off:.3} steps of the exact f64 value; {} outside the bounds",
                bad.len()
            );
            if let Ok(dir) = std::env::var("NAMED_GROUP_DUMP") {
                let mut want = Vec::new();
                for y in 0..HEIGHT {
                    for x in 0..WIDTH {
                        let (_, _, exact) = reach(&case, x, y);
                        want.extend((0..3).map(|c| to_byte(exact.lo[c]).round() as u8));
                    }
                }
                let got: Vec<u8> = shot.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
                for (name, data) in [("got", got), ("want", want)] {
                    let mut file = format!("P6 {WIDTH} {HEIGHT} 255\n").into_bytes();
                    file.extend(data);
                    let path = format!("{dir}/{}-{same_scene}-{name}.ppm", &case.name[..1]);
                    std::fs::write(path, file).expect("dump");
                }
            }
            for (class, (count, worst, exact, got)) in &classes {
                println!(
                    "  interior class {class}: {count} values off, worst {worst:.1} (exact {exact:.1}, got {got:?})"
                );
            }
            if pane_px < 2000 {
                failures.push(format!(
                    "{label}: too little of the pane is interior ({pane_px})"
                ));
            }
            if !bad.is_empty() {
                failures.push(format!(
                    "{label}: {} channel values outside the reference, first: {}",
                    bad.len(),
                    bad[..bad.len().min(6)].join("; ")
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn named_groups_under_polygon_clips_match_the_reference() {
    assert_named_groups_match_the_reference(headless_tiny_skia);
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
    fn named_groups_under_polygon_clips_match_the_reference() {
        assert_named_groups_match_the_reference(headless_wgpu);
    }
}
