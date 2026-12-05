//! Finish pass GPUK: the GPU's certified evaluation of a 3D context (and so
//! of a composition run) held to the exact evaluator.
//!
//! - [`Replica`] is `context.wgsl`'s stage C on the CPU, operation for
//!   operation: its arithmetic is all integer, so the GPU's bytes equal the
//!   replica's EXACTLY (the GPU tests check that), whatever the adapter.
//! - The replica's bytes equal the exact evaluator's
//!   (`coverage::run::evaluate_pixel`, D82/D111, `Space::Linear` over the
//!   destination) wherever it decides: a CPU test over scenes with every
//!   kind of boundary (axis-aligned dyadic edges, rotated edges, conic
//!   corners, depth lines), and the same scenes on the GPU.

#![allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::needless_range_loop // channels by index, as `context.wgsl` writes them
)]

use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Degrees, Rectangle, Size, border};

use super::gpu_plan::{GpuPlan, TILE};
use super::{ContextPlane, certified};
use crate::coverage::table::{LINEAR, MIDPOINT};
use crate::texture_cache::TextureCache;

/// `context.wgsl`'s stage C on the CPU (see the module docs).
pub(super) struct Replica<'a> {
    pub(super) plan: &'a GpuPlan,
}

/// A value enclosed: each channel's lower and upper end, `2^-31` units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Value {
    lo: [u32; 4],
    hi: [u32; 4],
}

const ONE31: u32 = 1 << 31;

fn shr(p: u64, s: u32) -> (u32, u32) {
    let f = (p >> s) as u32;
    let rest = p & ((1 << s) - 1);
    (f, f.wrapping_add(u32::from(rest != 0)))
}

fn scale24(x: u32, k: u32) -> (u32, u32) {
    shr(u64::from(x) * u64::from(k), 24)
}

fn alpha_term(keep: u32, s: u32) -> (u32, u32) {
    let p = u64::from(keep) * u64::from(255 * s.min(1 << 24));
    let f = (p >> 32) as u32;
    (f, f.wrapping_add(u32::from(p as u32 != 0)))
}

#[derive(Debug, Clone, Copy)]
struct Fold {
    lo: [u32; 4],
    hi: [u32; 4],
    keep_lo: u32,
    keep_hi: u32,
}

fn fold_start() -> Fold {
    Fold {
        lo: [0; 4],
        hi: [0; 4],
        keep_lo: ONE31,
        keep_hi: ONE31,
    }
}

fn fold_add(f: Fold, s: [u32; 4]) -> Fold {
    let mut out = f;
    for c in 0..3 {
        out.lo[c] = out.lo[c].wrapping_add(scale24(f.keep_lo, s[c]).0);
        out.hi[c] = out.hi[c].wrapping_add(scale24(f.keep_hi, s[c]).1);
    }
    out.lo[3] = out.lo[3].wrapping_add(alpha_term(f.keep_lo, s[3]).0);
    out.hi[3] = out.hi[3].wrapping_add(alpha_term(f.keep_hi, s[3]).1);
    let k = (1 << 24) - s[3].min(1 << 24);
    out.keep_lo = scale24(f.keep_lo, k).0;
    out.keep_hi = scale24(f.keep_hi, k).1;
    out
}

fn fold_end(f: Fold, linear: [u32; 3], alpha: u32) -> Value {
    let mut v = Value { lo: f.lo, hi: f.hi };
    for c in 0..3 {
        v.lo[c] = v.lo[c].wrapping_add(scale24(f.keep_lo, linear[c]).0);
        v.hi[c] = v.hi[c].wrapping_add(scale24(f.keep_hi, linear[c]).1);
    }
    v.lo[3] = v.lo[3].wrapping_add(shr(u64::from(f.keep_lo) * u64::from(alpha), 8).0);
    v.hi[3] = v.hi[3].wrapping_add(shr(u64::from(f.keep_hi) * u64::from(alpha), 8).1);
    v
}

fn alpha_byte(v: u32) -> u32 {
    ((v >> 23) + u32::from(v & 0x7f_ffff >= 0x40_0000)).min(255)
}

fn colour_byte(v: u32) -> u32 {
    let x = v >> 7;
    MIDPOINT[..255].iter().filter(|&&m| m <= x).count() as u32
}

fn store_colour(nearest: u32, alpha: u32) -> u32 {
    nearest.min(u32::from(
        iced_animate::premultiplied::srgb_cap()[alpha as usize],
    ))
}

/// The bytes every value in `v` stores, when they agree.
pub(super) fn decide(v: Value) -> Option<[u8; 4]> {
    let a = alpha_byte(v.lo[3]);
    if alpha_byte(v.hi[3]) != a {
        return None;
    }
    let mut out = [0, 0, 0, a as u8];
    for c in 0..3 {
        let lo = store_colour(colour_byte(v.lo[c]), a);
        if store_colour(colour_byte(v.hi[c]), a) != lo {
            return None;
        }
        out[c] = lo as u8;
    }
    Some(out)
}

impl Replica<'_> {
    fn datum(&self, index: u32) -> [u32; 4] {
        self.plan.texels[index as usize]
    }

    fn line_holds(&self, index: u32, d: (i32, i32)) -> bool {
        let l = self.datum(self.plan.sections[2] + index).map(|v| v as i32);
        l[0].wrapping_mul(2 * d.0 + 1)
            .wrapping_add(l[1].wrapping_mul(2 * d.1 + 1))
            .wrapping_add(l[2])
            >= 0
    }

    fn covers(&self, e: [u32; 4], d: (i32, i32)) -> bool {
        (0..e[2]).all(|i| self.line_holds(e[1] + i, d))
    }

    fn in_front(&self, l: u32, m: u32, orders: u32, n: u32, d: (i32, i32)) -> bool {
        let word = |at: u32| self.datum(self.plan.sections[3] + at / 4)[(at % 4) as usize];
        let pixel = (d.1 * 16 + d.0) as u32;
        let order = (word(orders + pixel / 4) >> (8 * (pixel % 4))) & 255;
        let base = orders + 64 + order * n;
        word(base + l) < word(base + m)
    }

    fn whole(
        &self,
        samples: &dyn Fn(u32) -> [u32; 4],
        d: (i32, i32),
        tile: [u32; 4],
        flags: u32,
        linear: [u32; 3],
        alpha: u32,
    ) -> Value {
        let entries = self.plan.sections[1];
        let (start, count) = (tile[0], tile[1]);
        let mut f = fold_start();
        if flags & 1 != 0 {
            for i in 0..count {
                if f.keep_hi == 0 {
                    break;
                }
                f = fold_add(f, samples(self.datum(entries + start + i)[0]));
            }
            return fold_end(f, linear, alpha);
        }
        if flags & 2 == 0 {
            for i in 0..count {
                if f.keep_hi == 0 {
                    break;
                }
                let e = self.datum(entries + start + i);
                if self.covers(e, d) {
                    f = fold_add(f, samples(e[0]));
                }
            }
            return fold_end(f, linear, alpha);
        }
        let mut v = Value {
            lo: [0; 4],
            hi: [0; 4],
        };
        let mut all = fold_start();
        for mi in 0..count {
            let m = self.datum(entries + start + mi);
            if !self.covers(m, d) {
                continue;
            }
            let s = samples(m[0]);
            let mut front = fold_start();
            for li in 0..count {
                if li == mi {
                    continue;
                }
                let l = self.datum(entries + start + li);
                if !self.covers(l, d) || !self.in_front(li, mi, tile[2], count, d) {
                    continue;
                }
                let k = (1 << 24) - samples(l[0])[3].min(1 << 24);
                front.keep_lo = scale24(front.keep_lo, k).0;
                front.keep_hi = scale24(front.keep_hi, k).1;
            }
            for c in 0..3 {
                v.lo[c] = v.lo[c].wrapping_add(scale24(front.keep_lo, s[c]).0);
                v.hi[c] = v.hi[c].wrapping_add(scale24(front.keep_hi, s[c]).1);
            }
            v.lo[3] = v.lo[3].wrapping_add(alpha_term(front.keep_lo, s[3]).0);
            v.hi[3] = v.hi[3].wrapping_add(alpha_term(front.keep_hi, s[3]).1);
            let k = (1 << 24) - s[3].min(1 << 24);
            all.keep_lo = scale24(all.keep_lo, k).0;
            all.keep_hi = scale24(all.keep_hi, k).1;
        }
        all.lo = v.lo;
        all.hi = v.hi;
        fold_end(all, linear, alpha)
    }

    fn cut(
        &self,
        samples: &dyn Fn(u32) -> [u32; 4],
        record: [u32; 4],
        linear: [u32; 3],
        alpha: u32,
    ) -> Value {
        let [_, _, _, _, _, regions, members] = self.plan.sections;
        let mut v = Value {
            lo: [0; 4],
            hi: [record[2]; 4],
        };
        for r in 0..record[1] {
            let at = regions + 2 * (record[0] + r);
            let area = self.datum(at);
            let meta = self.datum(at + 1);
            let area_lo = (area[0] << 1) | (area[1] >> 31);
            let area_hi = ((area[2] << 1) | (area[3] >> 31))
                .wrapping_add(u32::from(area[3] & 0x7fff_ffff != 0));
            let mut f = fold_start();
            for i in 0..meta[1] {
                if f.keep_hi == 0 {
                    break;
                }
                let k = meta[0] + i;
                let element = self.datum(members + k / 4)[(k % 4) as usize];
                f = fold_add(f, samples(element));
            }
            let region = fold_end(f, linear, alpha);
            for c in 0..4 {
                v.lo[c] =
                    v.lo[c].wrapping_add(shr(u64::from(area_lo) * u64::from(region.lo[c]), 31).0);
                v.hi[c] =
                    v.hi[c].wrapping_add(shr(u64::from(area_hi) * u64::from(region.hi[c]), 31).1);
            }
        }
        v
    }

    /// Plan pixel `rel`'s value over the stored bytes `stored`; `samples`
    /// gives an element's sample there (`2^24` units).
    pub(super) fn value(
        &self,
        rel: (i32, i32),
        samples: &dyn Fn(u32) -> [u32; 4],
        stored: [u8; 4],
    ) -> Value {
        let linear = [0, 1, 2].map(|c| LINEAR[usize::from(stored[c])]);
        let alpha = u32::from(stored[3]);
        let (tx, ty) = (rel.0 / TILE, rel.1 / TILE);
        let d = (rel.0 - tx * TILE, rel.1 - ty * TILE);
        let at = self.plan.sections[0] + 4 * (ty as u32 * self.plan.tiles_x + tx as u32);
        let tile = self.datum(at);
        let flags = self.datum(at + 1)[0];
        let masks = [self.datum(at + 2), self.datum(at + 3)];
        let bit = (d.1 * TILE + d.0) as u32;
        let word = bit / 32;
        let mask = masks[(word / 4) as usize][(word % 4) as usize];
        if (mask >> (bit % 32)) & 1 == 0 {
            return self.whole(samples, d, tile, flags, linear, alpha);
        }
        let mut rank = (mask & ((1 << (bit % 32)) - 1)).count_ones();
        for w in 0..word {
            rank += masks[(w / 4) as usize][(w % 4) as usize].count_ones();
        }
        let record = self.datum(self.plan.sections[4] + tile[3] + rank);
        if record[3] & 1 != 0 {
            let mut v = self.whole(samples, d, tile, flags, linear, alpha);
            v.lo[3] = 0;
            v.hi[3] = 0x7fff_ffff;
            return v;
        }
        self.cut(samples, record, linear, alpha)
    }
}

/// Plane colour bytes (opaque) at `opacity`, as stage S stores the sample
/// of a solid texture read by its nearest texel.
fn sample_of(colour: [u8; 3], opacity: f32) -> [u32; 4] {
    let fixed = |x: f32| (x.clamp(0.0, 1.0) * 16_777_216.0 + 0.5).floor() as u32;
    let c = colour.map(|b| LINEAR[usize::from(b)] as f32 / 16_777_216.0);
    let o = opacity.clamp(0.0, 1.0);
    [fixed(c[0] * o), fixed(c[1] * o), fixed(c[2] * o), fixed(o)]
}

/// The exact evaluator's stored bytes of pixel `(px, py)` over `stored`.
fn exact_bytes(
    context: &certified::Context,
    samples: &[[u32; 4]],
    stored: [u8; 4],
    px: i32,
    py: i32,
) -> [u8; 4] {
    use crate::coverage::Q;
    use crate::coverage::run::{ElementOp, RunElement, Space, evaluate_pixel};
    let elements: Vec<RunElement<'_>> = context
        .elements
        .iter()
        .map(|e| RunElement {
            footprint: &e.footprint,
            block: e.block,
            op: ElementOp::Over,
        })
        .collect();
    let unit = Q::from_integer((1_u32 << 24).into());
    let q = |v: u32| Q::from_integer(v.into()) / &unit;
    let samples: Vec<[Q; 4]> = samples.iter().map(|s| s.map(q)).collect();
    let dst = [
        q(LINEAR[usize::from(stored[0])]),
        q(LINEAR[usize::from(stored[1])]),
        q(LINEAR[usize::from(stored[2])]),
        Q::new(i32::from(stored[3]).into(), 255.into()),
    ];
    evaluate_pixel(&elements, &samples, &dst, Space::Linear, px, py)
        .expect("the exact evaluator decides")
        .byte
}

/// A destination's stored bytes at `(px, py)`: varied, transparent in
/// places, every colour valid at its alpha.
fn destination(px: i32, py: i32) -> [u8; 4] {
    let h = (px as u32).wrapping_mul(0x9e37_79b9) ^ (py as u32).wrapping_mul(0x85eb_ca6b);
    let h = h ^ (h >> 13);
    let a = match h % 5 {
        0 => 0,
        1 => 255,
        _ => (h >> 8) as u8,
    };
    let cap = iced_animate::premultiplied::srgb_cap()[usize::from(a)];
    let c = |shift: u32| ((h >> shift) as u8).min(cap);
    [c(3), c(11), c(19), a]
}

/// A scene: planes, each one's colour and opacity.
pub(super) struct Scene {
    pub(super) name: &'static str,
    pub(super) planes: Vec<ContextPlane>,
    pub(super) colours: Vec<[u8; 3]>,
    pub(super) clip: Rectangle,
}

fn plane(content: Rectangle, transform: Matrix3d, radius: f32, opacity: f32) -> ContextPlane {
    let mut p = ContextPlane::new(TextureCache::new(), content, content, transform);
    p.corners = border::Radius::from(radius);
    p.opacity = opacity;
    p.filter = crate::FilterQuality::Snap;
    p
}

fn tilted(angle: f32, z: f32) -> Matrix3d {
    Matrix3d::with_translation(48.0, 40.0, 0.0)
        * Matrix3d::with_perspective(Some(160.0))
        * Matrix3d::with_rotation_y(Degrees(angle))
        * Matrix3d::with_translation(-30.0, -24.0, z)
}

/// Every kind of boundary the plan cuts.
pub(super) fn scenes() -> Vec<Scene> {
    let r = |x: f32, y: f32, w: f32, h: f32| {
        Rectangle::new(iced_core::Point::new(x, y), Size::new(w, h))
    };
    let clip = r(0.0, 0.0, 96.0, 80.0);
    vec![
        Scene {
            name: "flat siblings at dyadic edges, rounded, translucent",
            planes: vec![
                plane(r(4.5, 6.25, 40.0, 30.0), Matrix3d::IDENTITY, 0.0, 1.0),
                plane(r(44.5, 6.25, 36.5, 30.0), Matrix3d::IDENTITY, 0.0, 1.0),
                plane(r(20.25, 20.5, 50.0, 40.75), Matrix3d::IDENTITY, 9.0, 0.5),
                plane(r(30.0, 12.0, 37.0, 51.0), Matrix3d::IDENTITY, 15.5, 0.37),
            ],
            colours: vec![[200, 30, 40], [30, 200, 60], [20, 40, 220], [250, 250, 10]],
            clip,
        },
        Scene {
            name: "turned in the plane, rounded",
            planes: vec![
                plane(
                    r(10.0, 10.0, 60.0, 44.0),
                    Matrix3d::with_translation(48.0, 40.0, 0.0)
                        * Matrix3d::with_rotation_z(Degrees(17.0))
                        * Matrix3d::with_translation(-40.0, -32.0, 0.0),
                    12.0,
                    0.8,
                ),
                plane(r(30.0, 30.0, 40.0, 30.0), Matrix3d::IDENTITY, 6.0, 0.6),
            ],
            colours: vec![[120, 60, 200], [10, 180, 180]],
            clip,
        },
        Scene {
            name: "intersecting perspective planes, rounded, translucent",
            planes: vec![
                plane(r(0.0, 0.0, 60.0, 48.0), tilted(35.0, 0.0), 10.0, 0.7),
                plane(r(0.0, 0.0, 60.0, 48.0), tilted(-28.0, 4.0), 7.5, 0.55),
                plane(r(8.0, 8.0, 44.0, 30.0), tilted(5.0, -3.0), 0.0, 0.9),
            ],
            colours: vec![[230, 120, 30], [40, 90, 240], [90, 220, 90]],
            clip,
        },
    ]
}

fn overlapping_planes(width: u32, height: u32) -> Scene {
    let clip = Rectangle::with_size(Size::new(width as f32, height as f32));
    let mut planes = vec![plane(clip, Matrix3d::IDENTITY, 0., 0.5); 100];
    planes[0].transform = Matrix3d::with_translation(0., 0., 3.);
    let mut colours = vec![[0, 0, 255]; planes.len()];
    colours[0] = [255, 0, 0];
    Scene {
        name: "overlapping translucent planes",
        clip,
        planes,
        colours,
    }
}

#[test]
fn constant_depth_uses_only_tile_entries_at_full_hd() {
    for (width, height) in [(64, 48), (1920, 1080)] {
        let scene = overlapping_planes(width, height);
        let (plan, _) = plan_of(&scene);
        let tiles = width.div_ceil(16) * height.div_ceil(16);
        assert_eq!(plan.cut, 0);
        assert_eq!(plan.sections[3], plan.sections[4], "constant-order payload");
        assert!(plan.texels.len() <= tiles as usize * (4 + 100));
        eprintln!(
            "{width}×{height} total plan {} bytes",
            plan.texels.len() * 16
        );
        let front: Vec<u32> = std::iter::once(0).chain((1..100).rev()).collect();
        for (x, y) in [(0, 0), (width as i32 - 1, height as i32 - 1)] {
            assert!(
                matches!(plan.at(x, y), super::gpu_plan::PlanPixel::Whole(order) if order == front)
            );
        }
    }
}

fn crossing_planes() -> Scene {
    let mut scene = overlapping_planes(16, 4);
    // Plane zero crosses plane one at x = 8; both are above the other 98.
    let mut matrix = Matrix3d::with_translation(0., 0., 8.).to_array();
    matrix[2] = 0.25;
    scene.planes[0].transform = Matrix3d::new(matrix);
    scene.planes[1].transform = Matrix3d::with_translation(0., 0., 10.);
    scene
}

#[test]
fn mixed_depth_shares_orders_across_whole_pixels() {
    let scene = crossing_planes();
    let (plan, _) = plan_of(&scene);
    assert_eq!(
        (plan.sections[4] - plan.sections[3]) * 16,
        256 + 2 * 100 * 4
    );
    for (x, first) in [(1, [1, 0]), (14, [0, 1])] {
        let expected: Vec<_> = first.into_iter().chain((2..100).rev()).collect();
        assert!(
            matches!(plan.at(x, 1), super::gpu_plan::PlanPixel::Whole(order) if order == expected)
        );
    }
}

#[test]
fn constant_comparisons_can_require_different_orders_in_disjoint_footprints() {
    let r = |x, w| Rectangle::new(iced_core::Point::new(x, 0.), Size::new(w, 4.));
    let clip = r(0., 16.);
    // The omitted pair between 0 and 2 defaults to painting order.
    // Combined with the other two depth pairs that forms a cycle across
    // the tile; only the elements covering a pixel may be ranked there.
    let planes = [(r(0., 4.), 3.), (clip, 2.), (r(12., 4.), 1.)]
        .map(|(rect, z)| plane(rect, Matrix3d::with_translation(0., 0., z), 0., 0.5))
        .to_vec();
    let scene = Scene {
        name: "disjoint footprints",
        planes,
        colours: vec![],
        clip,
    };
    let (plan, _) = plan_of(&scene);
    for (x, expected) in [(1, vec![0, 1]), (8, vec![1]), (14, vec![1, 2])] {
        assert!(
            matches!(plan.at(x, 1), super::gpu_plan::PlanPixel::Whole(order) if order == expected)
        );
    }
}

/// Plans `scene` at scale 1, with every plane textured.
fn plan_of(scene: &Scene) -> (std::sync::Arc<GpuPlan>, certified::Context) {
    let textured = vec![true; scene.planes.len()];
    let prepared = super::prepare_gpu(
        &crate::context::gpu_plan::Cache::default(),
        &scene.planes,
        &textured,
        Affine::IDENTITY,
        scene.clip,
    )
    .expect("the scene is visible");
    let context = certified::Context::new(super::exact_elements(&scene.planes, Affine::IDENTITY));
    (prepared.plan, context)
}

/// The samples of `scene`'s elements (indexed as the plan's).
fn samples_of(scene: &Scene, plan: &GpuPlan) -> Vec<[u32; 4]> {
    plan.elements
        .iter()
        .map(|(plane, _)| sample_of(scene.colours[*plane], scene.planes[*plane].opacity))
        .collect()
}

#[test]
fn hidden_and_eye_crossing_caps_keep_the_exact_visible_arc() {
    // Device (4/(u−2), 4v/(u−2)): the left edge is behind the eye.
    // The larger top-left arc emerges above y=0 inside the clip.
    let transform = Matrix3d::new([
        0., 0., 0., 1., 0., 4., 0., 0., 0., 0., 1., 0., 4., 0., 0., -2.,
    ]);
    for (radius, crosses_eye) in [(1., false), (4., true)] {
        let mut p = plane(Rectangle::with_size(Size::new(16., 16.)), transform, 0., 1.);
        p.corners.top_left = radius;
        let scene = Scene {
            name: "left corner at the eye",
            planes: vec![p],
            colours: vec![[255; 3]],
            clip: Rectangle::with_size(Size::new(12., 8.)),
        };
        let (plan, context) = plan_of(&scene);
        let element = &context.elements[0];
        let arc = element.footprint.shape.corners[0].arc.as_ref().unwrap();
        let count = element.chords(arc, 1.).len();
        if crosses_eye {
            assert!((2..128).contains(&count), "{count} chords");
        } else {
            assert_eq!(count, 1);
        }
        let samples = samples_of(&scene, &plan);
        let replica = Replica { plan: &plan };
        let mut partial_arc = false;
        let mut decided = 0;
        for y in 0..plan.size[1] as i32 {
            for x in 0..plan.size[0] as i32 {
                let (px, py) = (plan.origin[0] + x, plan.origin[1] + y);
                if let Some(bytes) = decide(replica.value((x, y), &|e| samples[e as usize], [0; 4]))
                {
                    assert_eq!(
                        bytes,
                        exact_bytes(&context, &samples, [0; 4], px, py),
                        "r={radius} ({px},{py})"
                    );
                    decided += 1;
                    partial_arc |= px >= 4 && (1..255).contains(&bytes[3]);
                }
            }
        }
        assert!(decided > plan.size[0] * plan.size[1] / 2);
        assert_eq!(partial_arc, crosses_eye);
    }
}

/// Fail-first for the GPU plan and stage C's arithmetic: wherever the
/// replica decides a pixel, its bytes are the exact evaluator's, over a
/// varied destination, in scenes with every kind of boundary.
#[test]
fn the_gpu_evaluation_stores_the_exact_bytes() {
    for scene in scenes() {
        let (plan, context) = plan_of(&scene);
        let samples = samples_of(&scene, &plan);
        let replica = Replica { plan: &plan };
        let (mut decided, mut undecided, mut wrong) = (0, 0, Vec::new());
        for y in 0..plan.size[1] as i32 {
            for x in 0..plan.size[0] as i32 {
                let (px, py) = (plan.origin[0] + x, plan.origin[1] + y);
                let stored = destination(px, py);
                let value = replica.value((x, y), &|e| samples[e as usize], stored);
                let Some(bytes) = decide(value) else {
                    undecided += 1;
                    continue;
                };
                decided += 1;
                let exact = exact_bytes(&context, &samples, stored, px, py);
                if bytes != exact && wrong.len() < 12 {
                    wrong.push(format!(
                        "({px}, {py}): gpu {bytes:?}, exact {exact:?}, over {stored:?}"
                    ));
                }
            }
        }
        println!(
            "{}: {decided} decided, {undecided} undecided, {} cut ({} without regions)",
            scene.name, plan.cut, plan.unsupported
        );
        assert!(wrong.is_empty(), "{}: {wrong:#?}", scene.name);
        assert_eq!(
            plan.unsupported, 0,
            "{}: pixels without regions",
            scene.name
        );
    }
}

/// The GPU's side: each scene drawn on wgpu over a varied background.
#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;
    use crate::TextureRenderer as _;
    use iced_core::Renderer as _;
    use iced_core::renderer::{Headless, Quad};
    use iced_core::{Color, Point};

    struct RestoreCompositionRuns(bool);

    impl RestoreCompositionRuns {
        fn new() -> Self {
            Self(crate::testing::composition_runs_enabled())
        }
    }

    impl Drop for RestoreCompositionRuns {
        fn drop(&mut self) {
            crate::testing::composition_runs(self.0);
        }
    }

    fn headless() -> crate::Renderer {
        iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
            iced_core::Font::DEFAULT,
            iced_core::Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("a GPU adapter")
    }

    /// A background of 6-px cells, varied colours and alphas (transparent
    /// cells too).
    fn background(renderer: &mut crate::Renderer, clip: Rectangle) {
        let (w, h) = (clip.width as i32, clip.height as i32);
        for y in (0..h).step_by(6) {
            for x in (0..w).step_by(6) {
                let [r, g, b, a] = destination(x, y);
                if a == 0 {
                    continue;
                }
                renderer.fill_quad(
                    Quad {
                        bounds: Rectangle::new(Point::new(x as f32, y as f32), Size::new(6.0, 6.0)),
                        ..Quad::default()
                    },
                    Color::from_rgba8(r, g, b, f32::from(a) / 255.0),
                );
            }
        }
    }

    struct Drawn {
        under: Vec<u8>,
        over: Vec<u8>,
        planes: Vec<ContextPlane>,
        colours: Vec<[u8; 3]>,
    }

    /// `scene` drawn on `renderer`: the background alone, then with the
    /// context over it (each plane's texture recorded solid).
    fn draw(renderer: &mut crate::Renderer, scene: &Scene) -> Drawn {
        let size = Size::new(scene.clip.width as u32, scene.clip.height as u32);
        let mut planes = scene.planes.clone();
        let mut colours = Vec::new();
        for (plane, colour) in planes.iter_mut().zip(&scene.colours) {
            let cache = TextureCache::new();
            let [r, g, b] = *colour;
            let _ = renderer.record(&cache, Size::new(8, 8), 1.0, |r8| {
                r8.fill_quad(
                    Quad {
                        bounds: Rectangle::with_size(Size::new(8.0, 8.0)),
                        ..Quad::default()
                    },
                    Color::from_rgb8(r, g, b),
                );
            });
            let (_, bytes) =
                crate::renderer::texture_bytes(renderer, cache.id()).expect("recorded");
            assert_eq!(bytes[3], 255, "an opaque texture");
            colours.push([bytes[0], bytes[1], bytes[2]]);
            plane.cache = cache;
        }
        let shot = |renderer: &mut crate::Renderer, with: bool| {
            renderer.reset(scene.clip);
            background(renderer, scene.clip);
            if with {
                renderer.draw_context(&planes, scene.clip);
            }
            Headless::screenshot(renderer, size, 1.0, Color::TRANSPARENT)
        };
        let under = shot(renderer, false);
        let over = shot(renderer, true);
        Drawn {
            under,
            over,
            planes,
            colours,
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn moved_translucent_plane_matches_painting_it_last() {
        let mut renderer = headless();
        let mut scene = overlapping_planes(64, 48);
        let moved = draw(&mut renderer, &scene);
        scene.planes[0].transform = Matrix3d::IDENTITY;
        let under = draw(&mut renderer, &scene);
        scene.colours.rotate_left(1);
        let last = draw(&mut renderer, &scene);
        assert_ne!(moved.over, under.over);
        assert_eq!(moved.over, last.over);
        assert!(
            moved
                .over
                .as_chunks::<4>()
                .0
                .iter()
                .all(|p| p[0] > 160 && p[2] > 160 && p[3] == 255)
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn crossing_translucent_planes_match_both_constant_orders() {
        let mut renderer = headless();
        let mut scene = crossing_planes();
        let mixed = draw(&mut renderer, &scene);
        scene.planes[0].transform = Matrix3d::with_translation(0., 0., 8.);
        let left = draw(&mut renderer, &scene);
        scene.planes[0].transform = Matrix3d::with_translation(0., 0., 12.);
        let right = draw(&mut renderer, &scene);
        assert_ne!(left.over, right.over);
        for (i, pixel) in mixed.over.as_chunks::<4>().0.iter().enumerate() {
            let expected = if i % 16 < 8 { &left.over } else { &right.over };
            assert_eq!(pixel, &expected[4 * i..4 * i + 4], "pixel {i}");
        }
    }

    /// Fail-first (red on the build round's `f32` sweep and chords): the
    /// GPU stores, byte for byte, what the replica of its integer
    /// arithmetic stores, and that is the exact evaluator's byte at every
    /// pixel the enclosure decides; the undecided ones (marked) are
    /// counted. On whichever adapter `VK_ICD_FILENAMES` selects.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_gpu_stores_the_exact_bytes() {
        crate::testing::mark_undecided_context_pixels(true);
        let mut renderer = headless();
        let mut total = 0;
        for scene in scenes() {
            let drawn = draw(&mut renderer, &scene);
            let scene = Scene {
                planes: drawn.planes.clone(),
                colours: drawn.colours.clone(),
                ..scene
            };
            let (plan, context) = plan_of(&scene);
            let samples = samples_of(&scene, &plan);
            let replica = Replica { plan: &plan };
            let width = scene.clip.width as usize;
            let (mut checked, mut undecided, mut wrong) = (0, 0, Vec::new());
            for y in 0..plan.size[1] as i32 {
                for x in 0..plan.size[0] as i32 {
                    let (px, py) = (plan.origin[0] + x, plan.origin[1] + y);
                    let at = (py as usize * width + px as usize) * 4;
                    let stored: [u8; 4] = drawn.under[at..at + 4].try_into().expect("4 bytes");
                    let got: [u8; 4] = drawn.over[at..at + 4].try_into().expect("4 bytes");
                    let value = replica.value((x, y), &|e| samples[e as usize], stored);
                    match decide(value) {
                        None => {
                            undecided += 1;
                            if got != [255, 0, 255, 255] && wrong.len() < 12 {
                                wrong.push(format!("({px}, {py}): undecided, stored {got:?}"));
                            }
                        }
                        Some(bytes) => {
                            checked += 1;
                            let exact = exact_bytes(&context, &samples, stored, px, py);
                            if (got != bytes || got != exact) && wrong.len() < 12 {
                                wrong.push(format!(
                                    "({px}, {py}): gpu {got:?}, replica {bytes:?}, exact \
                                     {exact:?}, over {stored:?}"
                                ));
                            }
                        }
                    }
                }
            }
            println!(
                "{}: {checked} decided and equal checked, {undecided} undecided",
                scene.name
            );
            assert!(wrong.is_empty(), "{}: {wrong:#?}", scene.name);
            total += undecided;
        }
        crate::testing::mark_undecided_context_pixels(false);
        // Every undecided pixel is reported (a frame or more late): draw a
        // scene with none until the reports are all in.
        let quiet = scenes().remove(0);
        for _ in 0..4 {
            let _ = draw(&mut renderer, &quiet);
        }
        assert_eq!(
            crate::testing::undecided_context_pixels(),
            total,
            "undecided pixels reported"
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn sample_families_keep_whole_bytes_when_reordered_banded_and_corrected() {
        sample_family_partition_proof(false);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn warped_sample_families_keep_whole_bytes_when_reordered_banded_and_corrected() {
        sample_family_partition_proof(true);
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the same warped and unwarped fixture serves the whole and partitioned draws"
    )]
    fn sample_family_partition_proof(warped: bool) {
        let mut renderer = headless();
        let _restore = RestoreCompositionRuns::new();
        crate::testing::composition_runs(true);
        let whole = Rectangle::with_size(Size::new(8., 4.));
        let clip = Rectangle::with_size(Size::new(16., 10.));
        let mut caches = Vec::new();
        for (start, width) in [(0, 8), (0, 6), (2, 6)] {
            let cache = TextureCache::new();
            let _ = renderer.record(&cache, Size::new(width, 4), 1., |r| {
                for y in 0..4 {
                    for x in 0..width {
                        r.fill_quad(
                            Quad {
                                bounds: Rectangle::new(
                                    Point::new(x as f32, y as f32),
                                    Size::new(1., 1.),
                                ),
                                ..Quad::default()
                            },
                            Color::from_rgb8(
                                ((x + start) * 29) as u8,
                                (y * 51) as u8,
                                ((x + start + y) * 19) as u8,
                            ),
                        );
                    }
                }
            });
            caches.push(cache);
        }
        for filter in [
            crate::FilterQuality::Bilinear,
            crate::FilterQuality::CatmullRom,
            crate::FilterQuality::Snap,
        ] {
            for projective in [false, true] {
                let map = Matrix3d::with_translation(2.375, 2.625, 0.)
                    * Matrix3d::with_scale(1.25, 1.25, 1.)
                    * if projective {
                        Matrix3d::with_perspective(Some(30.))
                            * Matrix3d::with_rotation_y(iced_core::Degrees(35.))
                    } else {
                        Matrix3d::IDENTITY
                    };
                let mut original = ContextPlane::new(caches[0].clone(), whole, whole, map);
                original.filter = filter;
                original.window = Some((whole, 1.));
                if warped {
                    original.opacity = 0.625;
                    original.warp = Some(crate::warp::SampleWarp {
                        warp: crate::Genie::new(0.63, crate::GenieShape::default()).into(),
                        content: whole,
                        corners: 0.75.into(),
                        reader: None,
                    });
                }
                let mut left = original.clone();
                left.cache = caches[1].clone();
                left.bounds.width = 6.;
                left.content.width = 4.;
                left.sample_owned = Some([0., 0., 4., 4.]);
                left.sample_family = 71;
                let mut right = original.clone();
                right.cache = caches[2].clone();
                right.bounds = Rectangle::new(Point::new(2., 0.), Size::new(6., 4.));
                right.content = Rectangle::new(Point::new(4., 0.), Size::new(4., 4.));
                right.sample_owned = Some([4., 0., 8., 4.]);
                right.sample_family = 71;
                let shot = |r: &mut crate::Renderer, planes: &[ContextPlane], forced, budget| {
                    crate::testing::context_atlas_budget(budget);
                    let bytes = crate::context_gpu::with_forced_cpu_decisions(forced, || {
                        r.reset(clip);
                        r.draw_context(planes, clip);
                        Headless::screenshot(r, Size::new(16, 10), 1., Color::WHITE)
                    });
                    crate::testing::context_atlas_budget(0);
                    bytes
                };
                let expected = shot(&mut renderer, &[original.clone()], false, 0);
                for (forced, budget) in [(false, 0), (false, 32), (true, 32)] {
                    for planes in [[left.clone(), right.clone()], [right.clone(), left.clone()]] {
                        assert_eq!(
                            shot(&mut renderer, &planes, forced, budget),
                            expected,
                            "{filter:?} projective={projective} forced={forced} budget={budget}"
                        );
                    }
                }
                if warped {
                    // Same cache and map are two authored draws. Their
                    // different opacity must not be merged by family lookup.
                    let mut second = original.clone();
                    second.opacity = 0.375;
                    let expected_two =
                        shot(&mut renderer, &[original.clone(), second.clone()], false, 0);
                    let mut second_left = left.clone();
                    let mut second_right = right.clone();
                    second_left.opacity = second.opacity;
                    second_right.opacity = second.opacity;
                    second_left.sample_family = 72;
                    second_right.sample_family = 72;
                    assert_eq!(
                        shot(
                            &mut renderer,
                            &[right.clone(), left.clone(), second_right, second_left],
                            true,
                            32
                        ),
                        expected_two
                    );
                }
                // The authored cut removes the centre-owning window's
                // entire footprint. It remains source data for the other
                // piece's partial pixels, including flagged correction.
                original.content = Rectangle::new(Point::new(3.75, 0.), Size::new(4.25, 4.));
                left.sample_only = true;
                left.sample_owned = Some([0., 0., 3.75, 4.]);
                right.sample_owned = Some([3.75, 0., 8., 4.]);
                right.content = original.content;
                let expected = shot(&mut renderer, &[original], false, 0);
                for (forced, budget) in [(false, 0), (true, 32)] {
                    for planes in [[left.clone(), right.clone()], [right.clone(), left.clone()]] {
                        assert_eq!(
                            shot(&mut renderer, &planes, forced, budget),
                            expected,
                            "cut-culled owner {filter:?}, projective={projective}, forced={forced}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn more_than_eight_cut_rectangles_keep_every_gap_on_all_routes() {
        let _restore = RestoreCompositionRuns::new();
        let mut renderer = headless();
        let bounds = Rectangle::with_size(Size::new(36., 4.));
        let cache = TextureCache::new();
        let _ = renderer.record(&cache, Size::new(36, 4), 1., |r| {
            r.fill_quad(
                Quad {
                    bounds,
                    ..Quad::default()
                },
                Color::from_rgb(1., 0., 0.),
            );
        });
        let rects = (0..9).map(|i| [f64::from(i * 4), 0., f64::from(i * 4 + 2), 4.]);
        let composite = crate::Composite::new(crate::FilterQuality::Bilinear)
            .cut(crate::geometry::Cut::new(rects));
        for runs in [false, true] {
            for forced in [false, true] {
                crate::testing::composition_runs(runs);
                let shot = crate::context_gpu::with_forced_cpu_decisions(forced, || {
                    renderer.reset(bounds);
                    renderer.draw_cached(&cache, bounds, bounds, bounds, composite.clone());
                    Headless::screenshot(&mut renderer, Size::new(36, 4), 1., Color::WHITE)
                });
                for y in 0..4 {
                    for x in 0..36 {
                        let want = if x % 4 < 2 {
                            [255, 0, 0, 255]
                        } else {
                            [255, 255, 255, 255]
                        };
                        assert_eq!(
                            &shot[(y * 36 + x) * 4..(y * 36 + x + 1) * 4],
                            &want,
                            "gap {x},{y}, runs={runs}, forced={forced}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(
        clippy::too_many_lines,
        reason = "one coverage fixture establishes exact bytes and checks every streaming arrangement"
    )]
    fn live_warp_cut_streams_all_rectangles_without_colour_stores() {
        let _restore = RestoreCompositionRuns::new();
        let mut renderer = headless();
        crate::testing::composition_runs(true);
        let size = Size::new(76, 24);
        let bounds = Rectangle::with_size(Size::new(76., 24.));
        let cache = TextureCache::new();
        let _ = renderer.record(&cache, size, 1., |r| {
            r.fill_quad(
                Quad {
                    bounds,
                    ..Quad::default()
                },
                Color::from_rgba(0.8, 0.2, 0.5, 0.7),
            );
        });
        let shot = |r: &mut crate::Renderer, rectangles: Vec<[f64; 4]>, batch, tile| {
            crate::testing::simulate_clip_mask_tile((tile > 0).then_some(tile));
            let stores = (
                crate::testing::group_surface_records(),
                crate::testing::surface_tile_records(),
            );
            let result = crate::composite::cut::with_batch(batch, || {
                r.reset(bounds);
                let composite = crate::Composite::new(crate::FilterQuality::Bilinear)
                    .warp(crate::warp::Genie::new(
                        0.08,
                        crate::warp::GenieShape::default(),
                    ))
                    .cut(crate::geometry::Cut::new(rectangles));
                r.draw_cached(&cache, bounds, bounds, bounds, composite);
                Headless::screenshot(r, size, 1., Color::WHITE)
            });
            crate::testing::simulate_clip_mask_tile(None);
            assert_eq!(
                (
                    crate::testing::group_surface_records(),
                    crate::testing::surface_tile_records()
                ),
                stores,
                "coverage streaming adds no semantic colour store"
            );
            result
        };
        let reference = shot(&mut renderer, vec![[0., 0., 76., 24.]], 8, 0);
        assert!(
            reference.as_chunks::<4>().0.iter().any(|p| *p != [255; 4]),
            "live warp reference paints"
        );
        let strips: Vec<_> = (0..19)
            .map(|i| [f64::from(i * 4), 0., f64::from(i * 4 + 2), 24.])
            .collect();
        let expected: Vec<u8> = reference
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, p)| {
                if i % 76 % 4 < 2 {
                    p.to_vec()
                } else {
                    vec![255; 4]
                }
            })
            .collect();
        for batch in [1, 3, 8] {
            for tile in [0, 7] {
                for reverse in [false, true] {
                    let mut rects = strips.clone();
                    if reverse {
                        rects.reverse();
                    }
                    assert_eq!(
                        shot(&mut renderer, rects, batch, tile),
                        expected,
                        "nineteen independent strips, batch={batch}, tile={tile}, reverse={reverse}"
                    );
                }
            }
        }
        // Partial overlapping ramps, and rectangles crossing coverage tile
        // boundaries: splitting may change storage only, never max coverage.
        let overlap: Vec<_> = (0..19)
            .map(|i| {
                [
                    f64::from(i * 3) + 0.25,
                    0.125 + f64::from(i % 2),
                    f64::from(i * 3) + 4.625,
                    23.875,
                ]
            })
            .collect();
        let expected = shot(&mut renderer, overlap.clone(), 8, 0);
        for batch in [1, 3, 8] {
            for tile in [0, 7] {
                for reverse in [false, true] {
                    let mut rects = overlap.clone();
                    if reverse {
                        rects.reverse();
                    }
                    assert_eq!(
                        shot(&mut renderer, rects, batch, tile),
                        expected,
                        "overlap batch={batch}, tile={tile}, reverse={reverse}"
                    );
                }
            }
        }
    }

    /// D80: cut into bands of rows (a tiny atlas budget), every scene
    /// stores the same bytes as unsplit.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn bands_change_no_byte() {
        let mut renderer = headless();
        for scene in scenes() {
            let whole = draw(&mut renderer, &scene).over;
            crate::testing::context_atlas_budget(600);
            let banded = draw(&mut renderer, &scene).over;
            crate::testing::context_atlas_budget(0);
            let differ = whole
                .chunks(4)
                .zip(banded.chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(differ, 0, "{}: {differ} pixels differ banded", scene.name);
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn flagged_pixels_are_exact_before_the_frame_finishes() {
        let mut renderer = headless();
        let bounds = Rectangle::new(Point::new(0.25, 0.125), Size::new(5.5, 3.75));
        let scene = Scene {
            name: "forced same-frame exact decisions",
            planes: vec![plane(bounds, Matrix3d::IDENTITY, 0.0, 0.5)],
            colours: vec![[183, 27, 219]],
            clip: Rectangle::with_size(Size::new(7.0, 5.0)),
        };
        let before = crate::testing::undecided_context_pixels();
        let drawn =
            crate::context_gpu::with_forced_cpu_decisions(true, || draw(&mut renderer, &scene));
        let metrics = crate::testing::context_segment_metrics();
        crate::testing::context_atlas_budget(6);
        let banded =
            crate::context_gpu::with_forced_cpu_decisions(true, || draw(&mut renderer, &scene));
        crate::testing::context_atlas_budget(0);
        assert_eq!(
            banded.over, drawn.over,
            "forced exact correction is invariant under spatial bands"
        );
        let after = crate::testing::context_segment_metrics();
        assert!(
            after.1 - metrics.1 > after.0 - metrics.0,
            "the second frame actually used multiple bands"
        );
        assert!(
            crate::testing::undecided_context_pixels() > before,
            "the CPU decision path ran in this frame"
        );
        let scene = Scene {
            planes: drawn.planes,
            colours: drawn.colours,
            ..scene
        };
        let (plan, context) = plan_of(&scene);
        let samples = samples_of(&scene, &plan);
        for y in 0..plan.size[1] as i32 {
            for x in 0..plan.size[0] as i32 {
                let (px, py) = (plan.origin[0] + x, plan.origin[1] + y);
                let at = (py as usize * scene.clip.width as usize + px as usize) * 4;
                let stored = drawn.under[at..at + 4].try_into().expect("destination");
                let exact = exact_bytes(&context, &samples, stored, px, py);
                assert_eq!(
                    &drawn.over[at..at + 4],
                    &exact,
                    "flagged pixel ({px}, {py})"
                );
            }
        }
    }
}
