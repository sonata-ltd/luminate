//! The glass plan against an independent reference that evaluates every
//! backdrop by definition over the whole canvas, with its own fold and its
//! own filter, given the evaluation order the test states. Inputs are
//! dyadic, so both sides are exact in `f64`: every comparison is equality.

use std::collections::HashMap;

use super::lattice::{Element, Evaluate, Glass, Image, Rgba, Scene, Shape};
use super::{
    CachedPictureBytes, ExactVersion, GlassScene, GlassSet, Plan, PlanNode, ResolveError, RunCache,
    RunGlass, RunScene, Tile, named_source_plane, prepare_group_planes, prepare_run_scene,
};

impl CachedPictureBytes for u8 {
    fn resident_bytes(&self) -> u64 {
        1
    }
}

impl CachedPictureBytes for crate::glass_graph::GlassPicture {
    fn resident_bytes(&self) -> u64 {
        self.parts.iter().fold(0_u64, |acc, part| {
            acc.saturating_add(
                u64::from(part.size.width)
                    .saturating_mul(u64::from(part.size.height))
                    .saturating_mul(4),
            )
        })
    }
}

const CANVAS: Tile = Tile {
    x0: 0,
    y0: 0,
    x1: 64,
    y1: 48,
};

#[test]
fn shadow_reader_charges_only_the_clipped_input_extent() {
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    let frost = crate::Frost {
        radius: 0.,
        corners: iced_animate::Corners::ZERO,
        filter: FilterList::new([Filter::DropShadow(DropShadow::new(
            iced_core::Vector::new(8192., 0.),
            iced_core::Color::BLACK,
        ))]),
    };
    let plan = crate::effect::FrostPlan::resolve(&frost, 1.).unwrap();
    let pane = Tile::new(0, 0, 1, 1);
    let remote = Tile::new(-8192, 0, -8191, 1);
    assert_eq!(super::input_region(pane, &plan, &[pane]), pane);
    assert_eq!(super::input_region(pane, &plan, &[remote]), remote);
    // Both branches genuinely read source pixels on this same row.
    assert_eq!(
        super::input_region(pane, &plan, &[pane, remote]),
        remote.union(pane)
    );
}
#[test]
fn reader_budget_is_charged_per_pane() {
    let identity = crate::TextureCache::new().id();
    let limit = super::TEST_READER_BUDGET.get();
    assert_eq!(super::charge_pane(Some(limit), identity), Ok(()));
    assert_eq!(
        super::charge_pane(Some(limit + 1), identity),
        Err(ResolveError::ReaderBudget { identity })
    );
    assert_eq!(
        super::charge_pane(None, identity),
        Err(ResolveError::ReaderBudget { identity }),
        "an overflowing size is over budget"
    );

    // Two panes that each fit, though not together, both prepare: the
    // budget is per pane, not per run.
    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), run_piece(b, root.id())],
        clip: iced_core::Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let one = prepare_run_scene(
        &run,
        iced_animate::transform::Affine::IDENTITY,
        CANVAS,
        |_| Some(1.0),
    )
    .unwrap();
    let pane_bytes = |glass: &RunGlass| {
        glass
            .inputs
            .iter()
            .map(|input| input.rgba8_bytes().unwrap())
            .sum::<u64>()
            + Tile::new(0, 0, 16, 16).rgba8_bytes().unwrap()
    };
    let largest = one.glasses.iter().map(pane_bytes).max().unwrap();
    super::TEST_READER_BUDGET.set(largest);
    let fits = prepare_run_scene(
        &run,
        iced_animate::transform::Affine::IDENTITY,
        CANVAS,
        |_| Some(1.0),
    );
    super::TEST_READER_BUDGET.set(largest - 1);
    let over = prepare_run_scene(
        &run,
        iced_animate::transform::Affine::IDENTITY,
        CANVAS,
        |_| Some(1.0),
    );
    super::TEST_READER_BUDGET.set(limit);
    assert!(fits.is_ok(), "{:?}", fits.err());
    assert!(matches!(over, Err(ResolveError::ReaderBudget { .. })));
}

// ---------------------------------------------------------------------
// The plan.
// ---------------------------------------------------------------------

/// A scene given by its tables: the glass behind each plane, and painting.
struct Table {
    behind: Vec<Vec<usize>>,
    painting: Vec<usize>,
}

impl GlassScene for Table {
    fn glass_count(&self) -> usize {
        self.behind.len()
    }

    fn behind(&self, x: usize) -> GlassSet {
        let mut set = GlassSet::default();
        for &y in &self.behind[x] {
            set.insert(y);
        }
        set
    }

    fn painting(&self, x: usize) -> usize {
        self.painting[x]
    }
}

/// `(glass, excluded, children)` per node, and the order.
type Shape3 = (usize, Vec<usize>, Vec<usize>);

fn shape(plan: &Plan) -> (Vec<Shape3>, Vec<usize>) {
    let nodes = plan
        .nodes
        .iter()
        .map(|node| {
            (
                node.glass,
                node.excluded.iter().collect(),
                node.children.iter().map(|&(glass, _)| glass).collect(),
            )
        })
        .collect();
    (nodes, plan.order.clone())
}

fn assert_well_formed(plan: &Plan, n: usize) {
    assert_eq!(plan.nodes.len(), n, "one backdrop per glass plane");
    let mut done = vec![false; n];
    for &x in &plan.order {
        assert_eq!(plan.nodes[x].glass, x);
        for &(glass, node) in &plan.nodes[x].children {
            assert_eq!(glass, node);
            assert!(done[node], "{x} reads {node} before it is evaluated");
        }
        assert!(!done[x], "{x} evaluated twice");
        done[x] = true;
    }
    assert!(done.iter().all(|&d| d), "every plane evaluated");
}

#[test]
fn acyclic_glass_is_evaluated_back_to_front() {
    // 2 behind 1 behind 0.
    let table = Table {
        behind: vec![vec![1], vec![2], vec![]],
        painting: vec![0, 1, 2],
    };
    let plan = Plan::build(&table);
    assert_well_formed(&plan, 3);
    assert_eq!(
        shape(&plan),
        (
            vec![
                (0, vec![0], vec![1]),
                (1, vec![1], vec![2]),
                (2, vec![2], vec![]),
            ],
            vec![2, 1, 0]
        )
    );
}

#[test]
fn a_cycle_is_broken_once_by_painting_order() {
    // A two-plane cycle: the earlier painted goes first, without the other.
    for (painting, order) in [(vec![0, 1], vec![0, 1]), (vec![1, 0], vec![1, 0])] {
        let plan = Plan::build(&Table {
            behind: vec![vec![1], vec![0]],
            painting,
        });
        assert_well_formed(&plan, 2);
        let first = order[0];
        let second = order[1];
        assert_eq!(plan.order, order);
        assert_eq!(
            plan.nodes[first].excluded.iter().collect::<Vec<_>>(),
            {
                let mut both = vec![0, 1];
                both.sort_unstable();
                both
            },
            "the first omits the later member"
        );
        assert_eq!(plan.nodes[second].children, vec![(first, first)]);
    }

    // A three-plane cycle 0 -> 1 -> 2 -> 0 (each reads the next): 0 goes
    // first without 1; then 2 is ready (it reads only 0); then 1.
    let plan = Plan::build(&Table {
        behind: vec![vec![1], vec![2], vec![0]],
        painting: vec![0, 1, 2],
    });
    assert_well_formed(&plan, 3);
    assert_eq!(
        shape(&plan),
        (
            vec![
                (0, vec![0, 1], vec![]),
                (1, vec![1], vec![2]),
                (2, vec![2], vec![0]),
            ],
            vec![0, 2, 1]
        )
    );
}

#[test]
fn the_plan_does_not_depend_on_dense_enumeration() {
    let table = Table {
        behind: vec![vec![1, 3], vec![2], vec![0], vec![]],
        painting: vec![10, 11, 12, 13],
    };
    let plan = Plan::build(&table);
    assert_well_formed(&plan, 4);
    // Relabel the planes; painting stays with the plane.
    let relabel = [2, 0, 3, 1];
    let mut behind = vec![Vec::new(); 4];
    let mut painting = vec![0; 4];
    for x in 0..4 {
        behind[relabel[x]] = table.behind[x].iter().map(|&y| relabel[y]).collect();
        painting[relabel[x]] = table.painting[x];
    }
    let relabelled = Plan::build(&Table { behind, painting });
    assert_eq!(
        relabelled.order,
        plan.order.iter().map(|&x| relabel[x]).collect::<Vec<_>>()
    );
    for x in 0..4 {
        let excluded = |plan: &Plan, x: usize| {
            let mut set: Vec<_> = plan.nodes[x].excluded.iter().collect();
            set.sort_unstable();
            set
        };
        let mut want: Vec<_> = excluded(&plan, x).into_iter().map(|y| relabel[y]).collect();
        want.sort_unstable();
        assert_eq!(excluded(&relabelled, relabel[x]), want);
    }
}

// ---------------------------------------------------------------------
// The reference (independent of `lattice`'s fold, filter and regions).
// ---------------------------------------------------------------------

struct Reference<'a> {
    scene: &'a Scene,
    /// The evaluation order the test states: a glass plane sees, of the
    /// glass behind it, only those evaluated before it.
    order: Vec<usize>,
    memo: HashMap<usize, Vec<Rgba>>,
}

fn width() -> usize {
    usize::try_from(CANVAS.x1 - CANVAS.x0).unwrap()
}

fn idx(x: i32, y: i32) -> Option<usize> {
    ((CANVAS.x0..CANVAS.x1).contains(&x) && (CANVAS.y0..CANVAS.y1).contains(&y))
        .then(|| usize::try_from(y * (CANVAS.x1 - CANVAS.x0) + x).unwrap())
}

fn depth_at(e: &Element, x: i32, y: i32) -> f64 {
    e.depth[0] * (f64::from(x) + 0.5) + e.depth[1] * (f64::from(y) + 0.5) + e.depth[2]
}

impl<'a> Reference<'a> {
    fn new(scene: &'a Scene, order: &[usize]) -> Self {
        Self {
            scene,
            order: order.to_vec(),
            memo: HashMap::new(),
        }
    }

    fn position(&self, glass: usize) -> usize {
        self.order
            .iter()
            .position(|&g| g == glass)
            .expect("every glass plane is ordered")
    }

    /// The first piece of glass `id` (its painting index and element).
    fn glass(&self, id: usize) -> (usize, Element) {
        self.scene
            .elements
            .iter()
            .enumerate()
            .find(|(_, e)| e.glass.is_some_and(|g| g.id == id))
            .map(|(i, e)| (i, *e))
            .expect("a glass plane")
    }

    /// One pixel: every element back to front (depth, then painting
    /// order), only those strictly behind `x` (or tied and painted before)
    /// when `x` is given. A glass plane composites its picture over its own
    /// filtered backdrop and then `source-over` the destination (W3C Filter
    /// Effects Level 2 §2.1 Step 7), except one evaluated after `x`, which is
    /// left out.
    #[allow(clippy::many_single_char_names)] // the W3C source-over formula's names
    fn pixel(&mut self, px: i32, py: i32, x: Option<usize>) -> Rgba {
        let elements = self.scene.elements.clone();
        let mut ids: Vec<usize> = (0..elements.len()).collect();
        ids.sort_by(|&a, &b| {
            depth_at(&elements[a], px, py)
                .partial_cmp(&depth_at(&elements[b], px, py))
                .unwrap()
                .then(a.cmp(&b))
        });
        let front = x.map(|x| self.glass(x));
        let mut value = (self.scene.background)(px, py);
        for i in ids {
            let e = elements[i];
            if let (Some(x), Some((xi, xe))) = (x, front) {
                if e.glass.is_some_and(|g| g.id == x) {
                    continue;
                }
                let (de, dx) = (depth_at(&e, px, py), depth_at(&xe, px, py));
                if !(de < dx || (de == dx && i < xi)) {
                    continue;
                }
            }
            let cover = e.shape.coverage(px, py);
            if cover == 0.0 {
                continue;
            }
            if let Some(g) = e.glass {
                if x.is_some_and(|x| self.position(g.id) > self.position(x)) {
                    continue;
                }
                let f = self.filtered(g.id)[idx(px, py).unwrap()];
                // over(picture, filtered), then source-over with k = χ·o (W3C Filter Effects 2 §2.1 Step 7).
                let c: Rgba = std::array::from_fn(|ch| e.colour[ch] + f[ch] * (1.0 - e.colour[3]));
                let k = cover * g.opacity;
                value = std::array::from_fn(|ch| k * c[ch] + (1.0 - k * c[3]) * value[ch]);
            } else {
                value = std::array::from_fn(|ch| {
                    cover * e.colour[ch] + (1.0 - cover * e.colour[3]) * value[ch]
                });
            }
        }
        value
    }

    /// `F(x)` over the whole canvas, by definition.
    fn filtered(&mut self, x: usize) -> Vec<Rgba> {
        if let Some(found) = self.memo.get(&x) {
            return found.clone();
        }
        let mut backdrop = vec![[0.0; 4]; width() * usize::try_from(CANVAS.y1).unwrap()];
        for py in CANVAS.y0..CANVAS.y1 {
            for px in CANVAS.x0..CANVAS.x1 {
                backdrop[idx(px, py).unwrap()] = self.pixel(px, py, Some(x));
            }
        }
        let passes = self.glass(x).1.glass.unwrap().passes;
        let blurred = blur(&backdrop, passes);
        let _ = self.memo.insert(x, blurred.clone());
        blurred
    }

    /// The final picture.
    fn picture(&mut self) -> Vec<Rgba> {
        let mut out = Vec::new();
        for py in CANVAS.y0..CANVAS.y1 {
            for px in CANVAS.x0..CANVAS.x1 {
                out.push(self.pixel(px, py, None));
            }
        }
        out
    }
}

/// `[1, 2, 1] / 4` across, then down, `passes` times, zero past the canvas
/// (which is wide enough that nothing reaches its edge).
fn blur(picture: &[Rgba], passes: u32) -> Vec<Rgba> {
    let at = |p: &[Rgba], x: i32, y: i32| idx(x, y).map_or([0.0; 4], |i| p[i]);
    let mut current = picture.to_vec();
    for _ in 0..passes {
        for vertical in [false, true] {
            let mut next = current.clone();
            for py in CANVAS.y0..CANVAS.y1 {
                for px in CANVAS.x0..CANVAS.x1 {
                    let (a, b) = if vertical {
                        (at(&current, px, py - 1), at(&current, px, py + 1))
                    } else {
                        (at(&current, px - 1, py), at(&current, px + 1, py))
                    };
                    let m = at(&current, px, py);
                    next[idx(px, py).unwrap()] =
                        std::array::from_fn(|c| (a[c] + 2.0 * m[c] + b[c]) / 4.0);
                }
            }
            current = next;
        }
    }
    current
}

// ---------------------------------------------------------------------
// Scenes.
// ---------------------------------------------------------------------

/// Vertical stripes, 3 texels wide, of two colours; `alpha` scales both
/// (a translucent background).
fn stripes(alpha: f64) -> Box<dyn Fn(i32, i32) -> Rgba> {
    Box::new(move |x, _| {
        let c = if x.div_euclid(3) % 2 == 0 {
            [0.75, 0.25, 0.0, 1.0]
        } else {
            [0.0, 0.5, 0.75, 1.0]
        };
        c.map(|v| v * alpha)
    })
}

fn glass(id: usize, rect: [f64; 4], radius: f64, depth: [f64; 3], passes: u32) -> Element {
    Element {
        depth,
        shape: Shape { rect, radius },
        colour: [0.125, 0.0, 0.0625, 0.25],
        glass: Some(Glass {
            id,
            opacity: 0.75,
            passes,
        }),
        version: 1,
    }
}

fn plane(rect: [f64; 4], depth: [f64; 3], colour: Rgba) -> Element {
    Element {
        depth,
        shape: Shape { rect, radius: 0.0 },
        colour,
        glass: None,
        version: 1,
    }
}

/// Example 1: glass A and B crossing along `x = 32` (A behind B left of it,
/// B behind A right of it), slope `slope`, reach `passes`, over stripes,
/// with an opaque card between them at the crossing.
fn cycle(slope: f64, passes: u32, alpha: f64, radius: f64) -> Scene {
    Scene {
        background: stripes(alpha),
        elements: vec![
            plane(
                [26.0, 18.0, 38.0, 30.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.5],
            ),
            glass(
                0,
                [8.0, 8.0, 56.0, 40.0],
                radius,
                [slope, 0.0, -32.0 * slope],
                passes,
            ),
            glass(
                1,
                [12.0, 4.0, 52.0, 44.0],
                radius,
                [-slope, 0.0, 32.0 * slope],
                passes,
            ),
        ],
        glass: 2,
    }
}

/// Example 2: three glass planes crossing pairwise near `(32, 24)`.
fn triple(passes: u32) -> Scene {
    Scene {
        background: stripes(1.0),
        elements: vec![
            glass(0, [6.0, 6.0, 50.0, 40.0], 0.0, [0.25, 0.0, -8.0], passes),
            glass(
                1,
                [14.0, 6.0, 58.0, 42.0],
                0.0,
                [-0.125, 0.25, -2.0],
                passes,
            ),
            // 6.125, not 6: no texel centre ties two planes' depths (6 tied
            // A and C on `x + y = 55`, where painting order then decides).
            glass(
                2,
                [10.0, 10.0, 54.0, 44.0],
                0.0,
                [0.0, -0.25, 6.125],
                passes,
            ),
        ],
        glass: 3,
    }
}

/// Example 3: A in front of B everywhere.
fn acyclic(passes: u32) -> Scene {
    Scene {
        background: stripes(1.0),
        elements: vec![
            glass(1, [12.0, 4.0, 52.0, 40.0], 4.0, [0.0, 0.0, 0.0], passes),
            glass(0, [8.0, 8.0, 56.0, 44.0], 4.0, [0.0, 0.0, 1.0], passes),
        ],
        glass: 2,
    }
}

/// The lattice scene as a prepared run scene. `cached`: whether its
/// backdrops have an exact version (do not read the window prefix).
fn lattice_run_scene(scene: &Scene, ids: &[crate::TextureCacheId], cached: bool) -> RunScene {
    RunScene {
        glasses: (0..scene.glass)
            .map(|x| {
                let version = scene.glass_version(x);
                RunGlass {
                    identity: ids[x],
                    pieces: Vec::new(),
                    inputs: Vec::new(),
                    mirror_box: None,
                    behind: Vec::new(),
                    version,
                    exact_version: cached.then(|| ExactVersion::fixture(version)),
                }
            })
            .collect(),
        publications: vec![None; scene.glass],
    }
}

struct Frame {
    picture: Image,
    plan: Plan,
    /// Backdrops evaluated this frame.
    backdrops: usize,
    /// Cache entries kept after the frame.
    kept: usize,
}

/// One frame through the production plan and cache.
fn frame(
    root: crate::TextureCacheId,
    ids: &[crate::TextureCacheId],
    scene: &Scene,
    cache: &mut RunCache<Image>,
    frame: u64,
    cached: bool,
) -> Frame {
    let plan = Plan::build(scene);
    let run_scene = lattice_run_scene(scene, ids, cached);
    let mut backdrops = 0;
    for &index in &plan.order {
        let node = &plan.nodes[index];
        if cache.get(root, &run_scene, node, frame).is_some() {
            continue;
        }
        let filtered = {
            let children: HashMap<usize, usize> = node.children.iter().copied().collect();
            let nested = |y: usize| {
                children
                    .get(&y)
                    .and_then(|&child| cache.picture(root, &run_scene, &plan.nodes[child]))
            };
            let mut evaluate = Evaluate(scene);
            let backdrop = evaluate.backdrop(node.glass, &node.excluded, &nested);
            evaluate.filter(node.glass, &backdrop)
        };
        backdrops += 1;
        cache.insert(root, &run_scene, node, filtered, frame);
    }
    let picture = scene.compose(CANVAS, &|x| {
        cache.picture(root, &run_scene, &plan.nodes[plan.roots[x]])
    });
    let kept = cache.finish(frame);
    Frame {
        picture,
        plan,
        backdrops,
        kept,
    }
}

fn evaluate(scene: &Scene) -> (Image, Plan) {
    let root = crate::TextureCache::new().id();
    let ids: Vec<_> = (0..scene.glass)
        .map(|_| crate::TextureCache::new().id())
        .collect();
    let mut cache = RunCache::default();
    let Frame { picture, plan, .. } = frame(root, &ids, scene, &mut cache, 1, false);
    (picture, plan)
}

fn assert_equal(got: &Image, want: &[Rgba], what: &str) {
    let mut worst = 0.0_f64;
    let mut count = 0;
    for (a, b) in got.texels.iter().zip(want) {
        let d = (0..4).map(|c| (a[c] - b[c]).abs()).fold(0.0, f64::max);
        if d > 0.0 {
            count += 1;
        }
        worst = worst.max(d);
    }
    // Exact: dyadic CPU arithmetic on both sides.
    assert!(
        count == 0,
        "{what}: {count} texels differ from the reference (worst {worst})"
    );
}

fn reference(scene: &Scene, order: &[usize]) -> Vec<Rgba> {
    Reference::new(scene, order).picture()
}

// ---------------------------------------------------------------------
// Tests against the reference.
// ---------------------------------------------------------------------

#[test]
fn glass_sets_are_canonical() {
    let a = GlassSet::one(3).with(70);
    let b = GlassSet::one(70).with(3);
    assert_eq!(a, b);
    assert_eq!(a.iter().collect::<Vec<_>>(), vec![3, 70]);
    assert_eq!(a.len(), 2);
    assert_eq!(
        GlassSet::one(1).union(&GlassSet::one(65)),
        GlassSet::one(65).with(1)
    );
}

/// Example 1 at several angles and reaches: A and B each partly behind the
/// other. A is painted first, so it is evaluated first, without B; B then
/// sees A's filtered backdrop.
#[test]
fn a_two_plane_blur_cycle_matches_the_reference() {
    for slope in [0.25, 0.5, 0.125] {
        for passes in [1, 2, 3] {
            let scene = cycle(slope, passes, 1.0, 0.0);
            let (got, plan) = evaluate(&scene);
            assert_eq!(plan.order, [0, 1], "slope {slope} reach {passes}");
            assert_eq!(plan.nodes[0].excluded, GlassSet::one(0).with(1));
            assert_eq!(plan.nodes[1].children, [(0, 0)]);
            let want = reference(&scene, &[0, 1]);
            assert_equal(&got, &want, &format!("cycle slope {slope} reach {passes}"));
        }
    }
}

/// Example 2: three planes crossing pairwise: one backdrop each, in
/// painting order.
#[test]
fn a_triple_intersection_matches_the_reference() {
    for passes in [1, 2] {
        let scene = triple(passes);
        let (got, plan) = evaluate(&scene);
        assert_eq!(plan.order, [0, 1, 2]);
        assert_eq!(plan.nodes.len(), 3);
        let want = reference(&scene, &[0, 1, 2]);
        assert_equal(&got, &want, &format!("triple reach {passes}"));
    }
}

/// Example 3: A in front of B everywhere: B first, then A over it.
#[test]
fn acyclic_glass_needs_one_backdrop_per_plane() {
    let scene = acyclic(2);
    let (got, plan) = evaluate(&scene);
    assert_eq!(plan.order, [1, 0]);
    assert!(scene.behind(0).contains(1), "A reads B");
    assert!(!scene.behind(1).contains(0), "B never reads A");
    assert_eq!(plan.nodes[0].excluded, GlassSet::one(0));
    let want = reference(&scene, &[1, 0]);
    assert_equal(&got, &want, "acyclic");
}

/// Example 4: glass A cut into two pieces (one identity) draws as A whole.
#[test]
fn split_and_unsplit_glass_agree() {
    let whole = cycle(0.25, 2, 1.0, 0.0);
    let (want, whole_plan) = evaluate(&whole);
    let mut split = cycle(0.25, 2, 1.0, 0.0);
    let piece = split.elements[1];
    let mut left = piece;
    left.shape.rect = [8.0, 8.0, 30.0, 40.0];
    let mut right = piece;
    right.shape.rect = [30.0, 8.0, 56.0, 40.0];
    split.elements.splice(1..2, [left, right]);
    let (got, split_plan) = evaluate(&split);
    // Exact: the same arithmetic on the same texels.
    assert_eq!(got, want, "split vs unsplit");
    assert_eq!(split_plan.order, whole_plan.order);
    assert_equal(&got, &reference(&split, &[0, 1]), "split vs the reference");
}

/// Translucent backgrounds and rounded glass: against the reference.
#[test]
fn translucent_backgrounds_and_rounded_glass_match_the_reference() {
    for (alpha, radius) in [(0.5, 0.0), (0.25, 6.0), (1.0, 6.0)] {
        let scene = cycle(0.25, 2, alpha, radius);
        let (got, _) = evaluate(&scene);
        assert_equal(
            &got,
            &reference(&scene, &[0, 1]),
            &format!("background alpha {alpha}, corners {radius}"),
        );
    }
}

/// Breaking the cycle reveals what lies behind the omitted glass, never a
/// hole: A's backdrop holds the opaque stripes where B, omitted, lies
/// behind A (right of the crossing).
#[test]
fn breaking_a_cycle_reveals_content_not_a_hole() {
    let scene = cycle(0.25, 2, 1.0, 0.0);
    let plan = Plan::build(&scene);
    let node = &plan.nodes[0];
    assert!(node.excluded.contains(1));
    let none = |_: usize| None;
    let backdrop = Evaluate(&scene).backdrop(0, &node.excluded, &none);
    for y in 10..38 {
        for x in 34..50 {
            if (26..38).contains(&x) && (18..30).contains(&y) {
                continue; // the card
            }
            let texel = backdrop.at(x, y);
            // Exact: dyadic CPU arithmetic.
            assert_eq!(
                texel,
                (scene.background)(x, y),
                "({x}, {y}) shows the stripes"
            );
        }
    }
}

/// Backdrops that do not read the window prefix are kept while nothing
/// changes; ones that do are made again every frame and kept only until
/// the frame ends.
#[test]
fn only_backdrops_independent_of_the_window_are_kept_across_frames() {
    let ui = |panes: usize| -> Scene {
        let mut elements = Vec::new();
        for i in 0..panes {
            #[allow(clippy::cast_precision_loss)]
            let at = 4.0 + 6.0 * i as f64;
            elements.push(glass(
                i,
                [at, at, at + 24.0, at + 16.0],
                4.0,
                [0.0, 0.0, 0.0],
                2,
            ));
        }
        Scene {
            background: stripes(1.0),
            elements,
            glass: panes,
        }
    };
    let mut scenes: Vec<(String, Scene)> = vec![
        ("example 1".into(), cycle(0.25, 2, 1.0, 0.0)),
        ("example 2".into(), triple(2)),
        ("example 3".into(), acyclic(2)),
    ];
    for panes in 2..=6 {
        scenes.push((format!("ui {panes} panes"), ui(panes)));
    }
    for (name, mut scene) in scenes {
        let n = scene.glass;
        let root = crate::TextureCache::new().id();
        let ids: Vec<_> = (0..n).map(|_| crate::TextureCache::new().id()).collect();
        let mut kept: RunCache<Image> = RunCache::default();
        let mut window: RunCache<Image> = RunCache::default();
        let mut kept_counts = Vec::new();
        let mut runs = Vec::new();
        for number in 1..=4_u64 {
            if number == 3 {
                // Moving: the first glass shifts by a texel.
                if let Some(e) = scene.elements.iter_mut().find(|e| e.glass.is_some()) {
                    e.shape.rect[0] += 1.0;
                    e.shape.rect[2] += 1.0;
                    e.version += 1;
                }
            }
            let cached = frame(root, &ids, &scene, &mut kept, number, true);
            let fresh = frame(root, &ids, &scene, &mut window, number, false);
            // Exact: the same CPU arithmetic either way.
            assert_eq!(cached.picture, fresh.picture, "{name} frame {number}");
            assert_eq!(fresh.backdrops, n, "{name}: window backdrops every frame");
            assert_eq!(fresh.kept, 0, "{name}: window backdrops end with the frame");
            kept_counts.push(cached.kept);
            runs.push(cached.backdrops);
        }
        assert_eq!(runs, [n, 0, n, 0], "{name}: at rest, moving, still again");
        // Every pane was filtered again on frame 3 (`runs`): each also keeps
        // its previous version.
        assert_eq!(kept_counts, [n, n, 2 * n, 2 * n], "{name}: entries kept");
    }
}

/// result is the reference's.
#[test]
fn flat_panes_tie_by_painting_order() {
    let mut elements = Vec::new();
    for i in 0..4 {
        #[allow(clippy::cast_precision_loss)]
        let at = 6.0 + 8.0 * i as f64;
        elements.push(glass(
            i,
            [at, at, at + 26.0, at + 14.0],
            3.0,
            [0.0, 0.0, 0.0],
            2,
        ));
    }
    let scene = Scene {
        background: stripes(0.5),
        elements,
        glass: 4,
    };
    let (got, plan) = evaluate(&scene);
    // Acyclic (painting order): back to front, one backdrop per pane.
    assert_eq!(plan.order, [0, 1, 2, 3]);
    assert_equal(&got, &reference(&scene, &[0, 1, 2, 3]), "flat panes");
}

/// A lone glass plane behind nothing: its scene evaluates once and the
/// glass composites source-over the background per W3C Filter Effects Level 2
/// §2.1 Step 7 (tested on both opaque and translucent backgrounds so
/// `(1 − o·C_a)` is distinguished from `(1 − o)`).
#[test]
#[allow(clippy::many_single_char_names)] // the compositing rule's own names
fn lone_glass_is_source_over() {
    for alpha in [1.0, 0.5] {
        let scene = Scene {
            background: stripes(alpha),
            elements: vec![glass(0, [8.0, 8.0, 40.0, 30.0], 0.0, [0.0, 0.0, 0.0], 1)],
            glass: 1,
        };
        let (got, _) = evaluate(&scene);
        // Inside, away from the blur's edge: the stripes blurred, the picture
        // over, at o = ¾ source-over the stripes.
        let f = blur(
            &(0..width() * 48)
                .map(|i| {
                    let x = i32::try_from(i % width()).unwrap();
                    (scene.background)(x, 0)
                })
                .collect::<Vec<_>>(),
            1,
        );
        let (x, y) = (20, 20);
        let fv = f[idx(x, 5).unwrap()];
        let pic = [0.125, 0.0, 0.0625, 0.25];
        let c: Rgba = std::array::from_fn(|ch| pic[ch] + fv[ch] * 0.75);
        let s = (scene.background)(x, y);
        let keep = 1.0 - 0.75 * c[3];
        let want: Rgba = std::array::from_fn(|ch| 0.75 * c[ch] + keep * s[ch]);
        // Exact: dyadic CPU arithmetic.
        assert_eq!(got.at(x, y), want);
    }
}

// ---------------------------------------------------------------------
// Production scenes.
// ---------------------------------------------------------------------

fn run_piece(
    identity: crate::TextureCacheId,
    root: crate::TextureCacheId,
) -> crate::glass_graph::RunElement {
    use iced_animate::filter::FilterList;
    use iced_animate::transform::Matrix3d;
    use iced_core::Rectangle;

    let source = crate::TextureCache::new();
    let bounds = Rectangle::new(iced_core::Point::ORIGIN, iced_core::Size::new(16.0, 16.0));
    let mut plane = crate::ContextPlane::new(
        crate::TextureCache::new(),
        bounds,
        bounds,
        Matrix3d::IDENTITY,
    );
    plane.op = crate::glass_graph::RunOp::Glass {
        opacity: 0.75,
        blend: iced_animate::compositing::BlendMode::Normal,
    };
    let reader = Box::new(plane.clone());
    plane.glass = Some(crate::glass_graph::GlassPlane {
        identity,
        root,
        backdrop: crate::glass_graph::GlassBackdrop::Root,
        reader,
        source,
        picture: None,
        post_filter: None,
        picture_version: 0,
        publication: None,
        frost: crate::Frost {
            radius: 2.0,
            corners: iced_animate::Corners::ZERO,
            filter: FilterList::none(),
        },
        mirror: false,
        filtered: None,
    });
    crate::glass_graph::RunElement { plane, block: 0 }
}

fn glass_entry(identity: crate::TextureCacheId, exact: Option<u64>) -> RunGlass {
    RunGlass {
        identity,
        pieces: Vec::new(),
        inputs: Vec::new(),
        mirror_box: None,
        behind: Vec::new(),
        version: exact.unwrap_or(0),
        exact_version: exact.map(ExactVersion::fixture),
    }
}

fn node(glass: usize) -> PlanNode {
    PlanNode {
        glass,
        excluded: GlassSet::one(glass),
        children: Vec::new(),
    }
}

#[test]
fn production_scene_is_complete_and_canonical() {
    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), run_piece(b, root.id())],
        clip: iced_core::Rectangle::with_size(iced_core::Size::new(32.0, 16.0)),
    };
    let tile = Tile::new(0, 0, 16, 16);
    let entry = |identity, pieces: Vec<usize>, behind: Vec<usize>| RunGlass {
        pieces,
        inputs: vec![tile],
        behind,
        ..glass_entry(identity, None)
    };
    let scene = RunScene::new(
        &run,
        vec![
            entry(a, vec![0, 0], vec![1, 1, 0, 7]),
            entry(b, vec![1], vec![0]),
        ],
    )
    .expect("complete prepared scene");
    assert_eq!(scene.glasses[0].pieces, vec![0]);
    assert_eq!(
        scene.glasses[0].behind,
        vec![1],
        "itself and unknown planes are dropped, duplicates merged"
    );
    assert!(matches!(
        RunScene::new(&run, vec![entry(a, vec![0], Vec::new())]),
        Err(ResolveError::IncompletePlane { identity, element: 1 }) if identity == b
    ));
    assert!(matches!(
        RunScene::new(
            &run,
            vec![RunGlass {
                inputs: Vec::new(),
                ..entry(a, vec![0], Vec::new())
            }, entry(b, vec![1], Vec::new())]
        ),
        Err(ResolveError::EmptyReaderRegion { identity }) if identity == a
    ));
}

#[test]
fn production_cache_keys_survive_dense_reordering() {
    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let scene_ab = RunScene {
        glasses: vec![glass_entry(a, Some(7)), glass_entry(b, Some(9))],
        ..RunScene::default()
    };
    let scene_ba = RunScene {
        glasses: vec![glass_entry(b, Some(9)), glass_entry(a, Some(7))],
        ..RunScene::default()
    };
    let mut cache = RunCache::default();
    cache.insert(root.id(), &scene_ab, &node(0), 37_u8, 1);
    assert_eq!(
        cache.get(root.id(), &scene_ba, &node(1), 2),
        Some(&37),
        "the same root and plane survive dense reordering"
    );
    assert_eq!(
        cache.picture(crate::TextureCache::new().id(), &scene_ba, &node(1)),
        None,
        "another root cannot reuse the picture"
    );
    assert_eq!(cache.finish(2), 1);
}

#[test]
fn production_cache_rejects_a_changed_exact_version() {
    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let scene = |exact| RunScene {
        glasses: vec![glass_entry(identity, Some(exact))],
        ..RunScene::default()
    };
    let mut cache = RunCache::default();
    cache.insert(root.id(), &scene(11), &node(0), 41_u8, 1);
    assert_eq!(cache.get(root.id(), &scene(12), &node(0), 2), None);
    assert_eq!(cache.get(root.id(), &scene(11), &node(0), 2), Some(&41));
}

#[test]
fn production_cache_never_keeps_a_window_backdrop_past_its_frame() {
    let root = crate::TextureCache::new();
    let scene = RunScene {
        glasses: vec![glass_entry(crate::TextureCache::new().id(), None)],
        ..RunScene::default()
    };
    let mut cache = RunCache::default();
    cache.insert(root.id(), &scene, &node(0), 5_u8, 1);
    assert_eq!(
        cache.picture(root.id(), &scene, &node(0)),
        Some(&5),
        "the planes in front read it this frame"
    );
    assert_eq!(
        cache.get(root.id(), &scene, &node(0), 1),
        None,
        "never reused as a cache hit"
    );
    assert_eq!(cache.finish(1), 0);
    assert_eq!(cache.picture(root.id(), &scene, &node(0)), None);
}

#[test]
fn fresh_sample_family_ids_have_one_structural_equivalence_key() {
    use iced_animate::transform::Affine;
    use iced_core::Rectangle;
    fn exact(ids: &[u64]) -> ExactVersion {
        let mut families = Vec::new();
        let mut version = super::ExactHasher::default();
        for &id in ids {
            super::hash_sample_family(id, &mut families, &mut version);
        }
        version.version()
    }
    assert_eq!(
        exact(&[41, 41, 93, 41, 93]),
        exact(&[7_001, 7_001, 8_002, 7_001, 8_002]),
        "fresh allocation counters do not change family membership semantics"
    );
    assert_ne!(
        exact(&[41, 93, 41]),
        exact(&[41, 41, 93]),
        "which pieces share one centre-selected source remains semantic"
    );

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let mut piece = named_run_piece(identity, root.id());
    piece.plane.sample_family = 41;
    piece
        .plane
        .glass
        .as_mut()
        .expect("glass fixture")
        .reader
        .sample_family = 41;
    let first = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![piece],
        clip: Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let mut fresh = first.clone();
    fresh.elements[0].plane.sample_family = 7_001;
    fresh.elements[0]
        .plane
        .glass
        .as_mut()
        .expect("glass fixture")
        .reader
        .sample_family = 7_001;
    let first_scene = prepare_run_scene(&first, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    let fresh_scene = prepare_run_scene(&fresh, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert!(first_scene.glasses[0].exact_version.is_some());
    assert_eq!(
        first_scene.glasses[0].exact_version,
        fresh_scene.glasses[0].exact_version
    );

    let mut cache = RunCache::default();
    cache.insert(root.id(), &first_scene, &node(0), 91_u8, 1);
    assert_eq!(
        cache.get(root.id(), &fresh_scene, &node(0), 2),
        Some(&91),
        "fresh family allocation ids keep the cached backdrop"
    );
}

#[test]
fn live_warp_is_structural_glass_cache_geometry() {
    use iced_animate::transform::Matrix3d;
    use iced_core::{Rectangle, Size};

    fn key(plane: &crate::ContextPlane) -> ExactVersion {
        let mut key = super::ExactHasher::default();
        super::hash_plane_geometry(plane, &mut key);
        key.version()
    }

    let cache = crate::TextureCache::new();
    let bounds = Rectangle::with_size(Size::new(40.0, 28.0));
    let mut plane = crate::ContextPlane::new(cache, bounds, bounds, Matrix3d::IDENTITY);
    let flat = key(&plane);
    plane.warp = Some(crate::warp::SampleWarp {
        warp: crate::warp::Warp::Genie(crate::warp::Genie::new(
            0.5,
            crate::warp::GenieShape::default(),
        )),
        content: bounds,
        corners: iced_animate::Corners::from(3.0),
        reader: None,
    });
    let warped = key(&plane);
    assert_ne!(flat, warped);

    plane.warp.as_mut().expect("warp fixture").reader = Some(crate::warp::SampleReader {
        bounds: Rectangle::new(iced_core::Point::new(2.0, 1.0), Size::new(30.0, 20.0)),
        corners: iced_animate::Corners::from(5.0),
    });
    assert_ne!(warped, key(&plane), "the Reader mask frame is semantic");
    plane.warp.as_mut().expect("warp fixture").reader = None;

    plane.warp.as_mut().expect("warp fixture").content.x = 1.0;
    assert_ne!(warped, key(&plane), "the authored warp frame is semantic");

    plane.warp = Some(crate::warp::SampleWarp {
        warp: crate::warp::Warp::Genie(crate::warp::Genie::new(
            0.25,
            crate::warp::GenieShape::default(),
        )),
        content: bounds,
        corners: iced_animate::Corners::from(3.0),
        reader: None,
    });
    assert_ne!(warped, key(&plane), "warp progress is semantic");
}

fn bounds(inputs: &[Tile]) -> Tile {
    inputs
        .iter()
        .copied()
        .reduce(Tile::union)
        .expect("an input window")
}

#[test]
fn shared_prepare_finds_the_glass_behind_each_root_reader() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::Rectangle;

    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), run_piece(b, root.id())],
        clip: Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let prepared = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0))
        .expect("backend-independent scene");
    assert_eq!(prepared.glasses.len(), 2);
    assert!(
        prepared.glasses[0].behind.is_empty(),
        "later B is never behind earlier A"
    );
    assert_eq!(
        prepared.glasses[1].behind,
        [0],
        "earlier A is behind later B"
    );
    for glass in &prepared.glasses {
        let input = bounds(&glass.inputs);
        let pane = Tile::new(0, 0, 16, 16);
        assert_eq!(
            input.intersect(pane),
            Some(pane),
            "the input holds the pane"
        );
        assert!(input != pane, "and the Frost reach around it");
        assert_eq!(
            glass.exact_version, None,
            "a window backdrop is never cached"
        );
    }
    let again = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert_ne!(
        prepared.glasses[0].version, again.glasses[0].version,
        "a window backdrop publishes a fresh version each frame"
    );
    let mut nested = run.clone();
    nested.elements[0]
        .plane
        .nested_order
        .push((91, Matrix3d::IDENTITY));
    assert!(prepare_run_scene(&nested, Affine::IDENTITY, CANVAS, |_| Some(1.0)).is_ok());
    assert!(matches!(
        prepare_run_scene(&run, Affine::IDENTITY, CANVAS, |_| None),
        Err(ResolveError::InvalidFilter)
    ));
}

#[test]
fn root_input_region_is_the_union_of_root_reader_inputs() {
    use iced_animate::transform::Affine;

    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), named_run_piece(b, root.id())],
        clip: iced_core::Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let scene = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert_eq!(
        super::root_input_region(&run, &scene),
        Some(bounds(&scene.glasses[0].inputs)),
        "only the root reader reads the window"
    );
    let named = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![named_run_piece(b, root.id())],
        clip: run.clip,
    };
    let scene = prepare_run_scene(&named, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert_eq!(super::root_input_region(&named, &scene), None);
}

/// A clip cuts only what a mirrored pane shows: its filter region (and so
/// the mirror edge) is the whole border box, wherever the clip lies.
#[test]
fn mirror_edges_are_the_unclipped_border_box() {
    use iced_animate::transform::Affine;
    use iced_core::{Point, Rectangle, Size};

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let mut piece = run_piece(identity, root.id());
    let glass = piece.plane.glass.as_mut().unwrap();
    glass.mirror = true;
    glass.reader.clip =
        crate::clip::ClipPolygon::rect(Rectangle::new(Point::ORIGIN, Size::new(8.0, 16.0)));
    piece.plane.clip = glass.reader.clip.clone();
    let run = crate::glass_graph::Run {
        root,
        elements: vec![piece],
        clip: Rectangle::with_size(Size::new(16.0, 16.0)),
    };
    let border = Tile::new(0, 0, 16, 16);
    let clipped = crate::context::plane_device_bbox(
        &run.elements[0].plane.glass.as_ref().unwrap().reader,
        Affine::IDENTITY,
    );
    assert_eq!(
        clipped,
        Some([0, 0, 8, 16]),
        "the pane shows only its left half"
    );
    assert_eq!(
        super::reader_mirror_box(&run, &[0], Affine::IDENTITY),
        Ok(border)
    );
    let scene = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert_eq!(
        bounds(&scene.glasses[0].inputs).intersect(border),
        Some(border),
        "the mirrored input holds the whole border box"
    );
}

fn named_run_piece(
    identity: crate::TextureCacheId,
    root: crate::TextureCacheId,
) -> crate::glass_graph::RunElement {
    let mut piece = run_piece(identity, root);
    piece.plane.glass.as_mut().unwrap().backdrop =
        crate::glass_graph::GlassBackdrop::Named(named_glass_source(iced_core::Size::new(16, 16)));
    piece
}

fn named_glass_source(size: iced_core::Size<u32>) -> crate::node::NamedGlassSource {
    use iced_animate::transform::Matrix3d;
    let selected = crate::TextureCache::new();
    crate::node::NamedGlassSource {
        source: selected.id(),
        cache: selected,
        size,
        source_scale: 1.0,
        space: crate::node::NamedSourceSpace::Scope,
        to_target: Matrix3d::IDENTITY,
        filter: crate::FilterQuality::Bilinear,
        filter_scale: 1.0,
        lattice_shift: (0, 0),
        window: None,
        sample_family: 0,
        sample_owned: None,
        sample_read: None,
        mip: None,
        snapshot: None,
        source_clip: None,
        destination_clip: None,
        epoch: 7,
        placement_epoch: 11,
    }
}

/// The named source of the run's second element.
fn named(run: &mut crate::glass_graph::Run) -> &mut crate::node::NamedGlassSource {
    let crate::glass_graph::GlassBackdrop::Named(named) =
        &mut run.elements[1].plane.glass.as_mut().unwrap().backdrop
    else {
        unreachable!()
    };
    named
}

#[test]
fn shared_prepare_keeps_named_sources_out_of_root_dependencies() {
    use iced_animate::transform::Affine;

    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), named_run_piece(b, root.id())],
        clip: iced_core::Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let prepare = |run: &crate::glass_graph::Run| {
        prepare_run_scene(run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap()
    };
    let prepared = prepare(&run);
    assert!(
        prepared.glasses[1].behind.is_empty(),
        "a named B samples only its selected source, never root glass behind it"
    );
    assert!(prepared.glasses[1].exact_version.is_some());
    assert_eq!(
        prepared.glasses[1].exact_version,
        prepare(&run).glasses[1].exact_version,
        "the window prefix does not invalidate selected-source F"
    );
    let mut reallocated = run.clone();
    named(&mut reallocated).cache = crate::TextureCache::new();
    assert_eq!(
        prepared.glasses[1].exact_version,
        prepare(&reallocated).glasses[1].exact_version,
        "a fresh frozen allocation is not a selected-source content version"
    );
    let mut changed = run.clone();
    named(&mut changed).epoch += 1;
    assert_ne!(
        prepared.glasses[1].exact_version,
        prepare(&changed).glasses[1].exact_version,
        "the selected immutable source epoch invalidates F"
    );
    let mut rescaled = run.clone();
    named(&mut rescaled).filter_scale += 1. / 256.;
    assert_ne!(
        prepared.glasses[1].exact_version,
        prepare(&rescaled).glasses[1].exact_version,
        "the Frost scale is semantic even inside the same filter reach"
    );
}

#[test]
fn a_changed_outer_affine_inside_the_same_inputs_changes_the_exact_version() {
    use iced_animate::transform::Affine;
    use iced_core::{Rectangle, Size, Vector};

    let root = crate::TextureCache::new();
    let rooted = crate::TextureCache::new().id();
    let named = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![
            run_piece(rooted, root.id()),
            named_run_piece(named, root.id()),
        ],
        clip: Rectangle::with_size(Size::new(24., 24.)),
    };
    let maps = [
        Affine::with_translation(Vector::new(0.125, 0.)),
        Affine::new(1.03125, 0., 0., 1., 0.125, 0.),
    ];
    let reader = run.elements[0]
        .plane
        .glass
        .as_ref()
        .unwrap()
        .reader
        .as_ref();
    let areas = maps.map(|map| {
        let frags = crate::context::build_fragments(
            std::slice::from_ref(reader),
            map,
            None,
            None,
            &mut iced_animate::transform::scene::Budget::default(),
        );
        frags[0].edge_coverage(16.5, 8.5)
    });
    // The rightmost pixel is 1/8 versus 5/8 covered, though every integer
    // input window is identical.
    assert!(areas[0] < 0.2 && areas[1] > 0.6, "{areas:?}");
    let [before, after] =
        maps.map(|map| prepare_run_scene(&run, map, CANVAS, |_| Some(1.)).unwrap());
    for (before, after) in before.glasses.iter().zip(&after.glasses) {
        assert_eq!(before.inputs, after.inputs);
        // A window backdrop has no exact version: it is never reused.
        if before.exact_version.is_some() {
            assert_ne!(before.exact_version, after.exact_version);
        }
    }
    assert!(after.glasses[1].exact_version.is_some());
}

#[test]
fn shared_prepare_reuses_published_f_by_semantic_version() {
    use iced_animate::transform::Affine;
    use iced_core::Size;

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let mut piece = run_piece(identity, root.id());
    let published = |semantic_version| crate::glass_graph::PublishedGlass {
        reader_to_device: crate::read::Map64::IDENTITY,
        picture: crate::glass_graph::GlassPicture::one(
            crate::TextureCache::new(),
            crate::read::Map64::translate(0.0, 0.0),
            Size::new(16, 16),
            [0, 0, 16, 16],
            Vec::new(),
        ),
        source_epoch: 7,
        placement_epoch: 11,
        semantic_version,
    };
    piece.plane.glass.as_mut().unwrap().backdrop =
        crate::glass_graph::GlassBackdrop::Prepared(published(23));
    let run = crate::glass_graph::Run {
        root,
        elements: vec![piece],
        clip: iced_core::Rectangle::with_size(Size::new(16.0, 16.0)),
    };
    let first = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, |_| None).unwrap();

    let mut reallocated = run.clone();
    reallocated.elements[0]
        .plane
        .glass
        .as_mut()
        .unwrap()
        .backdrop = crate::glass_graph::GlassBackdrop::Prepared(published(23));
    let reallocated = prepare_run_scene(&reallocated, Affine::IDENTITY, CANVAS, |_| None).unwrap();
    assert_eq!(
        first.glasses[0].exact_version, reallocated.glasses[0].exact_version,
        "published F ignores both a fresh cache allocation and unrelated root prefix"
    );

    let mut moved_frame = run.clone();
    let mut moved_publication = published(23);
    moved_publication.reader_to_device = crate::read::Map64::translate(4.0, 3.0);
    moved_frame.elements[0]
        .plane
        .glass
        .as_mut()
        .unwrap()
        .backdrop = crate::glass_graph::GlassBackdrop::Prepared(moved_publication);
    let moved_frame = prepare_run_scene(&moved_frame, Affine::IDENTITY, CANVAS, |_| None).unwrap();
    assert_ne!(
        first.glasses[0].exact_version, moved_frame.glasses[0].exact_version,
        "same immutable F in a different retained reader frame needs a different replay map"
    );

    let mut changed = run;
    changed.elements[0].plane.glass.as_mut().unwrap().backdrop =
        crate::glass_graph::GlassBackdrop::Prepared(published(24));
    let changed = prepare_run_scene(&changed, Affine::IDENTITY, CANVAS, |_| None).unwrap();
    assert_ne!(
        first.glasses[0].exact_version, changed.glasses[0].exact_version,
        "a new published source/map/filter semantic version invalidates F"
    );
}

#[test]
fn shared_prepare_uses_the_reader_not_an_overflowing_picture_for_b() {
    use iced_animate::filter::FilterList;
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Rectangle, Size};

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let mut piece = run_piece(identity, root.id());
    // The grouped picture is far away and much larger than its backdrop
    // pane. Its output geometry must not move or grow B's reader lattice.
    let picture = Rectangle::new(Point::new(100.0, 80.0), Size::new(60.0, 40.0));
    piece.plane.bounds = picture;
    piece.plane.content = picture;
    let pane = Rectangle::new(Point::new(2.0, 3.0), Size::new(4.0, 5.0));
    let picture_cache = piece.plane.cache.clone();
    let payload = piece.plane.glass.as_mut().unwrap();
    *payload.reader =
        crate::ContextPlane::new(crate::TextureCache::new(), pane, pane, Matrix3d::IDENTITY);
    payload.picture = Some(picture_cache);
    payload.frost = crate::Frost {
        radius: 1.0,
        corners: iced_animate::Corners::ZERO,
        filter: FilterList::none(),
    };
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![piece],
        clip: Rectangle::new(Point::ORIGIN, Size::new(200.0, 160.0)),
    };
    let scene = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    let bounds = bounds(&scene.glasses[0].inputs);
    assert!(
        bounds.x1 < 16 && bounds.y1 < 16,
        "reader lattice {bounds:?} followed overflowing picture {picture:?}"
    );
}

#[test]
fn shared_prepare_depends_on_nested_reader_not_picture_only_coverage() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Rectangle, Size};

    let root = crate::TextureCache::new();
    let y = crate::TextureCache::new().id();
    let x = crate::TextureCache::new().id();
    let mut earlier = run_piece(y, root.id());
    let picture = earlier.plane.cache.clone();
    earlier.plane.glass.as_mut().unwrap().picture = Some(picture);
    let far = Rectangle::new(Point::new(1000.0, 0.0), Size::new(16.0, 16.0));
    let payload = earlier.plane.glass.as_mut().unwrap();
    *payload.reader =
        crate::ContextPlane::new(crate::TextureCache::new(), far, far, Matrix3d::IDENTITY);
    let later = run_piece(x, root.id());
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![earlier, later],
        clip: Rectangle::new(Point::ORIGIN, Size::new(1100.0, 32.0)),
    };
    let picture_only = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert!(
        !picture_only.glasses[1].behind.contains(&0),
        "Y's P-only coverage needs no nested F(Y) dependency"
    );
    let mut with_reader = run.clone();
    let bounds = with_reader.elements[0].plane.bounds;
    let payload = with_reader.elements[0].plane.glass.as_mut().unwrap();
    *payload.reader = crate::ContextPlane::new(
        crate::TextureCache::new(),
        bounds,
        bounds,
        Matrix3d::IDENTITY,
    );
    let with_reader =
        prepare_run_scene(&with_reader, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert!(
        with_reader.glasses[1].behind.contains(&0),
        "Y's reader coverage behind X requires nested F(Y)"
    );
}

#[test]
fn an_appended_reader_keeps_its_original_group_order_for_dependencies() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Rectangle, Size};

    let root = crate::TextureCache::new();
    let roles = || {
        let identity = crate::TextureCache::new().id();
        let mut reader = run_piece(identity, root.id());
        reader.plane.support = Some(Matrix3d::IDENTITY);
        reader.plane.glass.as_mut().unwrap().reader.support = reader.plane.support;
        let mut picture = reader.clone();
        let payload = picture.plane.glass.as_mut().unwrap();
        payload.picture = Some(picture.plane.cache.clone());
        payload.reader.bounds = Rectangle::with_size(Size::ZERO);
        payload.reader.content = payload.reader.bounds;
        (picture, reader)
    };
    let (earlier_picture, earlier_reader) = roles();
    let (later_picture, later_reader) = roles();
    let run = crate::glass_graph::Run {
        root,
        elements: vec![earlier_picture, later_picture, earlier_reader, later_reader],
        clip: Rectangle::with_size(Size::new(16.0, 16.0)),
    };
    let scene = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert!(!scene.glasses[0].behind.contains(&1));
    assert!(scene.glasses[1].behind.contains(&0));
}

#[test]
fn reader_regions_skip_empty_picture_roles() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Rectangle, Size};

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let reader = run_piece(identity, root.id());
    let mut picture = reader.clone();
    let picture_cache = picture.plane.cache.clone();
    let payload = picture.plane.glass.as_mut().unwrap();
    payload.picture = Some(picture_cache);
    let empty = Rectangle::new(Point::ORIGIN, Size::ZERO);
    let mut no_reader =
        crate::ContextPlane::new(crate::TextureCache::new(), empty, empty, Matrix3d::IDENTITY);
    no_reader.support = picture.plane.support;
    *payload.reader = no_reader;
    let run = crate::glass_graph::Run {
        root,
        elements: vec![reader, picture],
        clip: Rectangle::with_size(Size::new(16.0, 16.0)),
    };
    let regions = super::reader_piece_regions(&run, &[0, 1], Affine::IDENTITY, None).unwrap();
    assert_eq!(regions.len(), 1);
    assert_eq!(regions[0].0, 0, "only the Reader-only role owns B");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn grouped_reader_and_picture_fold_once_in_all_four_regions() {
    use iced_animate::filter::FilterList;
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Rectangle, Size};

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let mut piece = run_piece(identity, root.id());
    let picture = Rectangle::new(Point::new(1.0, 0.0), Size::new(2.0, 1.0));
    let reader = Rectangle::new(Point::new(0.0, 0.0), Size::new(2.0, 1.0));
    piece.plane.bounds = picture;
    piece.plane.content = picture;
    let picture_cache = piece.plane.cache.clone();
    let payload = piece.plane.glass.as_mut().unwrap();
    *payload.reader = crate::ContextPlane::new(
        crate::TextureCache::new(),
        reader,
        reader,
        Matrix3d::IDENTITY,
    );
    payload.picture = Some(picture_cache);
    payload.frost = crate::Frost {
        radius: 1.0,
        corners: iced_animate::Corners::ZERO,
        filter: FilterList::none(),
    };
    piece.plane.op = crate::glass_graph::RunOp::Glass {
        opacity: 0.5,
        blend: iced_animate::compositing::BlendMode::Normal,
    };
    let run = crate::glass_graph::Run {
        root,
        elements: vec![piece],
        clip: Rectangle::new(Point::ORIGIN, Size::new(4.0, 1.0)),
    };
    let prepared = prepare_group_planes(&run).unwrap();
    let reader_family = prepared.planes[0].sample_family;
    let picture_family = prepared.planes[1].sample_family;
    assert_ne!(reader_family, 0, "the Reader has a semantic sample family");
    assert_ne!(
        reader_family, picture_family,
        "Reader and Picture are distinct operands, not storage windows of one sample",
    );
    let paintings: Vec<_> = prepared.roles.iter().map(|role| role.painting).collect();
    let groups: Vec<_> = prepared.roles.iter().map(|role| role.group).collect();
    let ctx = crate::context::prepare_with_options(
        &prepared.planes,
        Affine::IDENTITY,
        run.clip,
        Some(&paintings),
        None,
        &mut iced_animate::transform::scene::Budget::default(),
    )
    .expect("prepared group planes");
    let mut rgba = [0_u8, 0, 255, 255].repeat(4);
    crate::context::composite_over(
        &ctx,
        &prepared.planes,
        &groups,
        &|plane, _px, _py| match prepared.roles[plane].group.as_ref().unwrap().role {
            crate::glass_graph::GroupRole::Reader => [128.0_f64 / 255.0, 0.0, 0.0, 128.0 / 255.0],
            crate::glass_graph::GroupRole::Picture => [0.0, 128.0_f64 / 255.0, 0.0, 128.0 / 255.0],
        },
        &mut rgba,
        Size::new(4, 1),
        (0, 0),
    );
    let got: Vec<[u8; 4]> = rgba.as_chunks::<4>().0.to_vec();
    assert_eq!(
        got,
        vec![
            [64, 0, 191, 255],
            [32, 64, 159, 255],
            [0, 64, 191, 255],
            [0, 0, 255, 255],
        ],
        "reader-only source-over, P-over-F source-over, P-only source-over, and neither \
         (W3C Filter Effects 2 §2.1 Step 7)"
    );
}

#[test]
fn named_window_selects_mip_level_by_minification() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Size, Vector};

    // Unit scale at a fractional translation stays at base mip level 0;
    // halving the placed width selects deeper mip levels via the Jacobian.
    let size = Size::new(94, 64);
    for (placed_width, expected_level) in [(94.0_f32, 0), (47.0, 1), (23.5, 2)] {
        let mut source = named_glass_source(size);
        source.window = Some([0.0, 0.0, 94.0, 64.0]);
        source.to_target = Matrix3d::from(
            Affine::with_translation(Vector::new(10.25, 8.5))
                * Affine::with_scale(placed_width, 64.0),
        );
        let plane = named_source_plane(&source).unwrap();
        let read = crate::sampling::WindowRead::new(&plane, Affine::IDENTITY, size).unwrap();
        let level = crate::snapshot::mip_level_for_read(&read.read, (20.0, 20.0), size);
        assert_eq!(level, expected_level);
    }
}

#[test]
fn named_window_plane_samples_the_same_global_grid_at_fractional_scale() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Size, Vector};

    let width = 8_u32;
    let height = 2_u32;
    let mut whole_bytes = Vec::new();
    for y in 0..height {
        for x in 0..width {
            whole_bytes.extend_from_slice(&[
                (17 * x + 3 * y) as u8,
                (11 * x + 5 * y) as u8,
                (7 * x + 13 * y) as u8,
                255,
            ]);
        }
    }
    let window = |x0: u32, columns: u32| {
        let mut bytes = Vec::new();
        for y in 0..height {
            let at = ((y * width + x0) * 4) as usize;
            bytes.extend_from_slice(&whole_bytes[at..at + (columns * 4) as usize]);
        }
        bytes
    };
    let placement = Matrix3d::from(
        Affine::with_translation(Vector::new(2.25, 1.75)) * Affine::with_scale(10.0, 5.0),
    );
    let source_identity = crate::TextureCache::new().id();
    let named = |cache, size, window| crate::node::NamedGlassSource {
        source: source_identity,
        cache,
        size,
        source_scale: 2.0,
        space: crate::node::NamedSourceSpace::Scope,
        to_target: placement,
        filter: crate::FilterQuality::Bilinear,
        filter_scale: 1.25,
        lattice_shift: (0, 0),
        window,
        sample_family: 0,
        sample_owned: None,
        sample_read: None,
        mip: None,
        snapshot: None,
        source_clip: None,
        destination_clip: None,
        epoch: 1,
        placement_epoch: 2,
    };
    let whole_named = named(crate::TextureCache::new(), Size::new(width, height), None);
    let left_named = named(
        crate::TextureCache::new(),
        Size::new(5, height),
        Some([0.0, 0.0, width as f32, height as f32]),
    );
    let right_named = named(
        crate::TextureCache::new(),
        Size::new(5, height),
        Some([3.0, 0.0, width as f32, height as f32]),
    );
    let whole_plane = named_source_plane(&whole_named).unwrap();
    let left_plane = named_source_plane(&left_named).unwrap();
    let right_plane = named_source_plane(&right_named).unwrap();
    let device = Affine::with_scale(1.25, 1.25);
    let sample = |plane: &crate::ContextPlane, bytes: &[u8], size: Size<u32>, normalized: Point| {
        let target = placement.flatten().map_point(normalized).unwrap();
        let centre = device.map_point(target);
        let pixel = (centre.x.floor() as i64, centre.y.floor() as i64);
        let read = crate::sampling::WindowRead::new(plane, device, size).unwrap();
        let (x, y) = read.point(pixel, false).unwrap();
        crate::resample::Texels { bytes, size }.sample_window(
            crate::resample::Kernel::Bilinear,
            x,
            y,
            read.offset,
            read.grid,
        )
    };
    let left = window(0, 5);
    let right = window(3, 5);
    for (u, plane, bytes, size) in [
        (0.25, &left_plane, left.as_slice(), Size::new(5, height)),
        (0.50, &left_plane, left.as_slice(), Size::new(5, height)),
        (0.50, &right_plane, right.as_slice(), Size::new(5, height)),
        (0.75, &right_plane, right.as_slice(), Size::new(5, height)),
    ] {
        let at = Point::new(u, 0.5);
        assert_eq!(
            sample(plane, bytes, size, at),
            sample(&whole_plane, &whole_bytes, Size::new(width, height), at),
            "window and whole source differ at normalized x={u}, scale 1.25"
        );
    }
}

fn cache_lifetime_scene(publication: Option<crate::glass_graph::WeakGlassPublication>) -> RunScene {
    RunScene {
        glasses: vec![glass_entry(crate::TextureCache::new().id(), Some(1))],
        publications: vec![publication],
    }
}

#[test]
fn production_cache_releases_dead_panes_but_preserves_live_idle_policy() {
    use crate::glass_graph::GlassPublication;

    let root = crate::TextureCache::new();
    let pane = GlassPublication::default();
    let deferred = pane.clone();
    let scene = cache_lifetime_scene(Some(pane.downgrade()));
    let mut cache = RunCache::default();
    cache.insert(root.id(), &scene, &node(0), 37_u8, 1);
    assert_eq!(
        cache.finish(8),
        1,
        "a live offscreen pane retains its cache"
    );
    drop(pane);
    assert_eq!(
        cache.finish(9),
        1,
        "an outstanding deferred reader owns the pane slot"
    );
    drop(deferred);
    assert_eq!(
        cache.finish(10),
        0,
        "no age delay after the last pane owner dies"
    );

    let live = GlassPublication::default();
    for owner in [None, Some(live.downgrade())] {
        let scene = cache_lifetime_scene(owner);
        let mut cache = RunCache::default();
        cache.insert(root.id(), &scene, &node(0), 41_u8, 1);
        assert_eq!(cache.finish(super::KEEP), 1);
        assert_eq!(cache.finish(super::KEEP + 1), 0);
    }
}

#[test]
fn production_cache_expiry_preserves_captured_immutable_picture() {
    use crate::glass_graph::{GlassPicture, GlassPublication, PublishedGlass};

    let root = crate::TextureCache::new();
    let pane = GlassPublication::default();
    let scene = cache_lifetime_scene(Some(pane.downgrade()));
    let native = crate::TextureCache::new();
    let weak = native.liveness();
    let picture = GlassPicture::one(
        native,
        crate::read::Map64::translate(0.0, 0.0),
        iced_core::Size::new(1, 1),
        [0, 0, 1, 1],
        Vec::new(),
    );
    pane.publish(PublishedGlass {
        picture: picture.clone(),
        reader_to_device: crate::read::Map64::translate(0.0, 0.0),
        source_epoch: 1,
        placement_epoch: 1,
        semantic_version: 1,
    });
    let captured = pane.snapshot().expect("completed immutable publication");
    let mut cache = RunCache::default();
    cache.insert(root.id(), &scene, &node(0), picture, 1);
    drop(pane);
    assert_eq!(cache.finish(2), 0);
    assert!(
        weak.upgrade().is_some(),
        "capture owns native resources independently"
    );
    assert_eq!(captured.picture.region, [0, 0, 1, 1]);
    drop(captured);
    assert!(
        weak.upgrade().is_none(),
        "last real consumer releases the native handle"
    );
}

#[test]
fn production_cache_hit_refreshes_only_incidental_pane_lifetime() {
    use crate::glass_graph::GlassPublication;

    let root = crate::TextureCache::new();
    let original = GlassPublication::default();
    let mut scene = cache_lifetime_scene(Some(original.downgrade()));
    let mut cache = RunCache::default();
    cache.insert(root.id(), &scene, &node(0), 43_u8, 1);
    drop(original);
    let current = GlassPublication::default();
    scene.publications[0] = Some(current.downgrade());
    assert_eq!(cache.get(root.id(), &scene, &node(0), 2), Some(&43));
    assert_eq!(cache.finish(2), 1);
    drop(current);
    assert_eq!(cache.finish(3), 0);
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SizedPicture {
    tag: u32,
    bytes: u64,
}

impl CachedPictureBytes for SizedPicture {
    fn resident_bytes(&self) -> u64 {
        self.bytes
    }
}

#[test]
fn run_cache_evicts_lru_entries_when_byte_budget_or_entry_cap_is_exceeded() {
    let root = crate::TextureCache::new().id();
    let s1 = cache_lifetime_scene(None);
    let s2 = cache_lifetime_scene(None);
    let s3 = cache_lifetime_scene(None);
    let sized = |tag, bytes| SizedPicture { tag, bytes };

    // Budget fits at most 2 × 100 bytes.
    let mut cache: RunCache<SizedPicture> = RunCache::with_budget(200, 10);
    cache.insert(root, &s1, &node(0), sized(1, 100), 1);
    cache.insert(root, &s2, &node(0), sized(2, 100), 2);
    // Touch s1 on frame 3 so s2 becomes the least recently used entry.
    assert_eq!(cache.get(root, &s1, &node(0), 3), Some(&sized(1, 100)));
    // Inserting s3 on frame 4 pushes bytes to 300 > 200; s2 (LRU) goes.
    cache.insert(root, &s3, &node(0), sized(3, 100), 4);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.bytes(), 200);
    assert!(cache.picture(root, &s2, &node(0)).is_none(), "s2 was LRU");
    assert!(cache.picture(root, &s1, &node(0)).is_some(), "s1 was used");
    assert!(cache.picture(root, &s3, &node(0)).is_some(), "s3 is new");

    // Entry cap: at most 2 entries even when the bytes fit.
    let mut capped: RunCache<SizedPicture> = RunCache::with_budget(10_000, 2);
    capped.insert(root, &s1, &node(0), sized(1, 16), 1);
    capped.insert(root, &s2, &node(0), sized(2, 16), 2);
    capped.insert(root, &s3, &node(0), sized(3, 16), 3);
    assert_eq!(capped.len(), 2);
    assert_eq!(capped.bytes(), 32);
    assert!(
        capped.picture(root, &s1, &node(0)).is_none(),
        "oldest entry evicted by entry cap"
    );
}

/// A pane switched to a new version and back (say, a blur radius) finds its
/// previous picture; a third version lets the oldest go. At most two
/// versions per pane are kept.
#[test]
fn run_cache_keeps_one_previous_version_per_pane() {
    let root = crate::TextureCache::new().id();
    let pane = crate::TextureCache::new().id();
    let at = |version| RunScene {
        glasses: vec![glass_entry(pane, Some(version))],
        publications: vec![None],
    };
    let (a, b, c) = (at(1), at(2), at(3));
    let mut cache: RunCache<u8> = RunCache::default();
    cache.insert(root, &a, &node(0), 1, 1);
    assert_eq!(
        cache.get(root, &b, &node(0), 2),
        None,
        "a new version misses"
    );
    cache.insert(root, &b, &node(0), 2, 2);
    assert_eq!(cache.get(root, &a, &node(0), 3), Some(&1), "switched back");
    assert_eq!(cache.len(), 2);
    cache.insert(root, &c, &node(0), 3, 4);
    assert_eq!(cache.len(), 2, "at most two versions per pane");
    assert_eq!(cache.get(root, &b, &node(0), 5), None, "the oldest went");
    assert_eq!(cache.get(root, &a, &node(0), 5), Some(&1));
    assert_eq!(cache.get(root, &c, &node(0), 5), Some(&3));
}
