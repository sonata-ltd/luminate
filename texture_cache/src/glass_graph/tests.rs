//! Phase 4 glass (design v4 §7.5, §7.7) against an independent reference
//! that evaluates `B(X, S)` recursively BY DEFINITION: over the whole
//! canvas, with the full exclusion set (no reach reduction, no tiles, no
//! plan), its own fold and its own filter. Inputs are dyadic, so both
//! sides are exact in `f64`: every comparison is equality.

use std::collections::{BTreeSet, HashMap};
use std::hash::Hasher;

use super::lattice::{Element, Evaluate, Glass, Image, Rgba, Scene, Shape};
use super::{
    CachedPictureBytes, GlassSet, Plan, PlanNode, ResolveError, RunCache, RunGlass, RunScene,
    RunTile, Stats, Tile, named_source_plane, prepare_group_planes, prepare_run_scene, reach,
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
        corners: iced_core::border::Radius::default(),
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
fn reader_admission_accounts_for_a_run_before_enumerating_tiles() {
    use super::{READER_BUDGET_BYTES, ReaderBudget};

    let identity = crate::TextureCache::new().id();
    let region = Tile::new(0, 0, 20, 16);
    let mut budget = ReaderBudget::default();
    let tiles = budget.tiles(&[region], identity).unwrap();
    assert_eq!(tiles, [] as [RunTile; 0]);
    assert!(tiles.capacity() >= 2);
    let one_reader = budget.bytes;
    assert!(one_reader > 20 * 16 * 4);

    budget.bytes = READER_BUDGET_BYTES - one_reader;
    assert!(budget.tiles(&[region], identity).is_ok());
    assert_eq!(budget.bytes, READER_BUDGET_BYTES);
    assert_eq!(
        budget.tiles(&[region], identity),
        Err(ResolveError::ReaderBudget { identity })
    );
    assert_eq!(budget.bytes, READER_BUDGET_BYTES);
    assert_eq!(
        ReaderBudget::default().tiles(&[Tile::new(0, 0, 0, 16)], identity),
        Err(ResolveError::EmptyReaderRegion { identity })
    );
}

#[test]
fn dependency_plan_admission_counts_each_distinct_node_once() {
    let scene = cycle(0.25, 2, 1.0, 0.0);
    let reach = reach(&scene);
    let mut admitted = BTreeSet::new();
    let plan = Plan::build_checked(&scene, &reach, None, |glass, excluded| {
        assert!(admitted.insert((glass, excluded.clone())));
        Ok(())
    })
    .unwrap();
    assert_eq!(admitted.len(), plan.nodes.len());
    let mut finished = BTreeSet::new();
    for &index in &plan.order {
        assert!(
            plan.nodes[index]
                .children
                .iter()
                .all(|&(_, child)| finished.contains(&child))
        );
        assert!(finished.insert(index));
    }
    assert_eq!(finished.len(), plan.nodes.len());

    let identity = crate::TextureCache::new().id();
    let mut remaining = 2;
    let rejected = Plan::build_checked(&scene, &reach, None, |_, _| {
        if remaining == 0 {
            return Err(ResolveError::ReaderBudget { identity });
        }
        remaining -= 1;
        Ok(())
    });
    assert!(
        matches!(rejected, Err(ResolveError::ReaderBudget { identity: rejected }) if rejected == identity)
    );
}

// ---------------------------------------------------------------------
// The reference (independent of `lattice`'s fold, filter and regions).
// ---------------------------------------------------------------------

struct Reference<'a> {
    scene: &'a Scene,
    memo: HashMap<(usize, Vec<usize>), Vec<Rgba>>,
    /// Backdrops evaluated by definition (the repeated evaluation D109
    /// asks to measure, without sharing by reach).
    evaluations: u64,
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
    fn new(scene: &'a Scene) -> Self {
        Self {
            scene,
            memo: HashMap::new(),
            evaluations: 0,
        }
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
    /// order), only those strictly behind `x` (or tied and painted
    /// before) when `x` is given; glass in `s` dropped whole; glass not in
    /// `s` replacing with its filtered backdrop under `s ∪ {y}`.
    #[allow(clippy::many_single_char_names)] // the design's B(X, S) names
    fn pixel(&mut self, px: i32, py: i32, x: Option<usize>, s: &BTreeSet<usize>) -> Rgba {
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
                if s.contains(&g.id) {
                    continue;
                }
                let mut nested_set = s.clone();
                let _ = nested_set.insert(g.id);
                let f = self.filtered(g.id, &nested_set)[idx(px, py).unwrap()];
                // over(picture, filtered), then replace with k = χ·o.
                let c: Rgba = std::array::from_fn(|ch| e.colour[ch] + f[ch] * (1.0 - e.colour[3]));
                let k = cover * g.opacity;
                value = std::array::from_fn(|ch| k * c[ch] + (1.0 - k) * value[ch]);
            } else {
                value = std::array::from_fn(|ch| {
                    cover * e.colour[ch] + (1.0 - cover * e.colour[3]) * value[ch]
                });
            }
        }
        value
    }

    /// `F(x, s)` over the whole canvas, by definition.
    fn filtered(&mut self, x: usize, s: &BTreeSet<usize>) -> Vec<Rgba> {
        let key = (x, s.iter().copied().collect::<Vec<_>>());
        if let Some(found) = self.memo.get(&key) {
            return found.clone();
        }
        self.evaluations += 1;
        let mut backdrop = vec![[0.0; 4]; width() * usize::try_from(CANVAS.y1).unwrap()];
        for py in CANVAS.y0..CANVAS.y1 {
            for px in CANVAS.x0..CANVAS.x1 {
                backdrop[idx(px, py).unwrap()] = self.pixel(px, py, Some(x), s);
            }
        }
        let passes = self.glass(x).1.glass.unwrap().passes;
        let blurred = blur(&backdrop, passes);
        let _ = self.memo.insert(key, blurred.clone());
        blurred
    }

    /// The final picture.
    fn picture(&mut self) -> Vec<Rgba> {
        let mut out = Vec::new();
        for py in CANVAS.y0..CANVAS.y1 {
            for px in CANVAS.x0..CANVAS.x1 {
                out.push(self.pixel(px, py, None, &BTreeSet::new()));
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
        reverse_tiles: false,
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
        reverse_tiles: false,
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
        reverse_tiles: false,
    }
}

fn lattice_run_scene(scene: &Scene, ids: &[crate::TextureCacheId]) -> RunScene {
    RunScene {
        glasses: (0..scene.glass)
            .map(|x| {
                let version = scene.glass_version(x);
                RunGlass {
                    inputs: Vec::new(),
                    output_extra_bytes: 0,
                    identity: ids[x],
                    pieces: Vec::new(),
                    tiles: Vec::new(),
                    version,
                    exact_version: super::ExactVersion::fixture(version),
                }
            })
            .collect(),
        publications: vec![None; scene.glass],
    }
}

fn evaluate_in_run_cache(
    root: crate::TextureCacheId,
    ids: &[crate::TextureCacheId],
    scene: &Scene,
    cache: &mut RunCache<Image>,
    frame: u64,
    visit: Option<&[usize]>,
) -> (Plan, Stats, RunScene) {
    let reach = reach(scene);
    let plan = Plan::build(scene, &reach, visit);
    let run_scene = lattice_run_scene(scene, ids);
    let versions = plan.exact_run_versions(&run_scene);
    let mut evaluator = Evaluate(scene);
    let mut stats = Stats {
        keys: plan.nodes.len(),
        ..Stats::default()
    };
    for &index in &plan.order {
        let node = &plan.nodes[index];
        if cache
            .get(root, &run_scene, node, &versions[index], frame)
            .is_some()
        {
            continue;
        }
        let children: HashMap<usize, usize> = node.children.iter().copied().collect();
        let nested = |y: usize| {
            children
                .get(&y)
                .and_then(|&child| cache.picture(root, &run_scene, &plan.nodes[child]))
        };
        let (backdrop, texels) =
            evaluator.backdrop(node.glass, &node.excluded, &node.tiles, &nested);
        let filtered = evaluator.filter(node.glass, &backdrop);
        stats.backdrops += 1;
        stats.texels += texels;
        stats.filter_runs += 1;
        stats.stores += 2;
        cache.insert(
            root,
            &run_scene,
            node,
            std::sync::Arc::clone(&versions[index]),
            filtered,
            frame,
        );
    }
    let (entries, peak) = cache.finish(frame);
    stats.entries = entries;
    stats.peak_entries = peak;
    (plan, stats, run_scene)
}

fn evaluate(scene: &Scene, visit: Option<&[usize]>) -> (Image, Plan) {
    let root = crate::TextureCache::new().id();
    let ids: Vec<_> = (0..scene.glass)
        .map(|_| crate::TextureCache::new().id())
        .collect();
    let mut cache = RunCache::default();
    let (plan, _, run_scene) = evaluate_in_run_cache(root, &ids, scene, &mut cache, 1, visit);
    let picture = scene.compose(CANVAS, &|x| {
        cache.picture(root, &run_scene, &plan.nodes[plan.roots[x]])
    });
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
    assert!(
        count == 0,
        "{what}: {count} texels differ from the reference (worst {worst})"
    );
}

fn reference(scene: &Scene) -> (Vec<Rgba>, u64) {
    let mut reference = Reference::new(scene);
    let picture = reference.picture();
    (picture, reference.evaluations)
}

// ---------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------

#[test]
fn glass_sets_are_canonical() {
    let a = GlassSet::one(3).with(70);
    let b = GlassSet::one(70).with(3);
    assert_eq!(a, b);
    assert_eq!(a.intersect(&GlassSet::one(3)), GlassSet::one(3));
    assert_eq!(a.intersect(&GlassSet::one(5)), GlassSet::default());
    assert_eq!(a.iter().collect::<Vec<_>>(), vec![3, 70]);
    assert_eq!(a.len(), 2);
    assert_eq!(
        GlassSet::one(1).union(&GlassSet::one(65)),
        GlassSet::one(65).with(1)
    );
}

#[test]
fn tiles_cover_a_region_once() {
    let tiles = Tile::grid(Tile::new(-5, 3, 40, 20));
    let mut area = 0;
    for t in tiles {
        assert!(t.x0 < t.x1 && t.y0 < t.y1);
        area += (t.x1 - t.x0) * (t.y1 - t.y0);
    }
    assert_eq!(area, 45 * 17);
}

#[test]
fn reader_grid_clips_cells_at_the_signed_lattice_ends() {
    for bounds in [
        Tile::new(i32::MIN, i32::MIN, i32::MIN + 1, i32::MIN + 1),
        Tile::new(i32::MAX - 1, i32::MAX - 1, i32::MAX, i32::MAX),
    ] {
        assert_eq!(bounds.grid_count(), 1);
        assert!(Tile::grid(bounds).eq([bounds]));
    }
}

fn run_piece(
    identity: crate::TextureCacheId,
    root: crate::TextureCacheId,
) -> crate::glass_graph::RunElement {
    use iced_animate::filter::FilterList;
    use iced_animate::transform::Matrix3d;
    use iced_core::{Rectangle, border};

    let source = crate::TextureCache::new();
    let bounds = Rectangle::new(iced_core::Point::ORIGIN, iced_core::Size::new(16.0, 16.0));
    let mut plane = crate::ContextPlane::new(
        crate::TextureCache::new(),
        bounds,
        bounds,
        Matrix3d::IDENTITY,
    );
    plane.op = crate::glass_graph::RunOp::Replace { opacity: 0.75 };
    let reader = Box::new(plane.clone());
    plane.glass = Some(crate::glass_graph::GlassPlane {
        identity,
        root,
        authored_scope: None,
        backdrop: crate::glass_graph::GlassBackdrop::Root,
        reader,
        source,
        picture: None,
        post_filter: None,
        picture_version: 0,
        publication: None,
        frost: crate::Frost {
            radius: 2.0,
            corners: border::Radius::default(),
            filter: FilterList::none(),
        },
        mirror: false,
        filtered: None,
    });
    crate::glass_graph::RunElement { plane, block: 0 }
}

fn prepared(
    identity: crate::TextureCacheId,
    pieces: Vec<usize>,
    tile: Tile,
    behind: Vec<usize>,
) -> RunGlass {
    RunGlass {
        inputs: Vec::new(),
        output_extra_bytes: 0,
        identity,
        pieces,
        tiles: vec![RunTile { tile, behind }],
        version: 7,
        exact_version: super::ExactVersion::fixture(7),
    }
}

#[test]
fn production_scene_is_complete_canonical_and_spatial() {
    use iced_core::Rectangle;

    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), run_piece(b, root.id())],
        clip: Rectangle::with_size(iced_core::Size::new(32.0, 16.0)),
    };
    let left = Tile::new(0, 0, 16, 16);
    let right = Tile::new(16, 0, 32, 16);
    let scene = RunScene::new(
        &run,
        vec![
            RunGlass {
                inputs: Vec::new(),
                output_extra_bytes: 0,
                identity: a,
                pieces: vec![0, 0],
                tiles: vec![
                    RunTile {
                        tile: right,
                        behind: vec![1, 1],
                    },
                    RunTile {
                        tile: left,
                        behind: Vec::new(),
                    },
                ],
                version: 7,
                exact_version: super::ExactVersion::fixture(7),
            },
            prepared(b, vec![1], left, vec![0]),
        ],
    )
    .expect("complete prepared scene");

    assert_eq!(scene.glasses[0].pieces, vec![0]);
    assert_eq!(scene.glasses[0].tiles[0].tile, left);
    assert_eq!(scene.glasses[0].tiles[1].behind, vec![1]);
    let mut right_behind = Vec::new();
    super::GlassScene::for_each_tile(&scene, 0, |tile, behind| {
        if tile == right {
            right_behind.extend_from_slice(behind);
        }
    });
    assert_eq!(right_behind, [1]);
}

#[test]
fn production_scene_rejects_missing_and_self_dependencies() {
    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), run_piece(b, root.id())],
        clip: iced_core::Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let tile = Tile::new(0, 0, 16, 16);
    assert!(matches!(
        RunScene::new(&run, vec![prepared(a, vec![0], tile, Vec::new())]),
        Err(ResolveError::IncompletePlane { identity, element: 1 }) if identity == b
    ));
    assert!(matches!(
        RunScene::new(
            &run,
            vec![
                prepared(a, vec![0], tile, vec![0]),
                prepared(b, vec![1], tile, Vec::new()),
            ],
        ),
        Err(ResolveError::InvalidDependency {
            glass: 0,
            behind: 0
        })
    ));
}

#[test]
fn production_scene_rejects_reader_grid_gaps_and_overlaps() {
    use iced_core::Rectangle;

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(identity, root.id())],
        clip: Rectangle::with_size(iced_core::Size::new(48.0, 16.0)),
    };
    let scene = |tiles: Vec<Tile>| {
        RunScene::new(
            &run,
            vec![RunGlass {
                inputs: Vec::new(),
                output_extra_bytes: 0,
                identity,
                pieces: vec![0],
                tiles: tiles
                    .into_iter()
                    .map(|tile| RunTile {
                        tile,
                        behind: Vec::new(),
                    })
                    .collect(),
                version: 1,
                exact_version: super::ExactVersion::fixture(1),
            }],
        )
    };
    assert!(matches!(
        scene(vec![Tile::new(0, 0, 16, 16), Tile::new(32, 0, 48, 16)]),
        Err(ResolveError::NonCoherentTiles {
            glass: 0,
            expected: 3,
            actual: 2
        })
    ));
    assert!(matches!(
        scene(vec![Tile::new(0, 0, 12, 16), Tile::new(8, 0, 16, 16)]),
        Err(ResolveError::NonCoherentTiles {
            glass: 0,
            expected: 1,
            actual: 2
        })
    ));
    assert!(matches!(
        scene(vec![Tile::new(0, 0, 15, 16), Tile::new(16, 0, 32, 16)]),
        Err(ResolveError::NonCoherentTiles {
            glass: 0,
            expected: 2,
            actual: 2
        })
    ));
}

#[test]
fn production_cache_keys_survive_dense_reordering() {
    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let glass = |identity, version| RunGlass {
        inputs: Vec::new(),
        output_extra_bytes: 0,
        identity,
        pieces: Vec::new(),
        tiles: Vec::new(),
        version,
        exact_version: super::ExactVersion::fixture(version),
    };
    let scene_ab = RunScene {
        glasses: vec![glass(a, 7), glass(b, 9)],
        ..RunScene::default()
    };
    let scene_ba = RunScene {
        glasses: vec![glass(b, 9), glass(a, 7)],
        ..RunScene::default()
    };
    let plan_ab = Plan {
        nodes: vec![PlanNode {
            glass: 0,
            excluded: GlassSet::one(0).with(1),
            tiles: Vec::new(),
            children: Vec::new(),
        }],
        order: vec![0],
        roots: vec![0, usize::MAX],
    };
    let plan_ba = Plan {
        nodes: vec![PlanNode {
            glass: 1,
            excluded: GlassSet::one(1).with(0),
            tiles: Vec::new(),
            children: Vec::new(),
        }],
        order: vec![0],
        roots: vec![usize::MAX, 0],
    };
    let exact_ab = plan_ab.exact_run_versions(&scene_ab)[0].clone();
    let exact_ba = plan_ba.exact_run_versions(&scene_ba)[0].clone();
    assert_eq!(exact_ab, exact_ba, "exact version is index-neutral");

    let mut cache = RunCache::default();
    cache.insert(root.id(), &scene_ab, &plan_ab.nodes[0], exact_ab, 37_u8, 1);
    assert_eq!(
        cache.get(root.id(), &scene_ba, &plan_ba.nodes[0], &exact_ba, 2),
        Some(&37),
        "the same retained root/plane/exclusion survives dense reordering"
    );
    assert_eq!(
        cache.picture(
            crate::TextureCache::new().id(),
            &scene_ba,
            &plan_ba.nodes[0]
        ),
        None,
        "another root cannot reuse the picture"
    );
    assert_eq!(cache.finish(2), (1, 1));
}

#[test]
fn production_cache_rejects_equal_digest_with_different_exact_semantics() {
    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let scene = |exact| RunScene {
        glasses: vec![RunGlass {
            inputs: Vec::new(),
            output_extra_bytes: 0,
            identity,
            pieces: Vec::new(),
            tiles: Vec::new(),
            // Deliberate collision injection: the compact diagnostic digest
            // is identical while the structural semantic value differs.
            version: 7,
            exact_version: super::ExactVersion::fixture(exact),
        }],
        ..RunScene::default()
    };
    let first = scene(11);
    let changed = scene(12);
    let plan = Plan {
        nodes: vec![PlanNode {
            glass: 0,
            excluded: GlassSet::default(),
            tiles: Vec::new(),
            children: Vec::new(),
        }],
        order: vec![0],
        roots: vec![0],
    };
    let first_version = plan.exact_run_versions(&first)[0].clone();
    let changed_version = plan.exact_run_versions(&changed)[0].clone();
    assert_ne!(first_version, changed_version);

    let mut cache = RunCache::default();
    cache.insert(root.id(), &first, &plan.nodes[0], first_version, 41_u8, 1);
    assert_eq!(
        cache.get(root.id(), &changed, &plan.nodes[0], &changed_version, 2,),
        None,
        "u64 digest equality must never validate a stale derivative"
    );
}

#[test]
fn fresh_sample_family_ids_have_one_structural_equivalence_key() {
    use iced_animate::transform::Affine;
    use iced_core::Rectangle;
    fn exact(ids: &[u64]) -> (u64, Vec<u8>) {
        let mut families = Vec::new();
        let mut version = super::ExactHasher::default();
        for &id in ids {
            super::hash_sample_family(id, &mut families, &mut version);
        }
        (version.finish(), version.exact)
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
    let mut piece = run_piece(identity, root.id());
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
    let first_scene =
        prepare_run_scene(&first, Affine::IDENTITY, CANVAS, 17, |_| Some(1.0)).unwrap();
    let fresh_scene =
        prepare_run_scene(&fresh, Affine::IDENTITY, CANVAS, 17, |_| Some(1.0)).unwrap();
    let first_plan = Plan::build(&first_scene, &reach(&first_scene), None);
    let fresh_plan = Plan::build(&fresh_scene, &reach(&fresh_scene), None);
    let first_version = first_plan.exact_run_versions(&first_scene)[0].clone();
    let fresh_version = fresh_plan.exact_run_versions(&fresh_scene)[0].clone();
    assert_eq!(first_version, fresh_version);

    let mut cache = RunCache::default();
    cache.insert(
        root.id(),
        &first_scene,
        &first_plan.nodes[0],
        first_version,
        91_u8,
        1,
    );
    assert_eq!(
        cache.get(
            root.id(),
            &fresh_scene,
            &fresh_plan.nodes[0],
            &fresh_version,
            2,
        ),
        Some(&91),
        "fresh family allocation ids retain the settled derivative"
    );
}

#[test]
fn live_warp_is_structural_glass_cache_geometry() {
    use iced_animate::transform::Matrix3d;
    use iced_core::{Rectangle, Size, border};

    fn key(plane: &crate::ContextPlane) -> Vec<u8> {
        let mut key = super::ExactHasher::default();
        super::hash_plane_geometry(plane, &mut key);
        key.exact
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
        corners: border::Radius::from(3.0),
        reader: None,
    });
    let warped = key(&plane);
    assert_ne!(flat, warped);

    plane.warp.as_mut().expect("warp fixture").reader = Some(crate::warp::SampleReader {
        bounds: Rectangle::new(iced_core::Point::new(2.0, 1.0), Size::new(30.0, 20.0)),
        corners: border::Radius::from(5.0),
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
        corners: border::Radius::from(3.0),
        reader: None,
    });
    assert_ne!(warped, key(&plane), "warp progress is semantic");
}

#[test]
fn shared_prepare_builds_reader_grid_dependencies_and_versions() {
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
    let prepared = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, 17, |_| Some(1.0))
        .expect("backend-independent scene");
    assert_eq!(prepared.glasses.len(), 2);
    assert!(
        prepared.glasses[0]
            .tiles
            .iter()
            .all(|tile| tile.behind.is_empty()),
        "later B is never behind earlier A"
    );
    assert!(
        prepared.glasses[1]
            .tiles
            .iter()
            .any(|tile| tile.behind == [0]),
        "earlier A is behind later B"
    );
    for glass in &prepared.glasses {
        let bounds = glass.tiles.iter().fold(
            Tile::new(i32::MAX, i32::MAX, i32::MIN, i32::MIN),
            |bounds, tile| {
                Tile::new(
                    bounds.x0.min(tile.tile.x0),
                    bounds.y0.min(tile.tile.y0),
                    bounds.x1.max(tile.tile.x1),
                    bounds.y1.max(tile.tile.y1),
                )
            },
        );
        let mut expected: Vec<_> = Tile::grid(bounds).collect();
        expected.sort_unstable();
        assert_eq!(
            glass.tiles.iter().map(|tile| tile.tile).collect::<Vec<_>>(),
            expected,
            "full reader bbox, including Frost reach"
        );
    }

    let changed = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, 18, |_| Some(1.0)).unwrap();
    assert_ne!(
        prepared.glasses[0].version, changed.glasses[0].version,
        "the backend's exact root-prefix version invalidates B"
    );
    let mut nested = run.clone();
    nested.elements[0]
        .plane
        .nested_order
        .push((91, Matrix3d::IDENTITY));
    let nested = prepare_run_scene(&nested, Affine::IDENTITY, CANVAS, 17, |_| Some(1.0)).unwrap();
    assert_ne!(
        prepared.glasses[0].version, nested.glasses[0].version,
        "nested context identity and map are semantic glass geometry"
    );
    assert!(matches!(
        prepare_run_scene(&run, Affine::IDENTITY, CANVAS, 17, |_| None),
        Err(ResolveError::InvalidFilter)
    ));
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
        snapshot: None,
        source_clip: None,
        destination_clip: None,
        epoch: 7,
        placement_epoch: 11,
    }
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
    let prepared = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, 99, |_| Some(1.0)).unwrap();
    assert!(
        prepared.glasses[1]
            .tiles
            .iter()
            .all(|tile| tile.behind.is_empty()),
        "a named B samples only its selected source, never root glass behind it"
    );
    let other_prefix =
        prepare_run_scene(&run, Affine::IDENTITY, CANVAS, 100, |_| Some(1.0)).unwrap();
    assert_eq!(
        prepared.glasses[1].version, other_prefix.glasses[1].version,
        "unrelated root-prefix pixels do not invalidate selected-source F"
    );
    let mut reallocated = run.clone();
    let crate::glass_graph::GlassBackdrop::Named(named) = &mut reallocated.elements[1]
        .plane
        .glass
        .as_mut()
        .unwrap()
        .backdrop
    else {
        unreachable!()
    };
    named.cache = crate::TextureCache::new();
    let reallocated =
        prepare_run_scene(&reallocated, Affine::IDENTITY, CANVAS, 99, |_| Some(1.0)).unwrap();
    assert_eq!(
        prepared.glasses[1].version, reallocated.glasses[1].version,
        "a fresh frozen allocation is not a selected-source content version"
    );
    let mut changed = run.clone();
    let crate::glass_graph::GlassBackdrop::Named(named) =
        &mut changed.elements[1].plane.glass.as_mut().unwrap().backdrop
    else {
        unreachable!()
    };
    named.epoch += 1;
    let changed = prepare_run_scene(&changed, Affine::IDENTITY, CANVAS, 99, |_| Some(1.0)).unwrap();
    assert_ne!(
        prepared.glasses[1].version, changed.glasses[1].version,
        "the selected immutable source epoch invalidates F"
    );
}

#[test]
fn preexisting_target_grid_rejects_a_changed_outer_affine_inside_same_reader_tiles() {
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
        let frags = crate::context::build_fragments(std::slice::from_ref(reader), map, None, None);
        frags[0].edge_coverage(16.5, 8.5)
    });
    // The rightmost pixel is 1/8 versus 5/8 covered, though every
    // integer reader tile and target prefix is identical.
    assert!(areas[0] < 0.2 && areas[1] > 0.6, "{areas:?}");
    let [before, after] =
        maps.map(|map| prepare_run_scene(&run, map, CANVAS, 17, |_| Some(1.)).unwrap());
    let collisions: Vec<_> = before
        .glasses
        .iter()
        .zip(&after.glasses)
        .filter_map(|(before, after)| {
            assert_eq!(before.tiles, after.tiles);
            (before.exact_version == after.exact_version).then_some(before.identity)
        })
        .collect();
    assert_eq!(collisions, Vec::<crate::TextureCacheId>::new());
}

#[test]
fn root_frost_scale_changes_store_evidence_inside_same_filter_reach() {
    use iced_animate::transform::Affine;
    use iced_core::{Rectangle, Size};

    let root = crate::TextureCache::new();
    let mut piece = run_piece(crate::TextureCache::new().id(), root.id());
    let glass = piece.plane.glass.as_mut().unwrap();
    glass.frost.radius = 1.25;
    let scales = [1., 1. + 1. / 256.];
    let plans = scales.map(|scale| crate::effect::FrostPlan::resolve(&glass.frost, scale).unwrap());
    assert_eq!(plans[0].reach(), plans[1].reach());
    assert_ne!(
        plans[0].key(glass.source.id()),
        plans[1].key(glass.source.id())
    );

    let run = crate::glass_graph::Run {
        root,
        elements: vec![piece],
        clip: Rectangle::with_size(Size::new(24., 24.)),
    };
    let [before, after] = scales.map(|scale| {
        prepare_run_scene(&run, Affine::IDENTITY, CANVAS, 17, |_| Some(scale)).unwrap()
    });
    assert_eq!(before.glasses[0].tiles, after.glasses[0].tiles);
    assert_ne!(
        before.glasses[0].exact_version,
        after.glasses[0].exact_version
    );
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
    let first = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, 31, |_| None).unwrap();

    let mut reallocated = run.clone();
    reallocated.elements[0]
        .plane
        .glass
        .as_mut()
        .unwrap()
        .backdrop = crate::glass_graph::GlassBackdrop::Prepared(published(23));
    let reallocated =
        prepare_run_scene(&reallocated, Affine::IDENTITY, CANVAS, 99, |_| None).unwrap();
    assert_eq!(
        first.glasses[0].version, reallocated.glasses[0].version,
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
    let moved_frame =
        prepare_run_scene(&moved_frame, Affine::IDENTITY, CANVAS, 31, |_| None).unwrap();
    assert_ne!(
        first.glasses[0].version, moved_frame.glasses[0].version,
        "same immutable F in a different retained reader frame needs a different replay map"
    );

    let mut changed = run;
    changed.elements[0].plane.glass.as_mut().unwrap().backdrop =
        crate::glass_graph::GlassBackdrop::Prepared(published(24));
    let changed = prepare_run_scene(&changed, Affine::IDENTITY, CANVAS, 31, |_| None).unwrap();
    assert_ne!(
        first.glasses[0].version, changed.glasses[0].version,
        "a new published source/map/filter semantic version invalidates F"
    );
}

#[test]
fn shared_prepare_uses_the_reader_not_an_overflowing_picture_for_b() {
    use iced_animate::filter::FilterList;
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Rectangle, Size, border};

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
        corners: border::Radius::default(),
        filter: FilterList::none(),
    };
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![piece],
        clip: Rectangle::new(Point::ORIGIN, Size::new(200.0, 160.0)),
    };
    let scene = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, 1, |_| Some(1.0)).unwrap();
    let bounds = scene.glasses[0].tiles.iter().fold(
        Tile::new(i32::MAX, i32::MAX, i32::MIN, i32::MIN),
        |bounds, tile| {
            Tile::new(
                bounds.x0.min(tile.tile.x0),
                bounds.y0.min(tile.tile.y0),
                bounds.x1.max(tile.tile.x1),
                bounds.y1.max(tile.tile.y1),
            )
        },
    );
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
    let picture_only = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, 1, |_| Some(1.0)).unwrap();
    assert!(
        picture_only.glasses[1]
            .tiles
            .iter()
            .all(|tile| !tile.behind.contains(&0)),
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
        prepare_run_scene(&with_reader, Affine::IDENTITY, CANVAS, 1, |_| Some(1.0)).unwrap();
    assert!(
        with_reader.glasses[1]
            .tiles
            .iter()
            .any(|tile| tile.behind.contains(&0)),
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
    let scene = prepare_run_scene(&run, Affine::IDENTITY, CANVAS, 1, |_| Some(1.0)).unwrap();
    assert!(
        !scene.glasses[0]
            .tiles
            .iter()
            .any(|tile| tile.behind.contains(&1))
    );
    assert!(
        scene.glasses[1]
            .tiles
            .iter()
            .any(|tile| tile.behind.contains(&0))
    );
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
    use iced_core::{Point, Rectangle, Size, border};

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
        corners: border::Radius::default(),
        filter: FilterList::none(),
    };
    piece.plane.op = crate::glass_graph::RunOp::Replace { opacity: 0.5 };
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
    )
    .expect("prepared group planes");
    let mut rgba = [0_u8, 0, 255, 255].repeat(4);
    crate::context::composite_over_rgba(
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
        None,
        None,
    );
    let got: Vec<[u8; 4]> = rgba.as_chunks::<4>().0.to_vec();
    assert_eq!(
        got,
        vec![
            [64, 0, 128, 192],
            [32, 64, 128, 223],
            [0, 64, 191, 255],
            [0, 0, 255, 255],
        ],
        "reader-only Replace, P-over-F Replace, P-only Over, and neither; \
         each byte is independently derived in the test comment"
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

/// Example 1 at several angles and reaches: the final picture equals the
/// reference's; the plan holds exactly the four keys of design §7.5.
#[test]
fn a_two_plane_blur_cycle_matches_the_reference() {
    for slope in [0.25, 0.5, 0.125] {
        for passes in [1, 2, 3] {
            let scene = cycle(slope, passes, 1.0, 0.0);
            let (want, by_definition) = reference(&scene);
            let (got, plan) = evaluate(&scene, None);
            assert_equal(&got, &want, &format!("cycle slope {slope} reach {passes}"));
            let mut keys: Vec<(usize, Vec<usize>)> = plan
                .nodes
                .iter()
                .map(|n| (n.glass, n.excluded.iter().collect()))
                .collect();
            keys.sort();
            assert_eq!(
                keys,
                vec![(0, vec![0]), (0, vec![0, 1]), (1, vec![0, 1]), (1, vec![1]),],
                "slope {slope} reach {passes}"
            );
            println!(
                "D109 example 1 slope {slope} reach {passes}: keys {}, reference evaluations {by_definition}",
                keys.len()
            );
        }
    }
}

/// Example 2: three planes crossing pairwise; at most 3 · 2² keys.
#[test]
fn a_triple_intersection_matches_the_reference() {
    for passes in [1, 2] {
        let scene = triple(passes);
        let (want, by_definition) = reference(&scene);
        let (got, plan) = evaluate(&scene, None);
        assert_equal(&got, &want, &format!("triple reach {passes}"));
        let keys = plan.nodes.len();
        assert!(keys <= 12, "{keys} keys");
        assert!(keys > 3, "the planes do reach one another: {keys} keys");
        println!(
            "D109 example 2 reach {passes}: keys {keys}, reference evaluations {by_definition}"
        );
    }
}

/// Example 3: acyclic glass behind glass shares one backdrop per plane, and
/// equals the plain (non-recursive) rule, which the reference is here.
#[test]
fn acyclic_glass_needs_one_backdrop_per_plane() {
    let scene = acyclic(2);
    let (want, _) = reference(&scene);
    let (got, plan) = evaluate(&scene, None);
    assert_equal(&got, &want, "acyclic");
    assert_eq!(plan.nodes.len(), 2, "one key per glass plane");
    let reach = reach(&scene);
    assert!(!reach[1].contains(0), "B never reaches A");
    assert!(reach[0].contains(1), "A reads B");
}

/// Permuting the evaluation order of the glass, the tiles' order, and the
/// painting order of planes that never tie changes no value.
#[test]
fn traversal_order_changes_nothing() {
    let base = triple(2);
    let (want, _) = evaluate(&base, None);
    let mut reversed = triple(2);
    reversed.reverse_tiles = true;
    let (got, _) = evaluate(&reversed, Some(&[2, 0, 1]));
    assert_eq!(got, want, "visit and tile order");
    let mut repainted = triple(2);
    repainted.elements.reverse();
    let (got, _) = evaluate(&repainted, Some(&[1, 2, 0]));
    assert_eq!(got, want, "painting order of planes that never tie");
}

/// Example 4: glass A cut into two pieces (one identity) draws as A whole,
/// with the same keys.
#[test]
fn split_and_unsplit_glass_agree() {
    let whole = cycle(0.25, 2, 1.0, 0.0);
    let (want, whole_plan) = evaluate(&whole, None);
    let mut split = cycle(0.25, 2, 1.0, 0.0);
    let piece = split.elements[1];
    let mut left = piece;
    left.shape.rect = [8.0, 8.0, 30.0, 40.0];
    let mut right = piece;
    right.shape.rect = [30.0, 8.0, 56.0, 40.0];
    split.elements.splice(1..2, [left, right]);
    let (got, split_plan) = evaluate(&split, None);
    assert_eq!(got, want, "split vs unsplit");
    assert_eq!(split_plan.nodes.len(), whole_plan.nodes.len());
    let (reference, _) = reference(&split);
    assert_equal(&got, &reference, "split vs the reference");
}

/// Translucent backgrounds and rounded glass: against the reference.
#[test]
fn translucent_backgrounds_and_rounded_glass_match_the_reference() {
    for (alpha, radius) in [(0.5, 0.0), (0.25, 6.0), (1.0, 6.0)] {
        let scene = cycle(0.25, 2, alpha, radius);
        let (want, _) = reference(&scene);
        let (got, _) = evaluate(&scene, None);
        assert_equal(
            &got,
            &want,
            &format!("background alpha {alpha}, corners {radius}"),
        );
    }
}

/// Exclusion reveals what lies behind the excluded glass, never a hole:
/// `B(B, {A, B})` holds the opaque stripes (alpha 1) where A, omitted,
/// would have been behind B.
#[test]
fn exclusion_reveals_content_not_a_hole() {
    let scene = cycle(0.25, 2, 1.0, 0.0);
    let reach = reach(&scene);
    let plan = Plan::build(&scene, &reach, None);
    let node = plan
        .nodes
        .iter()
        .find(|n| n.glass == 1 && n.excluded.contains(0))
        .expect("(B, {A, B})")
        .clone();
    let none = |_: usize| None;
    let (backdrop, _) = Evaluate(&scene).backdrop(1, &node.excluded, &node.tiles, &none);
    // Left of the crossing A lies behind B; it is omitted: stripes, opaque.
    for y in 10..38 {
        for x in 14..30 {
            let texel = backdrop.at(x, y);
            if (26..38).contains(&x) && (18..30).contains(&y) {
                continue; // the card
            }
            assert_eq!(texel[3], 1.0, "({x}, {y}) is no hole: {texel:?}");
            assert_eq!(
                texel,
                (scene.background)(x, y),
                "({x}, {y}) shows the stripes"
            );
        }
    }
}

/// D109's measurements: evaluations, filter runs, keys, entries, stores,
/// at rest and while a plane moves, for examples 1–3 and a UI scene of 2–6
/// overlapping flat panes. At rest nothing is evaluated again.
#[test]
fn measure_repeated_evaluation_and_cache_growth() {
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
            reverse_tiles: false,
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
    for (name, scene) in scenes {
        let mut scene = scene;
        let root = crate::TextureCache::new().id();
        let ids: Vec<_> = (0..scene.glass)
            .map(|_| crate::TextureCache::new().id())
            .collect();
        let mut cache: RunCache<Image> = RunCache::default();
        let mut frames = Vec::new();
        for frame in 1..=4_u64 {
            if frame == 3 {
                // Moving: the first glass shifts by a texel.
                if let Some(e) = scene.elements.iter_mut().find(|e| e.glass.is_some()) {
                    e.shape.rect[0] += 1.0;
                    e.shape.rect[2] += 1.0;
                    e.version += 1;
                }
            }
            let (_, stats, _) = evaluate_in_run_cache(root, &ids, &scene, &mut cache, frame, None);
            frames.push(stats);
        }
        let (_, by_definition) = reference(&scene);
        println!(
            "D109 {name}: rest {:?} | again at rest {:?} | moving {:?} | reference evaluations {by_definition}",
            frames[0], frames[1], frames[2]
        );
        assert_eq!(frames[1].backdrops, 0, "{name}: nothing again at rest");
        assert_eq!(frames[3].backdrops, 0, "{name}: nothing again once still");
        assert!(
            frames[2].backdrops > 0,
            "{name}: a move re-makes what it touches"
        );
        assert_eq!(
            frames[0].keys, frames[0].backdrops as usize,
            "{name}: each key once"
        );
    }
}

/// The UI scene's flat panes tie in depth: painting order decides, and the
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
        reverse_tiles: false,
    };
    let (want, _) = reference(&scene);
    let (got, plan) = evaluate(&scene, None);
    assert_equal(&got, &want, "flat panes");
    // Acyclic (painting order): one backdrop per pane.
    assert_eq!(plan.nodes.len(), 4);
}

/// A lone glass plane behind nothing: its scene evaluates once and the
/// glass draws the replace rule over the background.
#[test]
#[allow(clippy::many_single_char_names)] // the replace rule's own names
fn lone_glass_is_the_replace_rule() {
    let scene = Scene {
        background: stripes(1.0),
        elements: vec![glass(0, [8.0, 8.0, 40.0, 30.0], 0.0, [0.0, 0.0, 0.0], 1)],
        glass: 1,
        reverse_tiles: false,
    };
    let (got, _) = evaluate(&scene, None);
    // Inside, away from the blur's edge: the stripes blurred, the picture
    // over, at o = ¾ over the stripes.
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
    let want: Rgba = std::array::from_fn(|ch| 0.75 * c[ch] + 0.25 * s[ch]);
    assert_eq!(got.at(x, y), want);
}

fn cache_lifetime_scene(
    publication: Option<crate::glass_graph::WeakGlassPublication>,
) -> (RunScene, Plan) {
    let scene = RunScene {
        glasses: vec![RunGlass {
            inputs: Vec::new(),
            output_extra_bytes: 0,
            identity: crate::TextureCache::new().id(),
            pieces: Vec::new(),
            tiles: Vec::new(),
            version: 1,
            exact_version: super::ExactVersion::fixture(1),
        }],
        publications: vec![publication],
    };
    let plan = Plan {
        nodes: vec![PlanNode {
            glass: 0,
            excluded: GlassSet::default(),
            tiles: Vec::new(),
            children: Vec::new(),
        }],
        order: vec![0],
        roots: vec![0],
    };
    (scene, plan)
}

#[test]
fn production_cache_releases_dead_panes_but_preserves_live_idle_policy() {
    use crate::glass_graph::GlassPublication;

    let root = crate::TextureCache::new();
    let pane = GlassPublication::default();
    let deferred = pane.clone();
    let (scene, plan) = cache_lifetime_scene(Some(pane.downgrade()));
    let version = plan.exact_run_versions(&scene)[0].clone();
    let mut cache = RunCache::default();
    cache.insert(root.id(), &scene, &plan.nodes[0], version, 37_u8, 1);
    assert_eq!(
        cache.finish(8),
        (1, 1),
        "a live offscreen pane retains its cache"
    );
    drop(pane);
    assert_eq!(
        cache.finish(9),
        (1, 1),
        "an outstanding deferred reader owns the pane slot"
    );
    drop(deferred);
    assert_eq!(
        cache.finish(10),
        (0, 1),
        "no age delay after the last pane owner dies"
    );

    let live = GlassPublication::default();
    for owner in [None, Some(live.downgrade())] {
        let (scene, plan) = cache_lifetime_scene(owner);
        let version = plan.exact_run_versions(&scene)[0].clone();
        let mut cache = RunCache::default();
        cache.insert(root.id(), &scene, &plan.nodes[0], version, 41_u8, 1);
        assert_eq!(cache.finish(super::KEEP), (1, 1));
        assert_eq!(cache.finish(super::KEEP + 1), (0, 1));
    }
}

#[test]
fn production_cache_expiry_preserves_captured_immutable_picture() {
    use crate::glass_graph::{GlassPicture, GlassPublication, PublishedGlass};

    let root = crate::TextureCache::new();
    let pane = GlassPublication::default();
    let (scene, plan) = cache_lifetime_scene(Some(pane.downgrade()));
    let version = plan.exact_run_versions(&scene)[0].clone();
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
    cache.insert(root.id(), &scene, &plan.nodes[0], version, picture, 1);
    drop(pane);
    assert_eq!(cache.finish(2), (0, 1));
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
    let (mut scene, plan) = cache_lifetime_scene(Some(original.downgrade()));
    let version = plan.exact_run_versions(&scene)[0].clone();
    let mut cache = RunCache::default();
    cache.insert(root.id(), &scene, &plan.nodes[0], version.clone(), 43_u8, 1);
    drop(original);
    let current = GlassPublication::default();
    scene.publications[0] = Some(current.downgrade());
    assert_eq!(
        plan.exact_run_versions(&scene)[0],
        version,
        "ownership is not semantic input"
    );
    assert_eq!(
        cache.get(root.id(), &scene, &plan.nodes[0], &version, 2),
        Some(&43)
    );
    assert_eq!(cache.finish(2), (1, 1));
    drop(current);
    assert_eq!(cache.finish(3), (0, 1));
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
    let mk = || {
        let (scene, plan) = cache_lifetime_scene(None);
        let version = plan.exact_run_versions(&scene)[0].clone();
        (scene, plan, version)
    };
    let (s1, p1, v1) = mk();
    let (s2, p2, v2) = mk();
    let (s3, p3, v3) = mk();

    // Budget fits at most 2 × 100 bytes.
    let mut cache: RunCache<SizedPicture> = RunCache::with_budget(200, 10);
    cache.insert(
        root,
        &s1,
        &p1.nodes[0],
        v1.clone(),
        SizedPicture { tag: 1, bytes: 100 },
        1,
    );
    cache.insert(
        root,
        &s2,
        &p2.nodes[0],
        v2.clone(),
        SizedPicture { tag: 2, bytes: 100 },
        2,
    );
    // Touch s1 on frame 3 so s2 becomes the least recently used entry.
    assert_eq!(
        cache.get(root, &s1, &p1.nodes[0], &v1, 3),
        Some(&SizedPicture { tag: 1, bytes: 100 })
    );
    // Inserting s3 on frame 4 pushes bytes to 300 > 200; s2 (LRU) must be evicted.
    cache.insert(
        root,
        &s3,
        &p3.nodes[0],
        v3.clone(),
        SizedPicture { tag: 3, bytes: 100 },
        4,
    );
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.bytes(), 200);
    assert!(
        cache.picture(root, &s2, &p2.nodes[0]).is_none(),
        "s2 was LRU and must be evicted"
    );
    assert!(
        cache.picture(root, &s1, &p1.nodes[0]).is_some(),
        "s1 was recently used and survives"
    );
    assert!(
        cache.picture(root, &s3, &p3.nodes[0]).is_some(),
        "s3 was just inserted"
    );

    // Entry cap enforcement: max 2 entries even when bytes easily fit.
    let mut capped: RunCache<SizedPicture> = RunCache::with_budget(10_000, 2);
    capped.insert(
        root,
        &s1,
        &p1.nodes[0],
        v1,
        SizedPicture { tag: 1, bytes: 16 },
        1,
    );
    capped.insert(
        root,
        &s2,
        &p2.nodes[0],
        v2,
        SizedPicture { tag: 2, bytes: 16 },
        2,
    );
    capped.insert(
        root,
        &s3,
        &p3.nodes[0],
        v3,
        SizedPicture { tag: 3, bytes: 16 },
        3,
    );
    assert_eq!(capped.len(), 2);
    assert_eq!(capped.bytes(), 32);
    assert!(
        capped.picture(root, &s1, &p1.nodes[0]).is_none(),
        "oldest entry evicted by entry cap"
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn root_version_pixels_hashes_content_without_retaining_raw_bytes() {
    let size = iced_core::Size::new(4, 4);
    let mut a = vec![12_u8; 64];
    let v1 = super::RootVersion::pixels(size, (0, 0), &a);
    let v2 = super::RootVersion::pixels(size, (0, 0), &a);
    assert_eq!(v1, v2);
    let shifted = super::RootVersion::pixels(size, (1, 0), &a);
    assert_ne!(v1, shifted);
    a[20] ^= 1;
    let changed = super::RootVersion::pixels(size, (0, 0), &a);
    assert_ne!(v1, changed);
}
