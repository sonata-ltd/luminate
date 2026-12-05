//! A demand-driven pipeline for sources which exceed a storage window.
//! Each axis, including its intermediate reduction levels, has its own
//! bounded working set. Only requested coordinates are populated, so the
//! two arms of a shadow can be arbitrarily far apart.

use super::{
    Axis, HALVING, Image, MIRROR_SHADOWS, Pairwise, Pass, TexelRect, intersect, product, reflect,
    signed,
};
use crate::filter::matrix::MatrixPass;
use std::collections::VecDeque;

type Texel = [f32; 4];

// 64 tiles of 16 × 16 texels retain 256 KiB of pixel data per active
// stage. Smaller jobs allocate only the tiles they touch. The validity
// mask keeps a miss from fetching unrelated renderer windows.
const SIDE: usize = 16;
const TILES: usize = 64;

struct Tile {
    key: (i64, i64),
    valid: [u16; SIDE],
    values: Box<[[Texel; SIDE]; SIDE]>,
}

#[derive(Default)]
struct Cache(VecDeque<Tile>);

impl Cache {
    fn get_or_compute(&mut self, x: i64, y: i64, compute: impl FnOnce() -> Texel) -> Texel {
        let key = (x.div_euclid(signed(SIDE)), y.div_euclid(signed(SIDE)));
        if self.0.front().is_none_or(|t| t.key != key) {
            let tile = if let Some(i) = self.0.iter().position(|t| t.key == key) {
                self.0.remove(i).expect("resident tile")
            } else if self.0.len() == TILES {
                let mut tile = self.0.pop_back().expect("full cache");
                tile.key = key;
                tile.valid.fill(0);
                tile
            } else {
                Tile {
                    key,
                    valid: [0; SIDE],
                    values: Box::new([[[0.0; 4]; SIDE]; SIDE]),
                }
            };
            self.0.push_front(tile);
        }
        let tile = self.0.front_mut().expect("selected tile");
        let x = x.rem_euclid(signed(SIDE)) as usize;
        let y = y.rem_euclid(signed(SIDE)) as usize;
        if tile.valid[y] & (1 << x) == 0 {
            tile.values[y][x] = compute();
            tile.valid[y] |= 1 << x;
        }
        tile.values[y][x]
    }
}

#[derive(Clone, Copy)]
enum Direction {
    X,
    Y,
}

impl Direction {
    fn along(self, x: i64, y: i64) -> i64 {
        match self {
            Self::X => x,
            Self::Y => y,
        }
    }
    fn replace(self, x: i64, y: i64, i: i64) -> (i64, i64) {
        match self {
            Self::X => (i, y),
            Self::Y => (x, i),
        }
    }
}

#[derive(Clone, Copy)]
enum Edge {
    // Inclusive nonzero range on the current lattice.
    Transparent(i64, i64),
    Mirror(i64, i64),
    Unbounded,
}

impl Edge {
    fn index(self, i: i64) -> Option<i64> {
        match self {
            Self::Transparent(lo, hi) => (lo <= i && i <= hi).then_some(i),
            Self::Mirror(lo, hi) => Some(reflect(i, lo, hi)),
            Self::Unbounded => Some(i),
        }
    }

    fn reduced(self) -> Self {
        match self {
            Self::Transparent(lo, hi) => {
                // [2j − 1, 2j + 2] intersects the preceding range.
                let lower = lo.saturating_sub(2);
                Self::Transparent(
                    lower.div_euclid(2) + i64::from(lower.rem_euclid(2) != 0),
                    hi.saturating_add(1).div_euclid(2),
                )
            }
            _ => Self::Unbounded,
        }
    }
}

enum Kernel<'a> {
    Mean(i64, i64),
    Halve,
    Taps(&'a Axis),
    Reconstruct(&'a Axis),
}

enum Op<'a> {
    Source(&'a dyn Fn(i64, i64) -> Texel),
    Matrix(&'a MatrixPass),
    Axis(Direction, Edge, Kernel<'a>),
    Shadow { content: usize, color: Texel },
}

struct Stage<'a> {
    op: Op<'a>,
    cache: Cache,
    support: Option<TexelRect>,
    clamp: bool,
}

impl<'a> Stage<'a> {
    fn new(op: Op<'a>) -> Self {
        Self {
            op,
            cache: Cache::default(),
            support: None,
            clamp: false,
        }
    }
}

fn sample(stages: &mut [Stage<'_>], x: i64, y: i64) -> Texel {
    let (stage, before) = stages.split_last_mut().expect("source stage");
    if stage
        .support
        .is_some_and(|r| x < r.x0 || x >= r.x1 || y < r.y0 || y >= r.y1)
    {
        return [0.0; 4];
    }
    // Every position on a mirrored-mean line shares the same result.
    let (x, y) = match stage.op {
        Op::Axis(dir, _, Kernel::Mean(lo, _)) => dir.replace(x, y, lo),
        _ => (x, y),
    };
    stage.cache.get_or_compute(x, y, || {
        let value = match &stage.op {
            Op::Source(read) => read(x, y),
            Op::Matrix(matrix) => matrix.apply(sample(before, x, y)),
            Op::Shadow { content, color } => {
                let alpha = sample(before, x, y)[3];
                let source = sample(&mut before[..=*content], x, y);
                std::array::from_fn(|c| {
                    (source[c] + color[c] * alpha * (1.0 - source[3])).clamp(0.0, 1.0)
                })
            }
            Op::Axis(dir, edge, kernel) => {
                let i = dir.along(x, y);
                let mut sum = Pairwise::new();
                let mut add = |index, weight| {
                    let value = edge.index(index).map_or([0.0; 4], |j| {
                        let (x, y) = dir.replace(x, y, j);
                        sample(before, x, y)
                    });
                    sum.push(product(weight, value));
                };
                match kernel {
                    Kernel::Mean(lo, hi) => {
                        let weight = (1.0 / (*hi - *lo) as f64) as f32;
                        for j in *lo..*hi {
                            add(j, weight);
                        }
                    }
                    Kernel::Halve => {
                        for (offset, weight) in [-1, 0, 1, 2].into_iter().zip(HALVING) {
                            add(i.saturating_mul(2).saturating_add(offset), weight);
                        }
                    }
                    Kernel::Taps(axis) => {
                        for (offset, weight) in (axis.taps().first()..).zip(axis.taps().weights()) {
                            add(i.saturating_add(offset), *weight);
                        }
                    }
                    Kernel::Reconstruct(axis) => {
                        let (start, weights) = axis.reconstruction(i).expect("reduced axis");
                        for (offset, weight) in (0..4).zip(weights) {
                            add(start.saturating_add(offset), weight);
                        }
                    }
                }
                sum.total()
            }
        };
        if stage.clamp {
            value.map(|c| c.clamp(0.0, 1.0))
        } else {
            value
        }
    })
}

fn append_axis<'a>(
    stages: &mut Vec<Stage<'a>>,
    dir: Direction,
    axis: &'a Axis,
    support: TexelRect,
    mirror: bool,
) {
    let lo = dir.along(support.x0, support.y0);
    let hi = dir.along(support.x1, support.y1);
    let mut push = |edge, kernel| stages.push(Stage::new(Op::Axis(dir, edge, kernel)));
    if mirror && axis.mirrored_mean(hi.abs_diff(lo)) {
        push(Edge::Unbounded, Kernel::Mean(lo, hi));
        return;
    }
    let mut edge = if mirror {
        Edge::Mirror(lo, hi)
    } else {
        Edge::Transparent(lo, hi.saturating_sub(1))
    };
    for _ in 0..axis.halvings() {
        push(edge, Kernel::Halve);
        edge = edge.reduced();
    }
    push(edge, Kernel::Taps(axis));
    if axis.halvings() > 0 {
        push(Edge::Unbounded, Kernel::Reconstruct(axis));
    }
}

fn append_blur<'a>(
    stages: &mut Vec<Stage<'a>>,
    x: &'a Axis,
    y: &'a Axis,
    support: TexelRect,
    mirror: bool,
) {
    append_axis(stages, Direction::X, x, support, mirror);
    append_axis(stages, Direction::Y, y, support, mirror);
    stages.last_mut().expect("vertical axis").clamp = true;
}

pub(super) fn run(
    passes: &[Pass],
    supports: &[TexelRect],
    output: TexelRect,
    source: &dyn Fn(i64, i64) -> Texel,
    mirror: bool,
) -> Image {
    let mut out = Image::new(output);
    let drawn = intersect(output, *supports.last().expect("output support"));
    if drawn.is_empty() || supports[0].is_empty() {
        return out;
    }
    let mut stages = vec![Stage::new(Op::Source(source))];
    stages[0].support = Some(supports[0]);
    for (k, pass) in passes.iter().enumerate() {
        match pass {
            Pass::Matrix(matrix) => stages.push(Stage::new(Op::Matrix(matrix))),
            Pass::Blur(b) => append_blur(&mut stages, b.x(), b.y(), supports[k], mirror),
            Pass::Shadow(shadow) => {
                let content = stages.len() - 1;
                append_blur(
                    &mut stages,
                    shadow.x(),
                    shadow.y(),
                    supports[k],
                    mirror && MIRROR_SHADOWS,
                );
                stages.push(Stage::new(Op::Shadow {
                    content,
                    color: shadow.color(),
                }));
            }
        }
        stages.last_mut().expect("pass output").support = Some(supports[k + 1]);
    }

    // Keep neighboring readers close even on output rows wider than a cache.
    for top in (drawn.y0..drawn.y1).step_by(SIDE) {
        for left in (drawn.x0..drawn.x1).step_by(SIDE) {
            for y in top..drawn.y1.min(top.saturating_add(signed(SIDE))) {
                for x in left..drawn.x1.min(left.saturating_add(signed(SIDE))) {
                    out.set(x, y, sample(&mut stages, x, y));
                }
            }
        }
    }
    out
}
