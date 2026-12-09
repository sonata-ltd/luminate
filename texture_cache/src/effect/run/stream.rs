//! A demand-driven pipeline for sources which exceed a storage window.
//! Each axis, including its intermediate reduction levels, has its own
//! bounded working set sized to cover its consumer's tap window. Only
//! requested coordinates are populated, so the two arms of a shadow can be
//! arbitrarily far apart.

use super::{
    Axis, HALVING, Image, MIRROR_SHADOWS, Pass, Sample, TexelRect, intersect, product, reflect,
    signed,
};
use crate::effect::matrix::MatrixPass;
use std::collections::HashMap;

type Texel = [f32; 4];

// Tiles are 16 × 16 texels (4 KiB of pixel data each). Each stage sizes its
// LRU cache dynamically to hold at least its consumer's tap window plus
// slack, bounded between MIN_TILES (256 KiB) and MAX_TILES (4 MiB). Smaller
// jobs allocate only the tiles they actually touch.
const SIDE: usize = 16;
const MIN_TILES: usize = 64;
const MAX_TILES: usize = 1024;

struct Entry {
    key: (i64, i64),
    valid: [u16; SIDE],
    values: Box<[[Texel; SIDE]; SIDE]>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// An `O(1)` tile LRU cache backed by a fixed-capacity arena and hash map.
struct Cache {
    capacity: usize,
    entries: Vec<Entry>,
    index: HashMap<(i64, i64), usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl Cache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::new(),
            index: HashMap::new(),
            head: None,
            tail: None,
        }
    }

    fn unlink(&mut self, slot: usize) {
        let prev = self.entries[slot].prev.take();
        let next = self.entries[slot].next.take();
        match prev {
            Some(p) => self.entries[p].next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.entries[n].prev = prev,
            None => self.tail = prev,
        }
    }

    fn push_front(&mut self, slot: usize) {
        self.entries[slot].prev = None;
        self.entries[slot].next = self.head;
        match self.head {
            Some(h) => self.entries[h].prev = Some(slot),
            None => self.tail = Some(slot),
        }
        self.head = Some(slot);
    }

    fn move_to_front(&mut self, slot: usize) {
        if self.head == Some(slot) {
            return;
        }
        self.unlink(slot);
        self.push_front(slot);
    }

    fn get_or_compute(&mut self, x: i64, y: i64, compute: impl FnOnce() -> Texel) -> Texel {
        let key = (x.div_euclid(signed(SIDE)), y.div_euclid(signed(SIDE)));
        let slot = if let Some(h) = self.head
            && self.entries[h].key == key
        {
            h
        } else if let Some(&slot) = self.index.get(&key) {
            self.move_to_front(slot);
            slot
        } else if self.entries.len() < self.capacity {
            let slot = self.entries.len();
            self.entries.push(Entry {
                key,
                valid: [0; SIDE],
                values: Box::new([[[0.0; 4]; SIDE]; SIDE]),
                prev: None,
                next: None,
            });
            self.index.insert(key, slot);
            self.push_front(slot);
            slot
        } else {
            let slot = self
                .tail
                .expect("full cache has a least-recently-used tile");
            let evicted = self.entries[slot].key;
            self.index.remove(&evicted);
            self.entries[slot].key = key;
            self.entries[slot].valid.fill(0);
            self.index.insert(key, slot);
            self.move_to_front(slot);
            slot
        };

        let tile = &mut self.entries[slot];
        let lx = x.rem_euclid(signed(SIDE)) as usize;
        let ly = y.rem_euclid(signed(SIDE)) as usize;
        if tile.valid[ly] & (1 << lx) == 0 {
            tile.values[ly][lx] = compute();
            tile.valid[ly] |= 1 << lx;
        }
        tile.values[ly][lx]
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

    fn max_span(self) -> Option<usize> {
        match self {
            Self::Transparent(lo, hi) => usize::try_from(hi.abs_diff(lo))
                .ok()
                .map(|d| d.saturating_add(1)),
            Self::Mirror(lo, hi) => usize::try_from(hi.abs_diff(lo)).ok(),
            Self::Unbounded => None,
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
    Axis {
        input: usize,
        dir: Direction,
        edge: Edge,
        kernel: Kernel<'a>,
    },
    Shadow {
        content: usize,
        color: Texel,
    },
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
            cache: Cache::new(MIN_TILES),
            support: None,
            clamp: false,
        }
    }
}

/// Sizes each stage's tile cache to hold at least the union of its
/// downstream consumers' active tap windows (plus slack), preventing LRU
/// thrashing on wide unreduced blurs and wide mirrored means.
fn size_stage_caches(stages: &mut [Stage<'_>]) {
    let mut needed = vec![0_usize; stages.len()];
    for (idx, stage) in stages.iter().enumerate().skip(1) {
        match &stage.op {
            Op::Source(_) => {}
            Op::Matrix(_) => {
                needed[idx - 1] = needed[idx - 1].saturating_add(4);
            }
            Op::Shadow { content, .. } => {
                needed[idx - 1] = needed[idx - 1].saturating_add(4);
                needed[*content] = needed[*content].saturating_add(4);
            }
            Op::Axis {
                input,
                edge,
                kernel,
                ..
            } => {
                let raw_span = match kernel {
                    Kernel::Mean(lo, hi) => usize::try_from(hi.abs_diff(*lo)).unwrap_or(usize::MAX),
                    Kernel::Halve => 2 * SIDE + 3,
                    Kernel::Reconstruct(_) => SIDE + 4,
                    Kernel::Taps(axis) => axis.taps().weights().len().saturating_add(SIDE - 1),
                };
                let span = edge
                    .max_span()
                    .map_or(raw_span, |limit| raw_span.min(limit));
                // Cover the tap span along the axis, doubled for a
                // misaligned perpendicular tile boundary.
                let window_tiles = span.div_ceil(SIDE).saturating_add(1).saturating_mul(2);
                needed[*input] = needed[*input].saturating_add(window_tiles);
            }
        }
    }
    for (stage, req) in stages.iter_mut().zip(needed) {
        let capacity = req.saturating_add(4).clamp(MIN_TILES, MAX_TILES);
        stage.cache = Cache::new(capacity);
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
        Op::Axis {
            dir,
            kernel: Kernel::Mean(lo, _),
            ..
        } => dir.replace(x, y, lo),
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
            Op::Axis {
                input,
                dir,
                edge,
                kernel,
            } => {
                let i = dir.along(x, y);
                let mut sum: Texel = [0.0; 4];
                let mut add = |index, weight| {
                    let value = edge.index(index).map_or([0.0; 4], |j| {
                        let (x, y) = dir.replace(x, y, j);
                        sample(&mut before[..=*input], x, y)
                    });
                    sum = sum.add(product(weight, value));
                };
                match kernel {
                    Kernel::Mean(lo, hi) => {
                        let count = hi.abs_diff(*lo);
                        if count > 0 {
                            let weight = (1.0 / count as f64) as f32;
                            for j in *lo..*hi {
                                add(j, weight);
                            }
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
                sum
            }
        };
        if stage.clamp {
            value.map(|c| c.clamp(0.0, 1.0))
        } else {
            value
        }
    })
}

fn append_axis_from<'a>(
    stages: &mut Vec<Stage<'a>>,
    first_input: usize,
    dir: Direction,
    axis: &'a Axis,
    support: TexelRect,
    mirror: bool,
) {
    let lo = dir.along(support.x0, support.y0);
    let hi = dir.along(support.x1, support.y1);
    let mut input = first_input;
    let mut push = |edge, kernel| {
        stages.push(Stage::new(Op::Axis {
            input,
            dir,
            edge,
            kernel,
        }));
        input = stages.len() - 1;
    };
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

fn append_blur_from<'a>(
    stages: &mut Vec<Stage<'a>>,
    input: usize,
    x: &'a Axis,
    y: &'a Axis,
    support: TexelRect,
    mirror: bool,
) {
    append_axis_from(stages, input, Direction::X, x, support, mirror);
    let x_out = stages.len() - 1;
    append_axis_from(stages, x_out, Direction::Y, y, support, mirror);
    stages.last_mut().expect("vertical axis").clamp = true;
}

fn append_blur<'a>(
    stages: &mut Vec<Stage<'a>>,
    x: &'a Axis,
    y: &'a Axis,
    support: TexelRect,
    mirror: bool,
) {
    let input = stages.len() - 1;
    append_blur_from(stages, input, x, y, support, mirror);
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
                append_blur_from(
                    &mut stages,
                    content,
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
            Pass::TextShadows(shadows) => {
                let orig = stages.len() - 1;
                let mut content = orig;
                for shadow in shadows {
                    append_blur_from(
                        &mut stages,
                        orig,
                        shadow.x(),
                        shadow.y(),
                        supports[k],
                        mirror && MIRROR_SHADOWS,
                    );
                    stages.push(Stage::new(Op::Shadow {
                        content,
                        color: shadow.color(),
                    }));
                    content = stages.len() - 1;
                }
            }
        }
        stages.last_mut().expect("pass output").support = Some(supports[k + 1]);
    }
    size_stage_caches(&mut stages);

    // Keep neighbouring readers close even on output rows wider than a cache.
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
