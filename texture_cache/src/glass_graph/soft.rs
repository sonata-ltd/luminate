//! Exact software adapter for one prepared backdrop lattice.
//!
//! Backend preparation supplies exact footprints (including X's synthetic,
//! full-reader-region marker), per-pixel ordinary/picture samples, the actual
//! destination prefix, and already evaluated nested `F(Y,S∪{Y})` samples.
//! This module removes excluded glass before partitioning, evaluates strictly
//! behind the marker with the D71 exact CPU evaluator, and filters the one
//! coherent result in its globally anchored reader lattice.

use crate::coverage::Q;
use crate::coverage::geometry::{Class, Footprint};
use crate::coverage::run::{DecisionError, ElementOp, RunElement, Space, evaluate_pixel_behind};

use super::{GlassSet, Tile};

thread_local! {
    static BACKDROP_FILTER_EXECUTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(crate) fn backdrop_filter_executions() -> u64 {
    BACKDROP_FILTER_EXECUTIONS.with(std::cell::Cell::get)
}

/// A prepared run element in one backdrop-root scope. A synthetic marker has
/// `glass == None`; its sample is ignored by `evaluate_pixel_behind`.
#[derive(Debug, Clone)]
pub(crate) struct Element<'a> {
    pub(crate) footprint: &'a Footprint,
    pub(crate) block: u32,
    pub(crate) glass: Option<Glass>,
}

/// The graph identity and D108 replacement opacity of a glass element.
#[derive(Debug, Clone)]
pub(crate) struct Glass {
    pub(crate) identity: usize,
    pub(crate) opacity: Q,
}

/// One coherent premultiplied encoded-RGBA8 picture in a device/reader
/// lattice. `region` is the exact global texel rectangle of `rgba`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Picture {
    pub(crate) region: Tile,
    pub(crate) rgba: Vec<u8>,
}

/// One software graph node retained across frames. `filtered` is the exact
/// exclusion-node F used by graph dependencies; `post` is that same node's
/// intentional C→G result when authored. The uploaded caches are retained
/// with the semantic node rather than recreated from allocation identities
/// on every deferred run.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CachedPicture {
    pub(crate) filtered: Picture,
    pub(crate) post: Vec<Picture>,
    pub(crate) stored: Option<crate::runs::GlassPicture>,
}

impl Picture {
    pub(crate) fn new(region: Tile, rgba: Vec<u8>) -> Result<Self, Error> {
        let width = region.x1.checked_sub(region.x0).filter(|v| *v > 0);
        let height = region.y1.checked_sub(region.y0).filter(|v| *v > 0);
        let expected = width
            .zip(height)
            .and_then(|(width, height)| {
                usize::try_from(width)
                    .ok()
                    .zip(usize::try_from(height).ok())
            })
            .and_then(|(width, height)| width.checked_mul(height))
            .and_then(|texels| texels.checked_mul(4));
        if expected != Some(rgba.len()) {
            return Err(Error::InvalidPicture {
                region,
                bytes: rgba.len(),
            });
        }
        Ok(Self { region, rgba })
    }

    pub(crate) fn sample(&self, px: i32, py: i32) -> Option<[u8; 4]> {
        if !(self.region.x0..self.region.x1).contains(&px)
            || !(self.region.y0..self.region.y1).contains(&py)
        {
            return None;
        }
        let width = usize::try_from(self.region.x1 - self.region.x0).ok()?;
        let x = usize::try_from(px - self.region.x0).ok()?;
        let y = usize::try_from(py - self.region.y0).ok()?;
        let at = y.checked_mul(width)?.checked_add(x)?.checked_mul(4)?;
        self.rgba.get(at..at + 4)?.try_into().ok()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Error {
    Decision(DecisionError),
    MissingNested { glass: usize, px: i32, py: i32 },
    InvalidPicture { region: Tile, bytes: usize },
    Allocation { region: Tile, bytes: usize },
    InvalidFilter,
}

impl From<DecisionError> for Error {
    fn from(error: DecisionError) -> Self {
        Self::Decision(error)
    }
}

fn rational(bytes: [u8; 4]) -> [Q; 4] {
    let steps = Q::from_integer(255.into());
    bytes.map(|byte| Q::from_integer(byte.into()) / &steps)
}

fn over(picture: &[Q; 4], filtered: &[Q; 4]) -> [Q; 4] {
    let keep = Q::from_integer(1.into()) - &picture[3];
    std::array::from_fn(|channel| &picture[channel] + &keep * &filtered[channel])
}

/// One exact backdrop texel. `marker` is an index in `elements`; it must be
/// the full-reader-region synthetic X marker at X's support/block/paint
/// position. `sample(i)` is element `i`'s exact premultiplied encoded sample,
/// normalised to `0..=1` as rationals (never prematurely stored to bytes);
/// `nested(y)` is the already stored filtered backdrop of glass y.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backdrop_pixel(
    elements: &[Element<'_>],
    marker: usize,
    excluded: &GlassSet,
    sample: &dyn Fn(usize) -> [Q; 4],
    nested: &dyn Fn(usize) -> Option<[u8; 4]>,
    destination: [u8; 4],
    px: i32,
    py: i32,
) -> Result<[u8; 4], Error> {
    let mut active = Vec::with_capacity(elements.len());
    let mut samples = Vec::with_capacity(elements.len());
    let mut active_marker = None;
    for (index, element) in elements.iter().enumerate() {
        if element
            .glass
            .as_ref()
            .is_some_and(|glass| excluded.contains(glass.identity))
        {
            continue;
        }
        if index == marker {
            active_marker = Some(active.len());
        }
        let (op, value) = if index == marker {
            (ElementOp::Over, rational([0; 4]))
        } else if element.footprint.classify(px, py) == Class::Outside {
            let op = element
                .glass
                .as_ref()
                .map_or(ElementOp::Over, |glass| ElementOp::Replace {
                    opacity: glass.opacity.clone(),
                });
            (op, rational([0; 4]))
        } else {
            match &element.glass {
                None => (ElementOp::Over, sample(index)),
                Some(glass) => {
                    let nested = nested(glass.identity).ok_or(Error::MissingNested {
                        glass: glass.identity,
                        px,
                        py,
                    })?;
                    (
                        ElementOp::Replace {
                            opacity: glass.opacity.clone(),
                        },
                        over(&sample(index), &rational(nested)),
                    )
                }
            }
        };
        active.push(RunElement {
            footprint: element.footprint,
            block: element.block,
            op,
        });
        samples.push(value);
    }
    // An out-of-range or excluded marker is reported by the exact evaluator,
    // never reinterpreted as an unscoped run.
    let active_marker = active_marker.unwrap_or(active.len());
    evaluate_pixel_behind(
        &active,
        active_marker,
        &samples,
        &rational(destination),
        Space::Encoded,
        px,
        py,
    )
    .map(|decided| decided.byte)
    .map_err(Error::from)
}

/// The complete coherent `B(X,S)` picture over `region`. Sampling callbacks
/// receive global reader/device texel coordinates; allocation is exact for the
/// requested region and has no size cap. Backend allocation failures remain
/// ordinary allocation failures, never a transparent or partial backdrop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backdrop(
    region: Tile,
    elements: &[Element<'_>],
    marker: usize,
    excluded: &GlassSet,
    sample: &dyn Fn(usize, i32, i32) -> [Q; 4],
    nested: &dyn Fn(usize, i32, i32) -> Option<[u8; 4]>,
    destination: &dyn Fn(i32, i32) -> [u8; 4],
) -> Result<Picture, Error> {
    picture(region, &|px, py| {
        backdrop_pixel(
            elements,
            marker,
            excluded,
            &|index| sample(index, px, py),
            &|glass| nested(glass, px, py),
            destination(px, py),
            px,
            py,
        )
    })
}

/// Stores one exact coherent reader-lattice picture from a per-texel
/// evaluator. Used by named-source B after the selected source plane has
/// been evaluated over transparent with its canonical map and edge coverage.
pub(crate) fn picture(
    region: Tile,
    pixel: &dyn Fn(i32, i32) -> Result<[u8; 4], Error>,
) -> Result<Picture, Error> {
    if region.x1 <= region.x0 || region.y1 <= region.y0 {
        return Err(Error::InvalidPicture { region, bytes: 0 });
    }
    let width = usize::try_from(region.x1 - region.x0).ok();
    let height = usize::try_from(region.y1 - region.y0).ok();
    let bytes = width
        .zip(height)
        .and_then(|(width, height)| width.checked_mul(height))
        .and_then(|texels| texels.checked_mul(4))
        .ok_or(Error::Allocation { region, bytes: 0 })?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(bytes)
        .map_err(|_| Error::Allocation { region, bytes })?;
    for py in region.y0..region.y1 {
        for px in region.x0..region.x1 {
            rgba.extend_from_slice(&pixel(px, py)?);
        }
    }
    Picture::new(region, rgba)
}

/// Filters one complete backdrop picture in its reader/device lattice. The
/// chain's reductions are anchored at the global lattice origin represented
/// by `picture.region`, so independently allocated regions agree exactly.
pub(crate) fn filter(
    picture: &Picture,
    frost: &crate::Frost,
    scale: f32,
) -> Result<Picture, Error> {
    filter_at(
        picture,
        frost,
        scale,
        (i64::from(picture.region.x0), i64::from(picture.region.y0)),
    )
}

/// [`filter`] with an explicit absolute reduction-lattice anchor. Named
/// glass inside a recording adds the canonical window-to-recording lattice
/// shift (D57.0); root backdrops use their reader-region coordinates.
pub(crate) fn filter_at(
    picture: &Picture,
    frost: &crate::Frost,
    scale: f32,
    anchor: (i64, i64),
) -> Result<Picture, Error> {
    filter_at_mirror(picture, frost, scale, anchor, None)
}

/// [`filter_at`] with the authored pane box at which a backdrop-root read
/// mirrors. `mirror` is in the same global device lattice as
/// `picture.region`; filtering reach outside it remains allocated but reads
/// the mirrored pane rather than treating the allocation edge as semantic.
pub(crate) fn filter_at_mirror(
    picture: &Picture,
    frost: &crate::Frost,
    scale: f32,
    anchor: (i64, i64),
    mirror: Option<crate::glass_graph::Tile>,
) -> Result<Picture, Error> {
    filter_region_at_mirror(picture, frost, scale, anchor, picture.region, mirror)
}

/// Filters the backdrop input over only the semantic Reader output region.
/// The input may include an arbitrarily large reach apron, but F itself is
/// retained only where the pane can consume it; storage growth must never
/// redefine Reader geometry.
pub(crate) fn filter_region_at_mirror(
    picture: &Picture,
    frost: &crate::Frost,
    scale: f32,
    anchor: (i64, i64),
    output: crate::glass_graph::Tile,
    mirror: Option<crate::glass_graph::Tile>,
) -> Result<Picture, Error> {
    use iced_animate::filter::chain::TexelRect;
    use iced_core::Size;

    let resolved = crate::effect::FrostPlan::resolve(frost, scale).ok_or(Error::InvalidFilter)?;
    let width = u32::try_from(picture.region.x1 - picture.region.x0).map_err(|_| {
        Error::InvalidPicture {
            region: picture.region,
            bytes: picture.rgba.len(),
        }
    })?;
    let height = u32::try_from(picture.region.y1 - picture.region.y0).map_err(|_| {
        Error::InvalidPicture {
            region: picture.region,
            bytes: picture.rgba.len(),
        }
    })?;
    let rect = TexelRect::new(
        i64::from(output.x0) - i64::from(picture.region.x0),
        i64::from(output.y0) - i64::from(picture.region.y0),
        i64::from(output.x1) - i64::from(picture.region.x0),
        i64::from(output.y1) - i64::from(picture.region.y0),
    );
    // `run_software` consumes/produces tiny-skia's BGRA byte order.
    let mut bgra = picture.rgba.clone();
    for texel in bgra.as_chunks_mut::<4>().0 {
        texel.swap(0, 2);
    }
    let mut job = resolved.job_over(rect, scale, anchor);
    if let Some(mirror) = mirror {
        let relative = TexelRect::new(
            i64::from(mirror.x0) - i64::from(picture.region.x0),
            i64::from(mirror.y0) - i64::from(picture.region.y0),
            i64::from(mirror.x1) - i64::from(picture.region.x0),
            i64::from(mirror.y1) - i64::from(picture.region.y0),
        );
        job = job.with_mirror(relative);
    }
    BACKDROP_FILTER_EXECUTIONS.with(|count| count.set(count.get() + 1));
    let mut rgba = crate::effect::run_software(&bgra, Size::new(width, height), &job);
    for texel in rgba.as_chunks_mut::<4>().0 {
        texel.swap(0, 2);
    }
    Picture::new(output, rgba)
}

/// Evaluate disjoint input windows on their common absolute lattice.
pub(crate) fn filter_inputs(
    backdrops: &[Picture],
    frost: &crate::Frost,
    scale: f32,
    pane: Tile,
    mirror: bool,
    shift: (i64, i64),
) -> Result<Picture, Error> {
    if let [picture] = backdrops {
        let anchor = (
            i64::from(picture.region.x0)
                .checked_add(shift.0)
                .ok_or(Error::InvalidFilter)?,
            i64::from(picture.region.y0)
                .checked_add(shift.1)
                .ok_or(Error::InvalidFilter)?,
        );
        return filter_region_at_mirror(
            picture,
            frost,
            scale,
            anchor,
            pane,
            mirror.then_some(pane),
        );
    }
    debug_assert!(!mirror);
    let source = backdrops
        .iter()
        .map(|part| part.region)
        .reduce(Tile::union)
        .ok_or(Error::InvalidFilter)?;
    let plan = crate::effect::FrostPlan::resolve(frost, scale).ok_or(Error::InvalidFilter)?;
    let job = plan.job_over(pane.texels(), scale, shift);
    BACKDROP_FILTER_EXECUTIONS.with(|count| count.set(count.get() + 1));
    let rgba = crate::effect::run_transfer_streamed(source.texels(), &job, |x, y| {
        backdrops
            .iter()
            .find(|part| part.region.contains(x, y))
            .and_then(|part| part.sample(x as i32, y as i32))
            .unwrap_or([0; 4])
    });
    Picture::new(pane, rgba)
}

/// Runs an authored CSS filter over one intentionally stored C picture.
/// `picture` is premultiplied RGBA; the shared software filter consumes and
/// returns the backend's BGRA storage, converted exactly at this boundary.
pub(crate) fn filter_job(
    picture: &Picture,
    job: &crate::effect::FilterJob,
) -> Result<Picture, Error> {
    use iced_core::Size;
    let width = u32::try_from(picture.region.x1 - picture.region.x0).map_err(|_| {
        Error::InvalidPicture {
            region: picture.region,
            bytes: picture.rgba.len(),
        }
    })?;
    let height = u32::try_from(picture.region.y1 - picture.region.y0).map_err(|_| {
        Error::InvalidPicture {
            region: picture.region,
            bytes: picture.rgba.len(),
        }
    })?;
    let mut bgra = picture.rgba.clone();
    for texel in bgra.as_chunks_mut::<4>().0 {
        texel.swap(0, 2);
    }
    let mut rgba = crate::effect::run_software(&bgra, Size::new(width, height), job);
    for texel in rgba.as_chunks_mut::<4>().0 {
        texel.swap(0, 2);
    }
    let x1 = i32::try_from(job.size().width).map_err(|_| Error::InvalidPicture {
        region: picture.region,
        bytes: rgba.len(),
    })?;
    let y1 = i32::try_from(job.size().height).map_err(|_| Error::InvalidPicture {
        region: picture.region,
        bytes: rgba.len(),
    })?;
    Picture::new(Tile::new(0, 0, x1, y1), rgba)
}

#[cfg(test)]
mod tests {
    use iced_animate::filter::{Filter, FilterList};
    use iced_core::border;

    use super::*;
    use crate::coverage::geometry::{PlaneInput, footprint};
    use crate::coverage::run::{ElementOp, RunElement, evaluate_pixel};
    use crate::glass_graph::{GlassScene, Plan, RunCache, RunGlass, RunScene, RunTile, reach};

    const IDENTITY: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];

    /// A footprint with exactly zero area needs no ordinary or nested sample.
    /// Retaining its slot also preserves the original indices of later reads.
    #[test]
    fn outside_backdrop_elements_never_resolve_unused_samples() {
        for (x, y) in [(-2_i16, 0_i16), (0, 0), (12, 14)] {
            let (px, py) = (i32::from(x), i32::from(y));
            let full = footprint(
                &PlaneInput::plain(IDENTITY, [f32::from(x - 1), f32::from(y - 1), 3.0, 3.0]),
                1.0,
            )
            .unwrap()
            .unwrap();
            let outside = footprint(
                &PlaneInput::plain(IDENTITY, [f32::from(x + 3), f32::from(y), 1.0, 1.0]),
                1.0,
            )
            .unwrap()
            .unwrap();
            assert_eq!(full.classify(px, py), Class::Inside);
            assert_eq!(outside.classify(px, py), Class::Outside);
            let elements = [
                Element {
                    footprint: &outside,
                    block: 0,
                    glass: None,
                },
                Element {
                    footprint: &outside,
                    block: 0,
                    glass: Some(Glass {
                        identity: 7,
                        opacity: Q::new(1.into(), 2.into()),
                    }),
                },
                Element {
                    footprint: &full,
                    block: 0,
                    glass: None,
                },
                Element {
                    footprint: &full,
                    block: 0,
                    glass: None,
                },
            ];
            let actual = backdrop_pixel(
                &elements,
                3,
                &GlassSet::default(),
                &|index| {
                    assert_eq!(index, 2, "only the covered ordinary element is sampled");
                    rational([128, 0, 0, 128])
                },
                &|_| panic!("the outside nested backdrop must not be read"),
                [0, 0, 255, 255],
                px,
                py,
            )
            .unwrap();
            assert_eq!(actual, [128, 0, 127, 255]);
        }
    }

    #[test]
    fn intersecting_backdrop_elements_still_require_their_nested_source() {
        let full = footprint(&PlaneInput::plain(IDENTITY, [-1.0, -1.0, 3.0, 3.0]), 1.0)
            .unwrap()
            .unwrap();
        let edge = footprint(&PlaneInput::plain(IDENTITY, [0.5, -1.0, 1.0, 3.0]), 1.0)
            .unwrap()
            .unwrap();
        for (shape, class) in [(&full, Class::Inside), (&edge, Class::Edge)] {
            assert_eq!(shape.classify(0, 0), class);
            let elements = [
                Element {
                    footprint: shape,
                    block: 0,
                    glass: Some(Glass {
                        identity: 7,
                        opacity: Q::from_integer(1.into()),
                    }),
                },
                Element {
                    footprint: &full,
                    block: 0,
                    glass: None,
                },
            ];
            assert_eq!(
                backdrop_pixel(
                    &elements,
                    1,
                    &GlassSet::default(),
                    &|_| rational([0; 4]),
                    &|_| None,
                    [0, 0, 255, 255],
                    0,
                    0,
                ),
                Err(Error::MissingNested {
                    glass: 7,
                    px: 0,
                    py: 0
                }),
                "{class:?} retains its genuine source dependency",
            );
        }
    }

    /// One translucent pane through the real production stages: D109 plan,
    /// exact behind-marker backdrop over a nonzero root prefix, the software
    /// filter lattice, stable graph cache, then D108 Replace. Every expected
    /// byte is exact; there is no tolerance.
    #[test]
    fn one_translucent_glass_is_exact_end_to_end() {
        let root = crate::TextureCache::new();
        let identity = crate::TextureCache::new().id();
        let region = Tile::new(0, 0, 1, 1);
        let scene = RunScene {
            glasses: vec![RunGlass {
                inputs: Vec::new(),
                output_extra_bytes: 0,
                identity,
                pieces: Vec::new(),
                tiles: vec![RunTile {
                    tile: region,
                    behind: Vec::new(),
                }],
                version: 11,
                exact_version: crate::glass_graph::ExactVersion::fixture(11),
            }],
            ..RunScene::default()
        };
        assert_eq!(scene.glass_count(), 1);
        let plan = Plan::build(&scene, &reach(&scene), None);
        assert_eq!(plan.nodes.len(), 1);

        let full = footprint(&PlaneInput::plain(IDENTITY, [0.0, 0.0, 1.0, 1.0]), 1.0)
            .unwrap()
            .unwrap();
        // Painting order 0 is behind order 1 (the synthetic X marker).
        let elements = [
            Element {
                footprint: &full,
                block: 0,
                glass: None,
            },
            Element {
                footprint: &full,
                block: 0,
                glass: None,
            },
        ];
        let backdrop = backdrop(
            region,
            &elements,
            1,
            &plan.nodes[0].excluded,
            &|index, _, _| match index {
                0 => rational([128, 0, 0, 128]), // translucent red ordinary content
                _ => panic!("the marker must never be sampled"),
            },
            &|_, _, _| None,
            &|_, _| [0, 0, 255, 255], // actual opaque-blue root prefix
        )
        .unwrap();
        assert_eq!(backdrop.rgba, [128, 0, 127, 255]);

        // An identity CSS function still traverses the real FilterPlan and
        // globally anchored software lattice.
        let filtered = filter(
            &backdrop,
            &crate::Frost {
                radius: 0.0,
                corners: border::Radius::default(),
                filter: FilterList::new([Filter::Brightness(1.0)]),
            },
            1.0,
        )
        .unwrap();
        assert_eq!(filtered.rgba, backdrop.rgba);

        let version = plan.exact_run_versions(&scene)[0].clone();
        let mut cache = RunCache::default();
        cache.insert(
            root.id(),
            &scene,
            &plan.nodes[plan.roots[0]],
            version,
            filtered,
            1,
        );
        let sample = cache
            .picture(root.id(), &scene, &plan.nodes[plan.roots[0]])
            .unwrap()
            .sample(0, 0)
            .unwrap();

        let q = |n: i64, d: i64| Q::new(n.into(), d.into());
        let final_element = [RunElement {
            footprint: &full,
            block: 0,
            op: ElementOp::Replace { opacity: q(1, 2) },
        }];
        let got = evaluate_pixel(
            &final_element,
            &[rational(sample)],
            &rational([0, 0, 255, 255]),
            Space::Encoded,
            0,
            0,
        )
        .unwrap();
        // Independent byte oracle: B is translucent red over blue,
        // [128,0,0,128] + (127/255)·[0,0,255,255]
        // = [128,0,127,255]. brightness(1) is identity. Replace at 1/2 is
        // 1/2·[128,0,127,255] + 1/2·[0,0,255,255]
        // = [64,0,191,255], with every term exactly on a stored byte.
        assert_eq!(got.byte, [64, 0, 191, 255]);
    }

    #[test]
    fn exclusion_omits_every_split_piece_of_one_plane() {
        let left = footprint(&PlaneInput::plain(IDENTITY, [0.0, 0.0, 1.0, 1.0]), 1.0)
            .unwrap()
            .unwrap();
        let right = footprint(&PlaneInput::plain(IDENTITY, [1.0, 0.0, 2.0, 1.0]), 1.0)
            .unwrap()
            .unwrap();
        let marker = footprint(&PlaneInput::plain(IDENTITY, [0.0, 0.0, 2.0, 1.0]), 1.0)
            .unwrap()
            .unwrap();
        let split_identity = 3;
        let split = Glass {
            identity: split_identity,
            opacity: Q::from_integer(1.into()),
        };
        let elements = [
            Element {
                footprint: &left,
                block: 0,
                glass: Some(split.clone()),
            },
            Element {
                footprint: &right,
                block: 0,
                glass: Some(split),
            },
            Element {
                footprint: &marker,
                block: 0,
                glass: None,
            },
        ];
        let excluded = GlassSet::one(split_identity);
        for px in [0, 1] {
            assert_eq!(
                backdrop_pixel(
                    &elements,
                    2,
                    &excluded,
                    &|_| panic!("D113 excludes each piece's picture before sampling"),
                    &|_| panic!("D109 excludes each piece before nested evaluation"),
                    [7, 11, 13, 17],
                    px,
                    0,
                )
                .unwrap(),
                [7, 11, 13, 17],
                "split piece at x={px} is the same excluded plane"
            );
        }
    }

    #[test]
    fn filter_reach_crosses_the_visible_plane_bounds_in_one_picture() {
        let region = Tile::new(-4, -4, 5, 5);
        let mut rgba = vec![0_u8; 9 * 9 * 4];
        let centre = (4 * 9 + 4) * 4;
        rgba[centre..centre + 4].copy_from_slice(&[255, 0, 0, 255]);
        let filtered = filter(
            &Picture::new(region, rgba).unwrap(),
            &crate::Frost {
                radius: 1.0,
                corners: border::Radius::default(),
                filter: FilterList::none(),
            },
            1.0,
        )
        .unwrap();
        let centre = filtered.sample(0, 0).unwrap();
        let left = filtered.sample(-1, 0).unwrap();
        let right = filtered.sample(1, 0).unwrap();
        assert!(centre[3] > 0, "the visible one-texel plane contributes");
        assert_eq!(
            left, right,
            "one coherent lattice is symmetric across its plane"
        );
        assert!(
            left[3] > 0,
            "blur reach is evaluated outside the visible plane's one-texel bound"
        );
    }
}
