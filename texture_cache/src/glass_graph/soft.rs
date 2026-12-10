//! Software adapter for one prepared backdrop lattice (`f32`/`f64` BSP).

use iced_animate::transform::Affine;
use iced_core::{Point, Rectangle, Size};

use super::{GlassPicture, GlassSet, RunOp, Tile};
use crate::context::ContextPlane;

thread_local! {
    static BACKDROP_FILTER_EXECUTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn backdrop_filter_executions() -> u64 {
    BACKDROP_FILTER_EXECUTIONS.with(std::cell::Cell::get)
}

/// The graph identity, replacement opacity and blend mode of a nested glass element.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Glass {
    pub(crate) identity: usize,
    pub(crate) opacity: f32,
    pub(crate) blend: iced_animate::compositing::BlendMode,
}

/// One coherent premultiplied encoded-RGBA8 picture in a device/reader lattice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Picture {
    pub(crate) region: Tile,
    pub(crate) rgba: Vec<u8>,
}

/// One software graph node retained across frames.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CachedPicture {
    pub(crate) filtered: Picture,
    pub(crate) post: Vec<Picture>,
    pub(crate) stored: Option<GlassPicture>,
}

impl super::CachedPictureBytes for CachedPicture {
    fn resident_bytes(&self) -> u64 {
        (self.filtered.rgba.len() as u64).saturating_add(
            self.post
                .iter()
                .fold(0_u64, |acc, p| acc.saturating_add(p.rgba.len() as u64)),
        )
    }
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
    MissingNested { glass: usize, px: i32, py: i32 },
    InvalidPicture { region: Tile, bytes: usize },
    Allocation { region: Tile, bytes: usize },
    InvalidFilter,
}

/// Evaluates `B(X, S)` over `region` by compositing all non-excluded elements
/// strictly behind `marker` onto `destination` using `context::composite_over`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backdrop(
    region: Tile,
    planes: &[ContextPlane],
    glasses: &[Option<Glass>],
    to_device: Affine,
    marker: usize,
    excluded: &GlassSet,
    sample: &dyn Fn(usize, i32, i32) -> [f64; 4],
    nested: &dyn Fn(usize, i32, i32) -> Option<[u8; 4]>,
    destination: &dyn Fn(i32, i32) -> [u8; 4],
    budget: &mut iced_animate::transform::scene::Budget,
) -> Result<Picture, Error> {
    if region.x1 <= region.x0 || region.y1 <= region.y0 {
        return Err(Error::InvalidPicture { region, bytes: 0 });
    }
    let width =
        u32::try_from(region.x1 - region.x0).map_err(|_| Error::Allocation { region, bytes: 0 })?;
    let height =
        u32::try_from(region.y1 - region.y0).map_err(|_| Error::Allocation { region, bytes: 0 })?;
    let bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|t| t.checked_mul(4))
        .ok_or(Error::Allocation { region, bytes: 0 })?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(bytes)
        .map_err(|_| Error::Allocation { region, bytes })?;
    for py in region.y0..region.y1 {
        for px in region.x0..region.x1 {
            rgba.extend_from_slice(&destination(px, py));
        }
    }

    let mut active_planes = Vec::with_capacity(planes.len());
    let mut active_map = Vec::with_capacity(planes.len());
    let mut active_marker = None;
    for (index, plane) in planes.iter().enumerate() {
        if glasses
            .get(index)
            .and_then(|g| g.as_ref())
            .is_some_and(|glass| excluded.contains(glass.identity))
        {
            continue;
        }
        if index == marker {
            active_marker = Some(active_planes.len());
        }
        let mut p = plane.clone();
        p.op = if index == marker {
            RunOp::Over
        } else if let Some(g) = glasses.get(index).and_then(|g| g.as_ref()) {
            RunOp::Replace {
                opacity: g.opacity,
                blend: g.blend,
            }
        } else {
            plane.op
        };
        active_planes.push(p);
        active_map.push(index);
    }

    let clip = Rectangle::new(
        Point::new(region.x0 as f32, region.y0 as f32),
        Size::new(width as f32, height as f32),
    );
    if let Some(prepared) = crate::context::prepare_with_options(
        &active_planes,
        to_device,
        clip,
        None,
        active_marker,
        budget,
    ) {
        let missing = std::cell::Cell::new(None);
        let no_groups = vec![None; active_planes.len()];
        crate::context::composite_over(
            &prepared,
            &active_planes,
            &no_groups,
            &|active_idx, px, py| {
                let orig = active_map[active_idx];
                if let Some(g) = glasses.get(orig).and_then(|g| g.as_ref()) {
                    let Some(nest_bytes) = nested(g.identity, px, py) else {
                        if missing.get().is_none() {
                            missing.set(Some((g.identity, px, py)));
                        }
                        return [0.0; 4];
                    };
                    let p = sample(orig, px, py);
                    let f = nest_bytes.map(|b| f64::from(b) / 255.0);
                    let keep = 1.0 - p[3];
                    std::array::from_fn(|c| p[c] + keep * f[c])
                } else {
                    sample(orig, px, py)
                }
            },
            &mut rgba,
            Size::new(width, height),
            (region.x0, region.y0),
        );
        if let Some((glass, px, py)) = missing.get() {
            return Err(Error::MissingNested { glass, px, py });
        }
    }

    Picture::new(region, rgba)
}

/// Stores one coherent reader-lattice picture from a per-texel evaluator.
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

/// Filters one complete backdrop picture in its reader/device lattice.
#[cfg(test)]
pub(crate) fn filter(
    picture: &Picture,
    frost: &crate::Frost,
    scale: f32,
) -> Result<Picture, Error> {
    filter_region_at_mirror(
        picture,
        frost,
        scale,
        (i64::from(picture.region.x0), i64::from(picture.region.y0)),
        picture.region,
        None,
    )
}

/// Filters the backdrop input over only the semantic Reader output region.
pub(crate) fn filter_region_at_mirror(
    picture: &Picture,
    frost: &crate::Frost,
    scale: f32,
    anchor: (i64, i64),
    output: Tile,
    mirror: Option<Tile>,
) -> Result<Picture, Error> {
    use crate::effect::TexelRect;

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
    mirror: Option<Tile>,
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
        return filter_region_at_mirror(picture, frost, scale, anchor, pane, mirror);
    }
    debug_assert!(mirror.is_none());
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

/// Runs an authored CSS filter over one intentionally stored C picture, with an
/// optional single-channel alpha mask multiplied into the filtered output.
pub(crate) fn filter_job_masked(
    picture: &Picture,
    job: &crate::effect::FilterJob,
    alpha_mask: Option<crate::effect::AlphaMaskSlice<'_>>,
) -> Result<Picture, Error> {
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
    let mut rgba =
        crate::effect::run_software_masked(&bgra, Size::new(width, height), job, alpha_mask);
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
    use iced_animate::filter::FilterList;
    use iced_animate::transform::Matrix3d;

    use super::*;

    #[test]
    fn exclusion_omits_every_split_piece_of_one_plane() {
        let cache = crate::TextureCache::new();
        let left = ContextPlane::new(
            cache.clone(),
            Rectangle::new(Point::new(0.0, 0.0), Size::new(1.0, 1.0)),
            Rectangle::new(Point::new(0.0, 0.0), Size::new(1.0, 1.0)),
            Matrix3d::IDENTITY,
        );
        let right = ContextPlane::new(
            cache.clone(),
            Rectangle::new(Point::new(1.0, 0.0), Size::new(1.0, 1.0)),
            Rectangle::new(Point::new(1.0, 0.0), Size::new(1.0, 1.0)),
            Matrix3d::IDENTITY,
        );
        let marker = ContextPlane::new(
            cache,
            Rectangle::new(Point::new(0.0, 0.0), Size::new(2.0, 1.0)),
            Rectangle::new(Point::new(0.0, 0.0), Size::new(2.0, 1.0)),
            Matrix3d::IDENTITY,
        );
        let split = Glass {
            identity: 3,
            opacity: 1.0,
            blend: iced_animate::compositing::BlendMode::Normal,
        };
        let pic = backdrop(
            Tile::new(0, 0, 2, 1),
            &[left, right, marker],
            &[Some(split), Some(split), None],
            Affine::IDENTITY,
            2,
            &GlassSet::one(3),
            &|_, _, _| panic!("excluded plane must not be sampled"),
            &|_, _, _| panic!("excluded plane must not read nested"),
            &|_, _| [7, 11, 13, 17],
            &mut iced_animate::transform::scene::Budget::default(),
        )
        .unwrap();
        assert_eq!(pic.sample(0, 0), Some([7, 11, 13, 17]));
        assert_eq!(pic.sample(1, 0), Some([7, 11, 13, 17]));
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
                corners: iced_animate::Corners::ZERO,
                filter: FilterList::none(),
            },
            1.0,
        )
        .unwrap();
        let centre = filtered.sample(0, 0).unwrap();
        let left = filtered.sample(-1, 0).unwrap();
        let right = filtered.sample(1, 0).unwrap();
        assert!(centre[3] > 0);
        assert_eq!(left, right);
        assert!(left[3] > 0);
    }
}
