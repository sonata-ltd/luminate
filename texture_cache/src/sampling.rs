//! Storage windows of one semantic draw share its pixel-centre read.

use crate::read::{Map64, ReadMap};
use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Point, Rectangle, Size};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) fn fresh_family() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .expect("sample family identity space exhausted")
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SourceFrame {
    pub(crate) origin: Point,
    pub(crate) transform: Matrix3d,
}

impl PartialEq for SourceFrame {
    fn eq(&self, other: &Self) -> bool {
        self.origin.x.to_bits() == other.origin.x.to_bits()
            && self.origin.y.to_bits() == other.origin.y.to_bits()
            && self.transform.to_array().map(f32::to_bits)
                == other.transform.to_array().map(f32::to_bits)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SourceGrid {
    /// The recorded origin in this plane's geometry coordinates.
    /// A rebased plane retains the original recording frame in `frame`.
    pub(crate) origin: Point,
    pub(crate) scale: f32,
    pub(crate) offset: (i32, i32),
    // Original sampling frame when coverage is rebased for distant geometry.
    pub(crate) frame: Option<SourceFrame>,
}

impl PartialEq for SourceGrid {
    fn eq(&self, other: &Self) -> bool {
        self.origin == other.origin
            && self.scale == other.scale
            && self.offset == other.offset
            && self.frame == other.frame
    }
}

impl SourceGrid {
    pub(crate) fn rebased(self, transform: Matrix3d, shift: Point) -> Option<Self> {
        if self.frame.is_some() {
            return None;
        }
        let axis = |origin: f32, shift: f32| {
            let exact = f64::from(origin) - f64::from(shift);
            let local = exact as f32;
            (local.is_finite() && f64::from(local) == exact).then_some(local)
        };
        Some(Self {
            origin: Point::new(axis(self.origin.x, shift.x)?, axis(self.origin.y, shift.y)?),
            frame: Some(SourceFrame {
                origin: self.origin,
                transform,
            }),
            ..self
        })
    }

    pub(crate) fn carry(&mut self, map: Matrix3d) {
        if let Some(frame) = &mut self.frame {
            frame.transform = map * frame.transform;
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct WindowRead {
    pub(crate) read: ReadMap,
    pub(crate) grid: (f32, f32),
    pub(crate) offset: (i64, i64),
    /// Original shading box in the canonical grid, independent of storage.
    pub(crate) domain: (i64, i64),
    /// Half-open owned interval in the same texel grid as `read`.
    pub(crate) owned: [f32; 4],
}

fn sampling_frame(plane: &crate::ContextPlane) -> (Matrix3d, Rectangle) {
    let frame = plane
        .sample_grid
        .and_then(|grid| grid.frame.map(|frame| (grid, frame)));
    frame.map_or((plane.transform, plane.shape()), |(grid, frame)| {
        let shape = plane.shape();
        let shift = (
            f64::from(frame.origin.x) - f64::from(grid.origin.x),
            f64::from(frame.origin.y) - f64::from(grid.origin.y),
        );
        (
            frame.transform,
            Rectangle {
                x: (f64::from(shape.x) + shift.0) as f32,
                y: (f64::from(shape.y) + shift.1) as f32,
                ..shape
            },
        )
    })
}

struct ClippedDomain {
    grid: (f32, f32),
    domain: (i64, i64),
    owned: [f32; 4],
}

fn apply_source_clip(
    plane: &crate::ContextPlane,
    grid: (f32, f32),
    domain: (i64, i64),
    has_sample_owned: bool,
    owned: [f32; 4],
) -> Option<ClippedDomain> {
    if plane.mip_window.is_none()
        && plane.sample_grid.is_none()
        && let Some([cx0, cy0, cx1, cy1]) = plane
            .snapshot
            .as_ref()
            .and_then(crate::snapshot::Sampling::source_clip_texels)
    {
        if cx1 <= cx0 || cy1 <= cy0 {
            return None;
        }
        let clipped_owned = if has_sample_owned {
            owned
        } else {
            [cx0 as f32, cy0 as f32, cx1 as f32, cy1 as f32]
        };
        return Some(ClippedDomain {
            grid: ((cx1 - cx0) as f32, (cy1 - cy0) as f32),
            domain: (i64::from(cx0), i64::from(cy0)),
            owned: clipped_owned,
        });
    }
    let default_owned = if has_sample_owned {
        owned
    } else {
        [
            domain.0 as f32,
            domain.1 as f32,
            domain.0 as f32 + grid.0,
            domain.1 as f32 + grid.1,
        ]
    };
    Some(ClippedDomain {
        grid,
        domain,
        owned: default_owned,
    })
}

impl WindowRead {
    pub(crate) fn new(
        plane: &crate::ContextPlane,
        to_device: Affine,
        texture: Size<u32>,
    ) -> Option<Self> {
        if let Some(read) = plane.sample_read {
            return Some(Self {
                read,
                grid: (texture.width as f32, texture.height as f32),
                offset: (0, 0),
                domain: (0, 0),
                owned: [0.0, 0.0, texture.width as f32, texture.height as f32],
            });
        }
        let layer = plane.layer();
        let [x, y, w, h] = if let Some(((ox, oy), level_size)) = plane.mip_window {
            [
                ox as f32,
                oy as f32,
                level_size.width as f32,
                level_size.height as f32,
            ]
        } else {
            plane.window.map_or(
                [0.0, 0.0, texture.width as f32, texture.height as f32],
                |(whole, scale)| crate::geometry::tile_window(plane.bounds, whole, scale),
            )
        };
        let (transform, near_domain) = sampling_frame(plane);
        let map = Map64::from_affine(to_device).then_after(Map64::from_plane(transform));
        let near = near_w(&transform.to_array(), near_domain)?;
        let (read, offset, domain) = match plane.sample_grid {
            Some(source) => {
                let read = ReadMap::with_near_plane(
                    map,
                    Rectangle::new(
                        source.frame.map_or(source.origin, |frame| frame.origin),
                        Size::new(1., 1.),
                    ),
                    (source.scale, source.scale),
                    near,
                )?;
                let offset = (i64::from(source.offset.0), i64::from(source.offset.1));
                assert!(
                    x.is_finite()
                        && y.is_finite()
                        && x.abs() < i64::MAX as f32
                        && y.abs() < i64::MAX as f32,
                    "source window offset is outside integer address range"
                );
                (
                    read,
                    offset,
                    (
                        offset
                            .0
                            .checked_sub(x as i64)
                            .expect("source domain address overflow"),
                        offset
                            .1
                            .checked_sub(y as i64)
                            .expect("source domain address overflow"),
                    ),
                )
            }
            None => (
                ReadMap::with_near_plane(map, layer, (w, h), near)?,
                (x as i64, y as i64),
                (0, 0),
            ),
        };
        let owned = plane.sample_owned.map_or([0.0, 0.0, w, h], |edges| {
            if let Some(source) = plane.sample_grid {
                return [
                    (edges[0] - source.origin.x) * source.scale,
                    (edges[1] - source.origin.y) * source.scale,
                    (edges[2] - source.origin.x) * source.scale,
                    (edges[3] - source.origin.y) * source.scale,
                ];
            }
            let scale = (w / layer.width, h / layer.height);
            [
                (edges[0] - layer.x) * scale.0 + domain.0 as f32,
                (edges[1] - layer.y) * scale.1 + domain.1 as f32,
                (edges[2] - layer.x) * scale.0 + domain.0 as f32,
                (edges[3] - layer.y) * scale.1 + domain.1 as f32,
            ]
        });
        let clipped =
            apply_source_clip(plane, (w, h), domain, plane.sample_owned.is_some(), owned)?;
        Some(Self {
            read,
            grid: clipped.grid,
            offset,
            domain: clipped.domain,
            owned: clipped.owned,
        })
    }

    #[cfg(any(feature = "tiny-skia", test))]
    pub(crate) fn point(&self, pixel: (i64, i64), snap: bool) -> Option<(f32, f32)> {
        let (x, y) = self.read.eval(pixel)?;
        let clamp = |value: f32, origin: i64, extent: f32| {
            let lo = origin as f32;
            let hi = lo + extent;
            let value = value.clamp(lo, hi);
            if snap && value >= hi && extent > 0.0 {
                hi.next_down()
            } else {
                value
            }
        };
        Some((
            clamp(x, self.domain.0, self.grid.0),
            clamp(y, self.domain.1, self.grid.1),
        ))
    }

    #[cfg(any(feature = "tiny-skia", test))]
    pub(crate) fn owns(&self, pixel: (i64, i64)) -> bool {
        let Some((x, y)) = self.point(pixel, false) else {
            return false;
        };
        let [left, top, right, bottom] = self.owned;
        let inside = |v, lo: f32, hi: f32, origin: i64, extent| {
            let first = origin as f32;
            let last = first + extent;
            v >= lo.max(first) && (v < hi || (v == last && hi >= last))
        };
        inside(x, left, right, self.domain.0, self.grid.0)
            && inside(y, top, bottom, self.domain.1, self.grid.1)
    }
}

/// Like [`owner`], but allows sparse sample families (such as region-bounded
/// or budget-capped named snapshots) where a point inside the logical source
/// extent has no retained part; returns `None` instead of panicking.
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) fn owner_if_retained(
    index: usize,
    pixel: (i64, i64),
    family: impl Fn(usize) -> u64,
    read: impl Fn(usize) -> Option<WindowRead>,
    count: usize,
) -> Option<usize> {
    let id = family(index);
    if id == 0 {
        return Some(index);
    }
    (0..count).find(|&candidate| {
        family(candidate) == id && read(candidate).is_some_and(|r| r.owns(pixel))
    })
}

/// The unique owning storage window, independent of clipping/paint order.
/// Repeated geometric pieces of that same window are interchangeable.
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) fn owner(
    index: usize,
    pixel: (i64, i64),
    family: impl Fn(usize) -> u64,
    read: impl Fn(usize) -> Option<WindowRead>,
    count: usize,
) -> Option<usize> {
    let id = family(index);
    let found = owner_if_retained(index, pixel, family, &read, count);
    // `owns` and `point` round alike, so a pixel a window reads has an
    // owner; if they ever disagree the pixel draws nothing (`None`).
    if id != 0 {
        debug_assert!(
            found.is_some() || read(index).is_none_or(|r| r.point(pixel, false).is_none()),
            "sample family {id} has no retained centre owner at {pixel:?}"
        );
    }
    found
}

/// Near-plane `w` threshold for a plane transform over `domain`, matching
/// `ReadMap::with_near_domain`: `1e-6 * max_corner_w`.
pub(crate) fn near_w(m: &[f32; 16], domain: Rectangle) -> Option<f64> {
    if !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    let x1 = domain.x + domain.width;
    let y1 = domain.y + domain.height;
    let corners = [
        (domain.x, domain.y),
        (x1, domain.y),
        (x1, y1),
        (domain.x, y1),
    ];
    let mut largest = 0.0_f64;
    for (x, y) in corners {
        let w = f64::from(m[3]) * f64::from(x) + f64::from(m[7]) * f64::from(y) + f64::from(m[15]);
        if !w.is_finite() {
            return None;
        }
        largest = largest.max(w);
    }
    (largest > 0.0).then_some(1.0e-6 * largest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_animate::transform::Matrix3d;
    use iced_core::{Point, Rectangle};

    #[test]
    fn canonical_unit_grid_keeps_the_actual_shape_near_domain() {
        let matrix = Matrix3d::new([
            203_192.,
            40960.,
            0.,
            4096.,
            0.,
            2.,
            0.,
            0.,
            0.,
            0.,
            1.,
            0.,
            -1_219_120.,
            -245_772.,
            0.,
            -24576.,
        ]);
        let whole = Rectangle::with_size(Size::new(262., 260.));
        let mut plane = crate::ContextPlane::new(crate::TextureCache::new(), whole, whole, matrix);
        let ordinary = WindowRead::new(&plane, Affine::IDENTITY, Size::new(262, 260)).unwrap();
        plane.sample_grid = Some(SourceGrid {
            origin: Point::ORIGIN,
            scale: 1.,
            offset: (0, 0),
            frame: None,
        });
        let canonical = WindowRead::new(&plane, Affine::IDENTITY, Size::new(262, 260)).unwrap();
        assert_eq!(ordinary.read.eval((80, 10)), canonical.read.eval((80, 10)));
        let mut piece = plane.clone();
        piece.bounds = Rectangle::new(Point::new(4., 4.), Size::new(8., 8.));
        piece.content = piece.bounds;
        piece.shape = Some(whole);
        piece.window = Some((whole, 1.));
        piece.sample_grid = Some(SourceGrid {
            origin: Point::ORIGIN,
            scale: 1.,
            offset: (4, 4),
            frame: None,
        });
        let tiled = WindowRead::new(&piece, Affine::IDENTITY, Size::new(8, 8)).unwrap();
        assert_eq!(canonical.read, tiled.read);
        assert_eq!(canonical.read.eval((80, 10)), tiled.read.eval((80, 10)));
    }

    #[test]
    #[cfg(feature = "tiny-skia")]
    fn signed_storage_offsets_are_subtracted_from_integer_taps() {
        let bytes: Vec<u8> = (0..32_u8)
            .flat_map(|i| [i * 7, i * 3, i * 5, 255])
            .collect();
        let texels = crate::resample::Texels {
            bytes: &bytes,
            size: Size::new(8, 4),
        };
        for kernel in [
            crate::resample::Kernel::Nearest,
            crate::resample::Kernel::Bilinear,
            crate::resample::Kernel::CatmullRom,
        ] {
            let expected = texels.sample_domain(kernel, 3.625, 1.375, (0, 0), (8., 4.), (0, 0));
            for offset in [
                (-1_000_000, 1_000_000),
                (1_000_000, -1_000_000),
                (-2_000_000, -2_000_000),
            ] {
                assert_eq!(
                    texels.sample_domain(
                        kernel,
                        offset.0 as f32 + 3.625,
                        offset.1 as f32 + 1.375,
                        offset,
                        (8., 4.),
                        offset
                    ),
                    expected
                );
            }
        }
    }

    #[test]
    #[cfg(feature = "tiny-skia")]
    fn authored_grid_phase_ignores_large_allocation_extents() {
        let bounds = Rectangle::with_size(Size::new(8., 4.));
        let bytes: Vec<u8> = (0..32_u8)
            .flat_map(|i| [i * 7, i * 3, i * 5, 255])
            .collect();
        let texels = crate::resample::Texels {
            bytes: &bytes,
            size: Size::new(8, 4),
        };
        for transform in [
            Matrix3d::with_translation(2.375, 3.625, 0.) * Matrix3d::with_scale(1.5, 1.5, 1.),
            Matrix3d::with_translation(2.375, 3.625, 0.)
                * Matrix3d::with_perspective(Some(40.))
                * Matrix3d::with_rotation_y(iced_core::Degrees(27.)),
        ] {
            let mut original =
                crate::ContextPlane::new(crate::TextureCache::new(), bounds, bounds, transform);
            original.sample_grid = Some(SourceGrid {
                origin: Point::ORIGIN,
                scale: 1.,
                offset: (0, 0),
                frame: None,
            });
            let reference = WindowRead::new(&original, Affine::IDENTITY, texels.size).unwrap();
            for (left, top) in [
                (-17., -41.),
                (-1_000_000., -700_000.),
                (-700_000., -1_000_000.),
            ] {
                let mut allocated = original.clone();
                allocated.window = Some((
                    Rectangle::new(Point::new(left, top), Size::new(8. - left, 4. - top)),
                    1.,
                ));
                let read = WindowRead::new(&allocated, Affine::IDENTITY, texels.size).unwrap();
                for pixel in [(4, 4), (6, 5), (8, 5)] {
                    let point = reference.read.eval(pixel).unwrap();
                    assert_eq!(read.read.eval(pixel), Some(point));
                    for kernel in [
                        crate::resample::Kernel::Nearest,
                        crate::resample::Kernel::Bilinear,
                        crate::resample::Kernel::CatmullRom,
                    ] {
                        // These centres are inside the recorded texture;
                        // changing its allocation domain changes no tap.
                        if point.0 >= 0.5 && point.0 <= 7.5 && point.1 >= 0.5 && point.1 <= 3.5 {
                            assert_eq!(
                                texels.sample_domain(
                                    kernel,
                                    point.0,
                                    point.1,
                                    read.offset,
                                    read.grid,
                                    read.domain
                                ),
                                texels.sample_domain(
                                    kernel,
                                    point.0,
                                    point.1,
                                    reference.offset,
                                    reference.grid,
                                    reference.domain
                                )
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn half_open_owner_has_no_epsilon_and_includes_original_outer_edge() {
        let whole = Rectangle::with_size(Size::new(8., 2.));
        let mut left =
            crate::ContextPlane::new(crate::TextureCache::new(), whole, whole, Matrix3d::IDENTITY);
        left.window = Some((whole, 1.));
        let mut right = left.clone();
        for edge in [
            f32::from_bits(2.5_f32.to_bits() - 1),
            2.5,
            f32::from_bits(2.5_f32.to_bits() + 1),
        ] {
            left.sample_owned = Some([0., 0., edge, 2.]);
            right.sample_owned = Some([edge, 0., 8., 2.]);
            let reads = [
                WindowRead::new(&left, Affine::IDENTITY, Size::new(8, 2)).unwrap(),
                WindowRead::new(&right, Affine::IDENTITY, Size::new(8, 2)).unwrap(),
            ];
            let want = usize::from(edge <= 2.5);
            for order in [[0, 1], [1, 0]] {
                let result = owner(0, (2, 0), |_| 41, |i| Some(reads[order[i]]), 2).unwrap();
                assert_eq!(order[result], want, "edge {edge:?}, order {order:?}");
            }
            assert!(
                reads[1].owns((100, 0)),
                "outer-edge clamp retains last owner"
            );
            assert!(
                reads[0].owns((-100, 0)),
                "near-edge clamp retains first owner"
            );
        }
    }

    #[test]
    fn window_read_preserves_whole_read_bits_at_fractional_phase_and_perspective() {
        let whole = Rectangle::new(Point::new(-3.25, -1.5), Size::new(32., 16.));
        for transform in [
            Matrix3d::with_translation(0.375, 0.625, 0.),
            Matrix3d::with_perspective(Some(70.))
                * Matrix3d::with_rotation_y(iced_core::Degrees(27.)),
        ] {
            let mut plane =
                crate::ContextPlane::new(crate::TextureCache::new(), whole, whole, transform);
            plane.window = Some((whole, 1.25));
            let mut window = plane.clone();
            window.bounds = Rectangle::new(Point::new(whole.x + 8., whole.y), Size::new(16., 16.));
            let a =
                WindowRead::new(&plane, Affine::with_scale(1.25, 1.25), Size::new(40, 20)).unwrap();
            let b = WindowRead::new(&window, Affine::with_scale(1.25, 1.25), Size::new(20, 20))
                .unwrap();
            for y in -4..24 {
                for x in -8..48 {
                    assert_eq!(a.read.eval((x, y)), b.read.eval((x, y)));
                    for snap in [false, true] {
                        assert_eq!(a.point((x, y), snap), b.point((x, y), snap));
                    }
                }
            }
        }
    }

    #[test]
    fn owned_edges_use_the_canonical_extent_origin_and_logical_units() {
        use iced_core::{Point, Rectangle};

        // A stored part was published from an extent whose origin was
        // nonzero (and may be negative). Its canonical named-reader plane
        // starts at zero, so publication normalises the owned rectangle by
        // the extent origin but does not multiply it by the source scale.
        let extent = Rectangle::new(Point::new(-7.25, 3.5), Size::new(12., 4.));
        let scale = 1.25;
        let whole = Rectangle::with_size(extent.size());
        let mut left = crate::ContextPlane::new(
            crate::TextureCache::new(),
            Rectangle::new(Point::new(-1.6, 0.), Size::new(8., 4.)),
            whole,
            Matrix3d::IDENTITY,
        );
        left.window = Some((whole, scale));
        left.sample_family = 73;
        left.sample_owned = Some([0., 0., 6.4, 4.]);
        let mut right = left.clone();
        right.bounds = Rectangle::new(Point::new(4.8, 0.), Size::new(8., 4.));
        right.sample_owned = Some([6.4, 0., 12., 4.]);
        let reads = [
            WindowRead::new(&left, Affine::IDENTITY, Size::new(12, 5)).unwrap(),
            WindowRead::new(&right, Affine::IDENTITY, Size::new(11, 5)).unwrap(),
        ];

        assert_eq!(reads[0].owned, [0., 0., 8., 5.]);
        assert_eq!(reads[1].owned, [8., 0., 15., 5.]);
        // The ownership edge is source-local 6.4, hence device 6.4 under
        // this identity placement. Pixel centres 5.5 and 6.5 lie on its
        // two sides; the source's 1.25 texels/unit map sends them to 6.875
        // and 8.125 in the canonical 15-texel grid.
        assert_eq!(reads[0].point((5, 2), false), Some((6.875, 3.125)));
        assert_eq!(reads[1].point((6, 2), false), Some((8.125, 3.125)));
        assert_eq!(owner(0, (5, 2), |_| 73, |i| Some(reads[i]), 2), Some(0));
        assert_eq!(owner(0, (6, 2), |_| 73, |i| Some(reads[i]), 2), Some(1));
    }

    fn far_rebased_pair() -> (crate::ContextPlane, crate::ContextPlane) {
        let authored = Matrix3d::from(Affine::new(0.3, 0., 0., 0.3, 10., 10.));
        let near_bounds = Rectangle::new(Point::new(-58., -10.), Size::new(188., 100.));
        let mut near = crate::ContextPlane::new(
            crate::TextureCache::new(),
            near_bounds,
            near_bounds,
            authored,
        );
        near.shape = Some(Rectangle::new(Point::new(-41.72, -2.), Size::new(14., 14.)));
        near.window = Some((
            Rectangle::new(Point::new(-50., -2.), Size::new(171., 84.)),
            0.5,
        ));
        near.sample_grid = Some(SourceGrid {
            origin: Point::new(-2., -2.),
            scale: 0.5,
            offset: (-28, -4),
            frame: None,
        });
        let far_bounds = Rectangle::with_size(Size::new(140., 100.));
        let mut far = crate::ContextPlane::new(
            near.cache.clone(),
            far_bounds,
            far_bounds,
            Matrix3d::from(Affine::new(0.3, 0., 0., 0.3, 7., 7.)),
        );
        far.shape = Some(Rectangle::new(Point::new(8., 8.), Size::new(123., 14.)));
        far.window = Some((
            Rectangle::new(Point::new(-4096., 8.), Size::new(4227., 84.)),
            0.5,
        ));
        far.sample_grid = Some(
            SourceGrid {
                origin: Point::new(-2., -2.),
                scale: 0.5,
                offset: (-4, -4),
                frame: None,
            }
            .rebased(authored, Point::new(-10., -10.))
            .unwrap(),
        );
        (near, far)
    }

    #[test]
    fn distant_visibility_rebase_keeps_authored_read_bits() {
        let (near, far) = far_rebased_pair();
        let expected = WindowRead::new(&near, Affine::IDENTITY, Size::new(94, 50)).unwrap();
        let actual = WindowRead::new(&far, Affine::IDENTITY, Size::new(70, 50)).unwrap();
        assert_eq!(expected.read, actual.read);
        assert_ne!(expected.offset, actual.offset);
        assert_ne!(expected.domain, actual.domain);
        for pixel in [(13, 10), (43, 10), (14, 13)] {
            assert_eq!(expected.read.eval(pixel), actual.read.eval(pixel));
        }
        let mut old = far;
        old.sample_grid = None;
        let old = WindowRead::new(&old, Affine::IDENTITY, Size::new(70, 50)).unwrap();
        assert_ne!(expected.read.eval((13, 10)), old.read.eval((13, 10)));
    }

    #[test]
    fn distant_sampling_frame_follows_plane_and_pending_run_scope_carry() {
        let (near, far) = far_rebased_pair();
        let map = Affine::with_translation(iced_core::Vector::new(3., 4.));
        let mut direct_near = near.clone();
        let mut direct_far = far.clone();
        direct_near.carry(Matrix3d::from(map));
        direct_far.carry(Matrix3d::from(map));
        let expected = WindowRead::new(&direct_near, Affine::IDENTITY, Size::new(94, 50)).unwrap();
        let actual = WindowRead::new(&direct_far, Affine::IDENTITY, Size::new(70, 50)).unwrap();
        assert_eq!(expected.read, actual.read);
        let mut pending = crate::glass_graph::PendingRun::default();
        for plane in [near, far] {
            pending.push(
                crate::glass_graph::RunElement { plane, block: 0 },
                Rectangle::new(Point::new(-100., -100.), Size::new(300., 300.)),
                map,
            );
        }
        let run = pending
            .take(Affine::IDENTITY, crate::TextureCache::new())
            .unwrap();
        assert_eq!(run.elements.len(), 2);
        for (element, size) in run
            .elements
            .iter()
            .zip([Size::new(94, 50), Size::new(70, 50)])
        {
            let read = WindowRead::new(&element.plane, Affine::IDENTITY, size).unwrap();
            assert_eq!(expected.read, read.read);
        }
    }

    #[test]
    #[cfg(feature = "tiny-skia")]
    fn distant_rebased_native_bilinear_taps_match_the_near_grid_exactly() {
        let (near, far) = far_rebased_pair();
        let reference = WindowRead::new(&near, Affine::IDENTITY, Size::new(94, 50)).unwrap();
        let moved = WindowRead::new(&far, Affine::IDENTITY, Size::new(70, 50)).unwrap();
        let native = |size: Size<u32>, offset: (i64, i64)| -> Vec<u8> {
            (0..size.height)
                .flat_map(|y| {
                    (0..size.width).flat_map(move |x| {
                        let red = (i64::from(x) + offset.0).rem_euclid(2) as u8 * 255;
                        let green = (i64::from(y) + offset.1).rem_euclid(2) as u8 * 255;
                        [red, green, 239, 255]
                    })
                })
                .collect()
        };
        let a = native(Size::new(94, 50), reference.offset);
        let b = native(Size::new(70, 50), moved.offset);
        for pixel in [(13, 10), (43, 10), (14, 13)] {
            let sample = |read: WindowRead, bytes: &[u8], size| {
                let point = read.read.eval(pixel).unwrap();
                crate::resample::Texels { bytes, size }.sample_domain(
                    crate::resample::Kernel::Bilinear,
                    point.0,
                    point.1,
                    read.offset,
                    read.grid,
                    read.domain,
                )
            };
            assert_eq!(
                sample(reference, &a, Size::new(94, 50)),
                sample(moved, &b, Size::new(70, 50))
            );
        }
    }
    #[test]
    #[cfg(feature = "wgpu")]
    fn distant_rebased_gpu_uniform_preserves_the_near_read() {
        let (near, far) = far_rebased_pair();
        let near =
            crate::context_gpu::canonical_role_params(&near, Affine::IDENTITY, Size::new(94, 50))
                .unwrap()
                .source_read();
        let far =
            crate::context_gpu::canonical_role_params(&far, Affine::IDENTITY, Size::new(70, 50))
                .unwrap()
                .source_read();
        assert_eq!(near, far);
        assert_eq!(near.eval((13, 10)), far.eval((13, 10)));
    }

    #[test]
    fn source_frame_rebase_requires_exact_local_origin_and_is_not_repeated() {
        let grid = SourceGrid {
            origin: Point::new(1., 1.),
            scale: 0.5,
            offset: (0, 0),
            frame: None,
        };
        assert!(
            grid.rebased(Matrix3d::IDENTITY, Point::new(16_777_216., 0.))
                .is_some()
        );
        assert!(
            grid.rebased(Matrix3d::IDENTITY, Point::new(-16_777_216., 0.))
                .is_none()
        );
        let rebased = grid
            .rebased(Matrix3d::IDENTITY, Point::new(-10., -10.))
            .unwrap();
        assert!(rebased.rebased(Matrix3d::IDENTITY, Point::ORIGIN).is_none());
        assert_ne!(grid, rebased);
    }
    #[test]
    fn retained_sampling_frame_equality_preserves_exact_operand_bits() {
        let frame = SourceFrame {
            origin: Point::ORIGIN,
            transform: Matrix3d::IDENTITY,
        };
        let mut changed = frame;
        changed.origin.x = -0.0;
        assert_ne!(frame, changed);
        let mut matrix = frame.transform.to_array();
        matrix[1] = -0.0;
        changed = SourceFrame {
            transform: Matrix3d::new(matrix),
            ..frame
        };
        assert_ne!(frame, changed);
        assert_eq!(frame, frame);
    }
}
