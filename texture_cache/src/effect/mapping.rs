//! Public reader-to-source mappings and publisher identities (D15/D21).

use iced_animate::transform::{Affine, Homography};
use iced_core::{Point, Rectangle, Vector, window};

/// Where a named source lies under a reader.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum SourceMapping {
    /// Where the source's own window drew it.
    ///
    /// This is window-anchored by definition. It is valid only when the
    /// source and reader use the same renderer; a foreign source needs an
    /// explicit mapping instead of a guessed placement.
    #[default]
    AsDrawn,
    /// An explicit application-supplied map.
    Explicit(Mapping),
    /// A translation through application-supplied physical client origins.
    ///
    /// This is window-anchored by definition.
    Desktop(DesktopOrigins),
}

impl From<Mapping> for SourceMapping {
    fn from(mapping: Mapping) -> Self {
        Self::Explicit(mapping)
    }
}

/// The coordinate space in which an explicit source mapping is authored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Anchor {
    /// The reader pane's local coordinates.
    #[default]
    Pane,
    /// The reader window's logical coordinates.
    Window,
}

/// An explicit map from reader coordinates to source coordinates.
///
/// `source_clip` cuts the input before filtering. `destination_clip` is a
/// separate output crop in the anchor's coordinates; in particular,
/// [`Fit::Cover`] uses it to keep the result inside its destination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mapping {
    anchor: Anchor,
    reader_to_source: Homography,
    source_clip: Option<Rectangle>,
    destination_clip: Option<Rectangle>,
}

impl SourceMapping {
    pub(crate) fn hash_canonical(&self, hasher: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        match self {
            Self::AsDrawn => 0_u8.hash(hasher),
            Self::Explicit(mapping) => {
                1_u8.hash(hasher);
                mapping.hash_canonical(hasher);
            }
            Self::Desktop(origins) => {
                2_u8.hash(hasher);
                crate::node::hash_point(origins.source, hasher);
                crate::node::hash_point(origins.reader, hasher);
            }
        }
    }
}

impl Mapping {
    pub(crate) fn hash_canonical(&self, hasher: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        (self.anchor as u8).hash(hasher);
        crate::node::hash_homography(self.reader_to_source, hasher);
        crate::node::hash_opt_rect(self.source_clip, hasher);
        crate::node::hash_opt_rect(self.destination_clip, hasher);
    }

    /// The source and reader origins coincide.
    #[must_use]
    pub const fn at_origin() -> Self {
        Self {
            anchor: Anchor::Pane,
            reader_to_source: Homography::IDENTITY,
            source_clip: None,
            destination_clip: None,
        }
    }

    /// Places source `(0, 0)` at `offset` in the reader.
    ///
    /// A non-finite offset is retained as invalid authored input. A reader
    /// reports it and draws transparently; it is never guessed or clamped.
    #[must_use]
    pub fn with_translation(offset: Vector) -> Self {
        Self {
            reader_to_source: Homography::from(Affine::new(
                1.0, 0.0, 0.0, 1.0, -offset.x, -offset.y,
            )),
            ..Self::at_origin()
        }
    }

    /// A finite, invertible reader-to-source map.
    #[must_use]
    pub fn new(reader_to_source: Homography) -> Option<Self> {
        reader_to_source.inverse().map(|_| Self {
            reader_to_source,
            ..Self::at_origin()
        })
    }

    /// Maps `source` into `destination` with `fit` and `align`.
    ///
    /// The source rectangle is always the input clip and the destination is
    /// always the output clip. Degenerate or non-finite input returns `None`.
    #[must_use]
    pub fn fit(
        source: Rectangle,
        destination: Rectangle,
        fit: Fit,
        align: FitAlign,
    ) -> Option<Self> {
        if !valid_rect(source) || !valid_rect(destination) {
            return None;
        }
        let (source_width, source_height) = (f64::from(source.width), f64::from(source.height));
        let (destination_width, destination_height) =
            (f64::from(destination.width), f64::from(destination.height));
        let (reader_per_source_x, reader_per_source_y) = match fit {
            Fit::Fill => (
                destination_width / source_width,
                destination_height / source_height,
            ),
            Fit::Contain => {
                let scale =
                    (destination_width / source_width).min(destination_height / source_height);
                (scale, scale)
            }
            Fit::Cover => {
                let scale =
                    (destination_width / source_width).max(destination_height / source_height);
                (scale, scale)
            }
        };
        if ![
            reader_per_source_x,
            reader_per_source_y,
            f64::from(align.x),
            f64::from(align.y),
        ]
        .iter()
        .all(|value| value.is_finite())
            || reader_per_source_x <= 0.0
            || reader_per_source_y <= 0.0
        {
            return None;
        }
        let origin_x = f64::from(destination.x)
            + f64::from(align.x) * (destination_width - reader_per_source_x * source_width);
        let origin_y = f64::from(destination.y)
            + f64::from(align.y) * (destination_height - reader_per_source_y * source_height);
        let to_source_x = 1.0 / reader_per_source_x;
        let to_source_y = 1.0 / reader_per_source_y;
        let reader_to_source = Homography::from(Affine::new(
            to_source_x as f32,
            0.0,
            0.0,
            to_source_y as f32,
            (f64::from(source.x) - origin_x * to_source_x) as f32,
            (f64::from(source.y) - origin_y * to_source_y) as f32,
        ));
        Self::new(reader_to_source).map(|mapping| Self {
            source_clip: Some(source),
            destination_clip: Some(destination),
            ..mapping
        })
    }

    /// The coordinate space the map and destination clip use.
    #[must_use]
    pub const fn anchor(&self) -> Anchor {
        self.anchor
    }

    /// Reads the same map in another explicit anchor space.
    #[must_use]
    pub const fn with_anchor(mut self, anchor: Anchor) -> Self {
        self.anchor = anchor;
        self
    }

    /// The map from reader coordinates to source coordinates.
    #[must_use]
    pub const fn reader_to_source(&self) -> Homography {
        self.reader_to_source
    }

    /// The input clip in source coordinates.
    #[must_use]
    pub const fn source_clip(&self) -> Option<Rectangle> {
        self.source_clip
    }

    /// Cuts the source before filtering.
    #[must_use]
    pub const fn with_source_clip(mut self, clip: Rectangle) -> Self {
        self.source_clip = Some(clip);
        self
    }

    /// The output crop in the anchor's reader coordinates.
    #[must_use]
    pub const fn destination_clip(&self) -> Option<Rectangle> {
        self.destination_clip
    }

    /// Crops the filtered result in the anchor's reader coordinates.
    #[must_use]
    pub const fn with_destination_clip(mut self, clip: Rectangle) -> Self {
        self.destination_clip = Some(clip);
        self
    }

    /// Whether the authored map and clips are finite, non-empty and the map
    /// is invertible. Readers use this to reject invalid builder input with a
    /// diagnostic instead of silently accepting it as a valid transparent
    /// source.
    pub(crate) fn is_valid(&self) -> bool {
        self.reader_to_source.inverse().is_some()
            && self.source_clip.is_none_or(valid_rect)
            && self.destination_clip.is_none_or(valid_rect)
    }
}

impl Default for Mapping {
    fn default() -> Self {
        Self::at_origin()
    }
}

/// How a source rectangle is scaled into a destination rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Fit {
    /// Scale each axis independently to fill the destination.
    Fill,
    /// Preserve aspect ratio and keep the whole source visible.
    Contain,
    /// Preserve aspect ratio and cover the whole destination.
    Cover,
}

/// Where a fitted source sits on each axis.
///
/// Zero is the start, `0.5` the centre and one the end. Any finite value is
/// valid; values outside `0..=1` deliberately move the source past an edge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitAlign {
    x: f32,
    y: f32,
}

impl FitAlign {
    /// Align both axes at their start.
    pub const START: Self = Self { x: 0.0, y: 0.0 };
    /// Centre both axes.
    pub const CENTER: Self = Self { x: 0.5, y: 0.5 };
    /// Align both axes at their end.
    pub const END: Self = Self { x: 1.0, y: 1.0 };

    /// A finite alignment.
    #[must_use]
    pub fn new(x: f32, y: f32) -> Option<Self> {
        (x.is_finite() && y.is_finite()).then_some(Self { x, y })
    }

    /// Horizontal alignment.
    #[must_use]
    pub const fn x(&self) -> f32 {
        self.x
    }

    /// Vertical alignment.
    #[must_use]
    pub const fn y(&self) -> f32 {
        self.y
    }
}

impl Default for FitAlign {
    fn default() -> Self {
        Self::CENTER
    }
}

/// The physical client origins of a source window and a reader window.
///
/// Both points use one physical desktop coordinate system: the same origin,
/// axes and one unit per physical pixel. They are client-area origins, where
/// iced draws physical `(0, 0)`, not decorated outer-window origins.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DesktopOrigins {
    /// The source window's physical client origin.
    pub source: Point,
    /// The reader window's physical client origin.
    pub reader: Point,
}

/// An application identity for the renderer publishing a source window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Publisher {
    window: window::Id,
    domain: Option<u64>,
}

impl Publisher {
    /// Names the renderer drawing `id`'s window.
    #[must_use]
    pub const fn window(id: window::Id) -> Self {
        Self {
            window: id,
            domain: None,
        }
    }

    /// The application window identity.
    #[must_use]
    pub const fn id(&self) -> window::Id {
        self.window
    }

    pub(crate) const fn in_domain(window: window::Id, domain: u64) -> Self {
        Self {
            window,
            domain: Some(domain),
        }
    }

    pub(crate) const fn domain(self) -> Option<u64> {
        self.domain
    }
}

fn valid_rect(rect: Rectangle) -> bool {
    [rect.x, rect.y, rect.width, rect.height]
        .iter()
        .all(|value| value.is_finite())
        && rect.width > 0.0
        && rect.height > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mapped(mapping: Mapping, point: Point) -> Point {
        mapping.reader_to_source().map_point(point).unwrap()
    }

    #[test]
    fn fit_has_independent_input_and_output_clips() {
        let source = Rectangle::new(Point::new(20.0, 40.0), iced_core::Size::new(100.0, 50.0));
        let destination = Rectangle::new(Point::new(3.0, 7.0), iced_core::Size::new(60.0, 90.0));
        for fit in [Fit::Fill, Fit::Contain, Fit::Cover] {
            let mapping = Mapping::fit(source, destination, fit, FitAlign::CENTER).unwrap();
            assert_eq!(mapping.source_clip(), Some(source));
            assert_eq!(mapping.destination_clip(), Some(destination));
        }
    }

    #[test]
    fn fit_maps_fill_contain_and_cover_exactly() {
        let source = Rectangle::new(Point::new(10.0, 20.0), iced_core::Size::new(100.0, 50.0));
        let destination =
            Rectangle::new(Point::new(30.0, 40.0), iced_core::Size::new(200.0, 200.0));

        let fill = Mapping::fit(source, destination, Fit::Fill, FitAlign::END).unwrap();
        assert_eq!(mapped(fill, Point::new(30.0, 40.0)), Point::new(10.0, 20.0));
        assert_eq!(
            mapped(fill, Point::new(230.0, 240.0)),
            Point::new(110.0, 70.0)
        );

        let contain = Mapping::fit(source, destination, Fit::Contain, FitAlign::CENTER).unwrap();
        // Scale 2: the source occupies y=90..190 in the destination.
        assert_eq!(
            mapped(contain, Point::new(30.0, 90.0)),
            Point::new(10.0, 20.0)
        );
        assert_eq!(
            mapped(contain, Point::new(230.0, 190.0)),
            Point::new(110.0, 70.0)
        );

        let cover = Mapping::fit(source, destination, Fit::Cover, FitAlign::CENTER).unwrap();
        // Scale 4: the source occupies x=-70..330 and is cropped by destination.
        assert_eq!(
            mapped(cover, Point::new(-70.0, 40.0)),
            Point::new(10.0, 20.0)
        );
        assert_eq!(
            mapped(cover, Point::new(330.0, 240.0)),
            Point::new(110.0, 70.0)
        );
    }

    #[test]
    fn mapping_rejects_degenerate_values_without_changing_anchor_meaning() {
        assert!(Mapping::new(Homography::new([0.0; 9])).is_none());
        assert!(
            Mapping::new(Homography::new([
                f32::NAN,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ]))
            .is_none()
        );
        assert!(
            Mapping::fit(
                Rectangle::new(Point::ORIGIN, iced_core::Size::new(0.0, 2.0)),
                Rectangle::new(Point::ORIGIN, iced_core::Size::new(1.0, 1.0)),
                Fit::Contain,
                FitAlign::CENTER,
            )
            .is_none()
        );
        assert_eq!(Mapping::at_origin().anchor(), Anchor::Pane);
        assert_eq!(
            Mapping::at_origin().with_anchor(Anchor::Window).anchor(),
            Anchor::Window
        );
        assert!(!Mapping::with_translation(Vector::new(f32::INFINITY, 0.0)).is_valid());
        assert!(
            !Mapping::at_origin()
                .with_source_clip(Rectangle::new(Point::ORIGIN, iced_core::Size::ZERO))
                .is_valid()
        );
    }

    #[test]
    fn fit_rejects_finite_ranges_that_cannot_form_an_invertible_f32_map() {
        let source = Rectangle::new(Point::ORIGIN, iced_core::Size::new(f32::MIN_POSITIVE, 1.0));
        let destination = Rectangle::new(Point::ORIGIN, iced_core::Size::new(f32::MAX, 1.0));
        assert!(Mapping::fit(source, destination, Fit::Fill, FitAlign::CENTER).is_none());
    }
}
