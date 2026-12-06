//! SVG path data (the `d` attribute) into a [`PathData`].

use iced_core::Point;
use svgtypes::{SimplePathSegment, SimplifyingPathParser};

use super::{MAX_PATH_SEGMENTS, PathData, PathError};

impl PathData {
    /// Parses SVG path data, the `d` attribute of a `<path>`.
    ///
    /// Absolute and relative commands, `H`/`V`, the `S`/`T` shorthands and
    /// arcs are all accepted; arcs are turned into cubics on the way in.
    /// Coordinates are read as `f64` and stored as `f32`.
    ///
    /// # Errors
    ///
    /// [`PathError::Syntax`] for data that does not parse,
    /// [`PathError::NonFinite`] for a coordinate that overflows `f32`,
    /// [`PathError::Empty`] for data that draws nothing, and
    /// [`PathError::TooManySegments`] if the path exceeds
    /// [`MAX_PATH_SEGMENTS`] commands or segments.
    pub fn parse(d: &str) -> Result<Self, PathError> {
        let mut builder = Self::builder();
        let mut commands = 0_usize;

        for segment in SimplifyingPathParser::from(d) {
            commands += 1;
            if commands > MAX_PATH_SEGMENTS {
                return Err(PathError::TooManySegments);
            }
            builder = match segment.map_err(|_| PathError::Syntax)? {
                SimplePathSegment::MoveTo { x, y } => builder.move_to(point(x, y)),
                SimplePathSegment::LineTo { x, y } => builder.line_to(point(x, y)),
                SimplePathSegment::Quadratic { x1, y1, x, y } => {
                    builder.quad_to(point(x1, y1), point(x, y))
                }
                SimplePathSegment::CurveTo {
                    x1,
                    y1,
                    x2,
                    y2,
                    x,
                    y,
                } => builder.cubic_to(point(x1, y1), point(x2, y2), point(x, y)),
                SimplePathSegment::ClosePath => builder.close(),
            };
        }

        builder.build()
    }
}

fn point(x: f64, y: f64) -> Point {
    Point::new(x as f32, y as f32)
}

#[cfg(test)]
mod tests {
    use crate::path::{ArcLength, PathData, PathError};

    #[test]
    fn relative_and_absolute_commands_build_the_same_path() {
        let relative = PathData::parse("M10 10 l10 0 l0 10 z").unwrap();
        let absolute = PathData::parse("M10 10 L20 10 L20 20 Z").unwrap();
        assert_eq!(relative, absolute);
    }

    #[test]
    fn shorthands_and_arcs_are_expanded() {
        assert_eq!(
            PathData::parse("M0 0 H10 V10").unwrap(),
            PathData::parse("M0 0 L10 0 L10 10").unwrap()
        );
        assert_eq!(
            PathData::parse("M0 0 Q5 10 10 0 T20 0").unwrap(),
            PathData::parse("M0 0 Q5 10 10 0 Q15 -10 20 0").unwrap()
        );

        let circle = PathData::parse("M10 0 A10 10 0 0 1 -10 0 A10 10 0 0 1 10 0 Z").unwrap();
        let length = ArcLength::new(&circle).length();
        assert!(
            (length - std::f32::consts::TAU * 10.0).abs() < 0.3,
            "{length}"
        );
    }

    #[test]
    fn bad_data_is_an_error_not_a_panic() {
        assert_eq!(PathData::parse("hello"), Err(PathError::Syntax));
        assert_eq!(PathData::parse(""), Err(PathError::Empty));
        assert_eq!(PathData::parse("M0 0 M5 5"), Err(PathError::Empty));
        assert_eq!(PathData::parse("M0 0 L1e39 0"), Err(PathError::NonFinite));
        assert!(PathData::parse("M0 0 L NaN 0").is_err());
    }

    #[test]
    fn pathological_huge_svg_paths_are_rejected_cleanly() {
        use crate::path::MAX_PATH_SEGMENTS;
        use std::fmt::Write as _;

        // Exceeding MAX_PATH_SEGMENTS drawing commands fails early with TooManySegments.
        let mut huge_lines = String::from("M0 0");
        for i in 0..MAX_PATH_SEGMENTS + 10 {
            let _ = write!(huge_lines, " L{} 1", i & 255);
        }
        assert_eq!(
            PathData::parse(&huge_lines),
            Err(PathError::TooManySegments)
        );

        // Exceeding MAX_PATH_SEGMENTS move-only commands also fails early without unbounded work.
        let huge_moves = "M0 0 ".repeat(MAX_PATH_SEGMENTS + 10);
        assert_eq!(
            PathData::parse(&huge_moves),
            Err(PathError::TooManySegments)
        );
    }
}
