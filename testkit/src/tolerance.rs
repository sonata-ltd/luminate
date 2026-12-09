//! The tolerance policy, as named constants and the comparisons that use
//! them. Every pixel assertion in the harnesses states which of these it
//! holds a picture to, and why:
//!
//! | Constant | Levels (8-bit, per channel) | When |
//! |---|---|---|
//! | [`EXACT`] | 0 | CPU arithmetic, and the same pipeline against itself: retained against fresh, tiles against one texture, a split plane against the whole, one backend's frame against the same frame drawn again. |
//! | [`ROUNDING`] | 1 | One 8-bit store of a computed value against the exact value: a value near a half-level may round either way. |
//! | [`GPU_VS_REFERENCE`] | 2 | GPU output against an independent `f64` reference: hardware blending and the sRGB encode round at the adapter's precision, which Vulkan, Metal and GL leave to the implementation. |
//! | [`CROSS_BACKEND`] | 8 | `wgpu` against `tiny-skia` on anti-aliased edges and filtered pixels; exact elsewhere where it is already exact, with at most [`GEOMETRIC_DRIFT_PX`] of drift. |
//! | [`CATEGORY`] | 40 | A categorical check ("which object shows here": red against blue), never a check of blending. |
//!
//! A test whose contract is looser than these (a documented divergence)
//! writes its own [`Tolerance`] with the reason, next to the assertion.
//!
//! The policy itself is written down in `docs/design/tolerances.md`.

use std::fmt;

/// How close two pictures must be: at most `levels` apart in every
/// channel, except at most `outliers` pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tolerance {
    /// The largest difference allowed in one channel, in 8-bit levels.
    pub levels: u8,
    /// How many pixels may exceed `levels`.
    pub outliers: usize,
    /// Why this tolerance: printed with a failure.
    pub reason: &'static str,
}

impl Tolerance {
    /// This tolerance with `outliers` pixels allowed past it.
    pub const fn with_outliers(self, outliers: usize) -> Self {
        Self { outliers, ..self }
    }

    /// This tolerance with another reason.
    pub const fn because(self, reason: &'static str) -> Self {
        Self { reason, ..self }
    }

    /// Whether `a` and `b` (one channel each) are within `levels`.
    pub fn holds(self, a: u8, b: u8) -> bool {
        a.abs_diff(b) <= self.levels
    }

    /// Whether two pixels are within `levels` in every channel.
    pub fn holds_px(self, a: &[u8], b: &[u8]) -> bool {
        a.iter().zip(b).all(|(a, b)| self.holds(*a, *b))
    }
}

/// Same pipeline, or CPU arithmetic: byte for byte.
pub const EXACT: Tolerance = Tolerance {
    levels: 0,
    outliers: 0,
    reason: "same pipeline or CPU arithmetic: exact",
};

/// One 8-bit store of a computed value against the exact value it stores:
/// the two may round a value near a half-level to neighbouring bytes. Within
/// [`GPU_VS_REFERENCE`], for checks that hold to a single store.
pub const ROUNDING: Tolerance = Tolerance {
    levels: 1,
    outliers: 0,
    reason: "one 8-bit store against the exact value: <= 1 level (rounding near a half-level)",
};

/// GPU output against an `f64` reference: hardware blending and the sRGB
/// encode round at an implementation-defined precision.
pub const GPU_VS_REFERENCE: Tolerance = Tolerance {
    levels: 2,
    outliers: 0,
    reason: "GPU against an f64 reference: <= 2 levels (adapter rounding)",
};

/// `wgpu` against `tiny-skia` on anti-aliased edges and filtered pixels.
pub const CROSS_BACKEND: Tolerance = Tolerance {
    levels: 8,
    outliers: 0,
    reason: "wgpu against tiny-skia on AA edges and filtered pixels: <= 8 levels",
};

/// A categorical check: which object shows, not how it blends.
pub const CATEGORY: Tolerance = Tolerance {
    levels: 40,
    outliers: 0,
    reason: "categorical: which object shows here (not a blending check)",
};

/// Geometric drift allowed between backends, in device pixels.
pub const GEOMETRIC_DRIFT_PX: u32 = 1;

/// The pixel at `(x, y)` of an RGBA8 picture `width` pixels wide.
pub fn pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let at = ((y * width + x) * 4) as usize;
    [rgba[at], rgba[at + 1], rgba[at + 2], rgba[at + 3]]
}

/// The colour channels of a pixel.
pub fn rgb(px: [u8; 4]) -> [u8; 3] {
    [px[0], px[1], px[2]]
}

/// How two RGBA8 pictures differ.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Diff {
    /// The largest channel difference.
    pub max: u8,
    /// Pixels with any channel past the tolerance compared against.
    pub over: usize,
    /// The first such pixel, as `(index, got, want)`.
    pub first: Option<(usize, [u8; 4], [u8; 4])>,
}

impl fmt::Display for Diff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "max {} levels, {} px over", self.max, self.over)?;
        if let Some((index, got, want)) = self.first {
            write!(f, ", first at pixel {index}: {got:?} against {want:?}")?;
        }
        Ok(())
    }
}

/// Compares two RGBA8 pictures of the same size under `tolerance`.
pub fn compare(got: &[u8], want: &[u8], tolerance: Tolerance) -> Diff {
    assert_eq!(got.len(), want.len(), "pictures of different sizes");
    let mut diff = Diff::default();
    for (index, (g, w)) in got
        .as_chunks::<4>()
        .0
        .iter()
        .zip(want.as_chunks::<4>().0)
        .enumerate()
    {
        let worst = g
            .iter()
            .zip(w)
            .map(|(g, w)| g.abs_diff(*w))
            .max()
            .unwrap_or(0);
        diff.max = diff.max.max(worst);
        if worst > tolerance.levels {
            diff.over += 1;
            if diff.first.is_none() {
                diff.first = Some((index, [g[0], g[1], g[2], g[3]], [w[0], w[1], w[2], w[3]]));
            }
        }
    }
    diff
}

/// Asserts two RGBA8 pictures are within `tolerance`.
#[track_caller]
pub fn assert_close(got: &[u8], want: &[u8], tolerance: Tolerance, what: &str) {
    let diff = compare(got, want, tolerance);
    assert!(
        diff.over <= tolerance.outliers,
        "{what}: {diff} (allowed: {} levels, {} px over; {})",
        tolerance.levels,
        tolerance.outliers,
        tolerance.reason
    );
}

/// Asserts two pictures are the same, byte for byte ([`EXACT`]).
#[track_caller]
pub fn assert_exact(got: &[u8], want: &[u8], what: &str) {
    if got != want {
        assert_close(got, want, EXACT, what);
        // Same pixels, different lengths or a trailing partial pixel.
        panic!(
            "{what}: the pictures differ ({} against {} bytes)",
            got.len(),
            want.len()
        );
    }
}

/// Asserts the pixel `got` shows the colour `want` ([`CATEGORY`]): which
/// object is there, not how it blends.
#[track_caller]
pub fn assert_category(got: [u8; 3], want: [u8; 3], what: &str) {
    assert!(
        CATEGORY.holds_px(&got, &want),
        "{what}: {got:?} is not {want:?} ({})",
        CATEGORY.reason
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_counts_pixels_past_the_tolerance() {
        let a = [10, 10, 10, 255, 0, 0, 0, 255];
        let b = [12, 10, 10, 255, 8, 0, 0, 255];
        let diff = compare(&a, &b, GPU_VS_REFERENCE);
        assert_eq!((diff.max, diff.over), (8, 1));
        assert_eq!(diff.first, Some((1, [0, 0, 0, 255], [8, 0, 0, 255])));
        assert_close(&a, &b, CROSS_BACKEND, "within 8");
    }

    #[test]
    #[should_panic(expected = "1 px over")]
    fn exact_reports_the_first_difference() {
        assert_exact(&[0, 0, 0, 0], &[1, 0, 0, 0], "one level");
    }
}
