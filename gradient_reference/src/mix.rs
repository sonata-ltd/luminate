//! Cross-fades (CSS Images 4 §7.1) as the library DECLARES it renders them
//! (`docs/design/gradient.md`, "Cross-fades" and "Rendering"): the
//! per-pixel sum of the terms' premultiplied values, each weighted by its
//! weight over the sum of the usable weights (finite and positive; the
//! others are left out, and none left paints nothing), BEFORE the single
//! store. Unlike CSS's `cross-fade()`, weights summing below 1 are
//! normalised too (`GradientMix::new`: "their weights normalised to sum
//! to 1").

/// The normalised weights: each usable weight over the usable sum (in
/// `f64`: eight `f32::MAX` weights sum exactly), 0 for the others.
#[must_use]
pub fn normalise(weights: &[f64]) -> Vec<f64> {
    let usable = |w: f64| w.is_finite() && w > 0.0;
    let total: f64 = weights.iter().copied().filter(|&w| usable(w)).sum();
    weights
        .iter()
        .map(|&w| {
            if usable(w) && total > 0.0 {
                w / total
            } else {
                0.0
            }
        })
        .collect()
}

/// A cross-fade's value: `Σ wᵢ·vᵢ` with the weights [`normalise`]d.
#[must_use]
pub fn cross_fade(terms: &[(f64, [f64; 4])]) -> [f64; 4] {
    let weights = normalise(&terms.iter().map(|t| t.0).collect::<Vec<_>>());
    let mut out = [0.0; 4];
    for (w, (_, v)) in weights.iter().zip(terms) {
        for c in 0..4 {
            out[c] += w * v[c];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights() {
        assert_eq!(normalise(&[1.0, 3.0]), [0.25, 0.75]);
        assert_eq!(normalise(&[0.1, 0.1]), [0.5, 0.5]);
        let max = f64::from(f32::MAX);
        assert_eq!(normalise(&[max, max]), [0.5, 0.5]);
        assert_eq!(normalise(&[-1.0, f64::NAN, 2.0]), [0.0, 0.0, 1.0]);
        assert_eq!(normalise(&[0.0]), [0.0]);
        let v = cross_fade(&[(1.0, [1.0, 0.0, 0.0, 1.0]), (3.0, [0.0, 0.0, 0.4, 0.4])]);
        for (got, want) in v.iter().zip([0.25, 0.0, 0.3, 0.55]) {
            assert!((got - want).abs() < 1e-15, "{v:?}");
        }
    }
}
