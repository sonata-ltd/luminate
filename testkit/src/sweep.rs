//! Cartesian sweeps split across tiers: the pull-request tier runs a fixed
//! subset chosen to keep the hard cases (fractional scales, tiles copied on
//! write, the partition switching), the nightly tier the whole grid.
//!
//! A long test is written once, over a [`Sweep`], and called twice: as a
//! plain `#[test]` with [`Sweep::Pr`], and in a `nightly` module, ignored,
//! with [`Sweep::Nightly`].

/// Which tier a sweep runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sweep {
    /// The pull-request tier: a fixed subset, a test under about 30 s.
    Pr,
    /// The nightly tier: the whole grid.
    Nightly,
}

impl Sweep {
    /// `all` in the nightly tier, `pr` in the pull-request tier.
    pub fn pick<T: Clone>(self, all: &[T], pr: &[T]) -> Vec<T> {
        match self {
            Self::Pr => pr.to_vec(),
            Self::Nightly => all.to_vec(),
        }
    }

    /// Whether this is the whole grid.
    pub fn is_full(self) -> bool {
        self == Self::Nightly
    }
}
