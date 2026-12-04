//! Measured storage policy for source snapshots (D24).
//!
//! Correctness does not depend on this module: whole and tiled snapshots are
//! required to be byte-identical. This only decides when a source that fits
//! one texture should pay the one-time conversion to or from copy-on-write
//! tiles. Cost coefficients are backend measurements, not capacity limits.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Storage {
    Whole,
    Tiled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Work {
    pub(crate) fits: bool,
    /// The canonical logical level-0 extent, including the source's
    /// recording gutter. Duplicate COW-part gutters are represented by the
    /// measured per-part term below, not by changing this logical extent.
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) total_texels: u64,
    pub(crate) damaged_texels: u64,
    pub(crate) total_parts: u32,
    pub(crate) damaged_parts: u32,
}

#[derive(Debug, Clone, Copy)]
struct Anchor {
    side: u32,
    whole: u64,
    tiled_fixed: u64,
    tiled_per_part: u64,
    to_tiles: u64,
    to_whole: u64,
}

impl Anchor {
    const fn texels(self) -> u64 {
        self.side as u64 * self.side as u64
    }
}

// Quiet release complete-frame medians from `tests/snapshot_tiles.rs`.
// WGPU was measured after owner-row reuse and is the conservative
// Intel/llvmpipe envelope at each point. `tiled_fixed + per_part * damaged`
// is the least upper straight line through the sparse/medium/dense medians.
// Conversion is the measured excess of the conversion frame over its target
// layout's steady frame (or boundary, whichever was larger).
const WGPU: [Anchor; 3] = [
    Anchor {
        side: 1_028,
        whole: 144_895_984,
        tiled_fixed: 154_396_862,
        tiled_per_part: 14_541_213,
        to_tiles: 97_668_913,
        to_whole: 5_966_303,
    },
    Anchor {
        side: 2_052,
        whole: 361_537_339,
        tiled_fixed: 339_815_957,
        tiled_per_part: 11_124_743,
        to_tiles: 385_638_583,
        to_whole: 70_930_366,
    },
    Anchor {
        side: 3_076,
        whole: 555_118_108,
        tiled_fixed: 583_087_574,
        tiled_per_part: 9_419_083,
        to_tiles: 539_840_047,
        to_whole: 542_976,
    },
];

// Quiet same-binary CPU release anchors from the complete-frame snapshot fixture.
const TINY_SKIA: [Anchor; 3] = [
    Anchor {
        side: 1_028,
        whole: 1_255_117_553,
        tiled_fixed: 919_286_874,
        tiled_per_part: 77_610_041,
        to_tiles: 287_884_876,
        to_whole: 0,
    },
    Anchor {
        side: 2_052,
        whole: 3_270_840_354,
        tiled_fixed: 1_990_693_160,
        tiled_per_part: 72_182_967,
        to_tiles: 1_221_104_281,
        to_whole: 14_156_894,
    },
    Anchor {
        side: 3_076,
        whole: 7_107_662_244,
        tiled_fixed: 3_899_903_597,
        tiled_per_part: 116_086_267,
        to_tiles: 3_754_226_786,
        to_whole: 172_465_812,
    },
];

fn interpolate(a: u64, b: u64, at: u64, low: u64, high: u64) -> u64 {
    debug_assert!(low <= at && at <= high && low < high);
    let numerator = u128::from(at - low);
    let denominator = u128::from(high - low);
    if b >= a {
        a.saturating_add(
            u64::try_from(u128::from(b - a) * numerator / denominator).unwrap_or(u64::MAX),
        )
    } else {
        a.saturating_sub(
            u64::try_from(u128::from(a - b) * numerator / denominator).unwrap_or(u64::MAX),
        )
    }
}

fn interpolate_anchor(anchors: [Anchor; 3], texels: u64) -> Anchor {
    let (low, high) = if texels <= anchors[1].texels() {
        (anchors[0], anchors[1])
    } else {
        (anchors[1], anchors[2])
    };
    let field = |a, b| interpolate(a, b, texels, low.texels(), high.texels());
    Anchor {
        side: 0,
        whole: field(low.whole, high.whole),
        tiled_fixed: field(low.tiled_fixed, high.tiled_fixed),
        tiled_per_part: field(low.tiled_per_part, high.tiled_per_part),
        to_tiles: field(low.to_tiles, high.to_tiles),
        to_whole: field(low.to_whole, high.to_whole),
    }
}

/// Backend measurements in one integral unit (production uses nanoseconds).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Costs {
    pub(crate) whole_fixed: u64,
    pub(crate) whole_per_texel: u64,
    pub(crate) tiled_fixed: u64,
    pub(crate) tiled_per_part: u64,
    pub(crate) tiled_per_texel: u64,
    pub(crate) to_tiles: u64,
    pub(crate) to_whole: u64,
    pub(crate) horizon: u8,
    pub(crate) confirmation: u8,
    pub(crate) residence: u8,
}

impl Costs {
    fn whole(self, work: Work) -> u128 {
        u128::from(self.whole_fixed).saturating_add(
            u128::from(self.whole_per_texel).saturating_mul(u128::from(work.total_texels)),
        )
    }

    fn tiled(self, work: Work) -> u128 {
        u128::from(self.tiled_fixed)
            .saturating_add(
                u128::from(self.tiled_per_part).saturating_mul(u128::from(work.damaged_parts)),
            )
            .saturating_add(
                u128::from(self.tiled_per_texel).saturating_mul(u128::from(work.damaged_texels)),
            )
    }

    /// Piecewise interpolation of quiet 1 024/2 048/3 072 logical-square
    /// complete-frame measurements (`tests/snapshot_tiles.rs`). One unit is
    /// a nanosecond. The source's authored work, downstream read/composite
    /// overhead and one-time layout conversion were measured separately.
    ///
    /// The calibrated domain is deliberately narrow: square canonical
    /// extents between the measured anchors, partitioned into the expected
    /// 512-COW grid. A rectangle or an extent outside it retains its current
    /// immutable layout rather than extrapolating an arbitrary ratio.
    pub(crate) fn measured(backend: crate::Backend, work: Work) -> Option<Self> {
        let texels = u64::from(work.width).checked_mul(u64::from(work.height))?;
        let expected_parts = work
            .width
            .div_ceil(512)
            .checked_mul(work.height.div_ceil(512))?;
        let anchors = match backend {
            crate::Backend::Wgpu => WGPU,
            crate::Backend::TinySkia => TINY_SKIA,
        };
        if work.width != work.height
            || work.total_texels != texels
            || work.total_parts != expected_parts
            || texels < anchors[0].texels()
            || texels > anchors[2].texels()
        {
            return None;
        }
        let profile = interpolate_anchor(anchors, texels);
        Some(Self {
            whole_fixed: profile.whole,
            whole_per_texel: 0,
            tiled_fixed: profile.tiled_fixed,
            tiled_per_part: profile.tiled_per_part,
            tiled_per_texel: 0,
            to_tiles: profile.to_tiles,
            to_whole: profile.to_whole,
            horizon: 32,
            confirmation: 3,
            residence: 8,
        })
    }
}

/// Per-source hysteresis. Placement-only changes never call [`observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Policy {
    storage: Storage,
    recommendation: Storage,
    consecutive: u8,
    retained: u8,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            storage: Storage::Whole,
            recommendation: Storage::Whole,
            consecutive: 0,
            // A first publication has no prior conversion to amortise.
            retained: u8::MAX,
        }
    }
}

impl Policy {
    pub(crate) const fn storage(self) -> Storage {
        self.storage
    }

    /// Observes one content-changing boundary and returns its storage.
    pub(crate) fn observe(&mut self, work: Work, costs: Option<Costs>) -> Storage {
        if !work.fits {
            self.force(Storage::Tiled);
            return self.storage;
        }
        let Some(costs) = costs else {
            // Outside the calibrated domain, retaining immutable storage is
            // conservative and pays no unmeasured conversion cost.
            return self.storage;
        };

        self.retained = self.retained.saturating_add(1);
        let whole = costs.whole(work);
        let tiled = costs.tiled(work);
        let horizon = u128::from(costs.horizon.max(1));
        let recommended = match self.storage {
            Storage::Whole => {
                if whole.checked_sub(tiled).is_some_and(|saving| {
                    saving.saturating_mul(horizon) > u128::from(costs.to_tiles)
                }) {
                    Storage::Tiled
                } else {
                    Storage::Whole
                }
            }
            Storage::Tiled => {
                if tiled.checked_sub(whole).is_some_and(|saving| {
                    saving.saturating_mul(horizon) > u128::from(costs.to_whole)
                }) {
                    Storage::Whole
                } else {
                    Storage::Tiled
                }
            }
        };
        if recommended == self.storage {
            self.recommendation = self.storage;
            self.consecutive = 0;
            return self.storage;
        }
        if recommended == self.recommendation {
            self.consecutive = self.consecutive.saturating_add(1);
        } else {
            self.recommendation = recommended;
            self.consecutive = 1;
        }
        if self.retained >= costs.residence && self.consecutive >= costs.confirmation.max(1) {
            self.storage = recommended;
            self.recommendation = recommended;
            self.consecutive = 0;
            self.retained = 0;
        }
        self.storage
    }

    fn force(&mut self, storage: Storage) {
        self.storage = storage;
        self.recommendation = storage;
        self.consecutive = 0;
        self.retained = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COSTS: Costs = Costs {
        whole_fixed: 100,
        whole_per_texel: 1,
        tiled_fixed: 100,
        tiled_per_part: 50,
        tiled_per_texel: 1,
        to_tiles: 500,
        to_whole: 300,
        horizon: 4,
        confirmation: 3,
        residence: 3,
    };

    fn work(damaged_parts: u32) -> Work {
        Work {
            fits: true,
            width: 4_000,
            height: 4_000,
            total_texels: 16_000,
            damaged_texels: u64::from(damaged_parts) * 1_000,
            total_parts: 16,
            damaged_parts,
        }
    }

    #[test]
    fn sparse_and_dense_evidence_switch_only_after_confirmation() {
        let mut policy = Policy::default();
        assert_eq!(policy.observe(work(1), Some(COSTS)), Storage::Whole);
        assert_eq!(policy.observe(work(1), Some(COSTS)), Storage::Whole);
        assert_eq!(policy.observe(work(1), Some(COSTS)), Storage::Tiled);
        assert_eq!(policy.observe(work(16), Some(COSTS)), Storage::Tiled);
        assert_eq!(policy.observe(work(16), Some(COSTS)), Storage::Tiled);
        assert_eq!(policy.observe(work(16), Some(COSTS)), Storage::Whole);
    }

    #[test]
    fn alternating_recommendations_do_not_oscillate() {
        let mut policy = Policy::default();
        for damaged in [1, 16, 1, 16, 1, 16, 1, 16] {
            assert_eq!(policy.observe(work(damaged), Some(COSTS)), Storage::Whole);
        }
    }

    #[test]
    fn capacity_forces_tiles_and_uncalibrated_sizes_retain_storage() {
        let mut policy = Policy::default();
        let mut large = work(16);
        large.fits = false;
        assert_eq!(policy.observe(large, None), Storage::Tiled);
        let mut tiny = work(1);
        tiny.total_parts = 3;
        assert_eq!(policy.observe(tiny, None), Storage::Tiled);
    }

    #[test]
    fn measured_profiles_retain_the_sparse_and_dense_counterevidence() {
        let measured = |backend, damaged_parts| {
            let mut policy = Policy::default();
            let work = Work {
                fits: true,
                width: 2_052,
                height: 2_052,
                total_texels: 2052 * 2052,
                damaged_texels: if damaged_parts == 25 {
                    2052 * 2052
                } else {
                    u64::from(damaged_parts) * 512 * 512
                },
                total_parts: 25,
                damaged_parts,
            };
            for _ in 0..3 {
                let _ = policy.observe(work, Costs::measured(backend, work));
            }
            policy.storage()
        };
        assert_eq!(measured(crate::Backend::TinySkia, 1), Storage::Tiled);
        assert_eq!(measured(crate::Backend::TinySkia, 16), Storage::Tiled);
        assert_eq!(measured(crate::Backend::TinySkia, 25), Storage::Whole);
        assert_eq!(measured(crate::Backend::Wgpu, 1), Storage::Whole);
        assert_eq!(measured(crate::Backend::Wgpu, 16), Storage::Whole);
        assert_eq!(measured(crate::Backend::Wgpu, 25), Storage::Whole);
    }

    #[test]
    fn unmeasured_sizes_retain_storage_without_an_arbitrary_ratio() {
        let mut policy = Policy::default();
        let unmeasured = Work {
            width: 1_024,
            height: 1_024,
            total_texels: 1024 * 1024,
            total_parts: 4,
            ..work(1)
        };
        assert!(Costs::measured(crate::Backend::Wgpu, unmeasured).is_none());
        assert_eq!(policy.observe(unmeasured, None), Storage::Whole);
    }

    #[test]
    fn measured_software_sparse_and_dense_confirm_the_profitable_layout() {
        for (side, dense, after_dense) in [
            (1_028_u32, 4, Storage::Tiled),
            (2_052, 16, Storage::Tiled),
            (3_076, 36, Storage::Whole),
        ] {
            let work = Work {
                fits: true,
                width: side,
                height: side,
                total_texels: u64::from(side).pow(2),
                damaged_texels: 512 * 512,
                total_parts: side.div_ceil(512).pow(2),
                damaged_parts: 1,
            };
            let costs = Costs::measured(crate::Backend::TinySkia, work);
            let mut policy = Policy::default();
            for expected in [Storage::Whole, Storage::Whole, Storage::Tiled] {
                assert_eq!(policy.observe(work, costs), expected, "sparse {side}");
            }

            let dense = Work {
                damaged_texels: u64::from(dense) * 512 * 512,
                damaged_parts: dense,
                ..work
            };
            for _ in 0..7 {
                assert_eq!(
                    policy.observe(dense, costs),
                    Storage::Tiled,
                    "residence {side}"
                );
            }
            assert_eq!(policy.observe(dense, costs), after_dense, "dense {side}");
        }
    }

    #[test]
    fn measured_gpu_anchors_keep_whole_and_reverse_capacity_forced_tiles() {
        for (side, dense_parts) in [(1_028_u32, 4), (2_052, 16), (3_076, 36)] {
            let sparse = Work {
                fits: true,
                width: side,
                height: side,
                total_texels: u64::from(side).pow(2),
                damaged_texels: 512 * 512,
                total_parts: side.div_ceil(512).pow(2),
                damaged_parts: 1,
            };
            let costs = Costs::measured(crate::Backend::Wgpu, sparse);
            let mut gpu = Policy::default();
            for _ in 0..3 {
                assert_eq!(gpu.observe(sparse, costs), Storage::Whole, "sparse {side}");
            }

            assert_eq!(
                gpu.observe(
                    Work {
                        fits: false,
                        ..sparse
                    },
                    None
                ),
                Storage::Tiled
            );
            let dense = Work {
                damaged_texels: u64::from(dense_parts) * 512 * 512,
                damaged_parts: dense_parts,
                ..sparse
            };
            for _ in 0..7 {
                assert_eq!(
                    gpu.observe(dense, costs),
                    Storage::Tiled,
                    "residence {side}"
                );
            }
            assert_eq!(gpu.observe(dense, costs), Storage::Whole, "dense {side}");
        }
    }
}
