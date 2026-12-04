//! Exact shared-family owner rows, retained only for one sample-atlas band.
use std::collections::{BTreeMap, btree_map::Entry};

use crate::sampling::WindowRead;

pub(super) struct Inputs {
    families: Vec<u64>,
    reads: Vec<Option<WindowRead>>,
}

impl Inputs {
    pub(super) fn new(planes: &super::Shaded) -> Self {
        Self {
            families: planes
                .iter()
                .map(|plane| plane.as_ref().map_or(0, |(_, params)| params.family()))
                .collect(),
            reads: planes
                .iter()
                .map(|plane| plane.as_ref().map(|(_, params)| params.read()))
                .collect(),
        }
    }

    fn owner(&self, index: usize, pixel: (i64, i64)) -> Option<usize> {
        crate::sampling::owner(
            index,
            pixel,
            |index| self.families[index],
            |index| self.reads[index],
            self.families.len(),
        )
    }

    fn validate_missing(&self, index: usize, pixel: (i64, i64)) {
        let id = self.families[index];
        assert!(
            self.reads[index].is_none_or(|read| read.point(pixel, false).is_none()),
            "sample family {id} has no retained centre owner at {pixel:?}"
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Run {
    pub(super) start: u32,
    pub(super) end: u32,
    pub(super) owner: Option<usize>,
}

#[derive(Debug, Default)]
pub(super) struct Work {
    pub(super) requested: u64,
    pub(super) resolutions: u64,
    pub(super) hits: u64,
    pub(super) missing_checks: u64,
}

impl Work {
    pub(super) fn add(&mut self, other: &Self) {
        self.requested += other.requested;
        self.resolutions += other.resolutions;
        self.hits += other.hits;
        self.missing_checks += other.missing_checks;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    family: u64,
    origin: (i64, i64),
    width: u32,
}

pub(super) struct Rows {
    entries: BTreeMap<Key, Vec<Run>>,
    trace: bool,
    pub(super) work: Work,
}

impl Rows {
    pub(super) fn new(trace: bool) -> Self {
        Self {
            entries: BTreeMap::new(),
            trace,
            work: Work::default(),
        }
    }

    /// Reuse only an identical requested device interval. None runs are kept
    /// so each initiating entry still validates every originally requested
    /// missing pixel. Successful owners depend only on the immutable family
    /// candidates in their original global order, not on the initiating index.
    pub(super) fn get(
        &mut self,
        inputs: &Inputs,
        index: usize,
        origin: (i64, i64),
        width: u32,
    ) -> &[Run] {
        let family = inputs.families[index];
        assert_ne!(family, 0, "owner-row reuse requires a shared sample family");
        let key = Key {
            family,
            origin,
            width,
        };
        if self.trace {
            self.work.requested += u64::from(width);
        }
        match self.entries.entry(key) {
            Entry::Occupied(entry) => {
                let runs = entry.into_mut();
                if self.trace {
                    self.work.hits += 1;
                }
                for run in runs.iter().filter(|run| run.owner.is_none()) {
                    for offset in run.start..run.end {
                        inputs.validate_missing(index, (origin.0 + i64::from(offset), origin.1));
                    }
                    if self.trace {
                        self.work.missing_checks += u64::from(run.end - run.start);
                    }
                }
                runs
            }
            Entry::Vacant(entry) => {
                let mut runs = Vec::new();
                let mut previous = None;
                let mut start = 0;
                for offset in 0..=width {
                    let owner = (offset < width)
                        .then(|| inputs.owner(index, (origin.0 + i64::from(offset), origin.1)))
                        .flatten();
                    if owner != previous {
                        if offset > start {
                            runs.push(Run {
                                start,
                                end: offset,
                                owner: previous,
                            });
                        }
                        start = offset;
                        previous = owner;
                    }
                }
                if start < width {
                    runs.push(Run {
                        start,
                        end: width,
                        owner: None,
                    });
                }
                if self.trace {
                    self.work.resolutions += u64::from(width);
                }
                entry.insert(runs)
            }
        }
    }
}
