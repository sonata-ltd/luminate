//! A value's components, inline up to [`INLINE`] and on the heap beyond:
//! the storage of one engine track, whatever its value's size.

use std::ops::{Deref, DerefMut};
use std::sync::atomic::AtomicU32;

/// How many components are stored inline, with no allocation: every value
/// this crate animates but a 3D transform origin fits.
pub(crate) const INLINE: usize = 4;

/// The components of one value, as `f32`s: inline up to [`INLINE`], on the
/// heap beyond. Exactly as long as the value has components.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Slots {
    Inline { values: [f32; INLINE], len: u8 },
    Heap(Box<[f32]>),
}

impl Slots {
    /// `len` zeros.
    pub(crate) fn zeroed(len: usize) -> Self {
        if len <= INLINE {
            Self::Inline {
                values: [0.0; INLINE],
                len: len as u8,
            }
        } else {
            Self::Heap(vec![0.0; len].into_boxed_slice())
        }
    }

    /// A copy of `values`.
    pub(crate) fn from_slice(values: &[f32]) -> Self {
        let mut slots = Self::zeroed(values.len());
        slots.copy_from_slice(values);
        slots
    }
}

impl Deref for Slots {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        match self {
            Self::Inline { values, len } => &values[..usize::from(*len)],
            Self::Heap(values) => values,
        }
    }
}

impl DerefMut for Slots {
    fn deref_mut(&mut self) -> &mut [f32] {
        match self {
            Self::Inline { values, len } => &mut values[..usize::from(*len)],
            Self::Heap(values) => values,
        }
    }
}

/// [`Slots`] published to lock-free readers: one atomic per component,
/// inline up to [`INLINE`].
#[derive(Debug)]
pub(crate) enum AtomicSlots {
    Inline([AtomicU32; INLINE], u8),
    Heap(Box<[AtomicU32]>),
}

impl AtomicSlots {
    /// Atomics holding `values`.
    pub(crate) fn new(values: &[f32]) -> Self {
        if values.len() <= INLINE {
            Self::Inline(
                std::array::from_fn(|i| {
                    AtomicU32::new(values.get(i).copied().unwrap_or(0.0).to_bits())
                }),
                values.len() as u8,
            )
        } else {
            Self::Heap(values.iter().map(|v| AtomicU32::new(v.to_bits())).collect())
        }
    }
}

impl Deref for AtomicSlots {
    type Target = [AtomicU32];

    fn deref(&self) -> &[AtomicU32] {
        match self {
            Self::Inline(values, len) => &values[..usize::from(*len)],
            Self::Heap(values) => values,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_values_are_inline_and_large_ones_on_the_heap() {
        let small = Slots::from_slice(&[1.0, 2.0, 3.0]);
        assert!(matches!(small, Slots::Inline { .. }));
        assert_eq!(&*small, &[1.0, 2.0, 3.0]);
        let large = Slots::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!(matches!(large, Slots::Heap(_)));
        assert_eq!(large.len(), 5);
        assert_eq!(AtomicSlots::new(&large).len(), 5);
        assert_eq!(AtomicSlots::new(&small).len(), 3);
    }
}
