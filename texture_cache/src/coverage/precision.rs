//! Precision bookkeeping and the typed exact-evaluation resource boundary.
use super::backend::{BigUint, IntegerBackendCapacity};
#[derive(Debug)]
struct Capacity {
    minimum_bytes: u128,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResourceError {
    AddressCapacity { minimum_bytes: u128 },
    IntegerBackendCapacity(IntegerBackendCapacity),
}
fn check(bits: u128) -> u128 {
    let minimum_bytes = bits / 8 + 1;
    if minimum_bytes > isize::MAX as u128 {
        std::panic::panic_any(Capacity { minimum_bytes });
    }
    bits
}
pub(crate) fn add(a: u128, b: u128) -> u128 {
    check(a.checked_add(b).unwrap_or_else(|| {
        std::panic::panic_any(Capacity {
            minimum_bytes: u128::MAX,
        })
    }))
}
pub(crate) fn index(bits: i128) -> u128 {
    check(u128::try_from(bits).expect("nonnegative shift"))
}
pub(crate) fn bit_length(n: &BigUint) -> u128 {
    n.bits()
}
pub(crate) fn catch<T>(f: impl FnOnce() -> T) -> Result<T, ResourceError> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(value) => Ok(value),
        Err(error) if error.is::<Capacity>() => Err(ResourceError::AddressCapacity {
            minimum_bytes: error
                .downcast::<Capacity>()
                .expect("checked capacity error")
                .minimum_bytes,
        }),
        Err(error) if error.is::<IntegerBackendCapacity>() => {
            Err(ResourceError::IntegerBackendCapacity(
                *error
                    .downcast::<IntegerBackendCapacity>()
                    .expect("checked backend capacity error"),
            ))
        }
        Err(error) => std::panic::resume_unwind(error),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::One;
    #[test]
    fn addressability_and_backend_capacity_are_distinct() {
        let bits = (isize::MAX as u128) * 8;
        assert_eq!(
            catch(|| add(bits, 0)),
            Err(ResourceError::AddressCapacity {
                minimum_bytes: isize::MAX as u128 + 1
            })
        );
        assert_eq!(add(u32::MAX as u128, 64), u32::MAX as u128 + 64);
        assert_eq!(bit_length(&(BigUint::one() << 257usize)), 258);
    }
    #[test]
    fn unrelated_panics_are_never_resource_errors() {
        let failure =
            std::panic::catch_unwind(|| catch(|| std::panic::panic_any(123u32))).unwrap_err();
        assert_eq!(*failure.downcast::<u32>().unwrap(), 123);
    }
}
