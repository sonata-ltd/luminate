//! The content hash of a full-resolution area of a tiled layer: whether a
//! re-drawn area changed, so that only changed areas are reduced again.
//!
//! Four 32-bit lanes, each the wrapping sum over every texel of the murmur3
//! finaliser of the texel's four bytes (as a little-endian `u32`) mixed with
//! its index times the lane's own odd multiplier and the lane's own seed:
//! 128 bits. A sum is
//! order-free, so a GPU computes it in parallel (`shader/hash.wgsl`, atomic
//! adds) and gets the same four numbers as this CPU loop.
//!
//! Strength: not cryptographic. If the finaliser behaves as a random
//! function of its input — the property it is built for — the change in
//! each lane's sum when any texel changes is uniform and independent of the
//! others', so a changed area hashes the same as before with probability
//! about 2⁻¹²⁸ per comparison: a stale picture once in some 10³⁸ redrawn
//! areas. Content chosen to collide (the mix is public and invertible) can
//! defeat it; content that merely happens to does not.

/// Each lane's seed and index multiplier (odd): distinct, so each lane
/// mixes a different function of a texel and its index.
pub(crate) const SEEDS: [u32; 4] = [0x9e37_79b9, 0x85eb_ca6b, 0xc2b2_ae35, 0x27d4_eb2f];
pub(crate) const INDEX: [u32; 4] = [0x9e37_79b1, 0x7feb_352d, 0x846c_a68b, 0xcc9e_2d51];

/// The murmur3 32-bit finaliser.
#[must_use]
pub(crate) const fn finalise(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// One texel's term in lane `lane`.
#[must_use]
pub(crate) const fn term(texel: u32, index: u32, lane: usize) -> u32 {
    finalise(texel ^ index.wrapping_mul(INDEX[lane]) ^ SEEDS[lane])
}

/// The hash of `texels`, four bytes each, rows packed, in order.
#[must_use]
pub(crate) fn hash(texels: &[u8]) -> [u32; 4] {
    let mut lanes = [0_u32; 4];
    for (index, texel) in texels.as_chunks::<4>().0.iter().enumerate() {
        let value = u32::from_le_bytes(*texel);
        for (lane, sum) in lanes.iter_mut().enumerate() {
            *sum = sum.wrapping_add(term(value, index as u32, lane));
        }
    }
    lanes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_of_one_byte_changes_every_lane() {
        let mut texels = vec![7_u8; 64 * 64 * 4];
        let before = hash(&texels);
        texels[1000] ^= 1;
        let after = hash(&texels);
        assert!(before.iter().zip(after).all(|(a, b)| *a != b));
    }

    #[test]
    fn swapping_two_texels_changes_the_hash() {
        let mut texels: Vec<u8> = (0..256_u32).flat_map(|i| [i as u8, 0, 0, 255]).collect();
        let before = hash(&texels);
        texels.swap(0, 4);
        assert_ne!(before, hash(&texels));
    }
}
