// A balanced (pairwise) sum of texels (item 4, D1): the tree of
// `iced_animate::filter::run::Pairwise`, step for step — terms 2i and 2i + 1
// added first, then those sums pairwise, level by level, an odd one at a
// level's end carried up. A binary counter: `pairwise_push` adds a term to
// the partial sum of each complete subtree below it (the set low bits of
// the count), `pairwise_total` folds the remaining partials from the
// smallest up, `partial[l] + total`.
//
// Every addition passes through `guard` (which the shader including this
// one defines: an XOR of the bits with a uniform that is always 0), and so
// should every product a caller pushes, so a compiler can neither contract
// a product into a fused multiply-add nor reassociate the sums: the GPU
// rounds each sum as the CPU does (`tests/filter_parity.rs`,
// `tests/pairwise_sum.rs`).
//
// 17 levels hold fewer than 2^17 terms, more than any texture dimension (a
// sum runs over taps, a halving's four or a line of one texture); the
// caller asserts it (`effect::gpu`).

struct Pairwise {
    partial: array<vec4<f32>, 17>,
    count: u32,
}

fn pairwise_push(s: ptr<function, Pairwise>, term: vec4<f32>) {
    var carry = term;
    var bits = (*s).count;
    var level = 0u;
    loop {
        if ((bits & 1u) == 0u) {
            break;
        }
        carry = guard((*s).partial[level] + carry);
        bits = bits >> 1u;
        level = level + 1u;
    }
    (*s).partial[level] = carry;
    (*s).count = (*s).count + 1u;
}

fn pairwise_total(s: ptr<function, Pairwise>) -> vec4<f32> {
    var total = vec4<f32>(0.0);
    var started = false;
    var bits = (*s).count;
    var level = 0u;
    loop {
        if (bits == 0u) {
            break;
        }
        if ((bits & 1u) == 1u) {
            if (started) {
                total = guard((*s).partial[level] + total);
            } else {
                total = (*s).partial[level];
                started = true;
            }
        }
        bits = bits >> 1u;
        level = level + 1u;
    }
    return total;
}
