//! `divide` (`src/shader/divide.wgsl`), the shaders' exactly rounded
//! division, against the long division it replaced
//! (`tests/data/divide_long.wgsl`, kept as the reference), bit for bit.
//!
//! The new `divide` estimates the significands' quotient with WGSL's `/`
//! and makes it exact with an integer remainder (the proof:
//! docs/design/gradient.md, "The exact division"). Here:
//! - on the CPU, a model of each, operation for operation (`fast`, `long`):
//!   `fast` takes the estimate from IEEE `/` stepped `err` floats away, for
//!   every `err` a GPU's `/` within its 2.5 ULP bound can give and far past
//!   it, over a structured sweep of significands (the quotients nearest a
//!   rounding boundary, built per divisor) and of exponents and special
//!   operands, and a random one; `long` is checked against IEEE `/` too;
//! - on the GPU, the shader functions themselves, from inputs the compiler
//!   cannot see: `divide` against `divide_long`, bit for bit, and both
//!   against the CPU's IEEE quotient wherever it is normal.
#![allow(clippy::cast_possible_wrap, clippy::many_single_char_names)]

use luminate_testkit::rng::Lcg;

/// `divide_long` (`tests/data/divide_long.wgsl`), operation for operation;
/// WGSL's `/` (its special operands and out-of-range quotients) as IEEE `/`.
fn long(x: f32, a: f32) -> f32 {
    let (xb, ab) = (x.to_bits(), a.to_bits());
    let (xe, ae) = ((xb >> 23) & 0xff, (ab >> 23) & 0xff);
    if xe == 0 || ae == 0 || xe == 255 || ae == 255 {
        return x / a;
    }
    let mut n = (xb & 0x7f_ffff) | 0x80_0000;
    let d = (ab & 0x7f_ffff) | 0x80_0000;
    let mut e = xe as i32 - ae as i32 + 127;
    if n < d {
        n <<= 1;
        e -= 1;
    }
    let mut q = 0_u32;
    for _ in 0..24 {
        q <<= 1;
        if n >= d {
            n -= d;
            q |= 1;
        }
        n <<= 1;
    }
    if n > d || (n == d && q & 1 == 1) {
        q += 1;
        if q == 0x100_0000 {
            q = 0x80_0000;
            e += 1;
        }
    }
    if e <= 0 || e >= 255 {
        return x / a;
    }
    let sign = (xb ^ ab) & 0x8000_0000;
    f32::from_bits(sign | ((e as u32) << 23) | (q & 0x7f_ffff))
}

/// The float `steps` floats above `v` (below, negative), for a positive
/// finite `v`.
fn step(v: f32, steps: i32) -> f32 {
    f32::from_bits(v.to_bits().wrapping_add_signed(steps))
}

/// `divide` (`src/shader/divide.wgsl`), operation for operation, its
/// estimate `f32(n) / f32(d)` the correctly rounded one stepped `err` floats
/// away: what a GPU's `/` may return.
fn fast(x: f32, a: f32, err: i32) -> f32 {
    let (xb, ab) = (x.to_bits(), a.to_bits());
    let (xe, ae) = ((xb >> 23) & 0xff, (ab >> 23) & 0xff);
    if xe == 0 || ae == 0 || xe == 255 || ae == 255 {
        return x / a;
    }
    let mut n = (xb & 0x7f_ffff) | 0x80_0000;
    let d = (ab & 0x7f_ffff) | 0x80_0000;
    let mut e = xe as i32 - ae as i32 + 127;
    if n < d {
        n <<= 1;
        e -= 1;
    }
    // WGSL's `u32(f32)`: truncated, saturated (never out of range here).
    let q0 = (step(n as f32 / d as f32, err) * 8_388_608.0) as u32;
    let rem = (n << 23).wrapping_sub(q0.wrapping_mul(d)) as i32;
    let di = d as i32;
    // WGSL's i32 `/`: truncated.
    let mut k = rem / di;
    let mut r = rem - k * di;
    if r < 0 {
        k -= 1;
        r += di;
    }
    let mut q = (q0 as i32 + k) as u32;
    let twice = (r as u32) << 1;
    if twice > d || (twice == d && q & 1 == 1) {
        q += 1;
        if q == 0x100_0000 {
            q = 0x80_0000;
            e += 1;
        }
    }
    if e <= 0 || e >= 255 {
        return x / a;
    }
    let sign = (xb ^ ab) & 0x8000_0000;
    f32::from_bits(sign | ((e as u32) << 23) | (q & 0x7f_ffff))
}

/// The estimate errors checked: every one within 8 floats (a 2.5 ULP `/`
/// is within 3 floats of the correctly rounded quotient in [1, 2), within
/// 6 just under 1), and some far past: 32 floats are at most 64 ULP of
/// [1, 2) even past 2, where floats are twice as far apart (the proof
/// allows 126 ULP; 100 floats past 2 are 200, and do fail).
const ERRORS: [i32; 21] = [
    -32, -16, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 32,
];

/// Bit-for-bit equality, NaNs included (both are the same `x / a`).
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn check(x: f32, a: f32, wrong: &mut Vec<String>) {
    let reference = long(x, a);
    for err in ERRORS {
        let got = fast(x, a, err);
        if !same(got, reference) && wrong.len() < 20 {
            wrong.push(format!(
                "{x:e} / {a:e} ({:#010x} / {:#010x}), err {err}: {got:e} ({:#010x}), long {reference:e} ({:#010x})",
                x.to_bits(),
                a.to_bits(),
                got.to_bits(),
                reference.to_bits()
            ));
        }
    }
}

/// The divisors' significands swept: the ends of the binade, its middle,
/// patterns, and random odd and even ones.
fn divisors(count: usize) -> Vec<u32> {
    let mut out = vec![
        0x80_0000, 0x80_0001, 0x80_0002, 0x80_0003, 0xff_ffff, 0xff_fffe, 0xff_fffd, 0xc0_0000,
        0xc0_0001, 0xbf_ffff, 0xaa_aaaa, 0xaa_aaab, 0x95_5555, 0xb5_04f3, 0xe0_0001, 0x80_7fff,
    ];
    let mut random = Lcg(0x5eed);
    while out.len() < count {
        out.push(0x80_0000 | (random.next_u32() & 0x7f_ffff));
    }
    out
}

/// The dividends' significands (as `n` in [d, 2d) after the shift) whose
/// remainder `2²³·n mod d` is `r`, for each `r` nearest a rounding
/// boundary: 0 (an exact quotient), 1, 2, just under and over half of d,
/// d − 2, d − 1. For an odd d, 2²³ is invertible mod d, so each exists.
fn boundary_dividends(d: u32) -> Vec<u32> {
    if d.is_multiple_of(2) {
        return Vec::new();
    }
    // 2²³'s inverse mod d, by the extended Euclid's algorithm.
    let (mut t, mut new_t, mut r0, mut r1) =
        (0_i64, 1_i64, i64::from(d), (1_i64 << 23) % i64::from(d));
    while r1 != 0 {
        let q = r0 / r1;
        (t, new_t) = (new_t, t - q * new_t);
        (r0, r1) = (r1, r0 - q * r1);
    }
    let inverse = t.rem_euclid(i64::from(d));
    let half = i64::from(d) / 2;
    let d64 = i64::from(d);
    let targets = [
        0,
        1,
        2,
        half - 1,
        half,
        half + 1,
        half + 2,
        d64 - 2,
        d64 - 1,
    ];
    targets
        .into_iter()
        .filter(|r| (0..d64).contains(r))
        .map(|r| {
            let n = d64 + (r * inverse).rem_euclid(d64);
            debug_assert_eq!(((n << 23) % d64), r);
            n as u32
        })
        // Past 2²⁴, `n` is a 24-bit significand shifted: even.
        .filter(|n| *n < 0x100_0000 || n.is_multiple_of(2))
        .collect()
}

/// `n` (in [d, 2d)) as a dividend in [1, 2) or [2, 4) whose significand
/// gives it: `n` itself when it has 24 bits, else `n / 2` (then shifted
/// back by the division).
fn dividend(n: u32) -> f32 {
    if n < 0x100_0000 {
        f32::from_bits((127 << 23) | (n & 0x7f_ffff))
    } else {
        debug_assert!(n.is_multiple_of(2));
        f32::from_bits((127 << 23) | ((n >> 1) & 0x7f_ffff))
    }
}

/// The long division model is IEEE division wherever the quotient is
/// normal: the reference is what it says it is.
#[test]
fn the_long_division_is_ieee_division() {
    let mut random = Lcg(17);
    for _ in 0..200_000 {
        let x = f32::from_bits(random.next_u32());
        let a = f32::from_bits(random.next_u32());
        let q = x / a;
        if x.is_normal() && a.is_normal() && q.is_normal() {
            assert!(same(long(x, a), q), "{x:e} / {a:e}");
        }
    }
}

/// Every divisor's boundary quotients, both dividend binades, every
/// estimate error: `divide` is the long division.
#[test]
fn divide_is_the_long_division_at_rounding_boundaries() {
    let mut wrong = Vec::new();
    let mut checked = 0_u64;
    for d in divisors(4096) {
        let a = f32::from_bits((127 << 23) | (d & 0x7f_ffff));
        for n in boundary_dividends(d) {
            let x = dividend(n);
            for (x, a) in [(x, a), (-x, a), (x * 1024.0, a / 64.0)] {
                check(x, a, &mut wrong);
                checked += 1;
            }
        }
    }
    assert!(checked > 20_000, "{checked}");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Every pair of exponents (all 256 × 256, the special ones included) for a
/// few significands, and the special operands: zero, subnormal, infinite,
/// NaN, each sign. The exponent handling and every fallback to `x / a`
/// agree.
#[test]
fn divide_is_the_long_division_across_exponents_and_special_operands() {
    let mut wrong = Vec::new();
    let significands = [0, 1, 0x40_0000, 0x7f_ffff, 0x55_5555, 0x12_3457];
    for xe in 0..256_u32 {
        for ae in 0..256_u32 {
            for (i, xs) in significands.iter().enumerate() {
                let as_ = significands[(i * 5 + 1) % significands.len()];
                let x = f32::from_bits((xe << 23) | xs);
                let a = f32::from_bits((ae << 23) | as_);
                check(x, a, &mut wrong);
                check(-x, a, &mut wrong);
            }
        }
    }
    let specials = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x7f_ffff),
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1.0,
        3.0,
        -7.5,
    ];
    for x in specials {
        for a in specials {
            check(x, a, &mut wrong);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Random operands across the whole range.
#[test]
fn divide_is_the_long_division_on_random_operands() {
    let mut wrong = Vec::new();
    let mut random = Lcg(0xd17);
    for _ in 0..300_000 {
        let x = f32::from_bits(random.next_u32());
        let a = f32::from_bits(random.next_u32());
        check(x, a, &mut wrong);
        // And with near exponents, where most quotients are normal.
        let a = f32::from_bits((x.to_bits() & 0xff80_0000) ^ (random.next_u32() & 0x83ff_ffff));
        check(x, a, &mut wrong);
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::{Lcg, boundary_dividends, dividend, divisors, long, same};
    use iced_test::futures::futures::executor::block_on;
    use wgpu::util::DeviceExt as _;

    /// Each invocation divides one pair through both functions.
    const PROBE: &str = r"
@group(0) @binding(0) var<storage, read> inputs: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<u32>>;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&inputs)) {
        return;
    }
    let p = inputs[i];
    out[i] = vec2<u32>(bitcast<u32>(divide(p.x, p.y)), bitcast<u32>(divide_long(p.x, p.y)));
}
";

    /// The operands: every divisor's boundary quotients (as on the CPU),
    /// random significands, random operands over the whole range.
    fn inputs() -> Vec<[f32; 2]> {
        let mut out = Vec::new();
        for d in divisors(2048) {
            let a = f32::from_bits((127 << 23) | (d & 0x7f_ffff));
            for n in boundary_dividends(d) {
                let x = dividend(n);
                out.extend([[x, a], [-x, a], [x * 1024.0, a / 64.0], [x * 1e-30, a]]);
            }
        }
        let mut random = Lcg(0x6b0);
        for _ in 0..(1 << 19) {
            let x = f32::from_bits((127 << 23) | (random.next_u32() & 0x7f_ffff));
            let a = f32::from_bits((127 << 23) | (random.next_u32() & 0x7f_ffff));
            out.push([x, a]);
            out.push([
                f32::from_bits(random.next_u32()),
                f32::from_bits(random.next_u32()),
            ]);
        }
        out
    }

    /// The adapter `WGPU_BACKEND` and `VK_ICD_FILENAMES` select, its name,
    /// and per input `(divide, divide_long)` as bits.
    fn run(inputs: &[[f32; 2]]) -> Option<(String, Vec<[u32; 2]>)> {
        let _permit = iced_texture_cache::testing::gpu_permit::acquire();
        let instance = iced_texture_cache::testing::probing_wgpu(|| {
            wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
                ..Default::default()
            })
        });
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .ok()?;
        let name = format!(
            "{} ({:?})",
            adapter.get_info().name,
            adapter.get_info().backend
        );
        let (device, queue) =
            block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
        let source = [
            include_str!("../../../src/shader/divide.wgsl"),
            include_str!("../../data/divide_long.wgsl"),
            PROBE,
        ]
        .concat();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("divide"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("divide"),
            layout: None,
            module: &module,
            entry_point: Some("probe"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bytes: Vec<u8> = inputs
            .iter()
            .flat_map(|[x, a]| x.to_le_bytes().into_iter().chain(a.to_le_bytes()))
            .collect();
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("divide inputs"),
            contents: &bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let size = (inputs.len() * 8) as u64;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("divide out"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("divide readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("divide"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((inputs.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
        queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let bytes = readback.slice(..).get_mapped_range().to_vec();
        let values = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| {
                [
                    u32::from_le_bytes(b[..4].try_into().expect("four bytes")),
                    u32::from_le_bytes(b[4..].try_into().expect("four bytes")),
                ]
            })
            .collect();
        Some((name, values))
    }

    /// On the GPU, the shader's `divide` is its long division bit for bit
    /// on every input, and both are the CPU's IEEE quotient wherever the
    /// operands and the quotient are normal (elsewhere both are WGSL's
    /// `/`, which the adapter may round or flush as it likes).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_divide_is_the_long_division() {
        let inputs = inputs();
        let Some((name, out)) = run(&inputs) else {
            panic!("no adapter");
        };
        let mut differ = Vec::new();
        let mut inexact = Vec::new();
        let mut exact_path = 0_u64;
        for (&[x, a], &[new, old]) in inputs.iter().zip(&out) {
            let (new, old) = (f32::from_bits(new), f32::from_bits(old));
            if !same(new, old) && differ.len() < 20 {
                differ.push(format!(
                    "{x:e} / {a:e}: divide {new:e}, divide_long {old:e}"
                ));
            }
            let q = x / a;
            if x.is_normal() && a.is_normal() && q.is_normal() {
                exact_path += 1;
                if (!same(new, q) || !same(long(x, a), q)) && inexact.len() < 20 {
                    inexact.push(format!("{x:e} / {a:e}: divide {new:e}, cpu {q:e}"));
                }
            }
        }
        assert!(
            differ.is_empty(),
            "{name}: divide differs from divide_long:\n{}",
            differ.join("\n")
        );
        assert!(
            inexact.is_empty(),
            "{name}: not the IEEE quotient:\n{}",
            inexact.join("\n")
        );
        // The inputs reach the exact path at all.
        assert!(exact_path > 0, "{name}: no quotient took the exact path");
    }
}

/// The exhaustive sweep: the nightly tier (release).
mod nightly {
    use super::*;

    /// Exhaustive in the dividend: every significand of [1, 2) over 64
    /// divisors (`DIVIDE_SWEEP_DIVISORS` for more; 13 s for 64 on 16 cores),
    /// every estimate error within 8 floats. Hours unoptimised; the nightly
    /// tier runs it in release (`./ci.sh nightly`).
    #[test]
    #[ignore = "nightly: exhaustive, in release"]
    fn every_dividend_significand_over_64_divisors() {
        let count = std::env::var("DIVIDE_SWEEP_DIVISORS")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(64);
        let divisors = divisors(count);
        let failures: Vec<String> = std::thread::scope(|scope| {
            let workers: Vec<_> = divisors
                .chunks(divisors.len().div_ceil(16))
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut wrong = Vec::new();
                        for &d in chunk {
                            let a = f32::from_bits((127 << 23) | (d & 0x7f_ffff));
                            for m in 0..0x80_0000_u32 {
                                let x = f32::from_bits((127 << 23) | m);
                                let reference = long(x, a);
                                for err in -8..=8 {
                                    if !same(fast(x, a, err), reference) && wrong.len() < 5 {
                                        wrong.push(format!("{x:e} / {a:e}, err {err}"));
                                    }
                                }
                            }
                        }
                        wrong
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().expect("worker"))
                .collect()
        });
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
