//! Whether the adapter's shader compiler keeps `f32` arithmetic as written
//! (review round 7, item 6). WGSL and SPIR-V promise no IEEE strictness: a
//! driver may treat `f32` as real and fold `(s + h) − (s − h)` into `2h`
//! (this machine's default Vulkan adapter did, in `gradient.wgsl`, review
//! round 6), reassociate a sum, or contract `a − b·c` into one fused
//! multiply-add. The shaders keep every sum whose rounding is the point
//! (`gradient.wgsl`'s `opaque`) from the compiler's algebra.
//!
//! One compute shader evaluates each cancellation pattern the shaders hold
//! twice, as written and through `opaque` — an XOR of the value's bits with
//! a uniform that is always 0 — from inputs the compiler cannot see. The
//! guarded forms must come out exactly as the CPU rounds them on every
//! adapter (asserted); the plain forms are reported, as evidence of what the
//! adapter's compiler does (`kept`, `folded` to the real-number result,
//! `fused` into a multiply-add, or `other`). A compute shader is not a
//! fragment shader, and a compiler's choices depend on context, so this is
//! evidence, not proof: the shaders' own tests carry the cases that matter
//! (`gradients.rs`'s `a_repeating_radial_far_from_its_stops_…`, folded in
//! the fragment stage as here). Round 8 adds every operation left
//! unguarded, in the shader's own shape (`local`'s `outer − inner`, a fan
//! or disk edge, the fan's `t1`, `partial`'s piece end and quadrature
//! node), so the parity contract (`docs/design/gradient.md`) can say per
//! adapter which of them a compiler folds. Item 4 adds the read object's
//! arithmetic (D44 T2-c: `composite.wgsl`'s `read_row` and `read_point`,
//! the products and sums guarded, the quotient the exact `divide`).
#![cfg(feature = "wgpu")]
// The patterns are cancellations on purpose, named as the shaders name them.
#![allow(clippy::eq_op, clippy::many_single_char_names)]

use iced_test::futures::futures::executor::block_on;
use wgpu::util::DeviceExt as _;

/// The patterns, the `i`th from `v[i]`: as written into `out[2i]`, guarded
/// into `out[2i + 1]`.
const SHADER: &str = r"
struct Inputs {
    // x: 0, which `opaque` XORs in; the rest unused.
    key: vec4<u32>,
    v: array<vec4<f32>, 18>,
}
@group(0) @binding(0) var<uniform> inputs: Inputs;
@group(0) @binding(1) var<storage, read_write> out: array<f32, 36>;

fn opaque(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ inputs.key.x); }

@compute @workgroup_size(1)
fn main() {
    // (s + h) − (s − h): a footprint's width from its ends.
    let a = inputs.v[0];
    out[0] = (a.x + a.y) - (a.x - a.y);
    out[1] = opaque(a.x + a.y) - opaque(a.x - a.y);
    // (a + b) − a.
    let b = inputs.v[1];
    out[2] = (b.x + b.y) - b.x;
    out[3] = opaque(b.x + b.y) - b.x;
    // f + (x − f): a period's start added back to a reduction.
    let c = inputs.v[2];
    out[4] = c.x + (c.y - c.x);
    out[5] = c.x + opaque(c.y - c.x);
    // (y − o) − (x − o): an interval measured from a shifted origin.
    let d = inputs.v[3];
    out[6] = (d.z - d.x) - (d.y - d.x);
    out[7] = opaque(d.z - d.x) - opaque(d.y - d.x);
    // 1 − (1 − x): a mirror undone.
    let e = inputs.v[4];
    out[8] = e.y - (e.y - e.x);
    out[9] = e.y - opaque(e.y - e.x);
    // ((r + w) − r) − w: `piece`'s resolution test.
    let f = inputs.v[5];
    out[10] = (opaque(f.x + f.y) - f.x) - f.y;
    out[11] = opaque(opaque(f.x + f.y) - f.x) - f.y;
    // a − b·c: a phase reduction's `x − L·⌊x/L⌋`, a shift.
    let g = inputs.v[6];
    out[12] = g.x - g.y * g.z;
    out[13] = g.x - opaque(g.y * g.z);
    // a·d − b·c: a determinant.
    let h = inputs.v[7];
    out[14] = h.x * h.w - h.y * h.z;
    out[15] = opaque(h.x * h.w) - opaque(h.y * h.z);
    // x − L·⌊x / L⌋: a phase reduction (the same contraction as a clip
    // plane's `0.5 + a·x + b·y + c`). Guarded, the quotient is the exact
    // `divide` (`divide.wgsl`), as `gradient.wgsl` takes it (D17): RADV's
    // `/` lands an ulp below the integer quotient here.
    let m = inputs.v[8];
    out[16] = m.x - m.y * floor(m.x / m.y);
    out[17] = m.x - opaque(m.y * floor(divide(m.x, m.y)));
    // x − (y − z): a point from a corner's centre (`size − r`).
    let n = inputs.v[9];
    out[18] = n.x - (n.y - n.z);
    out[19] = n.x - opaque(n.y - n.z);
    // (r − d)·(r + d): a chord's half-length squared (`disk_area`).
    let q = inputs.v[10];
    out[20] = (q.x - q.y) * (q.x + q.y);
    out[21] = opaque(q.x - q.y) * (q.x + q.y);
    // (½a + ½b) − (½a − ½b): `local`'s ramp width, `outer − inner`.
    let l = inputs.v[11];
    out[22] = (0.5 * l.x + 0.5 * l.y) - (0.5 * l.x - 0.5 * l.y);
    out[23] = opaque(0.5 * l.x + 0.5 * l.y) - opaque(0.5 * l.x - 0.5 * l.y);
    // (r + ½j − ½k) − (r − ½j − ½k): a fan or disk edge, `vᵢ₊₁ − vᵢ`.
    let ev = inputs.v[12];
    out[24] = (ev.x + ev.y * 0.5 + ev.z * -0.5) - (ev.x + ev.y * -0.5 + ev.z * -0.5);
    out[25] = opaque(ev.x + ev.y * 0.5 + ev.z * -0.5) - opaque(ev.x + ev.y * -0.5 + ev.z * -0.5);
    // u + (θ − (u − 360·⌊u/360⌋)): the fan's unwrapped angle, `t1`.
    let fan = inputs.v[13];
    out[26] = fan.x + (fan.y - (fan.x - 360.0 * floor(fan.x / 360.0)));
    out[27] = fan.x + opaque(fan.y - (fan.x - 360.0 * floor(divide(fan.x, 360.0))));
    // s + p·(e − s): `partial`'s graded piece end.
    let pe = inputs.v[14];
    out[28] = pe.x + pe.z * (pe.y - pe.x);
    out[29] = pe.x + opaque(pe.z * (pe.y - pe.x));
    // ½(a + b) + ½(b − a)·x: `partial`'s and `local`'s quadrature node.
    let qn = inputs.v[15];
    out[30] = 0.5 * (qn.x + qn.y) + 0.5 * (qn.y - qn.x) * qn.z;
    out[31] = 0.5 * (qn.x + qn.y) + opaque(0.5 * (qn.y - qn.x) * qn.z);
    // (h0·x + h1·y) + h2: one row of the read object (`composite.wgsl`'s
    // `read_row`, D44 R2 step 3), here with y = x; guarded as `read_row`
    // guards it, every product and sum.
    let rr = inputs.v[16];
    out[32] = rr.x * rr.w + rr.y * rr.w + rr.z;
    out[33] = opaque(opaque(opaque(rr.x * rr.w) + opaque(rr.y * rr.w)) + rr.z);
    // U + u/w: the read object's texel coordinate (`read_point`, step 4),
    // guarded through the exact `divide`.
    let rd = inputs.v[17];
    out[34] = rd.x + rd.y / rd.z;
    out[35] = opaque(rd.x + divide(rd.y, rd.z));
}
";

/// What the CPU computes for each pattern (IEEE `f32`, never fused), and
/// the real-number (folded) and fused results.
struct Pattern {
    name: &'static str,
    inputs: [f32; 4],
    ieee: f32,
    folded: f32,
    fused: f32,
}

// Written as the shader writes them (`0.5 * (a + b)`, not a midpoint).
#[allow(clippy::too_many_lines, clippy::manual_midpoint)]
fn patterns() -> Vec<Pattern> {
    let (s, h) = (1e8_f32, 1.0_f32);
    let (r, w) = (359.999_f32, 1e-9_f32);
    let b = 1.0_f32 + 2f32.powi(-12);
    let a = 1.0_f32 + 2f32.powi(-11);
    let (x, l) = (1.0e9_f32 + 64.0, 360.0_f32);
    let d0 = 10_000.0_f32;
    // Each chosen so the CPU's rounding differs from the folded or fused
    // result (asserted in the test).
    let (la, lb) = (1.0_f32, 3.3e-4_f32);
    let (er, ej, ek) = (15.3_f32, 1.1e-3_f32, 0.7_f32);
    let (fu, ft) = (359.9_f32, 1.0e-3_f32);
    let (ps, pe, pp) = (0.1_f32, 7.3_f32, 0.3_f32);
    let (qa, qb, qx) = (0.795_193_55_f32, 9.482_053_f32, 0.774_596_7_f32);
    vec![
        Pattern {
            name: "(s + h) - (s - h)",
            inputs: [s, h, 0.0, 0.0],
            ieee: (s + h) - (s - h),
            folded: 2.0 * h,
            fused: f32::NAN,
        },
        Pattern {
            name: "(a + b) - a",
            inputs: [s, h, 0.0, 0.0],
            ieee: (s + h) - s,
            folded: h,
            fused: f32::NAN,
        },
        Pattern {
            name: "f + (x - f)",
            inputs: [s, 3.0, 0.0, 0.0],
            ieee: s + (3.0 - s),
            folded: 3.0,
            fused: f32::NAN,
        },
        Pattern {
            name: "(y - o) - (x - o)",
            inputs: [s, 1.0, 4.0, 0.0],
            ieee: (4.0 - s) - (1.0 - s),
            folded: 3.0,
            fused: f32::NAN,
        },
        Pattern {
            name: "1 - (1 - x)",
            inputs: [1e-10, 1.0, 0.0, 0.0],
            ieee: 1.0 - (1.0 - 1e-10_f32),
            folded: 1e-10,
            fused: f32::NAN,
        },
        Pattern {
            name: "((r + w) - r) - w",
            inputs: [r, w, 0.0, 0.0],
            ieee: ((r + w) - r) - w,
            folded: 0.0,
            fused: f32::NAN,
        },
        Pattern {
            name: "a - b*c",
            inputs: [a, b, b, 0.0],
            ieee: a - b * b,
            folded: f32::NAN,
            fused: (-b).mul_add(b, a),
        },
        Pattern {
            name: "a*d - b*c",
            inputs: [b, b, b, b],
            ieee: b * b - b * b,
            folded: f32::NAN,
            fused: b.mul_add(b, -(b * b)),
        },
        Pattern {
            name: "x - L*floor(x/L)",
            inputs: [x, l, 0.0, 0.0],
            ieee: x - l * (x / l).floor(),
            folded: f32::NAN,
            fused: (-l).mul_add((x / l).floor(), x),
        },
        Pattern {
            name: "x - (y - z)",
            inputs: [s, s, 3.0, 0.0],
            ieee: s - (s - 3.0),
            folded: 3.0,
            fused: f32::NAN,
        },
        Pattern {
            name: "(r - d)*(r + d)",
            inputs: [d0 + 1.0, d0, 0.0, 0.0],
            ieee: ((d0 + 1.0) - d0) * ((d0 + 1.0) + d0),
            folded: (d0 + 1.0) * (d0 + 1.0) - d0 * d0,
            fused: f32::NAN,
        },
        Pattern {
            name: "outer - inner",
            inputs: [la, lb, 0.0, 0.0],
            ieee: (0.5 * la + 0.5 * lb) - (0.5 * la - 0.5 * lb),
            folded: lb,
            fused: f32::NAN,
        },
        Pattern {
            name: "edge v[i+1] - v[i]",
            inputs: [er, ej, ek, 0.0],
            ieee: (er + ej * 0.5 + ek * -0.5) - (er + ej * -0.5 + ek * -0.5),
            folded: ej,
            fused: f32::NAN,
        },
        Pattern {
            name: "fan t1",
            inputs: [fu, ft, 0.0, 0.0],
            ieee: fu + (ft - (fu - 360.0 * (fu / 360.0).floor())),
            folded: ft,
            fused: f32::NAN,
        },
        Pattern {
            name: "s + p*(e - s)",
            inputs: [ps, pe, pp, 0.0],
            ieee: ps + pp * (pe - ps),
            folded: f32::NAN,
            fused: pp.mul_add(pe - ps, ps),
        },
        Pattern {
            name: "mid + half*x",
            inputs: [qa, qb, qx, 0.0],
            ieee: 0.5 * (qa + qb) + 0.5 * (qb - qa) * qx,
            folded: f32::NAN,
            fused: (0.5 * (qb - qa)).mul_add(qx, 0.5 * (qa + qb)),
        },
        // The products cancel exactly as rounded; contracted, the second
        // keeps the first's rounding error (-2^-24 from 1).
        Pattern {
            name: "read row",
            inputs: [b, -b, 1.0, b],
            ieee: (b * b + -b * b) + 1.0,
            folded: f32::NAN,
            fused: (-b).mul_add(b, b * b) + 1.0,
        },
        // D17's quotient, where RADV's `/` lands an ulp off.
        Pattern {
            name: "read U + u/w",
            inputs: [3.0, x, l, 0.0],
            ieee: 3.0 + x / l,
            folded: f32::NAN,
            fused: f32::NAN,
        },
    ]
}

/// The adapter `WGPU_BACKEND` and `VK_ICD_FILENAMES` select, its name, and
/// the outputs of `SHADER` on it.
fn run(patterns: &[Pattern]) -> Option<(String, Vec<f32>)> {
    // A share of the cross-process device budget, dropped after the device.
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

    // The key (0), then each pattern's inputs at `v[i]`.
    let mut data = vec![0.0_f32; 4 + 18 * 4];
    for (i, pattern) in patterns.iter().enumerate() {
        data[4 + 4 * i..8 + 4 * i].copy_from_slice(&pattern.inputs);
    }
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shader_algebra inputs"),
        contents: &bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let size = 36 * 4;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shader_algebra output"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shader_algebra readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shader_algebra"),
        source: wgpu::ShaderSource::Wgsl(
            [include_str!("../src/shader/divide.wgsl"), SHADER]
                .concat()
                .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("shader_algebra"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shader_algebra"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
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
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let bytes = readback.slice(..).get_mapped_range().to_vec();
    let values = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Some((name, values))
}

/// What the plain form came out as.
fn verdict(got: f32, pattern: &Pattern) -> &'static str {
    if got.to_bits() == pattern.ieee.to_bits() {
        "kept"
    } else if got.to_bits() == pattern.folded.to_bits() {
        "folded"
    } else if got.to_bits() == pattern.fused.to_bits() {
        "fused"
    } else {
        "other"
    }
}

/// Every guarded pattern exactly as the CPU rounds it; every plain one
/// reported.
#[test]
#[ignore = "needs a GPU adapter"]
fn guarded_arithmetic_rounds_as_the_cpu_on_the_gpu() {
    let patterns = patterns();
    // Each probe tells its outcomes apart (a NaN outcome does not apply).
    for pattern in &patterns {
        assert!(
            pattern.ieee != pattern.folded && pattern.ieee != pattern.fused,
            "{}: the CPU's result is the folded or fused one",
            pattern.name,
        );
    }
    let Some((name, out)) = run(&patterns) else {
        panic!("no adapter");
    };
    eprintln!("adapter: {name}");
    let mut wrong = Vec::new();
    for (i, pattern) in patterns.iter().enumerate() {
        let (plain, guarded) = (out[2 * i], out[2 * i + 1]);
        eprintln!(
            "algebra: {:<20} plain {:<6} ({plain:e}), guarded {} ({guarded:e}); cpu {:e}",
            pattern.name,
            verdict(plain, pattern),
            verdict(guarded, pattern),
            pattern.ieee,
        );
        if guarded.to_bits() != pattern.ieee.to_bits() {
            wrong.push(pattern.name);
        }
    }
    assert!(
        wrong.is_empty(),
        "{name}: guarded forms not as the CPU: {wrong:?}"
    );
}
