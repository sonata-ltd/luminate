//! Whether the adapter's shader compiler keeps the filter shader's sums,
//! products and divisions as the CPU rounds them (item 4, D1), in the style
//! of `shader_algebra.rs`: one compute shader built from the filter
//! shader's own source (`shader/pairwise.wgsl` + `shader/effect.wgsl`)
//! evaluates, from inputs the compiler cannot see,
//! - weighted sums of `n` terms through the guarded tree (`pairwise_push`
//!   of `guard(w·v)`, `pairwise_total`), through the same tree unguarded,
//!   and sequentially as the shader summed before D1 (`s + w·v`);
//! - quotients `x / a` through WGSL's `/` and through `divide`;
//! - matrix rows through `matrix_row` and written plainly.
//!
//! The guarded forms must equal the CPU's (`Pairwise`, IEEE `/`,
//! `MatrixPass::apply`'s left-to-right row) bit for bit on every adapter:
//! asserted. The plain forms are reported per adapter: `kept` (as the CPU),
//! `fused` (a product contracted into a fused multiply-add) or `other`,
//! with counts. A compute shader is not a fragment shader, so this is
//! evidence, not proof; `filter_parity.rs` holds the fragment shaders
//! themselves to the executor.
#![cfg(feature = "wgpu")]
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use iced_animate::filter::Pairwise;
use iced_test::futures::futures::executor::block_on;
use wgpu::util::DeviceExt as _;

const PROBE: &str = r"
@group(1) @binding(0) var<storage, read> f: array<f32>;
@group(1) @binding(1) var<storage, read> u: array<u32>;
@group(1) @binding(2) var<storage, read_write> out: array<vec4<f32>>;

fn term(at: u32) -> vec4<f32> {
    return vec4<f32>(f[at + 1u], f[at + 2u], f[at + 3u], f[at + 4u]);
}

@compute @workgroup_size(1)
fn probe() {
    let sums = u[0];
    let divisions = u[1];
    let rows = u[2];
    for (var s = 0u; s < sums; s++) {
        let first = u[3u + 2u * s];
        let n = u[4u + 2u * s];
        // Initialised explicitly: a declaration alone in a loop body is
        // zeroed once, not per iteration, by this toolchain (measured).
        var guarded = Pairwise();
        var plain: array<vec4<f32>, 17>;
        var count = 0u;
        var sequential = vec4<f32>(0.0);
        for (var i = 0u; i < n; i++) {
            let at = first + 5u * i;
            let w = f[at];
            let v = term(at);
            pairwise_push(&guarded, guard(w * v));
            sequential = sequential + w * v;
            // The same tree, unguarded.
            var carry = w * v;
            var bits = count;
            var level = 0u;
            loop {
                if ((bits & 1u) == 0u) {
                    break;
                }
                carry = plain[level] + carry;
                bits = bits >> 1u;
                level = level + 1u;
            }
            plain[level] = carry;
            count = count + 1u;
        }
        var total = vec4<f32>(0.0);
        var started = false;
        var bits = count;
        var level = 0u;
        loop {
            if (bits == 0u) {
                break;
            }
            if ((bits & 1u) == 1u) {
                if (started) {
                    total = plain[level] + total;
                } else {
                    total = plain[level];
                    started = true;
                }
            }
            bits = bits >> 1u;
            level = level + 1u;
        }
        out[3u * s] = pairwise_total(&guarded);
        out[3u * s + 1u] = total;
        out[3u * s + 2u] = sequential;
    }
    let div_at = u[3u + 2u * sums];
    for (var i = 0u; i < divisions; i++) {
        let x = f[div_at + 2u * i];
        let a = f[div_at + 2u * i + 1u];
        out[3u * sums + i] = vec4<f32>(x / a, divide(x, a), 0.0, 0.0);
    }
    let row_at = u[4u + 2u * sums];
    for (var i = 0u; i < rows; i++) {
        let at = row_at + 9u * i;
        let k = vec4<f32>(f[at], f[at + 1u], f[at + 2u], f[at + 3u]);
        let constant = f[at + 4u];
        let c = vec4<f32>(f[at + 5u], f[at + 6u], f[at + 7u], f[at + 8u]);
        let written = k.x * c.r + k.y * c.g + k.z * c.b + k.w * c.a + constant;
        out[3u * sums + divisions + i] = vec4<f32>(written, matrix_row(k, constant, c), 0.0, 0.0);
    }
}
";

/// A deterministic generator, uniform in `[0, 1)`.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

struct Sum {
    terms: Vec<(f32, [f32; 4])>,
}

impl Sum {
    fn pairwise(&self) -> [f32; 4] {
        let mut s = Pairwise::new();
        for (w, v) in &self.terms {
            s.push(v.map(|c| w * c));
        }
        s.total()
    }

    fn sequential(&self) -> [f32; 4] {
        let mut s = [0.0_f32; 4];
        for (w, v) in &self.terms {
            for c in 0..4 {
                s[c] += w * v[c];
            }
        }
        s
    }

    fn sequential_fused(&self) -> [f32; 4] {
        let mut s = [0.0_f32; 4];
        for (w, v) in &self.terms {
            for c in 0..4 {
                s[c] = w.mul_add(v[c], s[c]);
            }
        }
        s
    }
}

fn same(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn sums(random: &mut Lcg) -> Vec<Sum> {
    let mut out = Vec::new();
    for n in [2_usize, 3, 4, 5, 7, 16, 33, 171, 283, 1000, 2049, 4097] {
        for _ in 0..3 {
            // Weights of a blur's shape and magnitudes over binades; values
            // over binades (what makes the grouping show in the bits).
            let terms = (0..n)
                .map(|i| {
                    let t = (i as f64 - n as f64 / 2.0) / (n as f64 / 6.0);
                    let w = ((-0.5 * t * t).exp() * (0.5 + random.unit())) as f32 / n as f32;
                    let v = std::array::from_fn(|_| {
                        (random.unit() * 2f64.powi(-(random.unit() * 12.0) as i32)) as f32
                    });
                    (w, v)
                })
                .collect();
            out.push(Sum { terms });
        }
    }
    out
}

/// The adapter `WGPU_BACKEND` and `VK_ICD_FILENAMES` select, its name, and
/// the probe's outputs.
#[allow(clippy::too_many_lines)] // a device, buffers, a dispatch, a readback
fn run(floats: &[f32], words: &[u32], outputs: usize) -> Option<(String, Vec<[f32; 4]>)> {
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
        include_str!("../src/shader/pairwise.wgsl"),
        include_str!("../src/shader/divide.wgsl"),
        include_str!("../src/shader/effect.wgsl"),
        PROBE,
    ]
    .concat();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("pairwise_sum"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pairwise_sum"),
        layout: None,
        module: &module,
        entry_point: Some("probe"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let storage = |label, contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let f = storage("pairwise_sum f", bytemuck_f32(floats).as_slice());
    let u: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let u = storage("pairwise_sum u", &u);
    // The filter shader's `Params`: all zero, so `key` is 0.
    let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pairwise_sum params"),
        contents: &[0_u8; 64],
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let size = (outputs * 16) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pairwise_sum out"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pairwise_sum readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pairwise_sum params"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 3,
            resource: params.as_entire_binding(),
        }],
    });
    let group1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pairwise_sum io"),
        layout: &pipeline.get_bind_group_layout(1),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: f.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group0, &[]);
        pass.set_bind_group(1, &group1, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let bytes = readback.slice(..).get_mapped_range().to_vec();
    let values = bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|b| {
            std::array::from_fn(|c| {
                f32::from_le_bytes(b[4 * c..4 * c + 4].try_into().expect("four bytes"))
            })
        })
        .collect();
    Some((name, values))
}

fn bytemuck_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The guarded forms exactly as the CPU rounds them; the plain ones
/// reported.
#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)] // the inputs, then each form's verdicts
fn gpu_guarded_sums_and_divisions_round_as_the_cpu() {
    let mut random = Lcg(0xD1);
    let sums = sums(&mut random);
    // Quotients of premultiplied colour by alpha: x ≤ a over binades.
    let divisions: Vec<(f32, f32)> = (0..4096)
        .map(|_| {
            let a = (random.unit() * 2f64.powi(-(random.unit() * 20.0) as i32)).max(1e-30);
            ((a * random.unit()) as f32, a as f32)
        })
        .collect();
    // Matrix rows: coefficients of CSS's range and past it, c in [0, 1].
    let rows: Vec<([f32; 5], [f32; 4])> = (0..4096)
        .map(|_| {
            let k = std::array::from_fn(|_| ((random.unit() - 0.4) * 30.0) as f32);
            let c = std::array::from_fn(|_| random.unit() as f32);
            (k, c)
        })
        .collect();
    // Layout: u = [sums, divisions, rows, (first, n) per sum, division
    // offset, row offset]; f = the sums' terms (w, v) then the pairs, then
    // the rows (5 coefficients, c).
    let mut floats = Vec::new();
    let mut words = vec![
        u32::try_from(sums.len()).unwrap(),
        u32::try_from(divisions.len()).unwrap(),
        u32::try_from(rows.len()).unwrap(),
    ];
    for sum in &sums {
        words.push(u32::try_from(floats.len()).unwrap());
        words.push(u32::try_from(sum.terms.len()).unwrap());
        for (w, v) in &sum.terms {
            floats.push(*w);
            floats.extend(v);
        }
    }
    words.push(u32::try_from(floats.len()).unwrap());
    for (x, a) in &divisions {
        floats.extend([*x, *a]);
    }
    words.push(u32::try_from(floats.len()).unwrap());
    for (k, c) in &rows {
        floats.extend(k);
        floats.extend(c);
    }
    let outputs = 3 * sums.len() + divisions.len() + rows.len();
    let Some((name, out)) = run(&floats, &words, outputs) else {
        panic!("no adapter");
    };
    eprintln!("adapter: {name}");
    let mut wrong = Vec::new();
    let (mut kept, mut fused, mut other, mut tree_kept) = (0, 0, 0, 0);
    for (i, sum) in sums.iter().enumerate() {
        let (guarded, tree, sequential) = (out[3 * i], out[3 * i + 1], out[3 * i + 2]);
        let n = sum.terms.len();
        if !same(guarded, sum.pairwise()) {
            wrong.push(format!("guarded pairwise sum of {n}"));
        }
        if same(tree, sum.pairwise()) {
            tree_kept += 1;
        }
        let verdict = if same(sequential, sum.sequential()) {
            kept += 1;
            "kept"
        } else if same(sequential, sum.sequential_fused()) {
            fused += 1;
            "fused"
        } else {
            other += 1;
            "other"
        };
        eprintln!(
            "algebra: sum of {n:>4}: guarded {}, unguarded tree {}, sequential {verdict}",
            if same(guarded, sum.pairwise()) {
                "as the CPU"
            } else {
                "DIFFERS"
            },
            if same(tree, sum.pairwise()) {
                "kept"
            } else {
                "other"
            },
        );
    }
    eprintln!(
        "algebra: sums: unguarded tree as the CPU {tree_kept} of {}; sequential `s + w·v` kept {kept}, fused {fused}, other {other}",
        sums.len()
    );
    let base = 3 * sums.len();
    let (mut plain_wrong, mut worst_ulps) = (0, 0_i64);
    for (i, (x, a)) in divisions.iter().enumerate() {
        let want = x / a;
        let [plain, exact, ..] = out[base + i];
        if exact.to_bits() != want.to_bits() {
            wrong.push(format!("divide({x:e}, {a:e}): {exact:e}, not {want:e}"));
        }
        if plain.to_bits() != want.to_bits() {
            plain_wrong += 1;
            worst_ulps =
                worst_ulps.max((i64::from(plain.to_bits()) - i64::from(want.to_bits())).abs());
        }
    }
    eprintln!(
        "algebra: divisions: WGSL `/` differs from IEEE on {plain_wrong} of {} (worst {worst_ulps} ulp); `divide` on {}",
        divisions.len(),
        wrong.iter().filter(|w| w.starts_with("divide")).count()
    );
    let base = base + divisions.len();
    let (mut row_kept, mut row_fused, mut row_other) = (0, 0, 0);
    for (i, (k, c)) in rows.iter().enumerate() {
        let want = k[0] * c[0] + k[1] * c[1] + k[2] * c[2] + k[3] * c[3] + k[4];
        let fused_row =
            k[3].mul_add(c[3], k[2].mul_add(c[2], k[1].mul_add(c[1], k[0] * c[0]))) + k[4];
        let [written, guarded, ..] = out[base + i];
        if guarded.to_bits() != want.to_bits() {
            wrong.push(format!("matrix_row {k:?} {c:?}: {guarded:e}, not {want:e}"));
        }
        if written.to_bits() == want.to_bits() {
            row_kept += 1;
        } else if written.to_bits() == fused_row.to_bits() {
            row_fused += 1;
        } else {
            row_other += 1;
        }
    }
    eprintln!(
        "algebra: matrix rows written plainly: kept {row_kept}, fused {row_fused}, other {row_other} of {}",
        rows.len()
    );
    assert!(
        wrong.is_empty(),
        "{name}: guarded forms not as the CPU ({}): {:?}",
        wrong.len(),
        &wrong[..wrong.len().min(8)]
    );
}
