//! Exact single-plane Over for a bounded native target. Read the same Stage S
//! operands and original destination in one transfer, then store the decided bytes.
use super::{Band, ContextPrimitive, Drawn, correction::Corrector};
use crate::blend::counts;
use crate::context::gpu_plan::GpuPlan;
use crate::coverage::{
    Q,
    run::{self, ElementOp, RunElement, Space},
};
use iced_core::Rectangle;
use iced_wgpu::wgpu;

pub(super) fn finish(
    corrector: &Corrector,
    primitive: &ContextPrimitive,
    drawn: &Drawn,
    band: &Band,
    target: &wgpu::TextureView,
    clip: Rectangle<u32>,
    encoder: &mut wgpu::CommandEncoder,
) {
    let plan = &primitive.plan;
    let [sx, sy, ex, ey] = plan.elements[0].1;
    let (sx, ex) = (sx.max(band.bounds[0]), ex.min(band.bounds[2]));
    let top = sy.max(band.bounds[1]);
    let bottom = ey.min(band.bounds[3]);
    let sample_pitch = (ex.saturating_sub(sx) * 16).next_multiple_of(256).max(256);
    let dest_pitch = (clip.width * 4).next_multiple_of(256);
    let dest_offset = u64::from(sample_pitch) * u64::from(bottom.saturating_sub(top));
    let staging = corrector.staging(dest_offset + u64::from(dest_pitch) * u64::from(clip.height));
    if ex > sx && bottom > top {
        let (ax, ay) = band.places[0];
        copy_rows(
            encoder,
            &staging,
            &drawn.atlas_texture,
            Rectangle {
                x: ax,
                y: ay,
                width: ex - sx,
                height: bottom - top,
            },
            sample_pitch,
            0,
        );
    }
    copy_rows(
        encoder,
        &staging,
        target.texture(),
        clip,
        dest_pitch,
        dest_offset,
    );
    let mut data = corrector.read(encoder, &staging);
    let (samples, destination) = data.split_at_mut(dest_offset as usize);
    let bgra = target.texture().format() == wgpu::TextureFormat::Bgra8UnormSrgb;
    let e = &plan.context.elements[0];
    let element = RunElement {
        footprint: &e.footprint,
        block: e.block,
        op: ElementOp::Over,
    };
    for row in 0..clip.height {
        let y = (i64::from(clip.y + row) - drawn.origin.1) as u32;
        for col in 0..clip.width {
            let x = (i64::from(clip.x + col) - drawn.origin.0) as u32;
            let area = coverage(plan, x, y);
            let off = (row * dest_pitch + 4 * col) as usize;
            let mut dst: [u8; 4] = destination[off..off + 4].try_into().unwrap();
            if bgra {
                dst.swap(0, 2);
            }
            let raw: [u32; 4] = if (sx..ex).contains(&x) && (top..bottom).contains(&y) {
                let i = ((y - top) * sample_pitch + (x - sx) * 16) as usize;
                std::array::from_fn(|c| {
                    u32::from_le_bytes(samples[i + 4 * c..i + 4 * c + 4].try_into().unwrap())
                })
            } else {
                [0; 4]
            };
            let mut out = decide(plan, &element, [x, y], raw, dst, area);
            if bgra {
                out.swap(0, 2);
            }
            destination[off..off + 4].copy_from_slice(&out);
        }
    }
    corrector.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: target.texture(),
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: clip.x,
                y: clip.y,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        destination,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(dest_pitch),
            rows_per_image: None,
        },
        wgpu::Extent3d {
            width: clip.width,
            height: clip.height,
            depth_or_array_layers: 1,
        },
    );
    counts::add(&counts::EXACT_PASSES, 1);
    counts::add(&counts::COPIES, 1);
    counts::add(
        &counts::COPIED_BYTES,
        u64::from(clip.width) * u64::from(clip.height) * 4,
    );
}
fn copy_rows(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::Buffer,
    source: &wgpu::Texture,
    rect: Rectangle<u32>,
    pitch: u32,
    offset: u64,
) {
    let Rectangle {
        x,
        y,
        width: w,
        height: h,
    } = rect;
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: source,
            mip_level: 0,
            origin: wgpu::Origin3d { x, y, z: 0 },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: target,
            layout: wgpu::TexelCopyBufferLayout {
                offset,
                bytes_per_row: Some(pitch),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
}

pub(super) fn decide(
    plan: &GpuPlan,
    element: &RunElement<'_>,
    [x, y]: [u32; 2],
    raw: [u32; 4],
    dst: [u8; 4],
    area: [u32; 4],
) -> [u8; 4] {
    let s = raw.map(|v| v & 0x01ff_ffff);
    let identity =
        (raw[0] >> 25) | ((raw[1] >> 25) << 7) | ((raw[2] >> 25) << 14) | ((raw[3] >> 25) << 21);
    if area[3] == 0
        && area[0] == 1 << 31
        && area[2] != 0
        && dst == [0; 4]
        && identity & (1 << 24) != 0
    {
        [
            (identity >> 16) as u8,
            (identity >> 8) as u8,
            identity as u8,
            ((s[3] * 255 + (1 << 23)) >> 24) as u8,
        ]
    } else {
        let lo = endpoint(s, dst, area[0]);
        if area[3] == 0 && (area[0] == area[1] || lo == endpoint(s, dst, area[1])) {
            lo
        } else {
            let operands = s.map(|v| Q::new(v.into(), (1u32 << 24).into()));
            run::evaluate_pixel(
                std::slice::from_ref(element),
                &[operands],
                &run::decode(Space::Linear, dst),
                Space::Linear,
                plan.origin[0] + x as i32,
                plan.origin[1] + y as i32,
            )
            .expect("exact single plane pixel")
            .byte
        }
    }
}

/// Decode the single-plane proof from the same packed tile and cut-region
/// records used by the GPU. Bounds are inclusive multiples of 2^-31.
pub(super) fn coverage(plan: &crate::context::gpu_plan::GpuPlan, x: u32, y: u32) -> [u32; 4] {
    let tile_size = crate::context::gpu_plan::TILE as u32;
    let d = [x % tile_size, y % tile_size];
    let offset = (plan.sections[0] + (y / tile_size * plan.tiles_x + x / tile_size) * 4) as usize;
    let tile = plan.texels[offset];
    let bit = d[1] * tile_size + d[0];
    let words = &plan.texels[offset + 2..offset + 4];
    let word = bit / 32;
    let mask = words[(word / 4) as usize][(word % 4) as usize];
    if mask & (1 << (bit % 32)) != 0 {
        let rank = (mask & ((1 << (bit % 32)) - 1)).count_ones()
            + words
                .iter()
                .flatten()
                .take(word as usize)
                .map(|w| w.count_ones())
                .sum::<u32>();
        let record = plan.texels[(plan.sections[4] + tile[3] + rank) as usize];
        if record[1] == 0 {
            return [0, record[2].min(1 << 31), 0, record[3] & 1];
        }
        let span = plan.texels[(plan.sections[5] + 2 * record[0] + 1) as usize];
        return [span[2], span[3], record[3] >> 1, record[3] & 1];
    }
    if tile[1] == 0 {
        return [0; 4];
    }
    if plan.texels[offset + 1][0] & 1 == 0 {
        let entry = plan.texels[(plan.sections[1] + tile[0]) as usize];
        if (0..entry[2]).any(|i| {
            let l = plan.texels[(plan.sections[2] + entry[1] + i) as usize]
                .map(|v| i64::from(v as i32));
            l[0] * i64::from(2 * d[0] + 1) + l[1] * i64::from(2 * d[1] + 1) + l[2] < 0
        }) {
            return [0; 4];
        }
    }
    [1 << 31, 1 << 31, 1, 0]
}

/// Each component of linear source-over is affine in covered area. Equal
/// encoded channels and alpha at both bounds certify the entire interval:
/// the colour cap is fixed throughout when the rounded alpha is fixed.
fn endpoint(s: [u32; 4], dst: [u8; 4], area: u32) -> [u8; 4] {
    if area == 0 || s == [0; 4] {
        let cap = iced_animate::premultiplied::srgb_cap()[usize::from(dst[3])];
        return [dst[0].min(cap), dst[1].min(cap), dst[2].min(cap), dst[3]];
    }
    let a = i128::from(area);
    let alpha = i128::from(dst[3])
        + ((i128::from(255 - dst[3]) * i128::from(s[3]) * a + (1i128 << 54)) >> 55);
    let cap = iced_animate::premultiplied::srgb_cap()[alpha as usize];
    let mut out = [0, 0, 0, alpha as u8];
    for c in 0..3 {
        let d = i128::from(crate::coverage::table::LINEAR[usize::from(dst[c])]);
        let value = d + ((((i128::from(s[c]) << 24) - i128::from(s[3]) * d) * a) >> 55);
        out[c] = (crate::coverage::table::MIDPOINT.partition_point(|&v| i128::from(v) <= value)
            as u8)
            .min(cap);
    }
    out
}
