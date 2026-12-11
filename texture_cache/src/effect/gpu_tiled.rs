//! Tiled GPU filter execution for domains exceeding the texture side limit,
//! multipart GPU sources, and on-demand GPU tile providers.
//!
//! Every stage evaluates bounded GPU tiles (`width <= limit && height <= limit`)
//! strictly on the GPU with zero CPU readbacks, reusing pooled intermediate
//! textures across chunks and strips so peak memory stays bounded.

use std::sync::Arc;

use super::{
    Axis, FLAG_ACCUM, FLAG_CLAMP, FLAG_FROM_ALPHA, FLAG_GAMMA, FLAG_MASKED, FilterJob,
    FilterPipelines, GpuAlphaMask, GpuSource, PASS_BROADCAST, PASS_HALVE, PASS_HALVE_R, PASS_LINE,
    PASS_LOAD, PASS_MATRIX, PASS_SHADOW, PASS_TAPS, PASS_TAPS_R, Params, Pass, Plan, Run, Tex,
    TexelRect, WRAP_MIRROR, bounds, bytes_per_texel, height, intersect, intersect_regions, rel,
    relative_offset, side_limit, width,
};

/// Soft memory cap for a single tiled strip or output tile (`16 MiB`).
const STRIP_MEMORY_BUDGET: i64 = 16 << 20;

/// Soft memory cap for the per-run inter-stage GPU tile cache (`16 MiB`).
const STAGE_CACHE_BUDGET: u64 = 16 << 20;

/// Largest individual tile retained in the inter-stage cache (`4 MiB`).
const STAGE_CACHE_MAX_TILE: u64 = 4 << 20;

fn span(along: u32, r: TexelRect) -> (i64, i64) {
    if along == 0 {
        (r.x0, r.x1)
    } else {
        (r.y0, r.y1)
    }
}

fn perp(along: u32, r: TexelRect) -> (i64, i64) {
    if along == 0 {
        (r.y0, r.y1)
    } else {
        (r.x0, r.x1)
    }
}

fn make_rect(along: u32, a_lo: i64, a_hi: i64, p_lo: i64, p_hi: i64) -> TexelRect {
    if along == 0 {
        TexelRect::new(a_lo, p_lo, a_hi, p_hi)
    } else {
        TexelRect::new(p_lo, a_lo, p_hi, a_hi)
    }
}

fn place(along: u32, a: i32, p: i32) -> [i32; 2] {
    if along == 0 { [a, p] } else { [p, a] }
}

fn contains(outer: TexelRect, inner: TexelRect) -> bool {
    !outer.is_empty()
        && outer.x0 <= inner.x0
        && outer.y0 <= inner.y0
        && outer.x1 >= inner.x1
        && outer.y1 >= inner.y1
}

/// Maps an inclusive raw coordinate span `[raw_lo, raw_hi]` to the half-open
/// input span needed for a mirrored or transparent-edge tap pass.
fn taps_input_span(
    raw_lo: i64,
    raw_hi: i64,
    mirror_range: Option<(i64, i64)>,
    support_range: Option<(i64, i64)>,
) -> (i64, i64) {
    if let Some((m_lo, m_hi)) = mirror_range {
        crate::effect::run::reflect_span(raw_lo, raw_hi, m_lo, m_hi)
    } else {
        let (lo, hi) = (raw_lo, raw_hi.saturating_add(1));
        match support_range {
            Some((s_lo, s_hi)) => (lo.max(s_lo), hi.min(s_hi)),
            None => (lo, hi),
        }
    }
}

/// Partitions `rect` into row-major tiles of at most `tile_w × tile_h` texels.
fn rect_tiles(rect: TexelRect, tile_w: i64, tile_h: i64) -> Vec<TexelRect> {
    if rect.is_empty() {
        return vec![rect];
    }
    let tw = tile_w.max(1);
    let th = tile_h.max(1);
    let mut out = Vec::new();
    let mut y = rect.y0;
    while y < rect.y1 {
        let y1 = y.saturating_add(th).min(rect.y1);
        let mut x = rect.x0;
        while x < rect.x1 {
            let x1 = x.saturating_add(tw).min(rect.x1);
            out.push(TexelRect::new(x, y, x1, y1));
            x = x1;
        }
        y = y1;
    }
    out
}

fn tex_bytes(tex: &Tex) -> u64 {
    u64::from(tex.texture.width())
        * u64::from(tex.texture.height())
        * bytes_per_texel(tex.texture.format())
}

fn plan_uses_stage_cache(plan: &Plan, source: &GpuSource<'_>) -> bool {
    plan.passes().len() >= 2
        || matches!(source, GpuSource::Tiled { .. })
        || plan
            .passes()
            .iter()
            .any(|p| matches!(p, Pass::Shadow(_) | Pass::TextShadows(_)))
}

struct CachedStageTile {
    stage: usize,
    tex: Tex,
    bytes: u64,
    stamp: u64,
}

#[derive(Default)]
struct StageCache {
    enabled: bool,
    entries: Vec<CachedStageTile>,
    bytes: u64,
    clock: u64,
}

impl StageCache {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            entries: Vec::new(),
            bytes: 0,
            clock: 0,
        }
    }

    fn get(&mut self, stage: usize, req: TexelRect) -> Option<Tex> {
        if !self.enabled {
            return None;
        }
        let idx = self
            .entries
            .iter()
            .position(|entry| entry.stage == stage && contains(entry.tex.rect, req))?;
        self.clock += 1;
        self.entries[idx].stamp = self.clock;
        Some(self.entries[idx].tex.clone())
    }

    fn put(&mut self, stage: usize, tex: Tex) {
        if !self.enabled || tex.rect.is_empty() {
            return;
        }
        let bytes = tex_bytes(&tex);
        if bytes > STAGE_CACHE_MAX_TILE {
            return;
        }
        while self.bytes.saturating_add(bytes) > STAGE_CACHE_BUDGET {
            let Some((evict, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.stamp)
            else {
                break;
            };
            let removed = self.entries.swap_remove(evict);
            self.bytes = self.bytes.saturating_sub(removed.bytes);
        }
        self.clock += 1;
        self.bytes = self.bytes.saturating_add(bytes);
        self.entries.push(CachedStageTile {
            stage,
            tex,
            bytes,
            stamp: self.clock,
        });
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }
}

/// Checks whether a mirrored axis range `m_lo..m_hi` can be addressed by
/// `effect.wgsl`'s 32-bit `wrapped()` arithmetic with tiles up to `limit`.
fn mirror_axis_addressable(m_lo: i64, m_hi: i64, limit: i64) -> bool {
    let n = m_hi.saturating_sub(m_lo);
    if n <= 0 {
        return true;
    }
    if u32::try_from(n).is_err() {
        return false;
    }
    let Some(two_n) = n.checked_mul(2) else {
        return false;
    };
    two_n
        .checked_add(limit.saturating_mul(2))
        .and_then(|v| v.checked_add(4))
        .is_some_and(|v| i32::try_from(v).is_ok())
}

/// Executes `job` over `source` into `target` strictly on the GPU in bounded
/// tiles (`<= side_limit(device)`), returning `false` only if `limit < 4` or
/// a mirrored box's period overflows 32-bit shader addressing.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_tiled_gpu(
    pipelines: &FilterPipelines,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &mut GpuSource<'_>,
    job: &FilterJob,
    alpha_mask: Option<GpuAlphaMask<'_>>,
    target: &Arc<wgpu::TextureView>,
) -> bool {
    let limit = side_limit(device);
    if limit < 4 {
        return false;
    }
    let plan = job.plan();
    let formats = pipelines.formats(plan);
    let out_rect = job.in_lattice(job.target_rect());
    let mirror = job.mirror().map(|m| job.in_lattice(m));
    if let Some(m) = mirror
        && (!mirror_axis_addressable(m.x0, m.x1, limit)
            || !mirror_axis_addressable(m.y0, m.y1, limit))
    {
        return false;
    }

    let supports: Vec<Vec<TexelRect>> = match mirror {
        Some(m) => vec![vec![m]; plan.passes().len() + 1],
        None => plan.stage_extents(&[source.bounds()]),
    };

    let bpp = i64::try_from(bytes_per_texel(formats.rgba)).unwrap_or(8);
    let out_w = out_rect.x1.saturating_sub(out_rect.x0).max(1);
    let out_h = out_rect.y1.saturating_sub(out_rect.y0).max(1);
    let tile_w = out_w.min(limit);
    let max_texels = (STRIP_MEMORY_BUDGET / bpp).max(1);
    let tile_h = out_h.min(limit).min((max_texels / tile_w).max(1));
    let out_tiles = rect_tiles(out_rect, tile_w, tile_h);
    let use_cache = plan_uses_stage_cache(plan, source);

    let mut eval = TiledEvaluator {
        run: Run::new(
            pipelines,
            device,
            queue,
            "iced_texture_cache filter tiled",
            formats,
        ),
        source,
        job,
        plan,
        mirror,
        supports: &supports,
        cache: StageCache::new(use_cache),
    };
    for (index, tile) in out_tiles.into_iter().enumerate() {
        let current = eval.eval_stage(plan.passes().len(), tile);
        if eval.run.oversize {
            drop(current);
            eval.cache.clear();
            eval.run.abandon();
            return false;
        }
        eval.run
            .store_window(target, &current, out_rect, tile, index == 0, alpha_mask);
        drop(current);
    }
    eval.cache.clear();
    eval.run.submit();
    true
}

struct TiledEvaluator<'a, 's> {
    run: Run<'a>,
    source: &'a mut GpuSource<'s>,
    job: &'a FilterJob,
    plan: &'a Plan,
    mirror: Option<TexelRect>,
    supports: &'a [Vec<TexelRect>],
    cache: StageCache,
}

impl TiledEvaluator<'_, '_> {
    fn limit(&self) -> i64 {
        self.run.limit
    }

    fn copy_tex_into(&mut self, dst: &Tex, src: &Tex, dst_x: u32, dst_y: u32) {
        let w = width(src.rect);
        let h = height(src.rect);
        self.copy_tex_region(dst, src, 0, 0, dst_x, dst_y, w, h);
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_tex_region(
        &mut self,
        dst: &Tex,
        src: &Tex,
        src_x: u32,
        src_y: u32,
        dst_x: u32,
        dst_y: u32,
        w: u32,
        h: u32,
    ) {
        if w == 0 || h == 0 {
            return;
        }
        self.run.encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &src.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: src_x,
                    y: src_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &dst.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: dst_x,
                    y: dst_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Loads a bounded lattice rectangle `tile` (`width <= limit && height <= limit`)
    /// from `self.source` into a working-space RGBA float intermediate.
    #[allow(clippy::too_many_lines)]
    fn load_source(&mut self, tile: TexelRect) -> Tex {
        if tile.is_empty() {
            return self.run.blank(tile, self.run.formats.rgba);
        }
        let mut base_flags = if self.run.pipelines.format.is_srgb() {
            FLAG_GAMMA
        } else {
            0
        };
        let tile_local = self.job.in_source(tile);
        let (mask_rect, mask_radii, mask_radii_y, mask_origin) =
            if let Some(mask) = self.job.corners() {
                base_flags |= FLAG_MASKED;
                let (rect, radii, origin) = mask.relative_to((tile_local.x0, tile_local.y0));
                (rect, radii, mask.vertical_radii(), origin)
            } else {
                ([0.0; 4], [0.0; 4], [0.0; 4], [0; 2])
            };

        match self.source {
            GpuSource::Single { view, rect } => {
                let source_rect = *rect;
                let view = *view;
                self.run.load(view, self.job, tile, source_rect)
            }
            GpuSource::Multipart { parts, .. } => {
                let out = self.run.tex(tile, self.run.formats.rgba);
                let mut cleared = false;
                for part in *parts {
                    let owned = intersect(part.owned_rect, part.storage_rect);
                    let hit = intersect(tile, owned);
                    if hit.is_empty() {
                        continue;
                    }
                    let (Some(rx), Some(ry)) = (
                        relative_offset(tile.x0, part.storage_rect.x0),
                        relative_offset(tile.y0, part.storage_rect.y0),
                    ) else {
                        continue;
                    };
                    let src_size = [
                        i32::try_from(width(part.storage_rect)).unwrap_or(i32::MAX),
                        i32::try_from(height(part.storage_rect)).unwrap_or(i32::MAX),
                    ];
                    let scissor = [
                        u32::try_from(hit.x0 - tile.x0).unwrap_or(0),
                        u32::try_from(hit.y0 - tile.y0).unwrap_or(0),
                        width(hit),
                        height(hit),
                    ];
                    let params = Params {
                        rel: [rx, ry],
                        src_size,
                        flags: base_flags,
                        mask_rect,
                        mask_radii,
                        mask_radii_y,
                        mask_origin,
                        ..Params::default()
                    };
                    self.run.draw_into(
                        PASS_LOAD,
                        &out.view,
                        scissor,
                        !cleared,
                        part.view,
                        None,
                        &[],
                        params,
                    );
                    cleared = true;
                }
                if !cleared {
                    self.run.clear(&out);
                }
                out
            }
            GpuSource::Tiled { bounds, provider } => {
                let hit = intersect(tile, *bounds);
                if hit.is_empty() {
                    return self.run.blank(tile, self.run.formats.rgba);
                }
                let Some((view, storage_rect)) = provider(hit) else {
                    return self.run.blank(tile, self.run.formats.rgba);
                };
                let out = self.run.tex(tile, self.run.formats.rgba);
                let valid = intersect(hit, storage_rect);
                if valid.is_empty() {
                    self.run.clear(&out);
                    return out;
                }
                let (Some(rx), Some(ry)) = (
                    relative_offset(tile.x0, storage_rect.x0),
                    relative_offset(tile.y0, storage_rect.y0),
                ) else {
                    self.run.clear(&out);
                    return out;
                };
                let src_size = [
                    i32::try_from(width(storage_rect)).unwrap_or(i32::MAX),
                    i32::try_from(height(storage_rect)).unwrap_or(i32::MAX),
                ];
                let scissor = [
                    u32::try_from(valid.x0 - tile.x0).unwrap_or(0),
                    u32::try_from(valid.y0 - tile.y0).unwrap_or(0),
                    width(valid),
                    height(valid),
                ];
                let params = Params {
                    rel: [rx, ry],
                    src_size,
                    flags: base_flags,
                    mask_rect,
                    mask_radii,
                    mask_radii_y,
                    mask_origin,
                    ..Params::default()
                };
                self.run.draw_into(
                    PASS_LOAD,
                    &out.view,
                    scissor,
                    true,
                    &view,
                    None,
                    &[],
                    params,
                );
                // Submit before the provider can be called again so callers may
                // safely reuse a single GPU scratch texture across invocations.
                self.run.finish_batch();
                out
            }
        }
    }

    fn clip_to_stage(&self, stage: usize, rect: TexelRect) -> Option<TexelRect> {
        if let Some(m) = self.mirror {
            let hit = intersect(rect, m);
            (!hit.is_empty()).then_some(hit)
        } else {
            let hits = intersect_regions(&[rect], &self.supports[stage]);
            (!hits.is_empty()).then(|| bounds(&hits))
        }
    }

    /// Evaluates stage `stage` (`0` = loaded source, `k + 1` = output of pass `k`)
    /// over a bounded lattice rectangle `req` (`width <= limit && height <= limit`).
    fn eval_stage(&mut self, stage: usize, req: TexelRect) -> Tex {
        if req.is_empty() {
            return self.run.blank(req, self.run.formats.rgba);
        }
        let Some(active) = self.clip_to_stage(stage, req) else {
            return self.run.blank(
                TexelRect::new(req.x0, req.y0, req.x0, req.y0),
                self.run.formats.rgba,
            );
        };

        if let Some(cached) = self.cache.get(stage, active) {
            return cached;
        }

        // For intermediate stages of multi-pass chains (and on-demand tiled
        // sources), snap small requests to a fixed tile grid so overlapping
        // downstream tap windows reuse cached GPU tiles instead of recomputing
        // upstream passes.
        let grid_side = self.limit().min(256);
        let use_grid = self.cache.enabled
            && stage < self.plan.passes().len()
            && (stage > 0 || matches!(self.source, GpuSource::Tiled { .. }))
            && active.x1.saturating_sub(active.x0) <= grid_side
            && active.y1.saturating_sub(active.y0) <= grid_side;
        if use_grid {
            let gx0 = active.x0.div_euclid(grid_side);
            let gx1 = (active.x1 - 1).div_euclid(grid_side);
            let gy0 = active.y0.div_euclid(grid_side);
            let gy1 = (active.y1 - 1).div_euclid(grid_side);
            if gx0 == gx1 && gy0 == gy1 {
                let cell = TexelRect::new(
                    gx0.saturating_mul(grid_side),
                    gy0.saturating_mul(grid_side),
                    (gx0 + 1).saturating_mul(grid_side),
                    (gy0 + 1).saturating_mul(grid_side),
                );
                return self.eval_stage_cell(stage, cell);
            }
            let assembled = self.run.tex(active, self.run.formats.rgba);
            self.run.clear(&assembled);
            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    let cell = TexelRect::new(
                        gx.saturating_mul(grid_side),
                        gy.saturating_mul(grid_side),
                        (gx + 1).saturating_mul(grid_side),
                        (gy + 1).saturating_mul(grid_side),
                    );
                    let cell_tex = self.eval_stage_cell(stage, cell);
                    let hit = intersect(active, cell_tex.rect);
                    if !hit.is_empty() {
                        let sx = u32::try_from(hit.x0 - cell_tex.rect.x0).unwrap_or(0);
                        let sy = u32::try_from(hit.y0 - cell_tex.rect.y0).unwrap_or(0);
                        let dx = u32::try_from(hit.x0 - active.x0).unwrap_or(0);
                        let dy = u32::try_from(hit.y0 - active.y0).unwrap_or(0);
                        self.copy_tex_region(
                            &assembled,
                            &cell_tex,
                            sx,
                            sy,
                            dx,
                            dy,
                            width(hit),
                            height(hit),
                        );
                    }
                    drop(cell_tex);
                }
            }
            return assembled;
        }

        let result = self.compute_stage(stage, active);
        if stage < self.plan.passes().len() {
            self.cache.put(stage, result.clone());
        }
        result
    }

    fn eval_stage_cell(&mut self, stage: usize, cell: TexelRect) -> Tex {
        let Some(active) = self.clip_to_stage(stage, cell) else {
            return self.run.blank(
                TexelRect::new(cell.x0, cell.y0, cell.x0, cell.y0),
                self.run.formats.rgba,
            );
        };
        if let Some(cached) = self.cache.get(stage, active) {
            return cached;
        }
        let result = self.compute_stage(stage, active);
        self.cache.put(stage, result.clone());
        result
    }

    fn compute_stage(&mut self, stage: usize, active: TexelRect) -> Tex {
        if stage == 0 {
            self.load_source(active)
        } else {
            match &self.plan.passes()[stage - 1] {
                Pass::Matrix(matrix) => {
                    let input = self.eval_stage(stage - 1, active);
                    let out = self.run.tex(active, self.run.formats.rgba);
                    if !input.rect.is_empty()
                        && let Some(r) = rel(active, input.rect)
                    {
                        self.run.draw(
                            PASS_MATRIX,
                            &out,
                            &input.view,
                            None,
                            matrix.stages().as_flattened(),
                            Params {
                                rel: r,
                                src_size: input.logical_size(),
                                count: u32::try_from(matrix.stages().len()).unwrap_or(0),
                                ..Params::default()
                            },
                        );
                    } else {
                        self.run.clear(&out);
                    }
                    out
                }
                Pass::Blur(blur) => {
                    self.eval_separable(stage - 1, blur.x(), blur.y(), active, self.mirror, false)
                }
                Pass::Shadow(shadow) => {
                    let content = self.eval_stage(stage - 1, active);
                    let blurred =
                        self.eval_separable(stage - 1, shadow.x(), shadow.y(), active, None, true);
                    self.merge_shadow(&content, &blurred, shadow.color(), active)
                }
                Pass::TextShadows(shadows) => {
                    let mut acc = self.eval_stage(stage - 1, active);
                    for shadow in shadows {
                        let blurred = self.eval_separable(
                            stage - 1,
                            shadow.x(),
                            shadow.y(),
                            active,
                            None,
                            true,
                        );
                        acc = self.merge_shadow(&acc, &blurred, shadow.color(), active);
                    }
                    acc
                }
            }
        }
    }

    fn merge_shadow(
        &mut self,
        content: &Tex,
        blurred: &Tex,
        color: [f32; 4],
        rect: TexelRect,
    ) -> Tex {
        let out = self.run.tex(rect, self.run.formats.rgba);
        let r1 = if content.rect.is_empty() {
            [i32::MAX / 2; 2]
        } else {
            rel(rect, content.rect).unwrap_or([i32::MAX / 2; 2])
        };
        let r2 = if blurred.rect.is_empty() {
            [i32::MAX / 2; 2]
        } else {
            rel(rect, blurred.rect).unwrap_or([i32::MAX / 2; 2])
        };
        self.run.draw(
            PASS_SHADOW,
            &out,
            &content.view,
            Some(&blurred.view),
            &[],
            Params {
                rel: r1,
                rel2: r2,
                src_size: content.logical_size(),
                src2_size: blurred.logical_size(),
                color,
                ..Params::default()
            },
        );
        out
    }

    /// Evaluates a separable 2D blur (`x`, then `y`) reading from `input_stage`
    /// over bounded `out` (`width <= limit && height <= limit`).
    fn eval_separable(
        &mut self,
        input_stage: usize,
        x: &Axis,
        y: &Axis,
        out: TexelRect,
        blur_mirror: Option<TexelRect>,
        scalar: bool,
    ) -> Tex {
        let format = if scalar {
            self.run.formats.r
        } else {
            self.run.formats.rgba
        };
        if out.is_empty() {
            return self.run.blank(out, format);
        }
        let mx = blur_mirror.map(|m| (m.x0, m.x1));
        let my = blur_mirror.map(|m| (m.y0, m.y1));
        let x_is_mean = mx.is_some_and(|(lo, hi)| hi > lo && x.mirrored_mean(hi.abs_diff(lo)));
        let y_out_rect = if x_is_mean {
            TexelRect::new(out.x0, out.y0, out.x0 + 1, out.y1)
        } else {
            out
        };

        let y_support = if blur_mirror.is_some() {
            None
        } else {
            let xw = x.window();
            let x_need_lo = y_out_rect.x0.saturating_add(xw.0);
            let x_need_hi = y_out_rect.x1.saturating_add(xw.1);
            let y_sup = self.supports[input_stage]
                .iter()
                .filter(|s| !s.is_empty() && s.x1 > x_need_lo && s.x0 < x_need_hi)
                .map(|s| (s.y0, s.y1))
                .reduce(|(a0, a1), (b0, b1)| (a0.min(b0), a1.max(b1)));
            let Some(y_sup) = y_sup else {
                return self.run.blank(out, format);
            };
            Some(y_sup)
        };

        let vertical = self.eval_axis(
            1,
            y,
            y_out_rect,
            my,
            y_support,
            scalar,
            false,
            true,
            &mut |eval, y_req| {
                let x_support = if blur_mirror.is_some() {
                    None
                } else {
                    let x_sup = eval.supports[input_stage]
                        .iter()
                        .filter(|s| !s.is_empty() && s.y1 > y_req.y0 && s.y0 < y_req.y1)
                        .map(|s| (s.x0, s.x1))
                        .reduce(|(a0, a1), (b0, b1)| (a0.min(b0), a1.max(b1)));
                    let Some(x_sup) = x_sup else {
                        return eval.run.blank(y_req, format);
                    };
                    Some(x_sup)
                };
                eval.eval_axis(
                    0,
                    x,
                    y_req,
                    mx,
                    x_support,
                    scalar,
                    scalar,
                    false,
                    &mut |eval, x_req| eval.eval_stage(input_stage, x_req),
                )
            },
        );

        if vertical.rect == out {
            return vertical;
        }
        let broadcast = self.run.tex(out, format);
        self.run.draw(
            PASS_BROADCAST,
            &broadcast,
            &vertical.view,
            None,
            &[],
            Params {
                src_size: vertical.logical_size(),
                ..Params::default()
            },
        );
        broadcast
    }

    /// Evaluates one 1D axis over bounded `out` (`width <= limit && height <= limit`),
    /// slicing along the perpendicular axis when needed so intermediate strips
    /// stay within [`STRIP_MEMORY_BUDGET`].
    #[allow(clippy::too_many_arguments)]
    fn eval_axis(
        &mut self,
        along: u32,
        axis: &Axis,
        out: TexelRect,
        mirror_range: Option<(i64, i64)>,
        support_range: Option<(i64, i64)>,
        scalar: bool,
        from_alpha: bool,
        clamp: bool,
        fetch_input: &mut dyn FnMut(&mut Self, TexelRect) -> Tex,
    ) -> Tex {
        let format = if scalar {
            self.run.formats.r
        } else {
            self.run.formats.rgba
        };
        if out.is_empty()
            || mirror_range.is_some_and(|(lo, hi)| hi <= lo)
            || support_range.is_some_and(|(lo, hi)| hi <= lo)
        {
            return self.run.blank(out, format);
        }
        let (out_lo, out_hi) = span(along, out);
        let (p_lo, p_hi) = perp(along, out);
        let p_len = p_hi.saturating_sub(p_lo);
        let bpp = i64::try_from(bytes_per_texel(format)).unwrap_or(8);
        let max_strip_p = (STRIP_MEMORY_BUDGET / (self.limit().saturating_mul(bpp)).max(1)).max(1);
        if p_len <= max_strip_p {
            return self.eval_axis_strip(
                along,
                axis,
                out,
                mirror_range,
                support_range,
                scalar,
                from_alpha,
                clamp,
                fetch_input,
            );
        }

        let output = self.run.tex(out, format);
        let mut sp0 = p_lo;
        while sp0 < p_hi {
            let sp1 = sp0.saturating_add(max_strip_p).min(p_hi);
            let strip_rect = make_rect(along, out_lo, out_hi, sp0, sp1);
            let strip_tex = self.eval_axis_strip(
                along,
                axis,
                strip_rect,
                mirror_range,
                support_range,
                scalar,
                from_alpha,
                clamp,
                fetch_input,
            );
            let off = u32::try_from(sp0 - p_lo).unwrap_or(0);
            let (dx, dy) = if along == 0 { (0, off) } else { (off, 0) };
            self.copy_tex_into(&output, &strip_tex, dx, dy);
            drop(strip_tex);
            sp0 = sp1;
        }
        output
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn eval_axis_strip(
        &mut self,
        along: u32,
        axis: &Axis,
        out: TexelRect,
        mirror_range: Option<(i64, i64)>,
        support_range: Option<(i64, i64)>,
        scalar: bool,
        from_alpha: bool,
        clamp: bool,
        fetch_input: &mut dyn FnMut(&mut Self, TexelRect) -> Tex,
    ) -> Tex {
        let format = if scalar {
            self.run.formats.r
        } else {
            self.run.formats.rgba
        };
        let (out_lo, out_hi) = span(along, out);
        let (p_lo, p_hi) = perp(along, out);

        // Branch A: mirrored mean over arbitrarily wide boxes (1D hierarchical
        // mean reduction keeping all intermediates in [0, 1]).
        if let Some((m_lo, m_hi)) = mirror_range
            && axis.mirrored_mean(m_hi.abs_diff(m_lo))
        {
            let mut line = self.eval_mean_line(along, m_lo, m_hi, p_lo, p_hi, clamp, fetch_input);
            if out_hi - out_lo == 1 {
                line.rect = out;
                return line;
            }
            let output = self.run.tex(out, self.run.formats.rgba);
            self.run.draw(
                PASS_BROADCAST,
                &output,
                &line.view,
                None,
                &[],
                Params {
                    src_size: line.logical_size(),
                    ..Params::default()
                },
            );
            return output;
        }

        // Branch B: unreduced 1D FIR taps.
        if axis.halvings() == 0 {
            return self.eval_taps_from(
                along,
                axis.taps(),
                out,
                mirror_range,
                support_range,
                scalar,
                from_alpha,
                clamp,
                fetch_input,
            );
        }

        // Branch C: reduced grid (halving pyramid -> reduced taps -> B-spline reconstruct).
        let h = axis.halvings() as usize;
        let mut level_supports: Vec<(i64, i64)> = Vec::new();
        if mirror_range.is_none()
            && let Some((mut a, mut b)) = support_range
        {
            level_supports.reserve(h + 1);
            level_supports.push((a, b));
            for _ in 0..h {
                if b <= a {
                    level_supports.push((a, a));
                } else {
                    let last = b - 1;
                    let next_lo = (a - 2).div_euclid(2) + i64::from((a - 2).rem_euclid(2) != 0);
                    let next_hi = (last + 1).div_euclid(2).saturating_add(1);
                    a = next_lo;
                    b = next_hi;
                    level_supports.push((a, b));
                }
            }
        }
        let top_support = level_supports.last().copied();
        let (m_lo, _) = axis.reconstruction(out_lo).expect("reduced");
        let (m_hi, _) = axis.reconstruction(out_hi - 1).expect("reduced");
        let b_hi = m_hi.saturating_add(4);
        let b_w = b_hi.saturating_sub(m_lo);

        if b_w <= self.limit() {
            let b_rect = make_rect(along, m_lo, b_hi, p_lo, p_hi);
            let blurred = self.eval_taps_from(
                along,
                axis.taps(),
                b_rect,
                None,
                top_support,
                scalar,
                false,
                false,
                &mut |eval, req| {
                    let (r_lo, r_hi) = span(along, req);
                    eval.eval_halve_level(
                        h,
                        along,
                        r_lo,
                        r_hi,
                        p_lo,
                        p_hi,
                        mirror_range,
                        &level_supports,
                        scalar,
                        from_alpha,
                        fetch_input,
                    )
                },
            );
            let output = self.run.tex(out, format);
            self.run
                .reconstruct(axis, &blurred, &output, along, out_lo, clamp, scalar);
            return output;
        }

        // Tiny-limit fallback (`limit <= 8`): split `out` so each sub-chunk's
        // reconstruction window `m_lo..m_hi+4` fits `<= limit`.
        let output = self.run.tex(out, format);
        let mut c0 = out_lo;
        while c0 < out_hi {
            let (cm_lo, _) = axis.reconstruction(c0).expect("reduced");
            let mut c1 = c0 + 1;
            while c1 < out_hi {
                let (cm_hi, _) = axis.reconstruction(c1).expect("reduced");
                if cm_hi.saturating_add(4).saturating_sub(cm_lo) > self.limit() {
                    break;
                }
                c1 += 1;
            }
            let (cm_hi, _) = axis.reconstruction(c1 - 1).expect("reduced");
            let b_rect = make_rect(along, cm_lo, cm_hi.saturating_add(4), p_lo, p_hi);
            let blurred = self.eval_taps_from(
                along,
                axis.taps(),
                b_rect,
                None,
                top_support,
                scalar,
                false,
                false,
                &mut |eval, req| {
                    let (r_lo, r_hi) = span(along, req);
                    eval.eval_halve_level(
                        h,
                        along,
                        r_lo,
                        r_hi,
                        p_lo,
                        p_hi,
                        mirror_range,
                        &level_supports,
                        scalar,
                        from_alpha,
                        fetch_input,
                    )
                },
            );
            let chunk_rect = make_rect(along, c0, c1, p_lo, p_hi);
            let chunk_tex = self.run.tex(chunk_rect, format);
            self.run
                .reconstruct(axis, &blurred, &chunk_tex, along, c0, clamp, scalar);
            let off = u32::try_from(c0 - out_lo).unwrap_or(0);
            let (dx, dy) = if along == 0 { (off, 0) } else { (0, off) };
            self.copy_tex_into(&output, &chunk_tex, dx, dy);
            drop(chunk_tex);
            drop(blurred);
            c0 = c1;
        }
        output
    }

    /// Computes the exact 1D box mean along `along` over `[lo, hi)` (for
    /// perpendicular span `[p_lo, p_hi)`), returning a 1-wide `Tex` with
    /// `rect = make_rect(along, lo, lo + 1, p_lo, p_hi)`.
    #[allow(clippy::too_many_arguments)]
    fn eval_mean_line(
        &mut self,
        along: u32,
        lo: i64,
        hi: i64,
        p_lo: i64,
        p_hi: i64,
        clamp: bool,
        fetch_input: &mut dyn FnMut(&mut Self, TexelRect) -> Tex,
    ) -> Tex {
        let line_rect = make_rect(along, lo, lo + 1, p_lo, p_hi);
        let n = hi.saturating_sub(lo);
        if n <= 0 {
            return self.run.blank(line_rect, self.run.formats.rgba);
        }
        let limit = self.limit();
        if n <= limit {
            let src = fetch_input(self, make_rect(along, lo, hi, p_lo, p_hi));
            let out = self.run.tex(line_rect, self.run.formats.rgba);
            if src.rect.is_empty() {
                self.run.clear(&out);
                return out;
            }
            let (src_lo, _) = span(along, src.rect);
            let (src_p_lo, _) = perp(along, src.rect);
            let (Some(ra), Some(rp)) =
                (relative_offset(lo, src_lo), relative_offset(p_lo, src_p_lo))
            else {
                self.run.clear(&out);
                return out;
            };
            let weight = (1.0 / n as f64) as f32;
            self.run.draw(
                PASS_LINE,
                &out,
                &src.view,
                None,
                &[],
                Params {
                    rel: place(along, ra, rp),
                    src_size: src.logical_size(),
                    axis: along,
                    count: u32::try_from(n).unwrap_or(0),
                    flags: if clamp { FLAG_CLAMP } else { 0 },
                    color: [weight, 0.0, 0.0, 0.0],
                    ..Params::default()
                },
            );
            return out;
        }

        let chunk_len = limit;
        let full_chunks = n / chunk_len;
        let rem = n % chunk_len;
        let mut mean_full = self.reduce_equal_chunks(
            along,
            full_chunks,
            p_lo,
            p_hi,
            rem == 0 && clamp,
            &mut |eval, k| {
                let c0 = lo + k * chunk_len;
                eval.eval_mean_line(along, c0, c0 + chunk_len, p_lo, p_hi, false, fetch_input)
            },
        );
        if rem == 0 {
            mean_full.rect = line_rect;
            return mean_full;
        }
        let rem_lo = lo + full_chunks * chunk_len;
        let mean_rem = self.eval_mean_line(along, rem_lo, hi, p_lo, p_hi, false, fetch_input);
        let w0 = ((full_chunks * chunk_len) as f64 / n as f64) as f32;
        let w1 = (rem as f64 / n as f64) as f32;
        self.combine_two_means(along, line_rect, &mean_full, w0, &mean_rem, w1, clamp)
    }

    /// Hierarchically averages `count >= 1` equal-weight 1-wide lines produced
    /// by `get_chunk_mean`.
    #[allow(clippy::too_many_arguments)]
    fn reduce_equal_chunks(
        &mut self,
        along: u32,
        count: i64,
        p_lo: i64,
        p_hi: i64,
        clamp: bool,
        get_chunk_mean: &mut dyn FnMut(&mut Self, i64) -> Tex,
    ) -> Tex {
        let limit = self.limit();
        let line_rect = make_rect(along, 0, 1, p_lo, p_hi);
        if count <= 0 {
            return self.run.blank(line_rect, self.run.formats.rgba);
        }
        if count == 1 {
            let line = get_chunk_mean(self, 0);
            if !clamp {
                return line;
            }
            let clamped = self.run.tex(line_rect, self.run.formats.rgba);
            self.run.draw(
                PASS_LINE,
                &clamped,
                &line.view,
                None,
                &[],
                Params {
                    src_size: line.logical_size(),
                    axis: along,
                    count: 1,
                    flags: FLAG_CLAMP,
                    color: [1.0, 0.0, 0.0, 0.0],
                    ..Params::default()
                },
            );
            return clamped;
        }
        if count <= limit {
            let strip = self.run.tex(
                make_rect(along, 0, count, p_lo, p_hi),
                self.run.formats.rgba,
            );
            for k in 0..count {
                let mean = get_chunk_mean(self, k);
                let off = u32::try_from(k).unwrap_or(0);
                let (dx, dy) = if along == 0 { (off, 0) } else { (0, off) };
                self.copy_tex_into(&strip, &mean, dx, dy);
                drop(mean);
            }
            let out = self.run.tex(line_rect, self.run.formats.rgba);
            let weight = (1.0 / count as f64) as f32;
            self.run.draw(
                PASS_LINE,
                &out,
                &strip.view,
                None,
                &[],
                Params {
                    src_size: strip.logical_size(),
                    axis: along,
                    count: u32::try_from(count).unwrap_or(0),
                    flags: if clamp { FLAG_CLAMP } else { 0 },
                    color: [weight, 0.0, 0.0, 0.0],
                    ..Params::default()
                },
            );
            return out;
        }

        let groups = count / limit;
        let rem = count % limit;
        let mean_groups = self.reduce_equal_chunks(
            along,
            groups,
            p_lo,
            p_hi,
            rem == 0 && clamp,
            &mut |eval, g| {
                let base = g * limit;
                eval.reduce_equal_chunks(along, limit, p_lo, p_hi, false, &mut |eval, j| {
                    get_chunk_mean(eval, base + j)
                })
            },
        );
        if rem == 0 {
            return mean_groups;
        }
        let rem_base = groups * limit;
        let mean_rem = self.reduce_equal_chunks(along, rem, p_lo, p_hi, false, &mut |eval, j| {
            get_chunk_mean(eval, rem_base + j)
        });
        let w0 = ((groups * limit) as f64 / count as f64) as f32;
        let w1 = (rem as f64 / count as f64) as f32;
        self.combine_two_means(along, line_rect, &mean_groups, w0, &mean_rem, w1, clamp)
    }

    #[allow(clippy::too_many_arguments)]
    fn combine_two_means(
        &mut self,
        along: u32,
        out_rect: TexelRect,
        a: &Tex,
        wa: f32,
        b: &Tex,
        wb: f32,
        clamp: bool,
    ) -> Tex {
        let (p_lo, p_hi) = perp(along, out_rect);
        let pair = self
            .run
            .tex(make_rect(along, 0, 2, p_lo, p_hi), self.run.formats.rgba);
        self.copy_tex_into(&pair, a, 0, 0);
        let (dx, dy) = if along == 0 { (1, 0) } else { (0, 1) };
        self.copy_tex_into(&pair, b, dx, dy);
        let out = self.run.tex(out_rect, self.run.formats.rgba);
        self.run.draw(
            PASS_TAPS,
            &out,
            &pair.view,
            None,
            &[wa, wb],
            Params {
                src_size: pair.logical_size(),
                axis: along,
                count: 2,
                flags: if clamp { FLAG_CLAMP } else { 0 },
                ..Params::default()
            },
        );
        out
    }

    /// Recursively computes halving pyramid level `s` over `[req_lo, req_hi)`
    /// (`req_hi - req_lo <= limit`) in bounded chunks.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn eval_halve_level(
        &mut self,
        s: usize,
        along: u32,
        req_lo: i64,
        req_hi: i64,
        p_lo: i64,
        p_hi: i64,
        mirror_range: Option<(i64, i64)>,
        level_supports: &[(i64, i64)],
        scalar: bool,
        from_alpha: bool,
        fetch_input: &mut dyn FnMut(&mut Self, TexelRect) -> Tex,
    ) -> Tex {
        let format = if scalar {
            self.run.formats.r
        } else {
            self.run.formats.rgba
        };
        if req_hi <= req_lo {
            let fmt = if s == 0 && scalar && from_alpha {
                self.run.formats.rgba
            } else {
                format
            };
            return self
                .run
                .blank(make_rect(along, req_lo, req_hi, p_lo, p_hi), fmt);
        }
        if s == 0 {
            return fetch_input(self, make_rect(along, req_lo, req_hi, p_lo, p_hi));
        }

        let (act_lo, act_hi) = if let Some(&(sup_lo, sup_hi)) = level_supports.get(s) {
            let lo = req_lo.max(sup_lo);
            let hi = req_hi.min(sup_hi);
            if hi <= lo {
                return self
                    .run
                    .blank(make_rect(along, req_lo, req_lo, p_lo, p_hi), format);
            }
            (lo, hi)
        } else {
            (req_lo, req_hi)
        };

        let limit = self.limit();
        let halve_pass = if scalar { PASS_HALVE_R } else { PASS_HALVE };
        let step_flag = if s == 1 && scalar && from_alpha {
            FLAG_FROM_ALPHA
        } else {
            0
        };
        let level_mirror = if s == 1 { mirror_range } else { None };
        let out_rect = make_rect(along, act_lo, act_hi, p_lo, p_hi);
        let needed_prev_len = (act_hi - act_lo).saturating_mul(2).saturating_add(2);

        if needed_prev_len <= limit {
            let raw_lo = act_lo.saturating_mul(2).saturating_sub(1);
            let raw_hi = act_hi.saturating_mul(2);
            let (prev_lo, prev_hi) = match level_mirror {
                Some((m_lo, m_hi)) => crate::effect::run::reflect_span(raw_lo, raw_hi, m_lo, m_hi),
                None => (raw_lo, raw_hi.saturating_add(1)),
            };
            let prev = self.eval_halve_level(
                s - 1,
                along,
                prev_lo,
                prev_hi,
                p_lo,
                p_hi,
                mirror_range,
                level_supports,
                scalar,
                from_alpha,
                fetch_input,
            );
            let out_tex = self.run.tex(out_rect, format);
            if prev.rect.is_empty() {
                self.run.clear(&out_tex);
                return out_tex;
            }
            let (src_lo, _) = span(along, prev.rect);
            let (src_p_lo, _) = perp(along, prev.rect);
            let Some(rp) = relative_offset(p_lo, src_p_lo) else {
                self.run.clear(&out_tex);
                return out_tex;
            };
            let (ra, wrap, period, mirror_offset) = if let Some((m_lo, m_hi)) = level_mirror {
                let n = m_hi - m_lo;
                let two_n = n * 2;
                let raw_u0 = raw_lo.saturating_sub(m_lo).rem_euclid(two_n);
                let (Ok(ra), Ok(period), Ok(moff)) = (
                    i32::try_from(raw_u0),
                    u32::try_from(n),
                    i32::try_from(src_lo.saturating_sub(m_lo)),
                ) else {
                    self.run.oversize = true;
                    self.run.clear(&out_tex);
                    return out_tex;
                };
                (ra, WRAP_MIRROR, period, moff)
            } else {
                let Some(ra) = relative_offset(raw_lo, src_lo) else {
                    self.run.clear(&out_tex);
                    return out_tex;
                };
                (ra, 0, 0, 0)
            };
            self.run.draw(
                halve_pass,
                &out_tex,
                &prev.view,
                None,
                &[],
                Params {
                    rel: place(along, ra, rp),
                    src_size: prev.logical_size(),
                    axis: along,
                    flags: step_flag,
                    wrap,
                    period,
                    mirror_offset,
                    ..Params::default()
                },
            );
            return out_tex;
        }

        // Split `[act_lo, act_hi)` into chunks whose `s - 1` span `2 * sub_w + 2 <= limit`.
        let sub_w = ((limit - 2) / 2).max(1);
        let out_tex = self.run.tex(out_rect, format);
        let perp_len_u32 = u32::try_from(p_hi - p_lo).unwrap_or(0);
        let mut cleared = false;
        let mut c0 = act_lo;
        while c0 < act_hi {
            let c1 = c0.saturating_add(sub_w).min(act_hi);
            let raw_lo = c0.saturating_mul(2).saturating_sub(1);
            let raw_hi = c1.saturating_mul(2);
            let (prev_lo, prev_hi) = match level_mirror {
                Some((m_lo, m_hi)) => crate::effect::run::reflect_span(raw_lo, raw_hi, m_lo, m_hi),
                None => (raw_lo, raw_hi.saturating_add(1)),
            };
            let prev = self.eval_halve_level(
                s - 1,
                along,
                prev_lo,
                prev_hi,
                p_lo,
                p_hi,
                mirror_range,
                level_supports,
                scalar,
                from_alpha,
                fetch_input,
            );
            if !prev.rect.is_empty() {
                let (src_lo, _) = span(along, prev.rect);
                let (src_p_lo, _) = perp(along, prev.rect);
                let chunk_off = u32::try_from(c0 - act_lo).unwrap_or(0);
                let chunk_len = u32::try_from(c1 - c0).unwrap_or(0);
                let scissor = if along == 0 {
                    [chunk_off, 0, chunk_len, perp_len_u32]
                } else {
                    [0, chunk_off, perp_len_u32, chunk_len]
                };
                if let Some(rp) = relative_offset(p_lo, src_p_lo) {
                    let params = match level_mirror {
                        Some((m_lo, m_hi)) => {
                            let n = m_hi - m_lo;
                            let two_n = n * 2;
                            let anchor_raw = act_lo.saturating_mul(2).saturating_sub(1);
                            let raw_u0 = anchor_raw.saturating_sub(m_lo).rem_euclid(two_n);
                            if let (Ok(ra), Ok(period), Ok(moff)) = (
                                i32::try_from(raw_u0),
                                u32::try_from(n),
                                i32::try_from(src_lo.saturating_sub(m_lo)),
                            ) {
                                Some(Params {
                                    rel: place(along, ra, rp),
                                    src_size: prev.logical_size(),
                                    axis: along,
                                    flags: step_flag,
                                    wrap: WRAP_MIRROR,
                                    period,
                                    mirror_offset: moff,
                                    ..Params::default()
                                })
                            } else {
                                self.run.oversize = true;
                                None
                            }
                        }
                        None => relative_offset(act_lo.saturating_mul(2).saturating_sub(1), src_lo)
                            .map(|ra| Params {
                                rel: place(along, ra, rp),
                                src_size: prev.logical_size(),
                                axis: along,
                                flags: step_flag,
                                ..Params::default()
                            }),
                    };
                    if let Some(params) = params {
                        self.run.draw_into(
                            halve_pass,
                            &out_tex.view,
                            scissor,
                            !cleared,
                            &prev.view,
                            None,
                            &[],
                            params,
                        );
                        cleared = true;
                    }
                }
            }
            drop(prev);
            c0 = c1;
        }
        if !cleared {
            self.run.clear(&out_tex);
        }
        out_tex
    }

    /// Evaluates 1D FIR `taps` along `along` over bounded `out`, tiling along
    /// `along` and (when `taps.len() > limit`) accumulating tap sub-ranges on
    /// GPU via `FLAG_ACCUM`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn eval_taps_from(
        &mut self,
        along: u32,
        taps: &super::Taps,
        out: TexelRect,
        mirror_range: Option<(i64, i64)>,
        support_range: Option<(i64, i64)>,
        scalar: bool,
        from_alpha: bool,
        clamp: bool,
        fetch_input: &mut dyn FnMut(&mut Self, TexelRect) -> Tex,
    ) -> Tex {
        let format = if scalar {
            self.run.formats.r
        } else {
            self.run.formats.rgba
        };
        let weights = taps.weights();
        let count = i64::try_from(weights.len()).unwrap_or(0);
        if count == 0 || out.is_empty() {
            return self.run.blank(out, format);
        }
        let limit = self.limit();
        let (out_lo, out_hi) = span(along, out);
        let (p_lo, p_hi) = perp(along, out);
        let out_w = out_hi - out_lo;
        let first = taps.first();
        let taps_pass = if scalar { PASS_TAPS_R } else { PASS_TAPS };
        let base_flags = if scalar && from_alpha {
            FLAG_FROM_ALPHA
        } else {
            0
        } | if clamp { FLAG_CLAMP } else { 0 };

        // Sub-case B1 & B2: `count <= limit` (all real GPUs and moderate simulated limits).
        if count <= limit {
            let chunk_w = (limit - (count - 1)).max(1);
            if out_w <= chunk_w {
                let raw_lo = out_lo.saturating_add(first);
                let raw_hi = (out_hi - 1).saturating_add(first).saturating_add(count - 1);
                let (req_lo, req_hi) = taps_input_span(raw_lo, raw_hi, mirror_range, support_range);
                if req_hi <= req_lo {
                    return self.run.blank(out, format);
                }
                let src = fetch_input(self, make_rect(along, req_lo, req_hi, p_lo, p_hi));
                let output = self.run.tex(out, format);
                if src.rect.is_empty() {
                    self.run.clear(&output);
                    return output;
                }
                let (src_lo, _) = span(along, src.rect);
                let (src_p_lo, _) = perp(along, src.rect);
                let Some(rp) = relative_offset(p_lo, src_p_lo) else {
                    self.run.clear(&output);
                    return output;
                };
                let params = if let Some((m_lo, m_hi)) = mirror_range {
                    let n = m_hi - m_lo;
                    let two_n = n * 2;
                    let raw_u0 = raw_lo.saturating_sub(m_lo).rem_euclid(two_n);
                    let (Ok(ra), Ok(period), Ok(moff)) = (
                        i32::try_from(raw_u0),
                        u32::try_from(n),
                        i32::try_from(src_lo.saturating_sub(m_lo)),
                    ) else {
                        self.run.oversize = true;
                        self.run.clear(&output);
                        return output;
                    };
                    Params {
                        rel: place(along, ra, rp),
                        src_size: src.logical_size(),
                        axis: along,
                        count: u32::try_from(count).unwrap_or(0),
                        flags: base_flags,
                        wrap: WRAP_MIRROR,
                        period,
                        mirror_offset: moff,
                        ..Params::default()
                    }
                } else {
                    let Some(ra) = relative_offset(raw_lo, src_lo) else {
                        self.run.clear(&output);
                        return output;
                    };
                    Params {
                        rel: place(along, ra, rp),
                        src_size: src.logical_size(),
                        axis: along,
                        count: u32::try_from(count).unwrap_or(0),
                        flags: base_flags,
                        ..Params::default()
                    }
                };
                self.run
                    .draw(taps_pass, &output, &src.view, None, weights, params);
                return output;
            }

            // Sub-case B2: split `out` along `along` into chunks of width `chunk_w`.
            let output = self.run.tex(out, format);
            let perp_len_u32 = u32::try_from(p_hi - p_lo).unwrap_or(0);
            let mut cleared = false;
            let mut c0 = out_lo;
            while c0 < out_hi {
                let c1 = c0.saturating_add(chunk_w).min(out_hi);
                let raw_lo = c0.saturating_add(first);
                let raw_hi = (c1 - 1).saturating_add(first).saturating_add(count - 1);
                let (req_lo, req_hi) = taps_input_span(raw_lo, raw_hi, mirror_range, support_range);
                if req_hi > req_lo {
                    let src = fetch_input(self, make_rect(along, req_lo, req_hi, p_lo, p_hi));
                    if !src.rect.is_empty() {
                        let (src_lo, _) = span(along, src.rect);
                        let (src_p_lo, _) = perp(along, src.rect);
                        let chunk_off = u32::try_from(c0 - out_lo).unwrap_or(0);
                        let chunk_len = u32::try_from(c1 - c0).unwrap_or(0);
                        let scissor = if along == 0 {
                            [chunk_off, 0, chunk_len, perp_len_u32]
                        } else {
                            [0, chunk_off, perp_len_u32, chunk_len]
                        };
                        if let Some(rp) = relative_offset(p_lo, src_p_lo) {
                            let anchor_raw = out_lo.saturating_add(first);
                            let params = match mirror_range {
                                Some((m_lo, m_hi)) => {
                                    let n = m_hi - m_lo;
                                    let two_n = n * 2;
                                    let raw_u0 = anchor_raw.saturating_sub(m_lo).rem_euclid(two_n);
                                    if let (Ok(ra), Ok(period), Ok(moff)) = (
                                        i32::try_from(raw_u0),
                                        u32::try_from(n),
                                        i32::try_from(src_lo.saturating_sub(m_lo)),
                                    ) {
                                        Some(Params {
                                            rel: place(along, ra, rp),
                                            src_size: src.logical_size(),
                                            axis: along,
                                            count: u32::try_from(count).unwrap_or(0),
                                            flags: base_flags,
                                            wrap: WRAP_MIRROR,
                                            period,
                                            mirror_offset: moff,
                                            ..Params::default()
                                        })
                                    } else {
                                        self.run.oversize = true;
                                        None
                                    }
                                }
                                None => relative_offset(anchor_raw, src_lo).map(|ra| Params {
                                    rel: place(along, ra, rp),
                                    src_size: src.logical_size(),
                                    axis: along,
                                    count: u32::try_from(count).unwrap_or(0),
                                    flags: base_flags,
                                    ..Params::default()
                                }),
                            };
                            if let Some(params) = params {
                                self.run.draw_into(
                                    taps_pass,
                                    &output.view,
                                    scissor,
                                    !cleared,
                                    &src.view,
                                    None,
                                    weights,
                                    params,
                                );
                                cleared = true;
                            }
                        }
                    }
                    drop(src);
                }
                c0 = c1;
            }
            if !cleared {
                self.run.clear(&output);
            }
            return output;
        }

        // Sub-case B3: `count > limit` (e.g., simulated tiny texture limits).
        // Accumulate tap sub-ranges via ping-pong `FLAG_ACCUM` passes.
        let chunk_w = (limit / 2).clamp(1, out_w);
        let tap_chunk = (limit - chunk_w + 1).max(1);
        let single_chunk = out_w <= chunk_w;
        let output = if single_chunk {
            None
        } else {
            Some(self.run.tex(out, format))
        };
        let from_alpha_flag = if scalar && from_alpha {
            FLAG_FROM_ALPHA
        } else {
            0
        };

        let mut c0 = out_lo;
        while c0 < out_hi {
            let c1 = c0.saturating_add(chunk_w).min(out_hi);
            let chunk_rect = make_rect(along, c0, c1, p_lo, p_hi);
            let mut acc: Option<Tex> = None;
            let mut t0 = 0_i64;
            while t0 < count {
                let t1 = t0.saturating_add(tap_chunk).min(count);
                let is_last = t1 == count;
                let first_chunk = first.saturating_add(t0);
                let raw_lo = c0.saturating_add(first_chunk);
                let raw_hi = (c1 - 1)
                    .saturating_add(first_chunk)
                    .saturating_add(t1 - t0 - 1);
                let (req_lo, req_hi) = taps_input_span(raw_lo, raw_hi, mirror_range, support_range);

                let src = if req_hi > req_lo {
                    let s = fetch_input(self, make_rect(along, req_lo, req_hi, p_lo, p_hi));
                    if s.rect.is_empty() { None } else { Some(s) }
                } else {
                    None
                };

                if let Some(src) = src {
                    let (src_lo, _) = span(along, src.rect);
                    let (src_p_lo, _) = perp(along, src.rect);
                    if let Some(rp) = relative_offset(p_lo, src_p_lo) {
                        let accum_flag = if acc.is_some() { FLAG_ACCUM } else { 0 };
                        let clamp_flag = if is_last && clamp { FLAG_CLAMP } else { 0 };
                        let sub_count = u32::try_from(t1 - t0).unwrap_or(0);
                        let src2_size = acc.as_ref().map_or([0, 0], Tex::logical_size);
                        let params = match mirror_range {
                            Some((m_lo, m_hi)) => {
                                let n = m_hi - m_lo;
                                let two_n = n * 2;
                                let raw_u0 = raw_lo.saturating_sub(m_lo).rem_euclid(two_n);
                                if let (Ok(ra), Ok(period), Ok(moff)) = (
                                    i32::try_from(raw_u0),
                                    u32::try_from(n),
                                    i32::try_from(src_lo.saturating_sub(m_lo)),
                                ) {
                                    Some(Params {
                                        rel: place(along, ra, rp),
                                        src_size: src.logical_size(),
                                        src2_size,
                                        axis: along,
                                        count: sub_count,
                                        flags: from_alpha_flag | accum_flag | clamp_flag,
                                        wrap: WRAP_MIRROR,
                                        period,
                                        mirror_offset: moff,
                                        ..Params::default()
                                    })
                                } else {
                                    self.run.oversize = true;
                                    None
                                }
                            }
                            None => relative_offset(raw_lo, src_lo).map(|ra| Params {
                                rel: place(along, ra, rp),
                                src_size: src.logical_size(),
                                src2_size,
                                axis: along,
                                count: sub_count,
                                flags: from_alpha_flag | accum_flag | clamp_flag,
                                ..Params::default()
                            }),
                        };
                        if let Some(params) = params {
                            let next_acc = self.run.tex(chunk_rect, format);
                            let sub_weights = &weights[usize::try_from(t0).unwrap_or(0)
                                ..usize::try_from(t1).unwrap_or(weights.len())];
                            self.run.draw(
                                taps_pass,
                                &next_acc,
                                &src.view,
                                acc.as_ref().map(|t| &t.view),
                                sub_weights,
                                params,
                            );
                            acc = Some(next_acc);
                        }
                    }
                    drop(src);
                } else if is_last
                    && clamp
                    && let Some(prev_acc) = acc.take()
                {
                    let clamped = self.run.tex(chunk_rect, format);
                    self.run.draw(
                        taps_pass,
                        &clamped,
                        &prev_acc.view,
                        Some(&prev_acc.view),
                        &[],
                        Params {
                            src2_size: prev_acc.logical_size(),
                            axis: along,
                            count: 0,
                            flags: FLAG_ACCUM | FLAG_CLAMP,
                            ..Params::default()
                        },
                    );
                    acc = Some(clamped);
                }
                t0 = t1;
            }

            let chunk_tex = acc.unwrap_or_else(|| self.run.blank(chunk_rect, format));
            if let Some(ref output) = output {
                let off = u32::try_from(c0 - out_lo).unwrap_or(0);
                let (dx, dy) = if along == 0 { (off, 0) } else { (0, off) };
                self.copy_tex_into(output, &chunk_tex, dx, dy);
                drop(chunk_tex);
            } else {
                return chunk_tex;
            }
            c0 = c1;
        }
        output.expect("multi-chunk output allocated")
    }
}
