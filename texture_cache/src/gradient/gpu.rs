//! The GPU path: one iced primitive pipeline running `gradient.wgsl`, the
//! shader mirror of `iced_animate::gradient`. Each draw has a uniform slot
//! (placement and the gradient's header); every draw's segments go into one
//! growable store per frame — a read-only storage buffer, or, where the
//! fragment stage has none (WebGL2), an `Rgba32Float` texture read with
//! `textureLoad`, as the composite pipeline's clips do.
//!
//! The shader is specialised (2026-12-01): a draw is drawn by the render
//! pipeline of its [`Variant`] — the field kinds, period, snapshot and
//! colour spaces its terms use — built from `gradient.wgsl` with the blocks
//! for every other feature left out ([`specialise`]). The whole shader in
//! one pipeline took Mesa ANV 36 s and 1.9 GB to compile (66 s and 3 GB
//! with the long division `divide` was then), on the UI thread.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use iced_animate::gradient::Packed;
use iced_core::Rectangle;
use iced_graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};

use super::{Device, GradientPaint, Local, PaintTerm, SnapshotRaster};

#[cfg(test)]
#[path = "gpu_lifetime_tests.rs"]
mod lifetime_tests;

/// The most cross-fade terms one draw evaluates (`iced_animate`'s bound).
const MAX_TERMS: usize = iced_animate::gradient::motion::MAX_TERMS;

/// The exact division (D17: its period and turn decisions), then the shader.
const SOURCE: &str = concat!(
    include_str!("../shader/divide.wgsl"),
    include_str!("../shader/gradient.wgsl")
);

/// Draws a CPU-rasterised gradient (premultiplied stored levels) texel for
/// device pixel: the fallback for a gradient whose segments the GPU store
/// cannot hold, or whose pipeline is being built. `textureLoad`, no
/// filtering, so the levels are the CPU's; on an sRGB target (`SRGB`, D68)
/// a colour level `k` is written as `DECODED[k]`, as the shader writes it,
/// so the target stores `k` (the table a uniform: [`blit_uniform`]).
const BLIT: &str = r"
const SRGB: bool = //@SRGB;
struct Blit { origin: vec4<f32>, decoded: array<vec4<f32>, 64> }
@group(0) @binding(0) var<uniform> blit: Blit;
fn decoded(k: u32) -> f32 { return blit.decoded[k / 4u][k % 4u]; }
@group(0) @binding(1) var image: texture_2d<f32>;
struct Vertex { @builtin(position) position: vec4<f32> }
@vertex fn vs_main(@builtin(vertex_index) index: u32) -> Vertex {
    let positions = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var out: Vertex;
    out.position = vec4(positions[index], 0.0, 1.0);
    return out;
}
fn blit_main(in: Vertex) -> vec4<f32> {
    let p = vec2<i32>(floor(in.position.xy) - blit.origin.xy);
    let size = vec2<i32>(textureDimensions(image));
    if any(p < vec2(0)) || any(p >= size) { return vec4(0.0); }
    let t = textureLoad(image, p, 0);
    if SRGB {
        let k = vec3<u32>(round(t.xyz * 255.0));
        return vec4(decoded(k.x), decoded(k.y), decoded(k.z), t.w);
    }
    return t;
}
@group(1) @binding(1) var<uniform> blend_tables: BlendTables;
@group(1) @binding(2) var destination: texture_2d<f32>;
@fragment fn fs_main(in: Vertex) -> @location(0) vec4<f32> {
    return exact_over(blit_main(in), in.position);
}
";

/// D70: a gradient's fragment (the shader's, or the CPU raster's blit) over
/// the target by the one exact blend (`blend.wgsl`), reading the target's
/// stored bytes from a copy made just before its pass; a transparent
/// fragment is not stored (`over(0, d) == d`). Appended, with `blend.wgsl`,
/// to a shader that declares `blend_tables` and `destination`.
const EXACT_OVER: &str = r"
fn exact_over(source: vec4<f32>, position: vec4<f32>) -> vec4<f32> {
    if all(source == vec4<f32>(0.0)) { discard; }
    let under = blend_bytes(textureLoad(destination, vec2<i32>(floor(position.xy)), 0));
    return blend_store_srgb(blend_over(source, under));
}
";

/// What `gradient.wgsl`'s fragment entry is renamed to, so the exact entry
/// (`EXACT_ENTRY`) can wrap it.
const GRADIENT_ENTRY: &str = "@fragment fn fs_main(in: Vertex) -> @location(0) vec4<f32> {";

/// D70: the gradient shader's own fragment, renamed `gradient_main`, under
/// an entry that blends it exactly (group 2: the tables and the
/// destination's copy).
const EXACT_ENTRY: &str = r"
@group(2) @binding(1) var<uniform> blend_tables: BlendTables;
@group(2) @binding(2) var destination: texture_2d<f32>;
@fragment fn fs_main(in: Vertex) -> @location(0) vec4<f32> {
    return exact_over(gradient_main(in), in.position);
}
";

/// `text` (a gradient shader, as `source` or a test's override gives it)
/// drawn by the one exact blend (D70): its fragment entry renamed and
/// wrapped. The colour arithmetic is untouched; `None` when `text` has no
/// fragment entry to wrap.
fn exact_source(text: &str) -> Option<String> {
    (text.matches(GRADIENT_ENTRY).count() == 1).then(|| {
        format!(
            "{}\n{}\n{EXACT_OVER}\n{EXACT_ENTRY}",
            text.replacen(
                GRADIENT_ENTRY,
                "fn gradient_main(in: Vertex) -> vec4<f32> {",
                1
            ),
            crate::blend::SHADER
        )
    })
}

// The test hooks' settings (a forced texture store, simulated limits) and
// the counters of stores allocated and range fallbacks travel with each
// primitive: see `diagnostics`.

/// Vectors a row of the segment texture holds.
const TEXTURE_WIDTH: u32 = 1024;

/// The colour spaces `gradient.wgsl`'s blocks name, by the decoder kind a
/// header holds (`header[2].x`, `iced_animate`'s `color::Kind`).
const SPACES: [&str; 11] = [
    "srgb_curve",
    "linear_rgb",
    "a98",
    "prophoto",
    "rec2020",
    "lab",
    "lch",
    "oklab",
    "oklch",
    "hsl",
    "hwb",
];

/// The colour spaces a draw's gradient terms decode from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Colour {
    /// No gradient term (snapshots only): no decoding at all.
    None,
    /// Every gradient term in this space (`SPACES`' index).
    One(u8),
    /// Terms in more than one space: every space's decoding.
    Any,
}

/// What a gradient pipeline's shader is built for: the features of
/// `gradient.wgsl` the terms of the draws it draws use, read from the
/// headers the shader reads (so a draw's variant never leaves out what its
/// terms reach). A cross-fade's variant is the union of its terms'. Linear
/// and solid fields are in every variant (a few lines).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Variant {
    /// A radial term (field kind 1): its disk integral, `far`,
    /// `curves_across`.
    pub(crate) radial: bool,
    /// A conic term (kind 4): its fan integral, turns, `conic_split`.
    pub(crate) conic: bool,
    /// A zero-width term (kind 2): its fold across the cusp.
    pub(crate) zero_width: bool,
    /// A repeating term: period reductions and pieces.
    pub(crate) period: bool,
    /// A snapshot term: its sampling.
    pub(crate) snapshot: bool,
    /// The colour spaces decoded.
    pub(crate) colour: Colour,
}

impl Variant {
    /// Every feature: the shader as one pipeline, as it was before the
    /// split (token for token, see the tests).
    pub(crate) const EVERY_FEATURE: Self = Self {
        radial: true,
        conic: true,
        zero_width: true,
        period: true,
        snapshot: true,
        colour: Colour::Any,
    };

    /// No term yet.
    const NOTHING: Self = Self {
        radial: false,
        conic: false,
        zero_width: false,
        period: false,
        snapshot: false,
        colour: Colour::None,
    };

    /// Adds a gradient term, from its packed header.
    fn add_gradient(&mut self, header: &[[f32; 4]]) {
        match header[0][0] as u32 {
            1 | 5 => self.radial = true,
            2 => self.zero_width = true,
            4 => self.conic = true,
            _ => {}
        }
        if header[6][1] != 0.0 {
            self.period = true;
        }
        let space = header[2][0] as u8;
        self.colour = match self.colour {
            Colour::None => Colour::One(space),
            Colour::One(own) if own == space => Colour::One(space),
            _ => Colour::Any,
        };
    }

    /// Whether `feature` (a name in a `//#if`) is on.
    ///
    /// # Panics
    ///
    /// For a name the shader's blocks do not use (a typo in a directive:
    /// the tests build every variant).
    fn on(self, feature: &str) -> bool {
        match feature {
            "radial" => self.radial,
            "conic" => self.conic,
            "zero_width" => self.zero_width,
            "period" => self.period,
            "snapshot" => self.snapshot,
            space => {
                let Some(index) = SPACES.iter().position(|s| *s == space) else {
                    panic!("gradient.wgsl: no feature `{space}`");
                };
                match self.colour {
                    Colour::None => false,
                    Colour::One(own) => usize::from(own) == index,
                    Colour::Any => true,
                }
            }
        }
    }

    /// Every variant a draw can ask for.
    #[cfg(test)]
    pub(crate) fn every() -> Vec<Self> {
        let colours = std::iter::once(Colour::None)
            .chain((0..SPACES.len() as u8).map(Colour::One))
            .chain(std::iter::once(Colour::Any))
            .collect::<Vec<_>>();
        let mut out = Vec::new();
        for mask in 0..32_u32 {
            for &colour in &colours {
                out.push(Self {
                    radial: mask & 1 != 0,
                    conic: mask & 2 != 0,
                    zero_width: mask & 4 != 0,
                    period: mask & 8 != 0,
                    snapshot: mask & 16 != 0,
                    colour,
                });
            }
        }
        out
    }
}

impl std::fmt::Display for Variant {
    /// `radial+period/oklch`: the features on (`linear` for none), then
    /// the colour (`none`, a space, `any`).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let features: Vec<&str> = [
            (self.radial, "radial"),
            (self.conic, "conic"),
            (self.zero_width, "zero_width"),
            (self.period, "period"),
            (self.snapshot, "snapshot"),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect();
        let features = if features.is_empty() {
            "linear".to_owned()
        } else {
            features.join("+")
        };
        let colour = match self.colour {
            Colour::None => "none",
            Colour::One(space) => SPACES.get(usize::from(space)).copied().unwrap_or("?"),
            Colour::Any => "any",
        };
        write!(f, "{features}/{colour}")
    }
}

/// `text` with its `//#if a | b` … `//#else` … `//#endif` blocks resolved
/// (nested ones too): a block's first part is kept when `on` holds for one
/// of the names, its `//#else` part when for none. Directive lines are
/// dropped; every other line is kept as it is.
///
/// # Panics
///
/// On an unbalanced block (the tests build every variant).
pub(crate) fn specialise(text: &str, on: impl Fn(&str) -> bool) -> String {
    let mut out = String::with_capacity(text.len());
    // Per open block: whether its condition holds, and whether past its
    // `//#else`.
    let mut open: Vec<(bool, bool)> = Vec::new();
    for line in text.split_inclusive('\n') {
        let directive = line.trim();
        if let Some(names) = directive.strip_prefix("//#if ") {
            open.push((names.split('|').any(|name| on(name.trim())), false));
        } else if directive == "//#else" {
            let block = open
                .last_mut()
                .expect("gradient.wgsl: an //#else outside a block");
            assert!(!block.1, "gradient.wgsl: a second //#else");
            block.1 = true;
        } else if directive == "//#endif" {
            open.pop()
                .expect("gradient.wgsl: an //#endif outside a block");
        } else if open.iter().all(|(holds, past_else)| holds != past_else) {
            out.push_str(line);
        }
    }
    assert!(open.is_empty(), "gradient.wgsl: an //#if left open");
    out
}

/// The shader's source for `variant`, with a store in a texture or a
/// buffer.
pub(crate) fn source(texture: bool, variant: Variant) -> String {
    substitute(&specialise(SOURCE, |feature| variant.on(feature)), texture)
}

/// `text` (`SOURCE`, specialised, or a test's) with its store and
/// constants put in. (Its tables — blue noise, `DECODED`, the caps — are
/// uniforms, `Params::tables`, since the build round.)
fn substitute(text: &str, texture: bool) -> String {
    let (binding, fetch) = if texture {
        (
            "@group(1) @binding(0) var segments_texture: texture_2d<f32>;",
            "return textureLoad(segments_texture, vec2<u32>(index % TEXTURE_WIDTH, index / TEXTURE_WIDTH), 0);",
        )
    } else {
        (
            "@group(1) @binding(0) var<storage, read> segments_buffer: array<vec4<f32>>;",
            "return segments_buffer[index];",
        )
    };
    text.replace("//@BINDING", binding)
        .replace("//@FETCH", fetch)
        .replace(
            "//@CONSTANTS",
            &iced_animate::gradient::color::wgsl_constants(),
        )
}

/// The fallback blit's uniform (`BLIT`'s `Blit`): the tile's origin, then
/// `paint::srgb_decoded` (the very bits), four to a vector. A uniform, not
/// a WGSL `const` array: one read at a runtime index is built on the stack
/// per invocation by llvmpipe (the gradient shader's G13, build round).
fn blit_uniform(left: i32, top: i32) -> [[f32; 4]; BLIT_VECTORS] {
    let mut out = [[0.0; 4]; BLIT_VECTORS];
    out[0] = [left as f32, top as f32, 0.0, 0.0];
    for (k, value) in iced_animate::gradient::paint::srgb_decoded()
        .iter()
        .enumerate()
    {
        out[1 + k / 4][k % 4] = *value;
    }
    out
}

/// `blit_uniform`'s vectors: the origin and 64 of the table.
const BLIT_VECTORS: usize = 65;

/// Whether `format` stores colour sRGB-encoded (D68: what a gradient is
/// quantised in).
fn storage_of(format: wgpu::TextureFormat) -> iced_animate::gradient::paint::Storage {
    if format.is_srgb() {
        iced_animate::gradient::paint::Storage::Srgb
    } else {
        iced_animate::gradient::paint::Storage::AsComputed
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    origin_scale: [f32; 4],
    rect: [f32; 4],
    corners_rect: [f32; 4],
    radii01: [f32; 4],
    radii23: [f32; 4],
    anchor_dither: [f32; 4],
    /// The terms' count; unused; unused; `w` always 0: the key of the
    /// shader's `opaque`, which hides rounded sums from the GPU compiler's
    /// algebra.
    counts: [u32; 4],
    box_size: [f32; 4],
    /// The snapshot's uploaded texels' first column and row in its grid,
    /// and the grid's size.
    snapshot: [u32; 4],
    /// Per term: its header's offset in the store, its weight's bits, and
    /// 1 for the snapshot.
    terms: [[u32; 4]; MAX_TERMS],
    /// Per gradient term: the device position of the point it is measured
    /// from ([`Device::localise`]).
    fields: [[f32; 4]; MAX_TERMS],
    /// The draw's CPU share (`edges.rs`): the store offset of its rows'
    /// table, its first row, its rows, the store offset of its pixels.
    edges: [u32; 4],
    /// Per gradient term, its packed header (also in the store): the
    /// shader reads it as uniforms.
    headers: [[f32; 4]; HEADERS],
    /// The shader's tables ([`tables`]): uniforms, read at a runtime
    /// index (a WGSL `const` array so read, llvmpipe built on the stack for
    /// every pixel).
    tables: [[u32; 4]; TABLES],
}

/// The header vectors `Params` holds: [`MAX_TERMS`] headers.
const HEADERS: usize = MAX_TERMS * iced_animate::gradient::HEADER_LEN;
const _: () = assert!(HEADERS == 128);

const PARAMS_SIZE: u64 = std::mem::size_of::<Params>() as u64;
const _: () = assert!(PARAMS_SIZE == 416 + 128 * 16 + 512 * 16);

/// How a renderer services a gradient draw on first use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GradientMode {
    /// A single-frame capture waits for the shader.
    Immediate,
    /// A window displays a complete CPU raster while a shader builds.
    Background,
    /// The window uses the CPU raster throughout the paint's lifetime.
    Raster,
}

/// One gradient draw. Placed in device pixels in `prepare`, from iced's
/// own placement of the primitive and the viewport's scale factor: the
/// authoritative ones.
#[derive(Debug)]
pub(crate) struct GradientPrimitive {
    paint: GradientPaint,
    /// The bounds handed to iced, before its transformation.
    logical: Rectangle,
    slot: AtomicUsize,
    /// The test settings it was drawn under, and the drawing thread's
    /// counters (see `diagnostics`): the pipeline follows the one and
    /// counts in the other.
    settings: crate::diagnostics::GpuSettings,
    counters: Arc<crate::diagnostics::Gpu>,
    mode: GradientMode,
    /// Where it tells the drawing widget it waited for a build
    /// (`GradientCache::waiting`).
    waiting: Arc<std::sync::Mutex<Option<Arc<dyn Waited>>>>,
    frame: FrameClock,
    recording: Option<RecordingLease>,
}

/// Lifetime of one successfully recorded source version. It owns no GPU data.
/// The recording wrapper owns it while drawing; its stored texture then owns it.
#[derive(Debug)]
pub(crate) struct RecordingOwner {
    cache: crate::TextureCacheId,
    handle: std::sync::Weak<crate::texture_cache::Inner>,
}

impl RecordingOwner {
    pub(crate) fn new(cache: &crate::TextureCache) -> Self {
        Self {
            cache: cache.id(),
            handle: cache.liveness(),
        }
    }

    fn live(&self) -> bool {
        self.handle.strong_count() != 0
    }
}

#[derive(Debug, Clone)]
struct RasterKey {
    // Metadata must not retain snapshot paint resources after a recording dies.
    terms: std::sync::Weak<[(f32, PaintTerm)]>,
    device: Device,
    shown: [i32; 4],
    tile: Option<u32>,
}

impl PartialEq for RasterKey {
    fn eq(&self, other: &Self) -> bool {
        self.device == other.device
            && self.shown == other.shown
            && self.tile == other.tile
            && self
                .terms
                .upgrade()
                .zip(other.terms.upgrade())
                .is_some_and(|(a, b)| Arc::ptr_eq(&a, &b) || a == b)
    }
}

/// A widget retains only metadata and tokens, never raster/texture ownership.
#[derive(Debug, Default)]
pub(crate) struct RetainedRasters {
    entries: Vec<RetainedRaster>,
}

#[derive(Debug)]
struct RetainedRaster {
    namespace: usize,
    cache: crate::TextureCacheId,
    key: RasterKey,
    lease: Arc<RasterLease>,
}

#[derive(Debug)]
struct RasterLease {
    frame: FrameClock,
    recording: std::sync::Weak<RecordingOwner>,
}

impl RasterLease {
    fn live(&self) -> bool {
        self.frame.current().is_some()
            && self
                .recording
                .upgrade()
                .is_some_and(|recording| recording.live())
    }
}

#[derive(Debug)]
struct RecordingLease {
    widget: std::sync::Weak<std::sync::Mutex<RetainedRasters>>,
    owner: std::sync::Weak<RecordingOwner>,
}

impl RecordingLease {
    fn retain(&self, frame: &FrameClock, key: RasterKey) -> std::sync::Weak<RasterLease> {
        let Some(owner) = self.owner.upgrade().filter(|owner| owner.live()) else {
            return std::sync::Weak::new();
        };
        let Some(widget) = self.widget.upgrade() else {
            return std::sync::Weak::new();
        };
        let mut retained = widget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        retained.entries.retain(|entry| entry.lease.live());
        let lease = Arc::new(RasterLease {
            frame: frame.clone(),
            recording: Arc::downgrade(&owner),
        });
        let weak = Arc::downgrade(&lease);
        // Refresh the owner even for an unchanged key: the old recorded version
        // is dropped only after this replacement recording has finished.
        if let Some(entry) = retained.entries.iter_mut().find(|entry| {
            entry.namespace == frame.namespace && entry.cache == owner.cache && entry.key == key
        }) {
            entry.lease = lease;
        } else {
            retained.entries.push(RetainedRaster {
                namespace: frame.namespace,
                cache: owner.cache,
                key,
                lease,
            });
        }
        weak
    }

    fn release(&self, frame: &FrameClock, key: &RasterKey) {
        let Some(owner) = self.owner.upgrade() else {
            return;
        };
        let Some(widget) = self.widget.upgrade() else {
            return;
        };
        let mut retained = widget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        retained.entries.retain(|entry| {
            entry.lease.live()
                && !(entry.namespace == frame.namespace
                    && entry.cache == owner.cache
                    && entry.key == *key)
        });
    }
}

/// Stable store namespace and its actual frame boundary clock. The weak
/// clock never keeps a closed window/store alive. Stock Engine clones share
/// primitive storage, so its per-segment `trim` is not a frame boundary.
#[derive(Debug, Clone)]
pub(crate) struct FrameClock {
    namespace: usize,
    clock: std::sync::Weak<std::sync::atomic::AtomicU64>,
}

impl FrameClock {
    pub(crate) fn new(namespace: usize, clock: &Arc<std::sync::atomic::AtomicU64>) -> Self {
        Self {
            namespace,
            clock: Arc::downgrade(clock),
        }
    }

    fn current(&self) -> Option<u64> {
        self.clock
            .upgrade()
            .map(|clock| clock.load(Ordering::Relaxed))
    }

    pub(super) fn diagnostic_stamp(&self) -> (usize, Option<u64>) {
        (self.namespace, self.current())
    }
}

/// One exact CPU cache entry's most recent logical frame, independent of
/// how many stock segments or nested recordings were submitted that frame.
pub(crate) struct FrameUse {
    owner: FrameClock,
    last: u64,
}

impl FrameUse {
    pub(crate) fn new(owner: &FrameClock) -> Self {
        Self {
            owner: owner.clone(),
            last: owner.current().unwrap_or(0),
        }
    }

    pub(crate) fn belongs_to(&self, owner: &FrameClock) -> bool {
        self.owner.namespace == owner.namespace
    }

    pub(crate) fn touch(&mut self) {
        if let Some(frame) = self.owner.current() {
            self.last = frame;
        }
    }

    pub(crate) fn retained(&self) -> bool {
        self.owner
            .current()
            .is_some_and(|now| now <= self.last.saturating_add(1))
    }
}

/// Work done on a thread of its own: `done` once it is over, its result
/// kept until the drawing thread takes it.
#[derive(Debug)]
pub(crate) struct Background<T> {
    /// Set when the work is over (the result may have been taken since).
    over: std::sync::atomic::AtomicBool,
    /// The result, until the drawing thread takes it.
    result: std::sync::Mutex<Option<T>>,
}

impl<T> Default for Background<T> {
    fn default() -> Self {
        Self {
            over: std::sync::atomic::AtomicBool::new(false),
            result: std::sync::Mutex::new(None),
        }
    }
}

impl<T> Background<T> {
    /// Whether the work is over.
    pub(crate) fn done(&self) -> bool {
        self.over.load(Ordering::Acquire)
    }

    /// The work is over with `result`.
    pub(crate) fn finish(&self, result: T) {
        if let Ok(mut slot) = self.result.lock() {
            *slot = Some(result);
        }
        self.over.store(true, Ordering::Release);
    }

    /// The result, once the work is over (once: it is taken).
    pub(crate) fn take(&self) -> Option<T> {
        self.result.lock().ok().and_then(|mut slot| slot.take())
    }
}

/// What a drawing widget waits for (`GradientCache::waiting`): a pipeline
/// build, or a draw's CPU share computed in the background (`edges.rs`).
pub(crate) trait Waited: Send + Sync + std::fmt::Debug {
    /// Whether it is over: the widget draws again.
    fn done(&self) -> bool;
}

impl<T: Send + std::fmt::Debug> Waited for Background<T> {
    fn done(&self) -> bool {
        Background::done(self)
    }
}

/// A pipeline built on a thread of its own (decision 4): `done` once it is
/// built (or failed: `Err`, then the draws that wait for it keep the CPU's
/// raster, as on a device that cannot build it).
pub(crate) type Build = Background<Result<wgpu::RenderPipeline, ()>>;

/// A variant's pipeline in a [`GradientPipeline`].
enum Entry {
    Ready(wgpu::RenderPipeline),
    /// Being built in the background.
    Building(Arc<Build>),
    /// The build failed: drawn from the CPU's raster.
    Failed,
}

/// What a draw is drawn with.
enum Drawn {
    /// The pipeline of this key.
    Shader(PipelineKey),
    /// The CPU's raster: its pipeline is being built (or failed to be).
    Raster(Option<Arc<Build>>),
}

/// A gradient's packed header, segments and moment tree, as the shader
/// reads them from the store.
fn packing(resolved: &iced_animate::gradient::Resolved) -> Vec<[f32; 4]> {
    let Packed {
        header,
        segments,
        moments,
    } = resolved.packed();
    let mut data = header.to_vec();
    data.extend_from_slice(&segments);
    data.extend_from_slice(&moments);
    data
}

impl GradientPrimitive {
    /// A placed draw, with the widget's readiness handle and store clock.
    pub(crate) fn new(
        paint: &GradientPaint,
        logical: Rectangle,
        mode: GradientMode,
        waiting: Arc<std::sync::Mutex<Option<Arc<dyn Waited>>>>,
        frame: FrameClock,
    ) -> Self {
        let settings = crate::diagnostics::settings().gpu;
        Self {
            paint: paint.clone(),
            logical,
            slot: AtomicUsize::new(0),
            mode: if mode == GradientMode::Immediate && settings.gradient_background {
                GradientMode::Background
            } else {
                mode
            },
            settings,
            counters: crate::diagnostics::gpu(),
            waiting,
            frame,
            recording: None,
        }
    }

    fn prepare_raster(
        &self,
        pipeline: &mut GradientPipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        placed: Device,
        shown: [i32; 4],
        slot: usize,
    ) {
        let tile = self.settings.gradient_fallback_tile;
        let terms = self.paint.terms();
        let lease = self
            .recording
            .as_ref()
            .map_or_else(std::sync::Weak::new, |recording| {
                recording.retain(
                    &self.frame,
                    RasterKey {
                        terms: Arc::downgrade(terms),
                        device: placed,
                        shown,
                        tile,
                    },
                )
            });
        let kept = pipeline.rasters.iter_mut().find(|r| {
            r.used.belongs_to(&self.frame)
                && r.shown == shown
                && r.tile == tile
                && r.device == placed
                && (Arc::ptr_eq(&r.terms, terms) || r.terms == *terms)
        });
        let raster = if let Some(kept) = kept {
            kept.used.touch();
            kept.leases
                .retain(|lease| lease.upgrade().is_some_and(|lease| lease.live()));
            if lease.strong_count() != 0 && !kept.leases.iter().any(|held| held.ptr_eq(&lease)) {
                kept.leases.push(lease);
            }
            Arc::clone(&kept.raster)
        } else {
            let raster = Arc::new(fallback(pipeline, device, queue, self, &placed, shown));
            pipeline.rasters.push(CachedRaster {
                terms: Arc::clone(terms),
                device: placed,
                shown,
                tile,
                raster: Arc::clone(&raster),
                used: FrameUse::new(&self.frame),
                leases: if lease.strong_count() == 0 {
                    Vec::new()
                } else {
                    vec![lease]
                },
            });
            raster
        };
        pipeline.fallbacks.resize_with(slot + 1, || None);
        pipeline.skipped.resize(slot + 1, false);
        // Nothing that can show (or nothing made): the slot draws
        // nothing rather than the shader on another draw's parameters.
        pipeline.skipped[slot] = raster.tiles.is_empty();
        pipeline.fallbacks[slot] = Some(raster);
        self.slot.store(slot, Ordering::Relaxed);
    }

    pub(crate) fn in_recording(
        mut self,
        widget: &Arc<std::sync::Mutex<RetainedRasters>>,
        owner: &Arc<RecordingOwner>,
    ) -> Self {
        self.recording = Some(RecordingLease {
            widget: Arc::downgrade(widget),
            owner: Arc::downgrade(owner),
        });
        self
    }

    /// The device pixels of `placed` that can show: its visible part (the
    /// widget's viewport) on the target.
    fn shown(&self, placed: &Device, offset: [f32; 2], viewport: &Viewport) -> Option<[i32; 4]> {
        let target = viewport.physical_size();
        let screen = [
            0,
            0,
            i32::try_from(target.width).unwrap_or(i32::MAX),
            i32::try_from(target.height).unwrap_or(i32::MAX),
        ];
        let visible = self.paint.visible().map_or(placed.pixels, |visible| {
            super::device_rect(visible, placed.scale, offset)
        });
        super::intersect(placed.pixels, visible).and_then(|rect| super::intersect(rect, screen))
    }

    /// Whether the shader can draw `shown` of this paint with every
    /// intermediate in range: positions relative to each field's origin
    /// (in the box, for a snapshot), the scale, the stop positions and the
    /// integrals (see
    /// [`SHADER_RANGE`]). Overflow in WGSL gives an undefined value, not
    /// an infinity the limits could recognise, so what could overflow is
    /// not given to the shader at all.
    fn shader_safe(placed: &Device, shown: [i32; 4], local: &Local) -> bool {
        let within = |v: f64| v.abs() <= SHADER_RANGE;
        let inverse = 1.0 / f64::from(placed.scale);
        if !within(inverse) {
            return false;
        }
        // The farthest a shown pixel is from `origin` (device pixels), in
        // box units: the magnitude of the points the shader is handed.
        let reach = |origin: [f32; 2]| {
            [shown[0], shown[2]]
                .iter()
                .map(|x| (f64::from(*x) - f64::from(origin[0])) * inverse)
                .chain(
                    [shown[1], shown[3]]
                        .iter()
                        .map(|y| (f64::from(*y) - f64::from(origin[1])) * inverse),
                )
                .fold(0.0_f64, |most, v| most.max(v.abs()))
        };
        local
            .terms
            .iter()
            .zip(&local.origins)
            .all(|((_, term), origin)| {
                let PaintTerm::Gradient(resolved) = term else {
                    // A snapshot samples in box coordinates.
                    return within(reach(placed.origin));
                };
                // Points relative to the point the gradient is measured from
                // (see `Device::localise`): what `t` and its products are made
                // of.
                let reach = reach(*origin);
                let field = match resolved.field() {
                    iced_animate::gradient::Field::Linear { .. }
                    | iced_animate::gradient::Field::ZeroWidth { .. }
                    | iced_animate::gradient::Field::Solid => within(reach),
                    iced_animate::gradient::Field::Radial { ratio, .. } => {
                        let ratio = f64::from(ratio);
                        ratio >= 1.0 / SHADER_RANGE
                            && within(ratio)
                            && within(reach * ratio.max(1.0))
                    }
                    iced_animate::gradient::Field::RadialWindow {
                        inverse_radius,
                        ratio,
                        ..
                    } => {
                        let ratio = f64::from(ratio);
                        let radius = f64::from(inverse_radius).recip();
                        let metric_reach = reach * 1.0_f64.hypot(ratio);
                        let nearest = radius - metric_reach;
                        // The tangent filter is accurate over one pixel if the
                        // maximum curvature displaces an edge by < 1/4096 px.
                        // The CPU subdivides more strongly curved footprints.
                        within(metric_reach)
                            && nearest > 0.0
                            && (ratio == 0.0
                                || 4096.0 * inverse * (1.0 + ratio * ratio)
                                    < nearest * ratio.min(1.0))
                    }
                    iced_animate::gradient::Field::Conic { from, .. } => {
                        within(reach) && within(f64::from(from))
                    }
                };
                field
                    && resolved.finite_integrals()
                    && resolved.period().is_none_or(|p| within(f64::from(p)))
                    && resolved
                        .segments()
                        .iter()
                        .all(|s| within(f64::from(s.start)) && within(f64::from(s.end)))
            })
    }

    /// `terms` measured for this draw (round 8): every gradient from one
    /// point near what shows, the centre of the square
    /// (`Device::square`, anchored to the box, as the CPU's) holding the
    /// centre of `shown`. Within a target `f32` holds a pixel's offset
    /// from it to `2^-10` of a pixel at worst (16 384 pixels across).
    fn localise(placed: &Device, shown: [i32; 4], terms: &[(f32, PaintTerm)]) -> Local {
        let centre = |a: i32, b: i32| (i64::from(a) + i64::from(b)).div_euclid(2);
        placed.localise_square(
            terms,
            placed.square(centre(shown[0], shown[2]), centre(shown[1], shown[3])),
        )
    }

    /// The draw's parameters; each gradient term's field the device
    /// position of the point it is measured from (`local`).
    fn params(device: &Device, local: &Local) -> Params {
        let r = device.shape.radii;
        let mut fields = [[0.0; 4]; MAX_TERMS];
        for (field, origin) in fields.iter_mut().zip(&local.origins) {
            *field = [origin[0], origin[1], 0.0, 0.0];
        }
        Params {
            origin_scale: [
                device.origin[0],
                device.origin[1],
                1.0 / device.scale,
                device.opacity,
            ],
            rect: device.shape.rect,
            corners_rect: device.corners_rect,
            radii01: [r[0][0], r[0][1], r[1][0], r[1][1]],
            radii23: [r[2][0], r[2][1], r[3][0], r[3][1]],
            anchor_dither: [
                device.anchor[0] as f32,
                device.anchor[1] as f32,
                if device.dither { 1.0 } else { 0.0 },
                if device.storage == iced_animate::gradient::paint::Storage::Srgb {
                    1.0
                } else {
                    0.0
                },
            ],
            counts: [0; 4],
            box_size: [device.box_size.width, device.box_size.height, 0.0, 0.0],
            snapshot: [0; 4],
            terms: [[0; 4]; MAX_TERMS],
            fields,
            edges: [0; 4],
            headers: [[0.0; 4]; HEADERS],
            tables: *tables(),
        }
    }
}

struct Slot {
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
}

/// Every draw's segments this frame, in one store that grows.
struct Store {
    texture: bool,
    /// A simulated limit on the vectors it holds
    /// (`testing::simulate_gradient_store_limit`; `u64::MAX`: none).
    simulated: u64,
    /// Where allocations are counted: the drawing thread's counters.
    counters: Arc<crate::diagnostics::Gpu>,
    layout: wgpu::BindGroupLayout,
    /// Vectors the store holds.
    capacity: u32,
    buffer: Option<wgpu::Buffer>,
    image: Option<wgpu::Texture>,
    group: wgpu::BindGroup,
    /// This frame's vectors, so a larger store can be filled again.
    shadow: Vec<[f32; 4]>,
}

impl Store {
    fn new(
        device: &wgpu::Device,
        texture: bool,
        simulated: u64,
        counters: Arc<crate::diagnostics::Gpu>,
    ) -> Self {
        let ty = if texture {
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            }
        } else {
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(16),
            }
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache gradient segments layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty,
                count: None,
            }],
        });
        let (buffer, image, group) =
            Self::allocate(device, &layout, texture, TEXTURE_WIDTH, &counters);
        Self {
            texture,
            simulated,
            counters,
            layout,
            capacity: TEXTURE_WIDTH,
            buffer,
            image,
            group,
            shadow: Vec::new(),
        }
    }

    fn allocate(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        texture: bool,
        capacity: u32,
        counters: &crate::diagnostics::Gpu,
    ) -> (Option<wgpu::Buffer>, Option<wgpu::Texture>, wgpu::BindGroup) {
        if texture {
            crate::diagnostics::count(&counters.gradient_texture_stores);
        } else {
            crate::diagnostics::count(&counters.gradient_buffer_stores);
        }
        if texture {
            let image = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("iced_texture_cache gradient segments"),
                size: wgpu::Extent3d {
                    width: TEXTURE_WIDTH,
                    height: capacity / TEXTURE_WIDTH,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = image.create_view(&wgpu::TextureViewDescriptor::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iced_texture_cache gradient segments"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                }],
            });
            (None, Some(image), group)
        } else {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iced_texture_cache gradient segments"),
                size: u64::from(capacity) * 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iced_texture_cache gradient segments"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            (Some(buffer), None, group)
        }
    }

    /// The most vectors this device can hold in one store.
    fn limit(&self, device: &wgpu::Device) -> u64 {
        let limits = device.limits();
        let own = if self.texture {
            u64::from(TEXTURE_WIDTH) * u64::from(limits.max_texture_dimension_2d)
        } else {
            u64::from(limits.max_storage_buffer_binding_size) / 16
        };
        own.min(self.simulated)
    }

    /// Appends `vectors`; returns their offset, or `None` when the device
    /// cannot hold them.
    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vectors: &[[f32; 4]],
    ) -> Option<u32> {
        let start = self.shadow.len();
        let end = start + vectors.len();
        if end as u64 > self.limit(device) {
            return None;
        }
        self.shadow.extend_from_slice(vectors);
        let needed = u32::try_from(end).ok()?.max(1);
        if needed > self.capacity {
            let mut capacity = self.capacity;
            while capacity < needed {
                capacity = capacity.saturating_mul(2);
            }
            let capacity = capacity.div_ceil(TEXTURE_WIDTH) * TEXTURE_WIDTH;
            let (buffer, image, group) =
                Self::allocate(device, &self.layout, self.texture, capacity, &self.counters);
            self.buffer = buffer;
            self.image = image;
            self.group = group;
            self.capacity = capacity;
            self.write(queue, 0, self.shadow.len());
        } else {
            self.write(queue, start, end);
        }
        u32::try_from(start).ok()
    }

    fn write(&self, queue: &wgpu::Queue, start: usize, end: usize) {
        if end <= start {
            return;
        }
        if let Some(buffer) = &self.buffer {
            queue.write_buffer(
                buffer,
                start as u64 * 16,
                bytemuck::cast_slice(&self.shadow[start..end]),
            );
        }
        if let Some(image) = &self.image {
            // Whole rows from the first touched.
            let first = start / TEXTURE_WIDTH as usize;
            let last = end.div_ceil(TEXTURE_WIDTH as usize);
            let mut rows = vec![[0.0_f32; 4]; (last - first) * TEXTURE_WIDTH as usize];
            let from = first * TEXTURE_WIDTH as usize;
            let available = self.shadow.len().min(last * TEXTURE_WIDTH as usize);
            rows[..available - from].copy_from_slice(&self.shadow[from..available]);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: image,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: first as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&rows),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(TEXTURE_WIDTH * 16),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: TEXTURE_WIDTH,
                    height: (last - first) as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}

pub(crate) struct GradientPipeline {
    compute: OnceLock<super::raster_blend::Pipeline>,
    format: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    slots: Vec<Slot>,
    used: usize,
    /// What depends on where segments are kept, built by the first
    /// `prepare` (and again when its primitives' settings change it).
    shaded: Option<Shaded>,
    /// Slots drawn as nothing (an empty paint).
    skipped: Vec<bool>,
    /// The CPU fallback: a blit of the software raster, for a gradient
    /// whose segments the store cannot hold this frame.
    blit: OnceLock<wgpu::RenderPipeline>,
    device: wgpu::Device,
    blit_layout: wgpu::BindGroupLayout,
    /// Per slot, the fallback's bind group (with its texture and uniform),
    /// when that slot fell back this frame.
    fallbacks: Vec<Option<Arc<Fallback>>>,
    /// The CPU rasters drawn last frame, kept while drawn unchanged (a
    /// gradient drawn from its raster while its pipeline builds is not
    /// rasterised again every frame): by terms, placement, what shows and
    /// the tile size.
    rasters: Vec<CachedRaster>,
    /// Snapshot rasters as textures, by snapshot: uploaded once, kept while
    /// drawn.
    /// By snapshot: its grid, the texels uploaded, their texture.
    snapshots: HashMap<
        u64,
        (
            Arc<super::mix::Grid>,
            [u32; 4],
            wgpu::Texture,
            wgpu::TextureView,
        ),
    >,
    snapshots_drawn: HashSet<u64>,
    /// No snapshot: a 1×1 texture for the binding.
    no_snapshot: (wgpu::Texture, wgpu::TextureView),
    /// Per slot, this frame's bind group when it samples a snapshot.
    slot_snapshot: Vec<Option<wgpu::BindGroup>>,
    /// Per slot drawn by the shader, the pipeline it is drawn with.
    slot_pipeline: Vec<Option<PipelineKey>>,
    /// D70: the blend's tables, and the copy of the target each draw's
    /// exact pass reads its destination from.
    tables: wgpu::Buffer,
    destination_layout: wgpu::BindGroupLayout,
    destination: Option<crate::blend::Destination>,
    /// D46: the passes' timestamps, on a device that has them.
    timer: Option<crate::timing::Timer>,
    /// The draws' CPU shares (`edges.rs`), kept while drawn unchanged.
    shares: Vec<super::edges::Cached>,
    /// What a fallback tile computed on a thread of its own is uploaded
    /// through at its draw's `render` ([`FallbackTile::upload`]).
    queue: wgpu::Queue,
}

/// The shader's tables as `Params::tables` holds them (`gradient.wgsl`
/// `table_word`): the blue noise's 4 096 bytes four to a word (1 024
/// words), `paint::srgb_cap`'s 256 levels four to a word (64), then
/// `paint::srgb_decoded`'s 256 values' bits; zero after.
fn tables() -> &'static [[u32; 4]; TABLES] {
    static WORDS: OnceLock<[[u32; 4]; TABLES]> = OnceLock::new();
    WORDS.get_or_init(|| {
        let pack = |b: &[u8]| {
            u32::from(b[0])
                | (u32::from(b[1]) << 8)
                | (u32::from(b[2]) << 16)
                | (u32::from(b[3]) << 24)
        };
        let words: Vec<u32> = iced_animate::gradient::paint::BLUE_NOISE
            .chunks(4)
            .map(pack)
            .chain(
                iced_animate::gradient::paint::srgb_cap()
                    .chunks(4)
                    .map(pack),
            )
            .chain(
                iced_animate::gradient::paint::srgb_decoded()
                    .iter()
                    .map(|v| v.to_bits()),
            )
            .collect();
        assert_eq!(words.len(), 1344);
        let mut out = [[0_u32; 4]; TABLES];
        for (i, w) in words.into_iter().enumerate() {
            out[i / 4][i % 4] = w;
        }
        out
    })
}

/// The table vectors `Params` holds (1 344 words used).
const TABLES: usize = 512;

/// A shader pipeline: its variant, and the source a test put in its place
/// (`testing::override_gradient_shader`, by address; 0 for none).
type PipelineKey = (Variant, usize);

/// A slot drawn from the CPU's raster.
struct Fallback {
    tiles: Vec<FallbackTile>,
}

/// A CPU raster, kept while drawn unchanged (`GradientPipeline::rasters`).
struct CachedRaster {
    terms: Arc<[(f32, PaintTerm)]>,
    device: Device,
    shown: [i32; 4],
    tile: Option<u32>,
    raster: Arc<Fallback>,
    used: FrameUse,
    leases: Vec<std::sync::Weak<RasterLease>>,
}

/// One texture of a fallback: at most the device's texture limit a side.
struct FallbackTile {
    compute: Option<super::raster_blend::Tile>,
    group: wgpu::BindGroup,
    texture: wgpu::Texture,
    _buffer: wgpu::Buffer,
    /// Its bytes until the first `render` that draws it uploads them
    /// ([`FallbackTile::upload`]).
    shading: std::sync::Mutex<Option<Shading>>,
}

/// The parts of the gradient pipeline that depend on where segments are
/// kept: the store, and the shaders that read it, one per variant drawn.
struct Shaded {
    layout: wgpu::PipelineLayout,
    pipelines: HashMap<PipelineKey, Entry>,
    store: Store,
}

/// The magnitude every quantity the shader squares or multiplies stays
/// within for its `f32` arithmetic never to overflow (1e18, squared, is
/// far below `f32::MAX`).
const SHADER_RANGE: f64 = 1e18;

impl GradientPipeline {
    /// Appends `vectors` to the segment store: see [`Store::push`].
    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vectors: &[[f32; 4]],
    ) -> Option<u32> {
        self.shaded.as_mut()?.store.push(device, queue, vectors)
    }

    /// Builds what depends on where segments are kept, unless it is built
    /// already as `settings` ask (a texture where the device has no storage
    /// buffers, or a test forces it): the first `prepare` builds it, and a
    /// change of the settings its primitives carry builds it again — at a
    /// frame's first `prepare`, as a frame's primitives are drawn under the
    /// same settings. Allocations are counted in `counters`.
    fn adopt(
        &mut self,
        device: &wgpu::Device,
        settings: &crate::diagnostics::GpuSettings,
        counters: &Arc<crate::diagnostics::Gpu>,
    ) {
        let texture =
            settings.gradient_texture || device.limits().max_storage_buffers_per_shader_stage == 0;
        let simulated = settings.gradient_store_limit.unwrap_or(u64::MAX);
        if let Some(shaded) = &mut self.shaded
            && shaded.store.texture == texture
        {
            shaded.store.simulated = simulated;
            if !Arc::ptr_eq(&shaded.store.counters, counters) {
                shaded.store.counters = Arc::clone(counters);
            }
            return;
        }
        let store = Store::new(device, texture, simulated, Arc::clone(counters));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache gradient"),
            bind_group_layouts: &[&self.layout, &store.layout, &self.destination_layout],
            push_constant_ranges: &[],
        });
        self.shaded = Some(Shaded {
            layout,
            pipelines: HashMap::new(),
            store,
        });
    }

    /// What draws `variant` under `settings` (after `adopt`): its pipeline,
    /// built at once if it is not yet — or, for a `background` draw, the
    /// CPU's raster while a thread of its own builds it (decision 4; the
    /// build wakes the windows when done, `wake::notify`).
    fn pipeline_for(
        &mut self,
        device: &wgpu::Device,
        settings: &crate::diagnostics::GpuSettings,
        variant: Variant,
        background: bool,
    ) -> Option<Drawn> {
        let format = self.format;
        let shaded = self.shaded.as_mut()?;
        let key = match settings.gradient_shader {
            Some(text) => (Variant::EVERY_FEATURE, text.as_ptr() as usize),
            None => (variant, 0),
        };
        match shaded.pipelines.get(&key) {
            Some(Entry::Ready(_)) => return Some(Drawn::Shader(key)),
            Some(Entry::Failed) => return Some(Drawn::Raster(None)),
            Some(Entry::Building(build)) => {
                match build.take() {
                    // Still building.
                    None => return Some(Drawn::Raster(Some(Arc::clone(build)))),
                    Some(Ok(pipeline)) => {
                        let _ = shaded.pipelines.insert(key, Entry::Ready(pipeline));
                        return Some(Drawn::Shader(key));
                    }
                    Some(Err(())) => {
                        let _ = shaded.pipelines.insert(key, Entry::Failed);
                        return Some(Drawn::Raster(None));
                    }
                }
            }
            None => {}
        }
        let texture = shaded.store.texture;
        let text = match settings.gradient_shader {
            Some(text) => substitute(text, texture),
            None => source(texture, variant),
        };
        if !background {
            let start = std::time::Instant::now();
            let pipeline = build_pipeline(device, &shaded.layout, format, &text);
            if let Ok(mut builds) = shaded.store.counters.gradient_builds.lock() {
                builds.push((variant, start.elapsed()));
            }
            let _ = shaded.pipelines.insert(key, Entry::Ready(pipeline));
            return Some(Drawn::Shader(key));
        }
        let build = Arc::new(Build::default());
        log::debug!("The gradient pipeline {variant} is built in the background");
        let (device, layout, done) = (device.clone(), shaded.layout.clone(), Arc::clone(&build));
        let spawned = std::thread::Builder::new()
            .name("iced_texture_cache gradient pipeline".to_owned())
            .spawn(move || {
                // One build at a time in the process: a driver's compile can
                // take a gigabyte (Mesa ANV), and a page's builds side by
                // side added up (2.7 GB on the overview's gradients page,
                // against 1.0 GB one at a time).
                static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
                let _turn = ONE_AT_A_TIME
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let start = std::time::Instant::now();
                let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    build_pipeline(&device, &layout, format, &text)
                }));
                log::debug!(
                    "The gradient pipeline {variant} was built in the background in {:?}",
                    start.elapsed()
                );
                if built.is_err() {
                    log::error!(
                        "A gradient pipeline failed to build; its gradients are drawn from the \
                         CPU's raster"
                    );
                }
                done.finish(built.map_err(|_| ()));
                super::wake::notify();
            });
        if spawned.is_err() {
            // The closure (and with it the shader text) is gone: the build
            // fails, and its gradients keep the CPU's raster.
            log::error!(
                "No thread to build a gradient pipeline on; its gradients are drawn from the \
                 CPU's raster"
            );
            build.finish(Err(()));
        }
        crate::diagnostics::count(&shaded.store.counters.gradient_background_builds);
        let _ = shaded
            .pipelines
            .insert(key, Entry::Building(Arc::clone(&build)));
        Some(Drawn::Raster(Some(build)))
    }
}

/// `text`'s render pipeline (`vs_main`, `fs_main`) into `format` under
/// `layout`, its fragment blended by the one exact blend (D70:
/// [`exact_source`]): the driver's compile, the long part.
///
/// # Panics
///
/// When `text` has no fragment entry to wrap (a test's malformed override):
/// in a background build this fails the build, whose gradients then keep
/// the CPU's raster, as any failed build does.
fn build_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
    text: &str,
) -> wgpu::RenderPipeline {
    {
        let text = exact_source(text).expect("a gradient shader has one fragment entry");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache gradient"),
            source: wgpu::ShaderSource::Wgsl(text.into()),
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iced_texture_cache gradient"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                // D70: written by the exact blend, no hardware blending.
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    }
}

impl Pipeline for GradientPipeline {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache gradient params"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(PARAMS_SIZE),
                    },
                    count: None,
                },
                // The snapshot a cross-fade samples (a 1×1 texture when none).
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let no_snapshot = snapshot_texture(device, 1, 1);
        let destination_layout = crate::blend::destination_layout(device);
        let blit_layout = blit_layout(device);
        Self {
            compute: OnceLock::new(),
            tables: crate::blend::Tables::buffer(device),
            destination_layout,
            destination: None,
            format,
            layout,
            slots: Vec::new(),
            used: 0,
            shaded: None,
            skipped: Vec::new(),
            blit: OnceLock::new(),
            device: device.clone(),
            blit_layout,
            fallbacks: Vec::new(),
            rasters: Vec::new(),
            snapshots: HashMap::new(),
            snapshots_drawn: HashSet::new(),
            no_snapshot,
            slot_snapshot: Vec::new(),
            slot_pipeline: Vec::new(),
            timer: crate::timing::Timer::of(device, queue),
            shares: Vec::new(),
            queue: queue.clone(),
        }
    }

    fn trim(&mut self) {
        self.shares.retain(|share| share.used.retained());
        self.slots.truncate(self.used);
        self.used = 0;
        if let Some(shaded) = &mut self.shaded {
            shaded.store.shadow.clear();
        }
        self.skipped.clear();
        self.fallbacks.clear();
        self.rasters.retain_mut(|raster| {
            raster
                .leases
                .retain(|lease| lease.upgrade().is_some_and(|lease| lease.live()));
            raster.used.retained() || !raster.leases.is_empty()
        });
        self.slot_snapshot.clear();
        self.slot_pipeline.clear();
        let drawn = std::mem::take(&mut self.snapshots_drawn);
        self.snapshots.retain(|id, _| drawn.contains(id));
    }
}

impl Primitive for GradientPrimitive {
    type Pipeline = GradientPipeline;

    #[allow(clippy::too_many_lines)] // one draw's placement, terms and pipeline, top to bottom
    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        if self.mode != GradientMode::Raster {
            pipeline.adopt(device, &self.settings, &self.counters);
        }
        // D70: the copy of the target the exact pass reads, as large as the
        // target (a frame or a cache of the viewport's size).
        let _ = crate::blend::Destination::ensure(
            &mut pipeline.destination,
            device,
            &pipeline.destination_layout,
            &pipeline.tables,
            pipeline.format,
            viewport.physical_size(),
        );
        let slot = pipeline.used;
        pipeline.used += 1;
        while self.mode != GradientMode::Raster && slot >= pipeline.slots.len() {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iced_texture_cache gradient params"),
                size: PARAMS_SIZE,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = params_group(device, &pipeline.layout, &buffer, &pipeline.no_snapshot.1);
            pipeline.slots.push(Slot { buffer, group });
        }
        // iced's transformation of the primitive: `bounds` is `logical`
        // under it. Device pixels are those times the viewport's scale.
        let k = if self.logical.width > 0.0 {
            bounds.width / self.logical.width
        } else {
            1.0
        };
        let scale = viewport.scale_factor() * k;
        let offset = [
            (bounds.x - self.logical.x * k) * viewport.scale_factor(),
            (bounds.y - self.logical.y * k) * viewport.scale_factor(),
        ];
        let Some(mut placed) = self.paint.device(scale, offset) else {
            pipeline.skipped.resize(slot + 1, false);
            pipeline.skipped[slot] = true;
            self.slot.store(slot, Ordering::Relaxed);
            return;
        };
        // What can show: the paint's visible part, on the target. Nothing:
        // the slot draws nothing (never the shader on stale parameters).
        let Some(shown) = self.shown(&placed, offset, viewport) else {
            pipeline.skipped.resize(slot + 1, false);
            pipeline.skipped[slot] = true;
            self.slot.store(slot, Ordering::Relaxed);
            return;
        };
        // D68: quantised in what the target stores, by the shader and by the
        // CPU's raster alike.
        placed.storage = storage_of(pipeline.format);
        if self.mode == GradientMode::Raster {
            self.prepare_raster(pipeline, device, queue, placed, shown, slot);
            return;
        }
        let local = Self::localise(&placed, shown, self.paint.terms());
        let mut params = Self::params(&placed, &local);
        let mut snapshot = None;
        // Geometry past what the shader's f32 holds without overflowing
        // (whose results WGSL leaves undefined) is drawn from the CPU's
        // raster, as a store that cannot hold it is.
        let safe = Self::shader_safe(&placed, shown, &local);
        let mut fits = safe && local.terms.len() <= MAX_TERMS;
        let mut count = 0;
        // What the terms use: the pipeline that draws them.
        let mut variant = Variant::NOTHING;
        for (weight, term_of) in &local.terms {
            if !fits {
                break;
            }
            let term = &mut params.terms[count];
            term[1] = weight.to_bits();
            match term_of {
                PaintTerm::Gradient(r) => {
                    let packed = packing(r);
                    let header = &packed[..iced_animate::gradient::HEADER_LEN];
                    variant.add_gradient(header);
                    let at = count * iced_animate::gradient::HEADER_LEN;
                    params.headers[at..at + header.len()].copy_from_slice(header);
                    match pipeline.push(device, queue, &packed) {
                        Some(offset) => term[0] = offset,
                        None => fits = false,
                    }
                }
                PaintTerm::Snapshot(raster) => {
                    // One snapshot per draw (a mix freezes into one), and
                    // only one whose sampled texels fit one texture: a box
                    // shrunk below the size it froze at samples the whole
                    // grid across a few pixels.
                    if snapshot.is_some() || !snapshot_fits(device, raster, &placed, shown, self) {
                        fits = false;
                    } else {
                        term[2] = 1;
                        variant.snapshot = true;
                        snapshot = Some(Arc::clone(raster));
                    }
                }
            }
            count += 1;
        }
        // What draws it: its variant's pipeline, or, while that is built in
        // the background, the CPU's raster (decision 4).
        let drawn = if fits {
            pipeline.pipeline_for(
                device,
                &self.settings,
                variant,
                self.mode == GradientMode::Background,
            )
        } else {
            None
        };
        // The pixels the shader's fast path does not draw, computed on the
        // CPU (`edges.rs`) and put in the store; where they would be most
        // of the draw (or cannot be found), the CPU's raster draws it all.
        let mut shared_out = false;
        // Finish pass (GRADIENT): a share computed in the background while
        // the raster drawn last frame is drawn again (see `edges::share`).
        let mut deferred = None;
        let tile = self.settings.gradient_fallback_tile;
        if fits && matches!(drawn, Some(Drawn::Shader(_))) {
            shared_out = true;
            let terms = self.paint.terms();
            let raster_at_hand = self.mode == GradientMode::Background
                && pipeline.rasters.iter().any(|r| {
                    r.used.belongs_to(&self.frame)
                        && r.shown == shown
                        && r.tile == tile
                        && r.device == placed
                        && (Arc::ptr_eq(&r.terms, terms) || r.terms == *terms)
                });
            let share = super::edges::share(
                &mut pipeline.shares,
                terms,
                (&placed, &local),
                shown,
                &self.counters,
                raster_at_hand,
                &self.frame,
            );
            match share {
                super::edges::Shared::Ready(Some(edges)) => {
                    let (rows, pixels) = edges.packed();
                    let at_rows = pipeline.push(device, queue, &rows);
                    let at_pixels = pipeline.push(device, queue, &pixels);
                    match (at_rows, at_pixels, u32::try_from(edges.rows.len())) {
                        (Some(at_rows), Some(at_pixels), Ok(count)) => {
                            params.edges = [at_rows, edges.top.max(0) as u32, count, at_pixels];
                            if edges.top < 0 {
                                // Rows above the target never show (`shown`
                                // is within it): unreachable.
                                fits = false;
                            }
                        }
                        _ => fits = false,
                    }
                }
                super::edges::Shared::Ready(None) => fits = false,
                super::edges::Shared::Pending(work) => deferred = Some(work),
            }
        }
        if let Some(Drawn::Raster(build)) = &drawn {
            crate::diagnostics::count(&self.counters.gradient_pipeline_waits);
            // The widget draws again when the build is over (a failed one
            // leaves nothing to wait for).
            if let Some(build) = build
                && let Ok(mut waiting) = self.waiting.lock()
            {
                *waiting = Some(Arc::clone(build) as Arc<dyn Waited>);
            }
        }
        if let Some(work) = &deferred
            && let Ok(mut waiting) = self.waiting.lock()
        {
            // The widget draws again when the share is over.
            *waiting = Some(Arc::clone(work));
        }
        if !fits || deferred.is_some() || matches!(drawn, Some(Drawn::Raster(_))) {
            // Never drawn as nothing: the software raster's bytes, blitted.
            if deferred.is_some() {
                log::debug!(
                    "A gradient is drawn from the CPU's raster while its share is computed"
                );
            } else if fits {
                log::debug!(
                    "A gradient is drawn from the CPU's raster while its pipeline is built"
                );
            } else if shared_out {
                log::debug!(
                    "A gradient's exact pixels are most of its draw (or its store is full); it \
                     is drawn from the CPU's raster"
                );
            } else if safe {
                log::warn!(
                    "A gradient's segments exceed what the GPU's store holds this frame; it \
                     is drawn from the CPU's raster"
                );
            } else {
                log::debug!(
                    "A gradient's geometry is past the shader's f32 range; it is drawn from \
                     the CPU's raster"
                );
                crate::diagnostics::count(&self.counters.gradient_range_fallbacks);
            }
            self.prepare_raster(pipeline, device, queue, placed, shown, slot);
            return;
        }
        params.counts[0] = count as u32;
        if let Some(recording) = &self.recording {
            recording.release(
                &self.frame,
                &RasterKey {
                    terms: Arc::downgrade(self.paint.terms()),
                    device: placed,
                    shown,
                    tile,
                },
            );
        }
        let key = match drawn {
            Some(Drawn::Shader(key)) => Some(key),
            _ => None,
        };
        // (A test's own shader is not a variant.)
        if let Some((drawn_with, 0)) = key
            && let Ok(mut drawn) = self.counters.gradient_variants.lock()
        {
            let _ = drawn.insert(drawn_with);
        }
        pipeline.slot_pipeline.resize_with(slot + 1, || None);
        pipeline.slot_pipeline[slot] = key;
        pipeline.slot_snapshot.resize_with(slot + 1, || None);
        if let Some(raster) = snapshot {
            bind_snapshot(
                pipeline,
                device,
                queue,
                slot,
                &raster,
                &placed,
                shown,
                &mut params,
            );
        }
        queue.write_buffer(&pipeline.slots[slot].buffer, 0, bytemuck::bytes_of(&params));
        self.slot.store(slot, Ordering::Relaxed);
    }

    /// D70: never in iced's pass (`draw` is iced's default, `false`): the
    /// gradient over the target by the one exact blend, in its own pass —
    /// the pixels it may write (the clip) copied first, the pass reading
    /// that copy — in the order iced renders its layer's primitives, so a
    /// gradient keeps its place among composites and contexts. A target the
    /// exact blend cannot take is refused (unreachable by construction,
    /// `blend::counts::refused`).
    fn render(
        &self,
        pipeline: &Self::Pipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
    ) {
        use crate::blend::counts;

        let slot = self.slot.load(Ordering::Relaxed);
        if clip_bounds.width == 0
            || clip_bounds.height == 0
            || pipeline.skipped.get(slot).copied().unwrap_or(false)
        {
            return;
        }
        // What draws it: the CPU's raster, or the shader's pipeline.
        let raster = pipeline.fallbacks.get(slot).and_then(Option::as_deref);
        if let Some(raster) = raster
            && raster.upload_and_blend(pipeline, encoder, target.texture(), clip_bounds)
        {
            return;
        }
        let shaded = if raster.is_some() {
            None
        } else {
            let Some(binding) = pipeline.slots.get(slot) else {
                return;
            };
            let Some(shaded) = &pipeline.shaded else {
                return;
            };
            let Some(Entry::Ready(drawn_by)) = pipeline
                .slot_pipeline
                .get(slot)
                .and_then(|key| shaded.pipelines.get(key.as_ref()?))
            else {
                return;
            };
            let group = pipeline
                .slot_snapshot
                .get(slot)
                .and_then(Option::as_ref)
                .unwrap_or(&binding.group);
            Some((drawn_by, group, &shaded.store.group))
        };
        let Some(destination) = pipeline
            .destination
            .as_ref()
            .filter(|destination| destination.takes(target.texture()))
        else {
            counts::refused(target.texture().format());
            return;
        };
        destination.copy(encoder, target.texture(), clip_bounds);
        counts::add(&counts::EXACT_PASSES, 1);
        let timer = crate::timing::begin(pipeline.timer.as_ref(), "gradient");
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iced_texture_cache gradient"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: crate::timing::writes(timer.as_ref()),
            occlusion_query_set: None,
        });
        pass.set_scissor_rect(
            clip_bounds.x,
            clip_bounds.y,
            clip_bounds.width,
            clip_bounds.height,
        );
        if let Some(raster) = raster {
            pass.set_pipeline(pipeline.blit.get_or_init(|| {
                blit_pipeline(
                    &pipeline.device,
                    pipeline.format,
                    &pipeline.blit_layout,
                    &pipeline.destination_layout,
                )
            }));
            pass.set_bind_group(1, destination.bind_group(), &[]);
            // Pipeline creation above overlaps the worker rasterising each
            // tile. Queue writes still precede submission of this pass.
            for tile in &raster.tiles {
                tile.upload(&pipeline.queue);
                pass.set_bind_group(0, &tile.group, &[]);
                pass.draw(0..3, 0..1);
            }
        } else if let Some((drawn_by, group, store)) = shaded {
            pass.set_pipeline(drawn_by);
            pass.set_bind_group(0, group, &[]);
            pass.set_bind_group(1, store, &[]);
            pass.set_bind_group(2, destination.bind_group(), &[]);
            pass.draw(0..3, 0..1);
        }
        drop(pass);
        crate::timing::finish(timer, encoder);
    }
}

/// Whether the texels of `raster` a draw over `shown` samples fit one
/// texture on `device` (see [`bind_snapshot`]); when not, the draw is the
/// CPU's raster, as for a store that cannot hold a gradient.
fn snapshot_fits(
    device: &wgpu::Device,
    raster: &Arc<SnapshotRaster>,
    placed: &Device,
    shown: [i32; 4],
    primitive: &GradientPrimitive,
) -> bool {
    let grid = raster.grid(placed.scale);
    let rect = grid.texels_for(shown, placed.box_origin(), placed.scale, placed.box_size);
    let side = device.limits().max_texture_dimension_2d.min(
        primitive
            .settings
            .gradient_snapshot_side
            .unwrap_or(u32::MAX),
    );
    rect[2] - rect[0] <= side && rect[3] - rect[1] <= side
}

/// Uploads `raster` (once per raster) and binds it for `slot`, its
/// extent into `params`.
#[allow(clippy::too_many_arguments)] // one slot's binding: its pipeline, device and placement
fn bind_snapshot(
    pipeline: &mut GradientPipeline,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    slot: usize,
    raster: &Arc<SnapshotRaster>,
    placed: &Device,
    shown: [i32; 4],
    params: &mut Params,
) {
    let id = raster.id;
    let grid = raster.grid(placed.scale);
    // Only the texels this draw samples, wherever they lie in the grid.
    let rect = grid.texels_for(shown, placed.box_origin(), placed.scale, placed.box_size);
    params.box_size[2] = grid.extent[0];
    params.box_size[3] = grid.extent[1];
    params.snapshot = [rect[0], rect[1], grid.width, grid.height];
    // The device position of the first uploaded texel's centre, in `f64`:
    // the shader places texels relative to it, so an index far into a
    // large grid keeps its fraction.
    if let Some(term) = params.terms.iter().position(|term| term[2] == 1) {
        let origin = placed.box_origin();
        let step = |k: usize, first: u32| {
            origin[k]
                + (f64::from(first) + 0.5) * f64::from(placed.box_size_side(k))
                    / f64::from(grid.extent[k])
                    * f64::from(placed.scale)
        };
        params.fields[term] = [step(0, rect[0]) as f32, step(1, rect[1]) as f32, 0.0, 0.0];
    }
    let current = pipeline
        .snapshots
        .get(&id)
        .is_some_and(|(made, at, _, _)| Arc::ptr_eq(made, &grid) && *at == rect);
    if !current {
        let (width, height) = (rect[2] - rect[0], rect[3] - rect[1]);
        let (texture, view) = snapshot_texture(device, width, height);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&grid.half_bits(rect)),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 8),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let _ = pipeline
            .snapshots
            .insert(id, (Arc::clone(&grid), rect, texture, view));
    }
    let _ = pipeline.snapshots_drawn.insert(id);
    let view = &pipeline.snapshots[&id].3;
    pipeline.slot_snapshot[slot] = Some(params_group(
        device,
        &pipeline.layout,
        &pipeline.slots[slot].buffer,
        view,
    ));
}

/// An `Rgba16Float` texture of `width × height` for a snapshot, and its
/// view.
fn snapshot_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("iced_texture_cache gradient snapshot"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// A slot's bind group: its parameters and the snapshot it samples.
fn params_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
    snapshot: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("iced_texture_cache gradient params"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(snapshot),
            },
        ],
    })
}

/// The fallback's shader for a target of `format`, blended exactly (D70).
fn blit_source(format: wgpu::TextureFormat) -> String {
    let srgb = storage_of(format) == iced_animate::gradient::paint::Storage::Srgb;
    let blit = BLIT.replace("//@SRGB", if srgb { "true" } else { "false" });
    format!("{blit}\n{}\n{EXACT_OVER}", crate::blend::SHADER)
}

fn blit_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                        [[f32; 4]; BLIT_VECTORS],
                    >() as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

/// The fallback's pipeline: a blit of premultiplied bytes, over the target
/// by the one exact blend (D70; its destination's copy in group 1).
fn blit_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    layout: &wgpu::BindGroupLayout,
    destination_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        source: wgpu::ShaderSource::Wgsl(blit_source(format).into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        bind_group_layouts: &[layout, destination_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            // D70: written by the exact blend, no hardware blending.
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

/// The software raster of `paint` over `rect` (device pixels: what can
/// show), uploaded in tiles no larger than the device allows: the CPU
/// fallback (the very bytes `software.rs` draws).
fn fallback(
    pipeline: &GradientPipeline,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    primitive: &GradientPrimitive,
    placed: &Device,
    rect: [i32; 4],
) -> Fallback {
    let area = |a: i32, b: i32| u64::try_from(i64::from(b) - i64::from(a)).unwrap_or(0);
    crate::diagnostics::count_by(
        &primitive.counters.gradient_raster_pixels,
        area(rect[0], rect[2]).saturating_mul(area(rect[1], rect[3])),
    );
    // Only `rect` (what shows) is rasterised: never the whole paint; in
    // tiles of at most 4 096 texels a side, or what a test simulates.
    let tile = primitive.settings.gradient_fallback_tile.unwrap_or(4096);
    let side = device.limits().max_texture_dimension_2d.min(tile).max(1);
    let side = i32::try_from(side).unwrap_or(4096);
    let mut tiles = Vec::new();
    let mut top = rect[1];
    while top < rect[3] {
        let bottom = top.saturating_add(side).min(rect[3]);
        let mut left = rect[0];
        while left < rect[2] {
            let right = left.saturating_add(side).min(rect[2]);
            tiles.push(fallback_tile(
                pipeline,
                device,
                queue,
                primitive,
                placed,
                [left, top, right, bottom],
            ));
            left = right;
        }
        top = bottom;
    }
    Fallback { tiles }
}

/// One tile of [`fallback`]. Its bytes are computed on a thread of its own
/// (finish pass, GRADIENT: the llvmpipe first frames), started here, and
/// uploaded by the draw's `render` ([`FallbackTile::upload`]), which waits
/// for them: the rasters of one frame are computed side by side, and beside
/// the rest of the frame's preparation, rather than one after another on
/// the drawing thread. The frame still draws the very raster, complete.
#[allow(clippy::cast_sign_loss)] // a non-empty tile: right > left, bottom > top
fn fallback_tile(
    pipeline: &GradientPipeline,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    primitive: &GradientPrimitive,
    placed: &Device,
    [left, top, right, bottom]: [i32; 4],
) -> FallbackTile {
    let paint = &primitive.paint;
    let (w, h) = ((right - left) as u32, (bottom - top) as u32);
    let shade = {
        let (placed, terms) = (*placed, Arc::clone(paint.terms()));
        move || {
            let bytes = placed.shade_rect(&terms, [left, top, right, bottom]);
            // The refinement counts the drawing thread adds at the upload,
            // as when it rasterised the tile itself.
            (bytes, super::refinement())
        }
    };
    let shading = if let Ok(thread) = std::thread::Builder::new()
        .name("iced_texture_cache gradient raster".to_owned())
        .spawn(shade)
    {
        Shading::Thread(thread)
    } else {
        // No thread: the closure is gone; shaded here instead (the same
        // function, the same bytes).
        let bytes = placed.shade_rect(paint.terms(), [left, top, right, bottom]);
        Shading::Done(bytes, super::Refinement::default())
    };
    let compute = if primitive.mode == GradientMode::Raster
        && super::raster_blend::Pipeline::supported(device)
    {
        pipeline
            .compute
            .get_or_init(|| super::raster_blend::Pipeline::new(device, pipeline.format))
            .tile(device, [left, top], w, h)
    } else {
        None
    };
    let size = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let uniform = blit_uniform(left, top);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        size: std::mem::size_of_val(&uniform) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&uniform));
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        layout: &pipeline.blit_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
        ],
    });
    FallbackTile {
        compute,
        group,
        texture,
        _buffer: buffer,
        shading: std::sync::Mutex::new(Some(shading)),
    }
}

/// A fallback tile's bytes: being computed on a thread (which returns the
/// refinement counts it made), or computed.
enum Shading {
    Thread(std::thread::JoinHandle<(Vec<[u8; 4]>, super::Refinement)>),
    Done(Vec<[u8; 4]>, super::Refinement),
}

impl Fallback {
    /// Upload outstanding rasters. Draw them here when all tiles and the
    /// attachment support the transfer/compute path. Other attachments use
    /// the exact fragment blit below in `GradientPrimitive::render`.
    fn upload_and_blend(
        &self,
        pipeline: &GradientPipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::Texture,
        clip: &Rectangle<u32>,
    ) -> bool {
        let Some(compute) = pipeline.compute.get() else {
            return false;
        };
        if !target
            .usage()
            .contains(wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC)
            || crate::blend::exact_format(target.format()).is_none()
            || target.format() != pipeline.format
            || target.sample_count() != 1
            || self.tiles.iter().any(|tile| tile.compute.is_none())
        {
            return false;
        }
        for tile in &self.tiles {
            tile.upload(&pipeline.queue);
        }
        for tile in self.tiles.iter().filter_map(|tile| tile.compute.as_ref()) {
            tile.draw(compute, encoder, target, clip, pipeline.timer.as_ref());
        }
        true
    }
}

impl FallbackTile {
    /// Uploads the tile's bytes, waiting for them to be computed (the
    /// first `render` that draws it; nothing after). Written through
    /// `queue` before the frame's commands are submitted, so the frame
    /// draws them. A panic computing them is this thread's, as when it
    /// computed them itself.
    fn upload(&self, queue: &wgpu::Queue) {
        let Some(shading) = self.shading.lock().ok().and_then(|mut s| s.take()) else {
            return;
        };
        let (bytes, counted) = match shading {
            Shading::Thread(thread) => thread
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
            Shading::Done(bytes, counted) => (bytes, counted),
        };
        let bytes = bytemuck::cast_slice(&bytes);
        if let Some(tile) = &self.compute {
            queue.write_buffer(&tile.source, 0, bytes);
        }
        super::add_refinement(counted);
        let size = self.texture.size();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width * 4),
                rows_per_image: None,
            },
            size,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::Variant;

    /// `source`, parsed and validated, or the error shown in it.
    fn module(source: &str) -> (naga::Module, naga::valid::ModuleInfo) {
        let module = match naga::front::wgsl::parse_str(source) {
            Ok(module) => module,
            Err(error) => panic!("{}", error.emit_to_string(source)),
        };
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        (module, info)
    }

    fn validate(texture: bool, variant: Variant) {
        let (module, _) = module(&super::source(texture, variant));
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("Params"))
            .unwrap();
        let naga::TypeInner::Struct { span, .. } = ty.inner else {
            panic!("Params is a struct")
        };
        assert_eq!(u64::from(span), super::PARAMS_SIZE);
    }

    #[test]
    fn the_shader_validates_with_a_buffer_store() {
        validate(false, Variant::EVERY_FEATURE);
    }

    #[test]
    fn the_shader_validates_with_a_texture_store() {
        validate(true, Variant::EVERY_FEATURE);
    }

    /// Every variant a draw can ask for is a valid shader (a block left out
    /// leaves nothing it needs out), with either store.
    #[test]
    fn every_variant_validates() {
        let variants = Variant::every();
        std::thread::scope(|scope| {
            for chunk in variants.chunks(variants.len().div_ceil(8)) {
                let _ = scope.spawn(move || {
                    for (i, &variant) in chunk.iter().enumerate() {
                        validate(i % 2 == 0, variant);
                    }
                });
            }
        });
    }

    /// D70: every variant, as built (its fragment wrapped by the exact
    /// blend), is a valid shader; and the CPU raster's exact blit too.
    #[test]
    fn every_variant_validates_under_the_exact_blend() {
        let variants = Variant::every();
        std::thread::scope(|scope| {
            for chunk in variants.chunks(variants.len().div_ceil(8)) {
                let _ = scope.spawn(move || {
                    for (i, &variant) in chunk.iter().enumerate() {
                        let text = super::source(i % 2 == 0, variant);
                        let wrapped = super::exact_source(&text).expect("one fragment entry");
                        let _ = module(&wrapped);
                    }
                });
            }
        });
        for format in [
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Bgra8UnormSrgb,
        ] {
            let _ = module(&super::blit_source(format));
        }
    }

    /// `text` as a stream of tokens: every comment and all white space
    /// removed (no token of the shader holds either).
    fn tokens(text: &str) -> String {
        text.lines()
            .map(|line| line.split("//").next().unwrap_or(""))
            .flat_map(str::chars)
            .filter(|c| !c.is_whitespace())
            .collect()
    }

    /// FNV-1a, 64 bits.
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// With every feature on, `gradient.wgsl` is the shader as it was
    /// before the split (2026-12-01; 63 007 bytes, FNV-1a 0x8084b1209dee7c4c
    /// as a file), token for token: the specialised shaders are that one
    /// with blocks left out, and this pins the one they are compared with
    /// on the GPU (`tests/gradient_variants.rs`). A deliberate change to the
    /// shader updates the hash: at the split `0xc087_cae7_a115_42f2`; since
    /// D68 (takeover 36: `quantise` in the stored encoding, `round_away`,
    /// the `DECODED`/`CAPS` tables; nothing else changed) 17 987 963 268 493 699 732; since
    /// the build round (2026-12-02, the release blocker: the shader runs
    /// only the fast path, every other pixel the CPU's share, `edges.rs`;
    /// headers and tables as uniforms; one decoding site per integration path, its
    /// loops kept from unrolling) `0xb713_92e4_7fee_9c5e`; after adding
    /// the local distant radial field the value below. The variants are still
    /// this text with blocks left out, compared on the GPU by
    /// `tests/gradient_variants.rs`.
    #[test]
    fn every_feature_is_the_shader_before_the_split() {
        let whole = super::specialise(include_str!("../shader/gradient.wgsl"), |_| true);
        let hash = fnv(tokens(&whole).as_bytes());
        assert_eq!(hash, 0x7581_e1dc_ebd2_42ca, "{hash:#018x}");
    }

    /// The instructions of `source`'s naga SPIR-V after inlining: per entry
    /// point, the instructions of its function body with each call replaced
    /// by the callee's (recursively), summed over the entry points. naga
    /// 27.0.3 (`Cargo.lock`) with its release options (no debug
    /// information); debug instructions are not counted. Deterministic and
    /// machine-independent: what a driver that inlines every call (Mesa
    /// does) starts from, before it unrolls loops.
    fn inlined_instructions(source: &str) -> u64 {
        use std::collections::HashMap;
        let (module, info) = module(source);
        let options = naga::back::spv::Options {
            flags: naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE
                | naga::back::spv::WriterFlags::LABEL_VARYINGS
                | naga::back::spv::WriterFlags::CLAMP_FRAG_DEPTH,
            ..naga::back::spv::Options::default()
        };
        let words = naga::back::spv::write_vec(&module, &info, &options, None).expect("SPIR-V");
        // Per function (by result id): its own instructions and its calls.
        let mut own: HashMap<u32, u64> = HashMap::new();
        let mut calls: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut entries = Vec::new();
        let mut function = None;
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            let opcode = words[at] & 0xffff;
            match opcode {
                // OpEntryPoint: its function.
                15 => entries.push(words[at + 2]),
                // OpFunction.
                54 => function = Some(words[at + 2]),
                _ => {}
            }
            // Not OpSource, OpName, OpMemberName, OpString, OpLine, OpNoLine.
            if let Some(f) = function
                && !matches!(opcode, 3 | 5 | 6 | 7 | 8 | 317)
            {
                *own.entry(f).or_default() += 1;
                // OpFunctionCall: result type, result, callee.
                if opcode == 57 {
                    calls.entry(f).or_default().push(words[at + 3]);
                }
            }
            // OpFunctionEnd.
            if opcode == 56 {
                function = None;
            }
            at += count.max(1);
        }
        let mut memo = HashMap::new();
        entries
            .iter()
            .map(|entry| inlined(*entry, &own, &calls, &mut memo))
            .sum()
    }

    /// Function `f`'s instructions with every call replaced by its
    /// callee's, recursively (`memo`: the ones known).
    fn inlined(
        f: u32,
        own: &std::collections::HashMap<u32, u64>,
        calls: &std::collections::HashMap<u32, Vec<u32>>,
        memo: &mut std::collections::HashMap<u32, u64>,
    ) -> u64 {
        if let Some(&known) = memo.get(&f) {
            return known;
        }
        let total = own[&f]
            + calls.get(&f).map_or(0, |callees| {
                callees.iter().map(|c| inlined(*c, own, calls, memo)).sum()
            });
        let _ = memo.insert(f, total);
        total
    }

    /// Each variant's recorded budget (`shader_budgets.txt`).
    fn budgets() -> std::collections::HashMap<String, u64> {
        include_str!("shader_budgets.txt")
            .lines()
            .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
            .map(|line| {
                let (name, count) = line.split_once(' ').expect("`variant count`");
                (name.to_owned(), count.trim().parse().expect("a count"))
            })
            .collect()
    }

    /// The regression test of the gradient shader's size (2026-12-01): each
    /// pipeline's shader, as naga SPIR-V after inlining
    /// ([`inlined_instructions`]), is at most its recorded budget, which
    /// changes only on purpose (`shader_budgets.txt`; set
    /// `GRADIENT_SHADER_SIZES=1` to print every variant's count). The shader
    /// as one pipeline with the long division (66 s and 3 GB on Mesa ANV)
    /// was 76 653 instructions, over every budget (measured: all 416 fail).
    #[test]
    fn every_variant_is_within_its_budget() {
        let budgets = budgets();
        let variants = Variant::every();
        let counts: Vec<(Variant, u64)> = std::thread::scope(|scope| {
            let workers: Vec<_> = variants
                .chunks(variants.len().div_ceil(8))
                .map(|chunk| {
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|&v| (v, inlined_instructions(&super::source(false, v))))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().expect("a worker"))
                .collect()
        });
        if std::env::var_os("GRADIENT_SHADER_SIZES").is_some() {
            for (variant, count) in &counts {
                println!("{variant} {count}");
            }
        }
        let mut over = Vec::new();
        for (variant, count) in &counts {
            match budgets.get(&variant.to_string()) {
                Some(budget) if count <= budget => {}
                Some(budget) => over.push(format!("{variant}: {count} > {budget}")),
                None => over.push(format!("{variant}: {count}, no budget")),
            }
        }
        assert!(over.is_empty(), "{}", over.join("\n"));
    }
}
