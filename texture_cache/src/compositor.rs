//! Compositors that own the cache stores.
//!
//! The wgpu compositor keeps its device so renderers can record into
//! offscreen textures; the `tiny_skia` compositor is iced's own plus a software
//! store. With both backends enabled, [`Compositor`] is iced's fallback
//! compositor over the two: wgpu when an adapter is available, `tiny_skia`
//! otherwise or when `ICED_BACKEND` asks for it. Uses only public API
//! (`Engine::new`, `Renderer::new`, `compositor::present`).
//!
//! Native only: the instance is created with `wgpu::Instance::new` (no
//! WebGPU detection) and the stores use `std::sync::Mutex`.

use std::sync::Arc;

use iced_core::Color;
use iced_graphics::compositor::{self, Information, SurfaceError};
use iced_graphics::{Shell, Viewport};

/// What a present makes of the frame's end (`finish_frame`): a frame drawn
/// for another target than the one presented is not presented. The
/// renderer has adopted the presented scale; the surface is reported
/// outdated, on which `iced_winit` (0.14) reconfigures it and requests a
/// redraw at once, with no input event needed — drawn at the adopted
/// scale, that frame is presented. So no frame is ever presented at a
/// scale it was not drawn for; until the redraw lands, the window keeps
/// its previous frame. `tests/iced_redraw.rs` pins the `iced_winit`
/// behaviour relied upon.
#[cfg(any(feature = "wgpu", feature = "tiny-skia"))]
pub(crate) fn skip_mismatch(finished: Result<(), crate::FrameError>) -> Result<(), SurfaceError> {
    match finished {
        Err(
            error @ (crate::FrameError::ScaleMismatch { .. }
            | crate::FrameError::TargetMismatch { .. }),
        ) => {
            crate::renderer::frame_mismatch(&error);
            Err(SurfaceError::Outdated)
        }
        // A viewport scale that is not positive and finite: iced's
        // present goes ahead as it always did.
        _ => Ok(()),
    }
}

/// The compositor behind [`Renderer`](crate::Renderer); iced selects it
/// through `compositor::Default`, so apps never name it.
#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
pub type Compositor = iced_renderer::fallback::Compositor<WgpuCompositor, TinySkiaCompositor>;

/// The compositor behind [`Renderer`](crate::Renderer); iced selects it
/// through `compositor::Default`, so apps never name it.
#[cfg(all(feature = "wgpu", not(feature = "tiny-skia")))]
pub type Compositor = WgpuCompositor;

/// The compositor behind [`Renderer`](crate::Renderer); iced selects it
/// through `compositor::Default`, so apps never name it.
#[cfg(all(not(feature = "wgpu"), feature = "tiny-skia"))]
pub type Compositor = TinySkiaCompositor;

#[cfg(feature = "wgpu")]
mod gpu {
    use super::{Arc, Color, Information, Shell, SurfaceError, Viewport, compositor};

    use iced_core::Size;
    use iced_graphics::error::Reason;
    use iced_wgpu::Engine;

    use crate::record::{GpuContext, WgpuCacheStore};
    use crate::renderer::WgpuRenderer;

    /// Picks the swapchain format matching iced's colour space
    /// ([`iced_graphics::color::GAMMA_CORRECTION`]): the first usable sRGB
    /// format when gamma correction is on, or the first usable non-sRGB format
    /// when `iced`'s `web-colors` feature is enabled. Caches always use
    /// [`CACHE_FORMAT`](crate::CACHE_FORMAT), converted to this format only
    /// by the composite onto the window.
    pub(crate) fn choose_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
        let want_srgb = iced_graphics::color::GAMMA_CORRECTION;
        let usable = || {
            formats
                .iter()
                .copied()
                .filter(|format| format.required_features() == wgpu::Features::empty())
        };

        usable()
            .find(|format| format.is_srgb() == want_srgb)
            .or_else(|| {
                log::warn!(
                    "no {} surface format; colours may be off",
                    if want_srgb { "sRGB" } else { "non-sRGB" }
                );
                usable().next()
            })
            .or_else(|| formats.first().copied())
    }

    /// Validation layers only with `strict-assertions` (as in `iced_wgpu`);
    /// otherwise none, but `WGPU_DEBUG`/`WGPU_VALIDATION` still work.
    pub(crate) fn instance_flags() -> wgpu::InstanceFlags {
        if cfg!(feature = "strict-assertions") {
            wgpu::InstanceFlags::debugging()
        } else {
            wgpu::InstanceFlags::empty().with_env()
        }
    }

    /// The most samples a multisample target may take here. Eight already
    /// gives eight coverage levels on an edge against four; sixteen costs a
    /// frame-sized colour buffer twice as large again for a difference hard to
    /// see, and few Vulkan drivers offer it.
    const MAX_SAMPLES: u32 = 8;

    /// The antialiasing to build the engine with: the finest MSAA up to
    /// [`MAX_SAMPLES`] that `supported` allows and is at least as fine as
    /// `requested`, or `None` (1×) when the application asked for none or
    /// the adapter supports no matching sample count.
    ///
    /// iced's `antialiasing(true)` always asks for 4×. Tessellated paths
    /// (canvas, `path()`) get their edges only from these samples, so 4× shows
    /// as visible steps on thin curves; taking what the adapter offers is the
    /// kit's policy, not a setting.
    pub(crate) fn finest_antialiasing(
        requested: Option<iced_graphics::Antialiasing>,
        supported: impl Fn(u32) -> bool,
    ) -> Option<iced_graphics::Antialiasing> {
        use iced_graphics::Antialiasing;

        let requested = requested?;
        [
            Antialiasing::MSAAx16,
            Antialiasing::MSAAx8,
            Antialiasing::MSAAx4,
            Antialiasing::MSAAx2,
        ]
        .into_iter()
        .filter(|candidate| candidate.sample_count() <= MAX_SAMPLES)
        .filter(|candidate| candidate.sample_count() >= requested.sample_count())
        .find(|candidate| supported(candidate.sample_count()))
    }

    /// The format a frame presented in `presented` is drawn in. Composites and
    /// 3D contexts blend via hardware fixed-function `PREMULTIPLIED_ALPHA_BLENDING`,
    /// so every swapchain format (`Bgra8UnormSrgb`, `Rgba8UnormSrgb`,
    /// `Rgba16Float`, `Rgb10a2Unorm`, etc.) can be presented to directly
    /// without forcing an offscreen `CACHE_FORMAT` frame or conversion pass.
    /// Cache textures themselves always remain [`CACHE_FORMAT`](crate::CACHE_FORMAT).
    fn frame_for(presented: wgpu::TextureFormat) -> wgpu::TextureFormat {
        presented
    }

    /// Builds device limits from `base`, requesting four bind groups and up
    /// to 2048 non-sampler bindings without exceeding what `adapter` actually
    /// supports.
    fn device_limits(base: &wgpu::Limits, adapter: &wgpu::Limits) -> wgpu::Limits {
        wgpu::Limits {
            // iced needs 2; the exact composite (D67) reads its
            // destination through a third, and its source's stored
            // bytes (D76) through a fourth: WebGPU's minimum.
            max_bind_groups: 4,
            max_non_sampler_bindings: base
                .max_non_sampler_bindings
                .max(2048)
                .min(adapter.max_non_sampler_bindings),
            ..base.clone()
        }
    }

    /// Requests a device from `adapter` (default limits first, then
    /// downlevel) and builds the shared GPU state around it. `format` is the
    /// presentation format. The window keeps its legacy sample-count
    /// policy; its frame uses the cache format when that exact count is
    /// supported, then D70 converts at presentation.
    #[allow(
        clippy::too_many_lines,
        reason = "keep device retry and shared engine selection in one path"
    )]
    pub(crate) async fn request_gpu(
        adapter: &wgpu::Adapter,
        format: wgpu::TextureFormat,
        antialiasing: Option<iced_graphics::Antialiasing>,
        shell: Shell,
        label: &'static str,
    ) -> Result<GpuContext, Vec<String>> {
        let mut errors = Vec::new();
        let presented = format;

        // Sample counts above 4 are adapter-specific: the device has to be
        // asked for them, and only offers them per format.
        let adapter_specific = adapter
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
        let mut required_features = if adapter_specific {
            wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
        } else {
            wgpu::Features::empty()
        };
        // D46: timestamps only for a device requested under
        // `testing::gpu_timestamps` (`timing.rs`), and only where the adapter
        // has them; every timed pass checks the device's features.
        if crate::diagnostics::settings().gpu.timestamps
            && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        // Keep the window's original target-based sample count. Choosing
        // a common storage format must neither raise nor lower AA. Cache
        // samples remain selected independently from the cache format.
        let requested = antialiasing;
        let antialiasing_for = |format: wgpu::TextureFormat| {
            let format_flags = adapter.get_texture_format_features(format).flags;
            finest_antialiasing(requested, |samples| {
                (samples <= 4 || adapter_specific) && format_flags.sample_count_supported(samples)
            })
        };
        let antialiasing = antialiasing_for(presented);
        let cache_antialiasing = antialiasing_for(crate::CACHE_FORMAT);
        let format = frame_for(presented);
        if let Some(antialiasing) = antialiasing {
            log::info!("antialiasing: {}x MSAA", antialiasing.sample_count());
        }

        let adapter_limits = adapter.limits();
        for limits in [wgpu::Limits::default(), wgpu::Limits::downlevel_defaults()] {
            let required_limits = device_limits(&limits, &adapter_limits);

            match adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some(label),
                    required_features,
                    required_limits: required_limits.clone(),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                })
                .await
            {
                Ok((device, queue)) => {
                    let max_texture_dimension = device.limits().max_texture_dimension_2d;
                    let info = adapter.get_info();
                    let device_type = info.device_type;
                    let is_lavapipe = device_type == wgpu::DeviceType::Cpu
                        && info.backend == wgpu::Backend::Vulkan
                        && info.driver.eq_ignore_ascii_case("llvmpipe");
                    let filter_quality = crate::filter::auto(device_type);

                    match crate::filter::filter_quality() {
                        Some(filter) => log::info!(
                            "reconstruction filter quality: {filter:?} (set_filter_quality; {device_type:?} would pick {filter_quality:?})"
                        ),
                        None => log::info!(
                            "selected reconstruction filter quality: {filter_quality:?} (auto for {device_type:?})"
                        ),
                    }

                    let engine_span = crate::timing::cpu_span("window Engine new");
                    crate::diagnostics::add(|local| &local.gpu_engine_builds, 1);
                    let engine = Engine::new(
                        adapter,
                        device.clone(),
                        queue.clone(),
                        format,
                        antialiasing,
                        shell.clone(),
                    );
                    drop(engine_span);
                    // Caches are recorded in `CACHE_FORMAT` whatever the
                    // window presents to (D58, D60): one engine when the
                    // two agree, else a second one for recordings.
                    let shared_engine =
                        format == crate::CACHE_FORMAT && antialiasing == cache_antialiasing;
                    let cache_engine = if shared_engine {
                        engine.clone()
                    } else {
                        log::info!(
                            "caches recorded in {:?} by an engine of their own (the window presents {format:?})",
                            crate::CACHE_FORMAT
                        );
                        let _span = crate::timing::cpu_span("cache Engine new");
                        crate::diagnostics::add(|local| &local.gpu_engine_builds, 1);
                        Engine::new(
                            adapter,
                            device.clone(),
                            queue.clone(),
                            crate::CACHE_FORMAT,
                            cache_antialiasing,
                            shell,
                        )
                    };
                    if std::env::var_os("LUMINATE_BENCH_PIPELINES").is_some() {
                        eprintln!(
                            "overview Engine configuration: presented={presented:?} frame={format:?} window_samples={} cache_samples={} shared={shared_engine}",
                            antialiasing.map_or(1, iced_graphics::Antialiasing::sample_count),
                            cache_antialiasing.map_or(1, iced_graphics::Antialiasing::sample_count),
                        );
                    }

                    return Ok(GpuContext {
                        engine,
                        cache_engine,
                        device,
                        queue,
                        format: presented,
                        frame_format: format,
                        max_texture_dimension,
                        is_lavapipe,
                        filter_quality,
                        context_resources: std::sync::Arc::new(std::sync::OnceLock::new()),
                        transfer_pump: std::sync::Arc::new(crate::record::TransferPump::new()),
                    });
                }
                Err(error) => errors.push(format!("{required_limits:?}: {error}")),
            }
        }

        Err(errors)
    }

    thread_local! {
        /// See [`force_target_format`].
        static FORCED_TARGET: std::cell::Cell<Option<wgpu::TextureFormat>> =
            const { std::cell::Cell::new(None) };
    }

    /// `testing::force_target_format`: the target of the headless
    /// renderers this thread builds next.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn force_target_format(format: Option<wgpu::TextureFormat>) {
        FORCED_TARGET.with(|forced| forced.set(format));
    }

    /// The format a headless renderer presents to: `Rgba8UnormSrgb`, the
    /// format iced's own headless renderer uses with gamma correction (the
    /// cache format, so one engine serves both), unless a test forced
    /// another.
    pub(crate) fn headless_format() -> wgpu::TextureFormat {
        FORCED_TARGET
            .with(std::cell::Cell::get)
            .unwrap_or(crate::CACHE_FORMAT)
    }

    /// Serialises the creation of wgpu instances and adapters in this
    /// process: the Vulkan loader scans its drivers inside
    /// `vkCreateInstance` without guarding against another thread doing the
    /// same, and two concurrent probes (parallel tests each building a
    /// headless renderer) crash it with a segfault.
    ///
    /// Async callers use [`Self::acquire_async`] (yielding to the executor
    /// without busy-spinning or blocking), while synchronous callers use
    /// [`Self::acquire`] (parking on a [`std::sync::Condvar`]). The guard is
    /// `Send` and safe to hold across `.await` points; dropping it (unwinding
    /// included) wakes the next queued waiter.
    pub(crate) type ProbeLock = ProbeGuard<'static>;

    /// Guard returned by [`ProbeGate`] (and [`ProbeLock`]); releases the
    /// probe lock and wakes the next waiter on drop.
    pub(crate) struct ProbeGuard<'a> {
        gate: &'a ProbeGate,
    }

    #[cfg_attr(not(any(test, feature = "internal-testing")), allow(dead_code))]
    enum ProbeWaiter {
        Async(std::task::Waker),
        Sync,
    }

    struct ProbeQueue {
        locked: bool,
        next_id: u64,
        waiters: std::collections::VecDeque<(u64, ProbeWaiter)>,
    }

    impl ProbeQueue {
        const fn new() -> Self {
            Self {
                locked: false,
                next_id: 0,
                waiters: std::collections::VecDeque::new(),
            }
        }

        fn alloc_id(&mut self) -> u64 {
            let id = self.next_id;
            self.next_id = id.wrapping_add(1);
            id
        }

        #[cfg(any(test, feature = "internal-testing"))]
        fn contains(&self, id: u64) -> bool {
            self.waiters.iter().any(|(entry_id, _)| *entry_id == id)
        }

        fn remove(&mut self, id: u64) -> Option<ProbeWaiter> {
            let index = self
                .waiters
                .iter()
                .position(|(entry_id, _)| *entry_id == id)?;
            self.waiters.remove(index).map(|(_, waiter)| waiter)
        }

        fn update_or_push_front(
            &mut self,
            id: u64,
            waker: std::task::Waker,
        ) -> Option<std::task::Waker> {
            if let Some((_, ProbeWaiter::Async(slot))) = self
                .waiters
                .iter_mut()
                .find(|(entry_id, _)| *entry_id == id)
            {
                return Some(std::mem::replace(slot, waker));
            }
            self.waiters.push_front((id, ProbeWaiter::Async(waker)));
            None
        }

        fn pop_next_waiter(&mut self) -> Option<ProbeWaiter> {
            self.waiters.pop_front().map(|(_, waiter)| waiter)
        }
    }

    struct ProbeGate {
        queue: std::sync::Mutex<ProbeQueue>,
        condvar: std::sync::Condvar,
    }

    impl ProbeGate {
        const fn new() -> Self {
            Self {
                queue: std::sync::Mutex::new(ProbeQueue::new()),
                condvar: std::sync::Condvar::new(),
            }
        }

        fn lock_queue(&self) -> std::sync::MutexGuard<'_, ProbeQueue> {
            self.queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        fn wake(&self, waiter: Option<ProbeWaiter>) {
            match waiter {
                Some(ProbeWaiter::Async(waker)) => waker.wake(),
                Some(ProbeWaiter::Sync) => self.condvar.notify_all(),
                None => {}
            }
        }

        #[cfg(any(test, feature = "internal-testing"))]
        fn acquire_blocking(&self) -> ProbeGuard<'_> {
            let mut queue = self.lock_queue();
            let mut waiter_id = None;
            while queue.locked {
                let is_retry = waiter_id.is_some();
                let id = *waiter_id.get_or_insert_with(|| queue.alloc_id());
                if !queue.contains(id) {
                    if is_retry {
                        queue.waiters.push_front((id, ProbeWaiter::Sync));
                    } else {
                        queue.waiters.push_back((id, ProbeWaiter::Sync));
                    }
                }
                queue = self
                    .condvar
                    .wait(queue)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if let Some(id) = waiter_id {
                let _ = queue.remove(id);
            }
            queue.locked = true;
            ProbeGuard { gate: self }
        }

        async fn acquire_async(&self) -> ProbeGuard<'_> {
            struct WaitGuard<'a> {
                gate: &'a ProbeGate,
                id: Option<u64>,
            }

            impl Drop for WaitGuard<'_> {
                fn drop(&mut self) {
                    let Some(id) = self.id.take() else {
                        return;
                    };
                    let (removed, next) = {
                        let mut queue = self.gate.lock_queue();
                        let removed = queue.remove(id);
                        // If we had already been popped and woken while the
                        // lock stayed free, forward the wake to the next
                        // waiter so cancellation never stalls the queue.
                        let next = if removed.is_none() && !queue.locked {
                            queue.pop_next_waiter()
                        } else {
                            None
                        };
                        (removed, next)
                    };
                    drop(removed);
                    self.gate.wake(next);
                }
            }

            let mut registration = WaitGuard {
                gate: self,
                id: None,
            };

            std::future::poll_fn(|cx| {
                // Keep custom waker clone/drop outside the mutex.
                let waker = cx.waker().clone();
                let (acquired, replaced) = {
                    let mut queue = self.lock_queue();
                    if !queue.locked {
                        let removed = registration.id.take().and_then(|id| queue.remove(id));
                        queue.locked = true;
                        (true, removed)
                    } else if let Some(id) = registration.id {
                        let replaced = queue
                            .update_or_push_front(id, waker)
                            .map(ProbeWaiter::Async);
                        (false, replaced)
                    } else {
                        let id = queue.alloc_id();
                        queue.waiters.push_back((id, ProbeWaiter::Async(waker)));
                        registration.id = Some(id);
                        (false, None)
                    }
                };
                drop(replaced);
                if acquired {
                    std::task::Poll::Ready(ProbeGuard { gate: self })
                } else {
                    std::task::Poll::Pending
                }
            })
            .await
        }
    }

    static PROBE_GATE: ProbeGate = ProbeGate::new();

    impl ProbeLock {
        /// Blocks the calling thread until the process-wide probe lock is
        /// free, then takes it without busy-spinning.
        #[cfg(any(test, feature = "internal-testing"))]
        pub(crate) fn acquire() -> Self {
            PROBE_GATE.acquire_blocking()
        }

        /// Asynchronously waits for, then takes, the process-wide probe lock
        /// without blocking the executor thread.
        pub(crate) async fn acquire_async() -> Self {
            PROBE_GATE.acquire_async().await
        }
    }

    impl Drop for ProbeGuard<'_> {
        fn drop(&mut self) {
            let next = {
                let mut queue = self.gate.lock_queue();
                queue.locked = false;
                queue.pop_next_waiter()
            };
            self.gate.wake(next);
        }
    }

    async fn find_adapter(
        backends: wgpu::Backends,
        window: impl compositor::Window + Clone,
    ) -> Result<(wgpu::Instance, wgpu::Surface<'static>, wgpu::Adapter), iced_graphics::Error> {
        let _probe = ProbeLock::acquire_async().await;
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            flags: instance_flags(),
            ..Default::default()
        });

        let surface = instance.create_surface(window).map_err(request_failed)?;

        let adapter = if let Some(power_preference) = wgpu::PowerPreference::from_env() {
            instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                })
                .await
                .map_err(|e| request_failed(format!("no adapter: {e}")))?
        } else {
            instance
                .enumerate_adapters(backends)
                .into_iter()
                .filter(|adapter| adapter.is_surface_supported(&surface))
                .min_by_key(|adapter| adapter.get_info().device_type == wgpu::DeviceType::Cpu)
                .ok_or_else(|| request_failed("no adapter can present to the window"))?
        };

        Ok((instance, surface, adapter))
    }

    fn request_failed(reason: impl std::fmt::Display) -> iced_graphics::Error {
        iced_graphics::Error::GraphicsAdapterNotFound {
            backend: "wgpu",
            reason: Reason::RequestFailed(reason.to_string()),
        }
    }

    /// The wgpu compositor: mirrors `iced_wgpu::window::Compositor`, but
    /// keeps the device in a `WgpuCacheStore` so nested renderers can be
    /// created.
    ///
    /// Not constructible by user code; see [`Compositor`](super::Compositor).
    pub struct WgpuCompositor {
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        alpha_mode: wgpu::CompositeAlphaMode,
        settings: iced_wgpu::Settings,
        store: Arc<WgpuCacheStore>,
    }

    impl std::fmt::Debug for WgpuCompositor {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("WgpuCompositor")
                .field("adapter", &self.adapter.get_info().name)
                .field("alpha_mode", &self.alpha_mode)
                .finish_non_exhaustive()
        }
    }

    /// A window's wgpu surface, and what presents a frame onto it (D70: an
    /// offscreen frame when the surface cannot be drawn into exactly).
    ///
    /// Not constructible by user code.
    pub struct WgpuSurface {
        surface: wgpu::Surface<'static>,
        /// Cached surface texture usages derived once from
        /// `surface.get_capabilities(&adapter)` so resize ticks do not
        /// re-query capabilities on every tick.
        usage: wgpu::TextureUsages,
        presenter: crate::blend::Presenter,
    }

    impl std::fmt::Debug for WgpuSurface {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("WgpuSurface")
                .field("presenter", &self.presenter)
                .finish_non_exhaustive()
        }
    }

    /// D70: presents the frame `renderer` holds onto `target` (a window's
    /// surface texture, or a test's): drawn straight into it when it IS a
    /// frame the exact blend can draw into (the frame format, `COPY_SRC`),
    /// else drawn into `presenter`'s offscreen frame and converted onto it
    /// (one more pass, no hardware blending). Each part is submitted.
    pub(crate) fn present_frame(
        renderer: &mut WgpuRenderer,
        gpu: &GpuContext,
        presenter: &mut crate::blend::Presenter,
        target: &wgpu::Texture,
        viewport: &Viewport,
        background_color: Color,
    ) {
        let _span = crate::timing::cpu_span("window present_frame");
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        if crate::blend::Presenter::direct(target, gpu.frame_format)
            && (!gpu.is_lavapipe || target.usage().contains(wgpu::TextureUsages::COPY_DST))
        {
            renderer.present_segments(&view, viewport, background_color);
            return;
        }
        let frame = presenter.offscreen(&gpu.device, gpu.frame_format, target.size());
        renderer.present_segments(&frame, viewport, background_color);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("iced_texture_cache presentation conversion"),
            });
        presenter.convert(&gpu.device, &mut encoder, &view, target.format());
        let _ = gpu.queue.submit([encoder.finish()]);
    }

    impl WgpuCompositor {
        fn surface_usage(&self, surface: &wgpu::Surface<'static>) -> wgpu::TextureUsages {
            // Surfaces that support COPY_SRC/COPY_DST enable direct copies;
            // surfaces without COPY_SRC (or not in the frame format) get an
            // offscreen frame (D70).
            let available = surface.get_capabilities(&self.adapter).usages;
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | (available & (wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST))
        }

        fn configure(&self, surface: &mut WgpuSurface, size: Size<u32>) {
            if size.width == 0 || size.height == 0 {
                return;
            }
            let gpu = self.store.gpu();
            surface.surface.configure(
                &gpu.device,
                &wgpu::SurfaceConfiguration {
                    usage: surface.usage,
                    format: gpu.format,
                    present_mode: self.settings.present_mode,
                    width: size.width,
                    height: size.height,
                    alpha_mode: self.alpha_mode,
                    view_formats: vec![],
                    desired_maximum_frame_latency: 1,
                },
            );
        }
    }

    impl iced_graphics::Compositor for WgpuCompositor {
        type Renderer = WgpuRenderer;
        type Surface = WgpuSurface;

        async fn with_backend(
            settings: iced_graphics::Settings,
            _display: impl compositor::Display + Clone,
            compatible_window: impl compositor::Window + Clone,
            shell: Shell,
            backend: Option<&str>,
        ) -> Result<Self, iced_graphics::Error> {
            if let Some(backend) = backend
                && backend != "wgpu"
            {
                return Err(iced_graphics::Error::GraphicsAdapterNotFound {
                    backend: "wgpu",
                    reason: Reason::DidNotMatch {
                        preferred_backend: backend.to_owned(),
                    },
                });
            }

            let mut settings = iced_wgpu::Settings::from(settings);

            if let Some(present_mode) = iced_wgpu::settings::present_mode_from_env() {
                settings.present_mode = present_mode;
            }

            let (instance, compatible_surface, adapter) = match wgpu::Backends::from_env() {
                Some(backends) => find_adapter(backends, compatible_window).await?,
                None => {
                    match find_adapter(wgpu::Backends::PRIMARY, compatible_window.clone()).await {
                        Ok(found) => found,
                        Err(e) => {
                            log::info!("no primary-backend adapter ({e}), trying GL");
                            find_adapter(wgpu::Backends::GL, compatible_window).await?
                        }
                    }
                }
            };

            log::info!("selected adapter: {:#?}", adapter.get_info());

            let capabilities = compatible_surface.get_capabilities(&adapter);

            log::info!(
                "surface formats (in adapter order): {:?}; alpha modes: {:?}",
                capabilities.formats,
                capabilities.alpha_modes
            );

            let preferred = choose_format(&capabilities.formats)
                .ok_or_else(|| request_failed("no compatible surface format"))?;

            // Rendering directly into a copyable RGBA surface saves a full-frame
            // conversion and its submission. Keep the selected window AA and
            // the copy directions used by the exact composite paths.
            let sample_counts = |format| {
                adapter
                    .get_texture_format_features(format)
                    .flags
                    .supported_sample_counts()
            };
            let format = if preferred == wgpu::TextureFormat::Bgra8UnormSrgb
                && capabilities.formats.contains(&crate::CACHE_FORMAT)
                && !crate::diagnostics::settings().legacy_frame_format
                && sample_counts(preferred) == sample_counts(crate::CACHE_FORMAT)
            {
                crate::CACHE_FORMAT
            } else {
                preferred
            };

            // `PostMultiplied` first, mirroring `iced_wgpu`, although every
            // iced pipeline (and the composite pipeline) blends premultiplied.
            // Opaque windows do not care; for transparent windows this keeps
            // the result identical to stock iced, which is the point of parity.
            let alpha_mode = if capabilities
                .alpha_modes
                .contains(&wgpu::CompositeAlphaMode::PostMultiplied)
            {
                wgpu::CompositeAlphaMode::PostMultiplied
            } else if capabilities
                .alpha_modes
                .contains(&wgpu::CompositeAlphaMode::PreMultiplied)
            {
                wgpu::CompositeAlphaMode::PreMultiplied
            } else {
                wgpu::CompositeAlphaMode::Auto
            };

            log::info!("selected format {format:?} with alpha mode {alpha_mode:?}");

            drop(compatible_surface);

            let gpu = request_gpu(
                &adapter,
                format,
                settings.antialiasing,
                shell,
                "iced_texture_cache device",
            )
            .await
            .map_err(|errors| request_failed(format!("no device request succeeded: {errors:?}")))?;

            let store = Arc::new(WgpuCacheStore::new(
                gpu,
                settings.default_font,
                settings.default_text_size,
            ));

            Ok(Self {
                instance,
                adapter,
                alpha_mode,
                settings,
                store,
            })
        }

        fn create_renderer(&self) -> Self::Renderer {
            let store = Arc::new(self.store.fork_window());
            WgpuRenderer::new(store.new_window_renderer(), store, 1.0)
        }

        /// # Panics
        ///
        /// Panics if the platform cannot create a surface for `window`,
        /// mirroring `iced_wgpu` (the trait offers no error channel).
        fn create_surface<W: compositor::Window + Clone>(
            &mut self,
            window: W,
            width: u32,
            height: u32,
        ) -> Self::Surface {
            let surface = self
                .instance
                .create_surface(window)
                .expect("create wgpu surface");
            let usage = self.surface_usage(&surface);
            let mut surface = WgpuSurface {
                surface,
                usage,
                presenter: crate::blend::Presenter::new(),
            };

            if width > 0 && height > 0 {
                self.configure(&mut surface, Size::new(width, height));
            }

            surface
        }

        fn configure_surface(&mut self, surface: &mut Self::Surface, width: u32, height: u32) {
            self.configure(surface, Size::new(width, height));
        }

        fn information(&self) -> Information {
            let info = self.adapter.get_info();

            Information {
                adapter: info.name,
                backend: format!("{:?}", info.backend),
            }
        }

        fn present(
            &mut self,
            renderer: &mut Self::Renderer,
            surface: &mut Self::Surface,
            viewport: &Viewport,
            background_color: Color,
            on_pre_present: impl FnOnce(),
        ) -> Result<(), SurfaceError> {
            let _present_span = crate::timing::cpu_span("window compositor present total");
            let before = crate::context_gpu::segment_metrics();
            let physical = viewport.physical_size();
            let scale = viewport.scale_factor();

            // Detect target/scale mismatch first without committing frame or
            // publication boundary state when the target matches. On mismatch,
            // finish the frame so the renderer adopts the new scale before
            // asking iced_winit for a redraw.
            if matches!(
                renderer.check_frame(physical, scale),
                Err(crate::FrameError::ScaleMismatch { .. }
                    | crate::FrameError::TargetMismatch { .. })
            ) {
                let finish_span = crate::timing::cpu_span("window finish_frame");
                let finished = renderer.finish_frame(physical, scale);
                drop(finish_span);
                return super::skip_mismatch(finished);
            }

            // Acquire the swapchain texture BEFORE committing irreversible
            // `finish_frame` / `publication::finish_boundary` state so a
            // transient `Timeout`/`Lost`/`Outdated` never leaves publication
            // state half-committed.
            let acquire_span = crate::timing::cpu_span("surface acquire");
            let frame = surface
                .surface
                .get_current_texture()
                .map_err(|error| match error {
                    wgpu::SurfaceError::Timeout => SurfaceError::Timeout,
                    wgpu::SurfaceError::Outdated => SurfaceError::Outdated,
                    wgpu::SurfaceError::Lost => SurfaceError::Lost,
                    wgpu::SurfaceError::OutOfMemory => SurfaceError::OutOfMemory,
                    wgpu::SurfaceError::Other => SurfaceError::Other,
                })?;
            drop(acquire_span);

            let finish_span = crate::timing::cpu_span("window finish_frame");
            // Adopts the viewport's scale factor too, before replaying.
            let finished = renderer.finish_frame(physical, scale);
            drop(finish_span);
            super::skip_mismatch(finished)?;

            // `iced_wgpu::window::compositor::present`, through the
            // presenter (D70).
            present_frame(
                renderer,
                self.store.gpu(),
                &mut surface.presenter,
                &frame.texture,
                viewport,
                background_color,
            );
            let boundary_span = crate::timing::cpu_span("publication frame boundary");
            renderer.store_frame_boundary();
            drop(boundary_span);
            on_pre_present();
            {
                let _span = crate::timing::cpu_span("surface present call");
                frame.present();
            }
            if crate::timing::cpu_enabled() {
                let after = crate::context_gpu::segment_metrics();
                eprintln!(
                    "overview present counters: segments={} presents={} submissions={} readbacks={} read_wait_us={}",
                    after.segments - before.segments,
                    after.presents - before.presents,
                    after.submissions - before.submissions,
                    after.readbacks - before.readbacks,
                    (after.wait_ns - before.wait_ns) / 1000,
                );
            }
            Ok(())
        }

        fn screenshot(
            &mut self,
            renderer: &mut Self::Renderer,
            viewport: &Viewport,
            background_color: Color,
        ) -> Vec<u8> {
            // Adopts the viewport's scale factor too, before replaying.
            let finished = renderer.finish_frame(viewport.physical_size(), viewport.scale_factor());
            if super::skip_mismatch(finished).is_err() {
                // Never an image of a frame drawn for another scale: iced
                // takes this one from the last frame drawn, without a
                // redraw.
                return Vec::new();
            }
            renderer.capture_and_advance(
                viewport.physical_size(),
                viewport.scale_factor(),
                background_color,
            )
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use iced_graphics::Antialiasing as Aa;
        use wgpu::TextureFormat as F;

        #[test]
        fn frame_for_presents_directly_to_every_swapchain_format() {
            for format in [
                F::Bgra8UnormSrgb,
                F::Rgba8UnormSrgb,
                F::Bgra8Unorm,
                F::Rgba8Unorm,
                F::Rgb10a2Unorm,
                F::Rgba16Float,
            ] {
                assert_eq!(super::frame_for(format), format);
            }
        }

        #[test]
        fn antialiasing_takes_the_finest_supported_samples_up_to_eight() {
            let up_to = |max: u32| move |samples: u32| samples <= max;

            assert_eq!(
                finest_antialiasing(Some(Aa::MSAAx4), up_to(8)),
                Some(Aa::MSAAx8)
            );
            assert_eq!(
                finest_antialiasing(Some(Aa::MSAAx4), up_to(16)),
                Some(Aa::MSAAx8),
                "capped at eight"
            );
            assert_eq!(
                finest_antialiasing(Some(Aa::MSAAx4), up_to(4)),
                Some(Aa::MSAAx4),
                "an adapter without more keeps what was asked for"
            );
            assert_eq!(
                finest_antialiasing(Some(Aa::MSAAx4), up_to(1)),
                None,
                "unsupported MSAA degrades to 1x instead of returning an unsupported count"
            );
            assert_eq!(
                finest_antialiasing(Some(Aa::MSAAx4), up_to(2)),
                None,
                "returns None when no supported count meets the request"
            );
            assert_eq!(
                finest_antialiasing(None, up_to(16)),
                None,
                "none asked, none given"
            );
        }

        #[test]
        fn device_limits_never_exceed_adapter_non_sampler_bindings() {
            let mut downlevel_adapter = wgpu::Limits::downlevel_defaults();
            downlevel_adapter.max_non_sampler_bindings = 512;

            let clamped_default = device_limits(&wgpu::Limits::default(), &downlevel_adapter);
            assert_eq!(clamped_default.max_bind_groups, 4);
            assert_eq!(clamped_default.max_non_sampler_bindings, 512);

            let clamped_downlevel =
                device_limits(&wgpu::Limits::downlevel_defaults(), &downlevel_adapter);
            assert_eq!(clamped_downlevel.max_bind_groups, 4);
            assert_eq!(clamped_downlevel.max_non_sampler_bindings, 512);

            let capable_adapter = wgpu::Limits {
                max_non_sampler_bindings: 4096,
                ..wgpu::Limits::default()
            };
            let small_base = wgpu::Limits {
                max_non_sampler_bindings: 128,
                ..wgpu::Limits::downlevel_defaults()
            };
            let raised = device_limits(&small_base, &capable_adapter);
            assert_eq!(raised.max_non_sampler_bindings, 2048);
        }

        #[test]
        fn async_probe_lock_serialises_on_single_threaded_executor() {
            use std::cell::RefCell;
            use std::future::poll_fn;
            use std::task::Poll;

            async fn yield_once() {
                let mut yielded = false;
                poll_fn(|cx| {
                    if yielded {
                        Poll::Ready(())
                    } else {
                        yielded = true;
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
            }

            let events = RefCell::new(Vec::new());
            let first = async {
                let _guard = ProbeLock::acquire_async().await;
                events.borrow_mut().push("first:enter");
                yield_once().await;
                events.borrow_mut().push("first:exit");
            };
            let second = async {
                let _guard = ProbeLock::acquire_async().await;
                events.borrow_mut().push("second:enter");
                yield_once().await;
                events.borrow_mut().push("second:exit");
            };

            iced_test::futures::futures::executor::block_on(
                iced_test::futures::futures::future::join(first, second),
            );
            assert_eq!(
                *events.borrow(),
                vec!["first:enter", "first:exit", "second:enter", "second:exit"]
            );
        }

        #[test]
        fn async_probe_lock_cancelled_waiter_passes_wake_to_next_waiter() {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::task::{Context, Poll, Wake, Waker};

            #[derive(Default)]
            struct Counter(AtomicUsize);
            impl Wake for Counter {
                fn wake(self: Arc<Self>) {
                    let _ = self.0.fetch_add(1, Ordering::Relaxed);
                }
            }

            let gate = ProbeGate::new();
            let held = gate.acquire_blocking();

            let mut cancelled = Box::pin(gate.acquire_async());
            let mut next = Box::pin(gate.acquire_async());
            let cancelled_waker = Arc::new(Counter::default());
            let next_waker = Arc::new(Counter::default());

            assert!(
                Future::poll(
                    cancelled.as_mut(),
                    &mut Context::from_waker(&Waker::from(cancelled_waker.clone())),
                )
                .is_pending()
            );
            assert!(
                Future::poll(
                    next.as_mut(),
                    &mut Context::from_waker(&Waker::from(next_waker.clone())),
                )
                .is_pending()
            );

            // Releasing pops and wakes `cancelled`. Dropping `cancelled`
            // before it polls must forward the wake to `next`.
            drop(held);
            assert_eq!(cancelled_waker.0.load(Ordering::Relaxed), 1);
            assert_eq!(next_waker.0.load(Ordering::Relaxed), 0);

            drop(cancelled);
            assert_eq!(next_waker.0.load(Ordering::Relaxed), 1);

            let Poll::Ready(_next_guard) = Future::poll(
                next.as_mut(),
                &mut Context::from_waker(&Waker::from(next_waker)),
            ) else {
                panic!("next waiter should acquire immediately after cancelled waiter dropped");
            };
        }

        #[test]
        fn probe_gate_recovers_after_mutex_poison() {
            let gate = Arc::new(ProbeGate::new());
            let poison = Arc::clone(&gate);
            let handle = std::thread::spawn(move || {
                let _guard = poison.queue.lock().unwrap();
                panic!("poison probe gate");
            });
            assert!(handle.join().is_err());
            assert!(gate.queue.is_poisoned());

            let blocking = gate.acquire_blocking();
            drop(blocking);

            iced_test::futures::futures::executor::block_on(async {
                let async_guard = gate.acquire_async().await;
                drop(async_guard);
            });
        }

        // Adapter orders observed on NVIDIA and Intel Vulkan/Wayland.
        const NVIDIA: [F; 6] = [
            F::Bgra8UnormSrgb,
            F::Rgba8UnormSrgb,
            F::Rgba16Float,
            F::Rgb10a2Unorm,
            F::Bgra8Unorm,
            F::Rgba8Unorm,
        ];
        // Intel lists `Rgba16Unorm` before `Rgb10a2Unorm`; it needs a device
        // feature, so `Rgb10a2Unorm` is the first *usable* non-sRGB format.
        const INTEL: [F; 7] = [
            F::Bgra8UnormSrgb,
            F::Rgba8UnormSrgb,
            F::Rgba16Unorm,
            F::Rgb10a2Unorm,
            F::Bgra8Unorm,
            F::Rgba8Unorm,
            F::Rgba16Float,
        ];

        #[test]
        fn format_matches_gamma_correction() {
            if iced_graphics::color::GAMMA_CORRECTION {
                assert_eq!(choose_format(&NVIDIA), Some(F::Bgra8UnormSrgb));
                assert_eq!(choose_format(&INTEL), Some(F::Bgra8UnormSrgb));
            } else {
                assert_eq!(choose_format(&NVIDIA), Some(F::Rgba16Float));
                assert_eq!(choose_format(&INTEL), Some(F::Rgb10a2Unorm));
            }
        }

        #[test]
        fn feature_gated_formats_are_skipped_even_as_a_last_resort() {
            let gated_first = [F::Rgba16Unorm, F::Bgra8UnormSrgb];
            assert_eq!(choose_format(&gated_first), Some(F::Bgra8UnormSrgb));
            let gated_only_before = [F::Rgba16Unorm, F::Rgba16Float];
            assert_eq!(choose_format(&gated_only_before), Some(F::Rgba16Float));
        }

        #[test]
        fn last_resort_is_the_adapters_first_usable_format() {
            let float_first = [F::Rgba16Float, F::Rgb10a2Unorm];
            assert_eq!(choose_format(&float_first), Some(F::Rgba16Float));
            let no_srgb = [F::Bgra8Unorm];
            assert_eq!(choose_format(&no_srgb), Some(F::Bgra8Unorm));
            assert_eq!(choose_format(&[]), None);
        }
    }
}

#[cfg(feature = "wgpu")]
pub use gpu::WgpuCompositor;
#[cfg(feature = "wgpu")]
pub(crate) use gpu::{ProbeLock, headless_format, instance_flags, request_gpu};
#[cfg(all(feature = "wgpu", any(test, feature = "internal-testing")))]
pub(crate) use gpu::{force_target_format, present_frame};

#[cfg(feature = "tiny-skia")]
mod cpu {
    use super::{Arc, Color, Information, Shell, SurfaceError, Viewport, compositor};

    use std::num::NonZeroU32;

    use crate::FilterQuality;
    use crate::record::TinySkiaCacheStore;
    use crate::renderer::TinySkiaRenderer;
    use crate::soft_present::History;

    /// The software compositor: iced's `tiny_skia` compositor plus a
    /// `TinySkiaCacheStore`, presenting through luminate's own present
    /// (`soft_present`).
    ///
    /// Not constructible by user code; see [`Compositor`](super::Compositor).
    pub struct TinySkiaCompositor {
        inner: iced_tiny_skia::window::Compositor,
        context: softbuffer::Context<Box<dyn compositor::Display>>,
        store: Arc<TinySkiaCacheStore>,
    }

    /// A window's software surface: `iced_tiny_skia`'s, with luminate's
    /// present history (`soft_present`).
    ///
    /// Not constructible by user code.
    pub struct TinySkiaSurface {
        window: softbuffer::Surface<Box<dyn compositor::Display>, Box<dyn compositor::Window>>,
        clip_mask: tiny_skia::Mask,
        history: History,
    }

    impl std::fmt::Debug for TinySkiaSurface {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("TinySkiaSurface").finish_non_exhaustive()
        }
    }

    impl std::fmt::Debug for TinySkiaCompositor {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("TinySkiaCompositor").finish_non_exhaustive()
        }
    }

    /// Finish the draw even on a target mismatch so the next redraw uses the
    /// new scale. Only completed output advances the window's cache ages.
    pub(super) fn output_frame<T>(
        renderer: &mut TinySkiaRenderer,
        viewport: &Viewport,
        background: Color,
        output: impl FnOnce(&mut iced_tiny_skia::Renderer) -> Result<T, SurfaceError>,
    ) -> Result<T, SurfaceError> {
        let physical = viewport.physical_size();
        let scale = viewport.scale_factor();
        super::skip_mismatch(renderer.finish_frame(physical, scale))?;
        renderer.finish_soft_segments(physical, scale, background);
        let result = output(renderer.inner_mut().real())?;
        renderer.store_frame_boundary();
        Ok(result)
    }

    /// Resizes the software surface and its clip mask when both dimensions
    /// are non-zero. Always clears `history` (even on `0x0`, e.g. a minimised
    /// window) and degrades cleanly with a warning instead of panicking if
    /// resizing or mask allocation fails.
    pub(super) fn configure_surface_with<E: std::fmt::Display>(
        clip_mask: &mut tiny_skia::Mask,
        history: &mut History,
        width: u32,
        height: u32,
        resize: impl FnOnce(NonZeroU32, NonZeroU32) -> Result<(), E>,
    ) -> bool {
        history.clear();
        let Some((width, height)) = NonZeroU32::new(width).zip(NonZeroU32::new(height)) else {
            return false;
        };
        if let Err(error) = resize(width, height) {
            log::warn!(
                "failed to resize software surface to {}x{}: {error}",
                width.get(),
                height.get()
            );
            return false;
        }
        let Some(mask) = tiny_skia::Mask::new(width.get(), height.get()) else {
            log::warn!(
                "failed to allocate software clip mask for {}x{}",
                width.get(),
                height.get()
            );
            return false;
        };
        *clip_mask = mask;
        true
    }

    impl iced_graphics::Compositor for TinySkiaCompositor {
        type Renderer = TinySkiaRenderer;
        type Surface = TinySkiaSurface;

        async fn with_backend(
            settings: iced_graphics::Settings,
            display: impl compositor::Display + Clone,
            compatible_window: impl compositor::Window + Clone,
            shell: Shell,
            backend: Option<&str>,
        ) -> Result<Self, iced_graphics::Error> {
            let inner =
                <iced_tiny_skia::window::Compositor as iced_graphics::Compositor>::with_backend(
                    settings,
                    display.clone(),
                    compatible_window,
                    shell,
                    backend,
                )
                .await?;
            // As `iced_tiny_skia::window::compositor::new` builds its own.
            let context = softbuffer::Context::new(Box::new(display) as _)
                .expect("Create softbuffer context");

            log::info!("using the tiny_skia software backend");

            let filter = crate::filter::filter_quality().unwrap_or(FilterQuality::Bilinear);
            log::info!("selected reconstruction filter quality: {filter:?}");

            Ok(Self {
                inner,
                context,
                store: Arc::new(TinySkiaCacheStore::new(
                    settings.default_font,
                    settings.default_text_size,
                )),
            })
        }

        fn create_renderer(&self) -> Self::Renderer {
            TinySkiaRenderer::new(
                self.inner.create_renderer(),
                Arc::new(self.store.fork_window()),
                1.0,
            )
        }

        // As `iced_tiny_skia::window::Compositor`'s.
        fn create_surface<W: compositor::Window + Clone>(
            &mut self,
            window: W,
            width: u32,
            height: u32,
        ) -> Self::Surface {
            let window = softbuffer::Surface::new(&self.context, Box::new(window) as _)
                .expect("Create softbuffer surface for window");
            let mut surface = TinySkiaSurface {
                window,
                clip_mask: tiny_skia::Mask::new(1, 1).expect("Create clip mask"),
                history: History::default(),
            };
            if width > 0 && height > 0 {
                self.configure_surface(&mut surface, width, height);
            }
            surface
        }

        fn configure_surface(&mut self, surface: &mut Self::Surface, width: u32, height: u32) {
            let _ = configure_surface_with(
                &mut surface.clip_mask,
                &mut surface.history,
                width,
                height,
                |width, height| surface.window.resize(width, height),
            );
        }

        fn information(&self) -> Information {
            self.inner.information()
        }

        fn present(
            &mut self,
            renderer: &mut Self::Renderer,
            surface: &mut Self::Surface,
            viewport: &Viewport,
            background_color: Color,
            on_pre_present: impl FnOnce(),
        ) -> Result<(), SurfaceError> {
            let physical = viewport.physical_size();
            output_frame(renderer, viewport, background_color, |inner| {
                if physical.width == 0 || physical.height == 0 {
                    return Ok(());
                }
                if surface.clip_mask.width() != physical.width
                    || surface.clip_mask.height() != physical.height
                {
                    return Err(SurfaceError::Outdated);
                }
                // `iced_tiny_skia::window::compositor::present`, with luminate's
                // damage (`soft_present`).
                let mut buffer = surface
                    .window
                    .buffer_mut()
                    .map_err(|_| SurfaceError::Lost)?;
                let expected = (physical.width as usize).saturating_mul(physical.height as usize);
                if buffer.len() != expected {
                    return Err(SurfaceError::Outdated);
                }
                let age = buffer.age();
                let start = std::time::Instant::now();
                let drawn = surface.history.draw(
                    inner,
                    &mut buffer,
                    &mut surface.clip_mask,
                    age,
                    viewport,
                    background_color,
                );
                log::trace!(
                    "software present: drawn={} us={}",
                    u8::from(drawn),
                    start.elapsed().as_micros()
                );
                on_pre_present();
                buffer.present().map_err(|_| SurfaceError::Lost)
            })
        }

        fn screenshot(
            &mut self,
            renderer: &mut Self::Renderer,
            viewport: &Viewport,
            background_color: Color,
        ) -> Vec<u8> {
            let physical = viewport.physical_size();
            output_frame(renderer, viewport, background_color, |inner| {
                if physical.width == 0 || physical.height == 0 {
                    return Ok(Vec::new());
                }
                Ok(self.inner.screenshot(inner, viewport, background_color))
            })
            .unwrap_or_default()
        }
    }
}

#[cfg(feature = "tiny-skia")]
pub use cpu::TinySkiaCompositor;

#[cfg(all(test, feature = "tiny-skia"))]
mod tests {
    use std::sync::Arc;

    use iced_core::renderer::Quad;
    use iced_core::{Background, Color, Font, Pixels, Rectangle, Size};
    use iced_graphics::compositor::SurfaceError;

    use crate::record::{InternalRenderer, TinySkiaCacheStore};
    use crate::renderer::TinySkiaRenderer;
    use crate::{TextureCache, TextureRenderer};

    /// Two windows of one compositor: private content stores in one
    /// publication domain.
    fn windows() -> (TinySkiaRenderer, TinySkiaRenderer) {
        let store = Arc::new(TinySkiaCacheStore::new(Font::DEFAULT, Pixels(16.0)));
        let window = || {
            TinySkiaRenderer::new(
                iced_tiny_skia::Renderer::new(Font::DEFAULT, Pixels(16.0)),
                Arc::new(store.fork_window()),
                1.0,
            )
        };
        (window(), window())
    }

    /// What `present` does with a frame of `renderer` for a viewport of
    /// `scale`, short of the surface.
    fn present(renderer: &mut TinySkiaRenderer, scale: f32) -> Result<(), SurfaceError> {
        iced_core::Renderer::reset(renderer, Rectangle::with_size(Size::new(10.0, 10.0)));
        let viewport = iced_graphics::Viewport::with_physical_size(Size::new(20, 20), scale);
        super::cpu::output_frame(renderer, &viewport, Color::BLACK, |_| Ok(()))
    }

    #[test]
    fn software_cache_ages_once_per_completed_output() {
        use iced_core::renderer::Headless;

        let store = Arc::new(TinySkiaCacheStore::new(Font::DEFAULT, Pixels(16.0)));
        let mut renderer = TinySkiaRenderer::new(store.new_renderer(), Arc::clone(&store), 1.0);
        let size = Size::new(20, 20);
        let target = crate::FrameTarget::new(size, 1.0).unwrap();
        let other = crate::FrameTarget::new(Size::new(21, 20), 1.0).unwrap();
        let viewport = iced_graphics::Viewport::with_physical_size(size, 1.0);
        let frame = store.frame();

        renderer.begin_frame(other).unwrap();
        let source = TextureCache::new();
        let _ = renderer.record(&source, size, 1.0, |_| {});
        let bounds = Rectangle::with_size(Size::new(20.0, 20.0));
        renderer.draw_context(
            &[crate::ContextPlane::new(
                source.clone(),
                bounds,
                bounds,
                iced_animate::transform::Matrix3d::IDENTITY,
            )],
            bounds,
        );
        assert_eq!(
            super::cpu::output_frame(
                &mut renderer,
                &viewport,
                Color::BLACK,
                |_| -> Result<(), _> { panic!("a mismatched frame reached the surface") }
            ),
            Err(SurfaceError::Outdated)
        );
        renderer.begin_frame(other).unwrap();
        assert!(renderer.screenshot_frame(target, Color::BLACK).is_err());
        renderer.begin_frame(other).unwrap();
        assert_eq!(
            renderer.screenshot(size, 1.0, Color::BLACK),
            Vec::<u8>::new()
        );
        renderer.begin_frame(target).unwrap();
        assert_eq!(
            super::cpu::output_frame(&mut renderer, &viewport, Color::BLACK, |_| Err::<(), _>(
                SurfaceError::Lost
            )),
            Err(SurfaceError::Lost)
        );

        assert_eq!(store.frame(), frame);
        assert_eq!(present(&mut renderer, 1.0), Ok(()));
        assert_eq!(store.frame(), frame + 1);
        renderer.begin_frame(target).unwrap();
        assert_eq!(
            renderer
                .screenshot_frame(target, Color::BLACK)
                .unwrap()
                .len(),
            20 * 20 * 4
        );
        assert_eq!(store.frame(), frame + 2);
    }

    #[test]
    fn a_frame_drawn_at_another_scale_is_outdated_once() {
        let (mut window, _) = windows();
        assert_eq!(present(&mut window, 1.0), Ok(()));
        assert_eq!(present(&mut window, 2.0), Err(SurfaceError::Outdated));
        // The scale is adopted before the error: the redraw is presented.
        assert_eq!(present(&mut window, 2.0), Ok(()));
        assert_eq!(present(&mut window, 2.0), Ok(()));
        assert_eq!(present(&mut window, 1.5), Err(SurfaceError::Outdated));
        assert_eq!(present(&mut window, 1.5), Ok(()));
    }

    #[test]
    fn windows_sharing_a_store_keep_their_own_scale() {
        let (mut low, mut high) = windows();
        assert_eq!(present(&mut low, 1.0), Ok(()));
        assert_eq!(present(&mut high, 2.0), Err(SurfaceError::Outdated));
        for _ in 0..3 {
            assert_eq!(present(&mut high, 2.0), Ok(()));
            assert_eq!(present(&mut low, 1.0), Ok(()));
        }
    }

    /// D27: a public cache identity is a source identity, not a compositor
    /// entry key shared by its windows. Each top-level renderer owns its
    /// content slot and immutable snapshot clock, whichever window draws
    /// first. Nested recorders still share their owning window's slot.
    #[test]
    fn compositor_windows_isolate_the_same_cache_handle_in_both_draw_orders() {
        fn check(reverse: bool) {
            let (mut red, mut blue) = windows();
            let source = TextureCache::new();
            let record = |renderer: &mut TinySkiaRenderer, size, colour| {
                assert_eq!(
                    TextureRenderer::record(renderer, &source, size, 1.0, |nested| {
                        iced_core::Renderer::fill_quad(
                            nested,
                            Quad {
                                bounds: Rectangle::with_size(Size::new(
                                    size.width as f32,
                                    size.height as f32,
                                )),
                                ..Quad::default()
                            },
                            Background::Color(colour),
                        );
                    }),
                    crate::Record::Fresh
                );
            };
            let red_size = Size::new(2, 1);
            let blue_size = Size::new(1, 2);
            if reverse {
                record(&mut blue, blue_size, Color::from_rgb8(0, 0, 255));
                record(&mut red, red_size, Color::from_rgb8(255, 0, 0));
            } else {
                record(&mut red, red_size, Color::from_rgb8(255, 0, 0));
                record(&mut blue, blue_size, Color::from_rgb8(0, 0, 255));
            }

            assert_eq!(
                red.stored_texture_bytes(source.id()),
                Some((red_size, [255, 0, 0, 255].repeat(2)))
            );
            assert_eq!(
                blue.stored_texture_bytes(source.id()),
                Some((blue_size, [0, 0, 255, 255].repeat(2)))
            );
            assert_ne!(red.snapshots().id(), blue.snapshots().id());
        }

        check(false);
        check(true);
    }

    #[test]
    fn cpu_transfer_preserves_premultiplied_bytes_dimensions_and_scale() {
        let (mut publisher, reader) = windows();
        let source = TextureCache::new();
        let size = Size::new(3, 2);
        let scale = 1.25;
        assert_eq!(
            TextureRenderer::record(&mut publisher, &source, size, scale, |nested| {
                iced_core::Renderer::fill_quad(
                    nested,
                    Quad {
                        bounds: Rectangle::with_size(Size::new(2.4, 1.6)),
                        ..Quad::default()
                    },
                    Background::Color(Color::from_rgba8(37, 149, 233, 0.37)),
                );
            }),
            crate::Record::Fresh
        );
        let original = publisher.stored_texture_bytes(source.id()).unwrap();
        let image = publisher.export_transfer_image(&source).unwrap();
        assert_eq!(image.size, size);
        assert_eq!(image.scale, scale);
        assert_eq!(
            image.encoding,
            crate::TransferEncoding::EncodedSrgbPremultipliedRgba8
        );
        assert_eq!(&*image.bytes, original.1.as_slice());

        let imported = reader.import_transfer_image(&image).unwrap();
        assert_eq!(reader.stored_texture_bytes(imported.id()), Some(original));
        assert_eq!(reader.recorded_of(&imported), Some((size, scale)));
    }

    #[test]
    fn configure_surface_handles_zero_dimensions_and_resize_errors() {
        let mut mask = tiny_skia::Mask::new(4, 4).expect("initial mask");
        let mut history = crate::soft_present::History::default();

        // Populate history with one drawn frame so we can prove 0x0 clears it.
        let mut inner = iced_tiny_skia::Renderer::new(Font::DEFAULT, Pixels(12.0));
        let viewport = iced_graphics::Viewport::with_physical_size(Size::new(4, 4), 1.0);
        let mut pixels = vec![0u32; 16];
        assert!(history.draw(
            &mut inner,
            &mut pixels,
            &mut mask,
            0,
            &viewport,
            Color::BLACK
        ));
        assert!(!history.draw(
            &mut inner,
            &mut pixels,
            &mut mask,
            1,
            &viewport,
            Color::BLACK
        ));

        let mut resize_calls = 0usize;
        for (width, height) in [(0, 0), (0, 8), (8, 0)] {
            assert!(!super::cpu::configure_surface_with(
                &mut mask,
                &mut history,
                width,
                height,
                |_, _| -> Result<(), &'static str> {
                    resize_calls += 1;
                    Ok(())
                },
            ));
        }
        assert_eq!(resize_calls, 0, "0x0 / degenerate resizes skip the surface");
        assert_eq!((mask.width(), mask.height()), (4, 4));
        // History was cleared, so age=1 redraws instead of skipping.
        assert!(history.draw(
            &mut inner,
            &mut pixels,
            &mut mask,
            1,
            &viewport,
            Color::BLACK
        ));

        // A failing resize degrades cleanly instead of panicking.
        assert!(!super::cpu::configure_surface_with(
            &mut mask,
            &mut history,
            8,
            6,
            |_, _| -> Result<(), &'static str> { Err("surface lost") },
        ));
        assert_eq!((mask.width(), mask.height()), (4, 4));

        // A valid resize updates the clip mask.
        assert!(super::cpu::configure_surface_with(
            &mut mask,
            &mut history,
            8,
            6,
            |w, h| -> Result<(), &'static str> {
                assert_eq!((w.get(), h.get()), (8, 6));
                Ok(())
            },
        ));
        assert_eq!((mask.width(), mask.height()), (8, 6));
    }
}
