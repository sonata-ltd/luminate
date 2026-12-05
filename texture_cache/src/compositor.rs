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

    /// Picks the swapchain format for gamma-correct linear colour, the
    /// crate's only colour contract (D60): iced writes linear colours, so
    /// the first usable sRGB format, else the first usable one with a
    /// warning. Caches never take it: they are
    /// [`CACHE_FORMAT`](crate::CACHE_FORMAT), converted to this format only
    /// by the composite onto the window.
    pub(crate) fn choose_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
        let usable = || {
            formats
                .iter()
                .copied()
                .filter(|format| format.required_features() == wgpu::Features::empty())
        };

        usable()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| {
                log::warn!("no sRGB surface format; colours may be off");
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
    /// [`MAX_SAMPLES`] that `supported` allows, never coarser than
    /// `requested`, and nothing when the application asked for none.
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
        .or(Some(requested))
    }

    /// The format a frame presented in `presented` is drawn in (D70),
    /// logged when it differs. No downlevel flag is required of the adapter:
    /// since D71 phase 3 the 3D context needs no multisampling and no
    /// per-sample shading (its stages are plain render passes over
    /// `Rgba32Uint` data textures), so a GL adapter without
    /// [`wgpu::DownlevelFlags::MULTISAMPLED_SHADING`] draws it too.
    fn frame_for(
        presented: wgpu::TextureFormat,
        legacy: bool,
        canonical_supports_samples: bool,
    ) -> wgpu::TextureFormat {
        // The existing D70 presentation boundary writes the same stored
        // bytes to the swapchain. Share the cache engine/primitive storage
        // when doing so preserves the window's exact sample count.
        let format = if !legacy && canonical_supports_samples {
            crate::CACHE_FORMAT
        } else {
            crate::blend::frame_format(presented)
        };
        if format != presented {
            log::info!(
                "the window presents {presented:?}; its frame is drawn in {format:?} and \
                 converted at presentation (D70)"
            );
        }
        format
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
        let legacy_format = crate::blend::frame_format(presented);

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
        let antialiasing = antialiasing_for(legacy_format);
        let cache_antialiasing = antialiasing_for(crate::CACHE_FORMAT);
        let samples = antialiasing.map_or(1, iced_graphics::Antialiasing::sample_count);
        let format = frame_for(
            presented,
            crate::diagnostics::settings().legacy_frame_format,
            adapter
                .get_texture_format_features(crate::CACHE_FORMAT)
                .flags
                .sample_count_supported(samples),
        );
        if let Some(antialiasing) = antialiasing {
            log::info!("antialiasing: {}x MSAA", antialiasing.sample_count());
        }

        for limits in [wgpu::Limits::default(), wgpu::Limits::downlevel_defaults()] {
            let required_limits = wgpu::Limits {
                // iced needs 2; the exact composite (D67) reads its
                // destination through a third, and its source's stored
                // bytes (D76) through a fourth: WebGPU's minimum.
                max_bind_groups: 4,
                max_non_sampler_bindings: 2048,
                ..limits
            };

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
    /// headless renderer) crash it with a segfault. Held across the probe's
    /// awaits, so the guard is `Send`: a spin on an atomic flag, released
    /// on drop, unwinding included.
    pub(crate) struct ProbeLock(());

    static PROBING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    impl ProbeLock {
        /// Waits for, then takes, the process-wide probe lock.
        pub(crate) fn acquire() -> Self {
            use std::sync::atomic::Ordering;
            while PROBING
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                std::thread::yield_now();
            }
            Self(())
        }
    }

    impl Drop for ProbeLock {
        fn drop(&mut self) {
            PROBING.store(false, std::sync::atomic::Ordering::Release);
        }
    }

    async fn find_adapter(
        backends: wgpu::Backends,
        window: impl compositor::Window + Clone,
    ) -> Result<(wgpu::Instance, wgpu::Surface<'static>, wgpu::Adapter), iced_graphics::Error> {
        let _probe = ProbeLock::acquire();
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
        fn configure(&self, surface: &mut wgpu::Surface<'static>, size: Size<u32>) {
            let gpu = self.store.gpu();
            // D67: composites onto the frame read it through a copy
            // (`blend::Destination`); a surface without COPY_SRC (or not in
            // the frame format) gets an offscreen frame (D70).
            let available = surface.get_capabilities(&self.adapter).usages;
            let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
                | (available & (wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST));
            surface.configure(
                &gpu.device,
                &wgpu::SurfaceConfiguration {
                    usage,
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
                && capabilities
                    .usages
                    .contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST)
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
            let mut surface = self
                .instance
                .create_surface(window)
                .expect("create wgpu surface");

            if width > 0 && height > 0 {
                self.configure(&mut surface, Size::new(width, height));
            }

            WgpuSurface {
                surface,
                presenter: crate::blend::Presenter::new(),
            }
        }

        fn configure_surface(&mut self, surface: &mut Self::Surface, width: u32, height: u32) {
            self.configure(&mut surface.surface, Size::new(width, height));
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
            let undecided = crate::diagnostics::read(&crate::diagnostics::gpu().context_undecided);
            let finish_span = crate::timing::cpu_span("window finish_frame");
            // Adopts the viewport's scale factor too, before replaying.
            let finished = renderer.finish_frame(viewport.physical_size(), viewport.scale_factor());
            drop(finish_span);
            super::skip_mismatch(finished)?;

            // `iced_wgpu::window::compositor::present`, through the
            // presenter (D70).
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
                    "overview present counters: segments={} presents={} submissions={} readbacks={} read_wait_us={} undecided={}",
                    after.segments - before.segments,
                    after.presents - before.presents,
                    after.submissions - before.submissions,
                    after.readbacks - before.readbacks,
                    (after.wait_ns - before.wait_ns) / 1000,
                    crate::diagnostics::read(&crate::diagnostics::gpu().context_undecided)
                        - undecided,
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
        fn canonical_frame_requires_the_same_supported_sample_count() {
            assert_eq!(
                super::frame_for(F::Bgra8UnormSrgb, false, true),
                crate::CACHE_FORMAT
            );
            assert_eq!(
                super::frame_for(F::Bgra8UnormSrgb, false, false),
                F::Bgra8UnormSrgb
            );
            assert_eq!(
                super::frame_for(F::Bgra8UnormSrgb, true, true),
                F::Bgra8UnormSrgb
            );
            assert_eq!(
                super::frame_for(F::Rgba16Float, true, true),
                crate::CACHE_FORMAT
            );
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
                Some(Aa::MSAAx4),
                "never below the request, even if the probe says no"
            );
            assert_eq!(
                finest_antialiasing(None, up_to(16)),
                None,
                "none asked, none given"
            );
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
        fn an_srgb_format_is_taken_first() {
            assert_eq!(choose_format(&NVIDIA), Some(F::Bgra8UnormSrgb));
            assert_eq!(choose_format(&INTEL), Some(F::Bgra8UnormSrgb));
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
pub(crate) use gpu::{
    ProbeLock, force_target_format, headless_format, instance_flags, present_frame, request_gpu,
};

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
            match filter {
                FilterQuality::CatmullRom => log::info!(
                    "selected reconstruction filter quality: {filter:?} (composited as Bilinear: no bicubic kernel)"
                ),
                _ => log::info!("selected reconstruction filter quality: {filter:?}"),
            }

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

        // As `iced_tiny_skia::window::Compositor`'s.
        fn configure_surface(&mut self, surface: &mut Self::Surface, width: u32, height: u32) {
            surface
                .window
                .resize(
                    NonZeroU32::new(width).expect("Non-zero width"),
                    NonZeroU32::new(height).expect("Non-zero height"),
                )
                .expect("Resize surface");
            surface.clip_mask = tiny_skia::Mask::new(width, height).expect("Create clip mask");
            surface.history.clear();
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
            output_frame(renderer, viewport, background_color, |inner| {
                // `iced_tiny_skia::window::compositor::present`, with luminate's
                // damage (`soft_present`).
                let mut buffer = surface
                    .window
                    .buffer_mut()
                    .map_err(|_| SurfaceError::Lost)?;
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
            output_frame(renderer, viewport, background_color, |inner| {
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

    use crate::record::TinySkiaCacheStore;
    use crate::renderer::TinySkiaRenderer;
    use crate::{SnapshotRenderer, TextureCache, TextureRenderer};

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
        use crate::context::{certified::Context, gpu_plan};
        use iced_core::renderer::Headless;

        let store = Arc::new(TinySkiaCacheStore::new(Font::DEFAULT, Pixels(16.0)));
        let mut renderer = TinySkiaRenderer::new(store.new_renderer(), Arc::clone(&store), 1.0);
        let plan = Arc::downgrade(
            &store
                .geometry_plans
                .cached(vec![1], || {
                    Some(gpu_plan::build(&Context::new(vec![]), [0, 0], [1, 1]))
                })
                .unwrap(),
        );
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
        assert!(
            store.texture_count() > 1,
            "the rejected run owns a frozen source"
        );
        renderer.begin_frame(other).unwrap();
        assert_eq!(
            store.texture_count(),
            1,
            "redraw releases the discarded run"
        );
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
        assert!(
            plan.upgrade().is_some(),
            "the adjacent frame can still reuse the plan"
        );
        renderer.begin_frame(target).unwrap();
        assert_eq!(
            renderer
                .screenshot_frame(target, Color::BLACK)
                .unwrap()
                .len(),
            20 * 20 * 4
        );
        assert_eq!(store.frame(), frame + 2);
        assert!(
            plan.upgrade().is_none(),
            "two completed outputs retire an idle plan"
        );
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
}
