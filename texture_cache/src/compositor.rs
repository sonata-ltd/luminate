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

    /// Integer surface formats that store iced's sRGB-encoded "web colours"
    /// unchanged, in order of preference: 8-bit first, so the bytes are
    /// exactly the bytes iced computed. Float formats (`Rgba16Float`) hold
    /// linear values and would double-encode every mid-tone; see the README's
    /// "Surface format" section.
    const WEB_COLOR_FORMATS: [wgpu::TextureFormat; 3] = [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Rgb10a2Unorm,
    ];

    /// Picks the swapchain format for iced's colour convention.
    ///
    /// With gamma correction iced writes linear colours and needs an sRGB
    /// format. Without it (iced's default `web-colors`) it writes
    /// sRGB-encoded values that must land in one of [`WEB_COLOR_FORMATS`];
    /// only if the adapter offers none is its first usable format taken,
    /// with a warning.
    pub(crate) fn choose_format(
        formats: &[wgpu::TextureFormat],
        gamma_correction: bool,
    ) -> Option<wgpu::TextureFormat> {
        let usable = || {
            formats
                .iter()
                .copied()
                .filter(|format| format.required_features() == wgpu::Features::empty())
        };

        if gamma_correction {
            return usable()
                .find(wgpu::TextureFormat::is_srgb)
                .or_else(|| {
                    log::warn!("no sRGB surface format; colours may be off");
                    usable().next()
                })
                .or_else(|| formats.first().copied());
        }

        WEB_COLOR_FORMATS
            .into_iter()
            .find(|wanted| usable().any(|format| format == *wanted))
            .or_else(|| {
                log::warn!("no 8-bit or 10-bit unorm surface format; colours may be off");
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

    /// Requests a device from `adapter` (default limits first, then
    /// downlevel) and builds the shared GPU state around it.
    pub(crate) async fn request_gpu(
        adapter: &wgpu::Adapter,
        format: wgpu::TextureFormat,
        antialiasing: Option<iced_graphics::Antialiasing>,
        shell: Shell,
        label: &'static str,
    ) -> Result<GpuContext, Vec<String>> {
        let mut errors = Vec::new();

        // Sample counts above 4 are adapter-specific: the device has to be
        // asked for them, and only offers them per format.
        let adapter_specific = adapter
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
        let required_features = if adapter_specific {
            wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
        } else {
            wgpu::Features::empty()
        };
        let format_flags = adapter.get_texture_format_features(format).flags;
        let antialiasing = finest_antialiasing(antialiasing, |samples| {
            (samples <= 4 || adapter_specific) && format_flags.sample_count_supported(samples)
        });
        if let Some(antialiasing) = antialiasing {
            log::info!("antialiasing: {}x MSAA", antialiasing.sample_count());
        }

        for limits in [wgpu::Limits::default(), wgpu::Limits::downlevel_defaults()] {
            let required_limits = wgpu::Limits {
                max_bind_groups: 2,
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
                    let device_type = adapter.get_info().device_type;
                    let filter_quality = crate::filter::auto(device_type);

                    match crate::filter::filter_quality() {
                        Some(filter) => log::info!(
                            "reconstruction filter quality: {filter:?} (set_filter_quality; {device_type:?} would pick {filter_quality:?})"
                        ),
                        None => log::info!(
                            "selected reconstruction filter quality: {filter_quality:?} (auto for {device_type:?})"
                        ),
                    }

                    let engine = Engine::new(
                        adapter,
                        device.clone(),
                        queue.clone(),
                        format,
                        antialiasing,
                        shell,
                    );

                    return Ok(GpuContext {
                        engine,
                        device,
                        queue,
                        format,
                        max_texture_dimension,
                        filter_quality,
                    });
                }
                Err(error) => errors.push(format!("{required_limits:?}: {error}")),
            }
        }

        Err(errors)
    }

    /// The format iced's own headless renderer uses.
    pub(crate) fn headless_format() -> wgpu::TextureFormat {
        if iced_graphics::color::GAMMA_CORRECTION {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        }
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

    impl WgpuCompositor {
        fn configure(&self, surface: &mut wgpu::Surface<'static>, size: Size<u32>) {
            let gpu = self.store.gpu();

            surface.configure(
                &gpu.device,
                &wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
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
        type Surface = wgpu::Surface<'static>;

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

            let format = choose_format(
                &capabilities.formats,
                iced_graphics::color::GAMMA_CORRECTION,
            )
            .ok_or_else(|| request_failed("no compatible surface format"))?;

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
            WgpuRenderer::new(self.store.new_renderer(), Arc::clone(&self.store), 1.0)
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
            // Adopts the viewport's scale factor too, before replaying.
            let finished = renderer.finish_frame(viewport.physical_size(), viewport.scale_factor());
            self.store.begin_frame();
            super::skip_mismatch(finished)?;

            iced_wgpu::window::compositor::present(
                renderer.inner_mut(),
                surface,
                viewport,
                background_color,
                on_pre_present,
            )
        }

        fn screenshot(
            &mut self,
            renderer: &mut Self::Renderer,
            viewport: &Viewport,
            background_color: Color,
        ) -> Vec<u8> {
            // Adopts the viewport's scale factor too, before replaying.
            let finished = renderer.finish_frame(viewport.physical_size(), viewport.scale_factor());
            self.store.begin_frame();
            if super::skip_mismatch(finished).is_err() {
                // Never an image of a frame drawn for another scale: iced
                // takes this one from the last frame drawn, without a
                // redraw.
                return Vec::new();
            }
            renderer.inner_mut().screenshot(viewport, background_color)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use iced_graphics::Antialiasing as Aa;
        use wgpu::TextureFormat as F;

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
        fn web_colours_never_land_in_a_float_format() {
            assert_eq!(choose_format(&NVIDIA, false), Some(F::Bgra8Unorm));
            assert_eq!(choose_format(&INTEL, false), Some(F::Bgra8Unorm));
        }

        #[test]
        fn gamma_correction_takes_an_srgb_format() {
            assert_eq!(choose_format(&NVIDIA, true), Some(F::Bgra8UnormSrgb));
        }

        #[test]
        fn ten_bit_unorm_is_the_third_choice() {
            let only_ten_bit = [F::Bgra8UnormSrgb, F::Rgba16Float, F::Rgb10a2Unorm];
            assert_eq!(choose_format(&only_ten_bit, false), Some(F::Rgb10a2Unorm));
        }

        #[test]
        fn unlisted_integer_formats_are_not_picked_over_the_first_usable_one() {
            // `Rgb10a2Uint` is integer and non-sRGB, but not a web-colour
            // format: the allow-list falls through to the first usable format.
            let odd = [F::Bgra8UnormSrgb, F::Rgb10a2Uint];
            assert_eq!(choose_format(&odd, false), Some(F::Bgra8UnormSrgb));
        }

        #[test]
        fn feature_gated_formats_are_skipped_even_as_a_last_resort() {
            let gated_first = [F::Rgba16Unorm, F::Bgra8UnormSrgb];
            assert_eq!(choose_format(&gated_first, false), Some(F::Bgra8UnormSrgb));
            assert_eq!(choose_format(&gated_first, true), Some(F::Bgra8UnormSrgb));
        }

        #[test]
        fn last_resort_is_the_adapters_first_usable_format() {
            let only_float_and_srgb = [F::Bgra8UnormSrgb, F::Rgba16Float];
            assert_eq!(
                choose_format(&only_float_and_srgb, false),
                Some(F::Bgra8UnormSrgb)
            );
            let no_srgb = [F::Bgra8Unorm];
            assert_eq!(choose_format(&no_srgb, true), Some(F::Bgra8Unorm));
            assert_eq!(choose_format(&[], false), None);
        }
    }
}

#[cfg(feature = "wgpu")]
pub use gpu::WgpuCompositor;
#[cfg(feature = "wgpu")]
pub(crate) use gpu::{ProbeLock, headless_format, instance_flags, request_gpu};

#[cfg(feature = "tiny-skia")]
mod cpu {
    use super::{Arc, Color, Information, Shell, SurfaceError, Viewport, compositor};

    use crate::FilterQuality;
    use crate::record::TinySkiaCacheStore;
    use crate::renderer::TinySkiaRenderer;

    /// The software compositor: iced's `tiny_skia` compositor plus a
    /// `TinySkiaCacheStore`.
    ///
    /// Not constructible by user code; see [`Compositor`](super::Compositor).
    pub struct TinySkiaCompositor {
        inner: iced_tiny_skia::window::Compositor,
        store: Arc<TinySkiaCacheStore>,
    }

    impl std::fmt::Debug for TinySkiaCompositor {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("TinySkiaCompositor").finish_non_exhaustive()
        }
    }

    impl iced_graphics::Compositor for TinySkiaCompositor {
        type Renderer = TinySkiaRenderer;
        type Surface = iced_tiny_skia::window::Surface;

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
                    display,
                    compatible_window,
                    shell,
                    backend,
                )
                .await?;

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
                store: Arc::new(TinySkiaCacheStore::new(
                    settings.default_font,
                    settings.default_text_size,
                )),
            })
        }

        fn create_renderer(&self) -> Self::Renderer {
            TinySkiaRenderer::new(self.inner.create_renderer(), Arc::clone(&self.store), 1.0)
        }

        fn create_surface<W: compositor::Window + Clone>(
            &mut self,
            window: W,
            width: u32,
            height: u32,
        ) -> Self::Surface {
            self.inner.create_surface(window, width, height)
        }

        fn configure_surface(&mut self, surface: &mut Self::Surface, width: u32, height: u32) {
            self.inner.configure_surface(surface, width, height);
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
            // Adopts the viewport's scale factor too, before replaying.
            let finished = renderer.finish_frame(viewport.physical_size(), viewport.scale_factor());
            self.store.begin_frame();
            super::skip_mismatch(finished)?;

            self.inner.present(
                renderer.inner_mut(),
                surface,
                viewport,
                background_color,
                on_pre_present,
            )
        }

        fn screenshot(
            &mut self,
            renderer: &mut Self::Renderer,
            viewport: &Viewport,
            background_color: Color,
        ) -> Vec<u8> {
            // Adopts the viewport's scale factor too, before replaying.
            let finished = renderer.finish_frame(viewport.physical_size(), viewport.scale_factor());
            self.store.begin_frame();
            if super::skip_mismatch(finished).is_err() {
                // Never an image of a frame drawn for another scale: iced
                // takes this one from the last frame drawn, without a
                // redraw.
                return Vec::new();
            }
            self.inner
                .screenshot(renderer.inner_mut(), viewport, background_color)
        }
    }
}

#[cfg(feature = "tiny-skia")]
pub use cpu::TinySkiaCompositor;

#[cfg(all(test, feature = "tiny-skia"))]
mod tests {
    use std::sync::Arc;

    use iced_core::{Font, Pixels, Rectangle, Size};
    use iced_graphics::compositor::SurfaceError;

    use crate::record::TinySkiaCacheStore;
    use crate::renderer::TinySkiaRenderer;

    /// Two windows of one compositor: two renderers on one store.
    fn windows() -> (TinySkiaRenderer, TinySkiaRenderer) {
        let store = Arc::new(TinySkiaCacheStore::new(Font::DEFAULT, Pixels(16.0)));
        let window = || {
            TinySkiaRenderer::new(
                iced_tiny_skia::Renderer::new(Font::DEFAULT, Pixels(16.0)),
                Arc::clone(&store),
                1.0,
            )
        };
        (window(), window())
    }

    /// What `present` does with a frame of `renderer` for a viewport of
    /// `scale`, short of the surface.
    fn present(renderer: &mut TinySkiaRenderer, scale: f32) -> Result<(), SurfaceError> {
        iced_core::Renderer::reset(renderer, Rectangle::with_size(Size::new(10.0, 10.0)));
        super::skip_mismatch(renderer.finish_frame(Size::new(20, 20), scale))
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
}
