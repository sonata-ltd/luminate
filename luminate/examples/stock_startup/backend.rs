//! Stock renderer and stock `window::present` with a diagnostic device host.
//! Stock Compositor requests no optional features and cannot enable8xMSAA.
//! This host requests that format feature through public wgpu APIs; drawing
//! and presentation still delegate to stock iced. No prewarming.
use core::{Background, Color, Font, Pixels, Point, Rectangle, Size, Transformation};
use graphics::compositor;
use iced_wgpu::{core, graphics, wgpu};

pub(crate) struct Renderer(iced_wgpu::Renderer);
pub(crate) struct Compositor {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    engine: iced_wgpu::Engine,
    format: wgpu::TextureFormat,
    alpha: wgpu::CompositeAlphaMode,
    present_mode: wgpu::PresentMode,
    settings: graphics::Settings,
}

impl core::Renderer for Renderer {
    fn start_layer(&mut self, bounds: Rectangle) {
        self.0.start_layer(bounds);
    }
    fn end_layer(&mut self) {
        self.0.end_layer();
    }
    fn start_transformation(&mut self, transform: Transformation) {
        self.0.start_transformation(transform);
    }
    fn end_transformation(&mut self) {
        self.0.end_transformation();
    }
    fn fill_quad(&mut self, quad: core::renderer::Quad, background: impl Into<Background>) {
        self.0.fill_quad(quad, background);
    }
    fn reset(&mut self, bounds: Rectangle) {
        self.0.reset(bounds);
    }
    fn allocate_image(
        &mut self,
        handle: &core::image::Handle,
        callback: impl FnOnce(Result<core::image::Allocation, core::image::Error>) + Send + 'static,
    ) {
        self.0.allocate_image(handle, callback);
    }
}

impl core::text::Renderer for Renderer {
    type Font = Font;
    type Paragraph = <iced_wgpu::Renderer as core::text::Renderer>::Paragraph;
    type Editor = <iced_wgpu::Renderer as core::text::Renderer>::Editor;
    const ICON_FONT: Font = <iced_wgpu::Renderer as core::text::Renderer>::ICON_FONT;
    const CHECKMARK_ICON: char = <iced_wgpu::Renderer as core::text::Renderer>::CHECKMARK_ICON;
    const ARROW_DOWN_ICON: char = <iced_wgpu::Renderer as core::text::Renderer>::ARROW_DOWN_ICON;
    const SCROLL_UP_ICON: char = <iced_wgpu::Renderer as core::text::Renderer>::SCROLL_UP_ICON;
    const SCROLL_DOWN_ICON: char = <iced_wgpu::Renderer as core::text::Renderer>::SCROLL_DOWN_ICON;
    const SCROLL_LEFT_ICON: char = <iced_wgpu::Renderer as core::text::Renderer>::SCROLL_LEFT_ICON;
    const SCROLL_RIGHT_ICON: char =
        <iced_wgpu::Renderer as core::text::Renderer>::SCROLL_RIGHT_ICON;
    const ICED_LOGO: char = <iced_wgpu::Renderer as core::text::Renderer>::ICED_LOGO;
    fn default_font(&self) -> Font {
        self.0.default_font()
    }
    fn default_size(&self) -> Pixels {
        self.0.default_size()
    }
    fn fill_paragraph(
        &mut self,
        text: &Self::Paragraph,
        position: Point,
        color: Color,
        clip: Rectangle,
    ) {
        self.0.fill_paragraph(text, position, color, clip);
    }
    fn fill_editor(
        &mut self,
        editor: &Self::Editor,
        position: Point,
        color: Color,
        clip: Rectangle,
    ) {
        self.0.fill_editor(editor, position, color, clip);
    }
    fn fill_text(
        &mut self,
        text: core::Text<String, Font>,
        position: Point,
        color: Color,
        clip: Rectangle,
    ) {
        self.0.fill_text(text, position, color, clip);
    }
}

impl core::renderer::Headless for Renderer {
    async fn new(font: Font, size: Pixels, backend: Option<&str>) -> Option<Self> {
        <iced_wgpu::Renderer as core::renderer::Headless>::new(font, size, backend)
            .await
            .map(Self)
    }
    fn name(&self) -> String {
        core::renderer::Headless::name(&self.0)
    }
    fn screenshot(&mut self, size: Size<u32>, scale: f32, background: Color) -> Vec<u8> {
        core::renderer::Headless::screenshot(&mut self.0, size, scale, background)
    }
}

impl compositor::Default for Renderer {
    type Compositor = Compositor;
}

impl graphics::Compositor for Compositor {
    type Renderer = Renderer;
    type Surface = wgpu::Surface<'static>;
    async fn with_backend(
        mut settings: graphics::Settings,
        _display: impl compositor::Display + Clone,
        window: impl compositor::Window + Clone,
        shell: graphics::Shell,
        backend: Option<&str>,
    ) -> Result<Self, graphics::Error> {
        settings.antialiasing = Some(graphics::Antialiasing::MSAAx8);
        let started = std::time::Instant::now();
        if let Some(backend) = backend
            && backend != "wgpu"
        {
            return Err(graphics::Error::BackendError(format!(
                "stock8 diagnostic needs wgpu, got {backend}"
            )));
        }
        let error = |error: String| graphics::Error::BackendError(error);
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all()),
            flags: wgpu::InstanceFlags::empty(),
            ..Default::default()
        });
        let compatible = instance
            .create_surface(window)
            .map_err(|e| error(e.to_string()))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::from_env()
                    .unwrap_or(wgpu::PowerPreference::HighPerformance),
                compatible_surface: Some(&compatible),
                force_fallback_adapter: false,
            })
            .await
            .map_err(|e| error(e.to_string()))?;
        let capabilities = compatible.get_capabilities(&adapter);
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(|format| format.is_srgb() && format.required_features().is_empty())
            .ok_or(graphics::Error::NoAvailablePixelFormat)?;
        if !adapter
            .get_texture_format_features(format)
            .flags
            .sample_count_supported(8)
        {
            return Err(error(format!(
                "stock8 diagnostic: {format:?} has no8xMSAA support"
            )));
        }
        let alpha = preferred_alpha(&capabilities);
        // Stock's primary limits/memory hint. The sole added device feature
        // is the one required for the explicitly matched8x setting.
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("stock8 diagnostic device"),
                required_features: wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
                required_limits: wgpu::Limits {
                    max_bind_groups: 2,
                    max_non_sampler_bindings: 2048,
                    ..Default::default()
                },
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })
            .await
            .map_err(|e| error(e.to_string()))?;
        let engine = iced_wgpu::Engine::new(
            &adapter,
            device.clone(),
            queue,
            format,
            settings.antialiasing,
            shell,
        );
        let present_mode =
            iced_wgpu::settings::present_mode_from_env().unwrap_or(if settings.vsync {
                wgpu::PresentMode::AutoVsync
            } else {
                wgpu::PresentMode::AutoNoVsync
            });
        println!(
            "stock8 diagnostic device+stock Engine construction: {:.2} ms; {:?}; {format:?}; {alpha:?}; {present_mode:?}",
            started.elapsed().as_secs_f64() * 1000.,
            adapter.get_info()
        );
        Ok(Self {
            instance,
            adapter,
            device,
            engine,
            format,
            alpha,
            present_mode,
            settings,
        })
    }
    fn create_renderer(&self) -> Renderer {
        Renderer(iced_wgpu::Renderer::new(
            self.engine.clone(),
            self.settings.default_font,
            self.settings.default_text_size,
        ))
    }
    fn create_surface<W: compositor::Window + Clone>(
        &mut self,
        window: W,
        width: u32,
        height: u32,
    ) -> Self::Surface {
        let mut surface = self
            .instance
            .create_surface(window)
            .expect("stock8 diagnostic surface");
        if width != 0 && height != 0 {
            self.configure_surface(&mut surface, width, height);
        }
        surface
    }
    fn configure_surface(&mut self, surface: &mut Self::Surface, width: u32, height: u32) {
        surface.configure(
            &self.device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: self.format,
                width,
                height,
                present_mode: self.present_mode,
                alpha_mode: self.alpha,
                view_formats: vec![],
                desired_maximum_frame_latency: 1,
            },
        );
    }
    fn information(&self) -> compositor::Information {
        let info = self.adapter.get_info();
        compositor::Information {
            adapter: info.name,
            backend: format!("{:?}", info.backend),
        }
    }
    fn present(
        &mut self,
        renderer: &mut Renderer,
        surface: &mut Self::Surface,
        viewport: &graphics::Viewport,
        background: Color,
        before_present: impl FnOnce(),
    ) -> Result<(), compositor::SurfaceError> {
        let started = std::time::Instant::now();
        let result = iced_wgpu::window::compositor::present(
            &mut renderer.0,
            surface,
            viewport,
            background,
            before_present,
        );
        println!(
            "stock8 unchanged window::present inclusive: {:.2} ms",
            started.elapsed().as_secs_f64() * 1000.
        );
        result
    }
    fn screenshot(
        &mut self,
        renderer: &mut Renderer,
        viewport: &graphics::Viewport,
        background: Color,
    ) -> Vec<u8> {
        renderer.0.screenshot(viewport, background)
    }
}

fn preferred_alpha(capabilities: &wgpu::SurfaceCapabilities) -> wgpu::CompositeAlphaMode {
    if capabilities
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
    }
}
