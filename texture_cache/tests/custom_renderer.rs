//! An external implementor retaining its own command format. The fixture
//! exercises capture and replay without access to the stock renderer or store.
use iced_core::{
    Background, Color, Rectangle, Renderer, Size, Transformation, image, renderer::Quad,
};
use iced_texture_cache::effect::FilterJob;
use iced_texture_cache::transform::{Homography, Transform};
use iced_texture_cache::{
    Backend, Composite, ContextPlane, DisplayList, FilterQuality, FrameError, FrameTarget, Frost,
    Record, TextureCache, TextureCacheId, TextureRenderer,
};

#[derive(Clone, Debug, PartialEq)]
enum Command {
    Clip(Rectangle),
    EndClip,
    Transform(Transformation),
    EndTransform,
    Quad(Quad, Box<Background>),
}

#[derive(Default)]
struct Commands(Vec<Command>);

#[derive(Default)]
struct Recorder {
    output: Commands,
    // None means this capture encountered a primitive it cannot keep.
    captures: Vec<Option<Commands>>,
}

impl Recorder {
    fn emit(&mut self, command: Command) {
        match self.captures.last_mut() {
            Some(Some(commands)) => commands.0.push(command),
            None => self.output.0.push(command),
            Some(None) => {}
        }
    }
}

impl Renderer for Recorder {
    fn start_layer(&mut self, bounds: Rectangle) {
        self.emit(Command::Clip(bounds));
    }

    fn end_layer(&mut self) {
        self.emit(Command::EndClip);
    }

    fn start_transformation(&mut self, transformation: Transformation) {
        self.emit(Command::Transform(transformation));
    }

    fn end_transformation(&mut self) {
        self.emit(Command::EndTransform);
    }

    fn fill_quad(&mut self, quad: Quad, background: impl Into<Background>) {
        self.emit(Command::Quad(quad, Box::new(background.into())));
    }

    fn reset(&mut self, _bounds: Rectangle) {
        self.output.0.clear();
    }

    fn allocate_image(
        &mut self,
        _handle: &image::Handle,
        callback: impl FnOnce(Result<image::Allocation, image::Error>) + Send + 'static,
    ) {
        callback(Err(image::Error::Unsupported));
    }
}

// These signatures must also be implementable from outside the crate.
// Fail the test if capture or replay unexpectedly needs a texture store.
macro_rules! unused_operations {
    ($(fn $name:ident($($arg:tt)*) $(-> $result:ty)?;)*) => {
        $(fn $name($($arg)*) $(-> $result)? { unreachable!(stringify!($name)) })*
    };
}

impl TextureRenderer for Recorder {
    fn capture(&mut self, f: impl FnOnce(&mut Self)) -> DisplayList {
        self.captures.push(Some(Commands::default()));
        f(self);
        self.captures
            .pop()
            .expect("capture")
            .map_or_else(DisplayList::unreplayable, DisplayList::from_payload)
    }

    fn replay(&mut self, list: &DisplayList) -> bool {
        let Some(commands) = list.payload::<Commands>() else {
            return false;
        };
        for command in &commands.0 {
            self.emit(command.clone());
        }
        true
    }

    fn draw_context(&mut self, _: &[ContextPlane], _: Rectangle) {
        *self.captures.last_mut().expect("context inside capture") = None;
    }

    unused_operations! {
        fn backend(&self) -> Backend;
        fn scale_factor(&self) -> f32;
        fn begin_frame(&mut self, _: FrameTarget) -> Result<(), FrameError>;
        fn screenshot_frame(&mut self, _: FrameTarget, _: Color) -> Result<Vec<u8>, FrameError>;
        fn filter_quality(&self) -> FilterQuality;
        fn record(&mut self, _: &TextureCache, _: Size<u32>, _: f32, _: impl FnOnce(&mut Self)) -> Record;
        fn record_in_grid(&mut self, _: &TextureCache, _: Size<u32>, _: f32, _: (i32, i32), _: impl FnOnce(&mut Self)) -> Record;
        fn draw_cached(&mut self, _: &TextureCache, _: Rectangle, _: Rectangle, _: Rectangle, _: Composite);
        fn draw_frosted(&mut self, _: &TextureCache, _: Rectangle, _: Rectangle, _: Transform, _: f32, _: Frost);
        fn with_primitives(&mut self, _: bool, _: impl FnOnce(&mut Self));
        fn note_flattened(&mut self, _: &TextureCache, _: Option<&TextureCache>) -> bool;
        fn transformation(&self) -> Transformation;
        fn clip_depth(&self) -> usize;
        fn clip_since(&self, _: usize) -> Option<Rectangle>;
        fn reduce(&mut self, _: &TextureCache, _: &TextureCache, _: u32, _: (i32, i32), _: Size<u32>, _: f32, _: Option<&TextureCache>) -> bool;
        fn filter_texture(&mut self, _: &TextureCache, _: &TextureCache, _: &FilterJob) -> bool;
        fn hash_area(&mut self, _: &TextureCache, _: &TextureCache) -> Option<bool>;
        fn compare_textures(&mut self, _: &TextureCache, _: &TextureCache, _: u64) -> Option<bool>;
        fn take_changes(&mut self) -> Vec<(u64, bool)>;
        fn note_window(&mut self, _: &TextureCache, _: Option<[f32; 4]>);
        fn recording(&self) -> Option<(TextureCacheId, Size<u32>)>;
        fn placement_of(&self, _: TextureCacheId) -> Option<Homography>;
        fn recorded_of(&self, _: &TextureCache) -> Option<(Size<u32>, f32)>;
        fn note_placed(&mut self, _: &TextureCache, _: Rectangle, _: Transform);
        fn fits(&self, _: Size<u32>) -> bool;
    }
}

#[test]
fn custom_renderer_replays_its_own_complete_commands() {
    let mut renderer = Recorder::default();
    let bounds = Rectangle::with_size(Size::new(21.0, 10.0));
    let quad = Quad {
        bounds,
        ..Quad::default()
    };
    let list = renderer.capture(|r| {
        r.with_layer(bounds, |r| {
            let inner = r.capture(|r| r.fill_quad(quad, Color::BLACK));
            assert!(r.replay(&inner));
        });
    });
    let incomplete = renderer.capture(|r| {
        r.fill_quad(quad, Color::WHITE);
        r.draw_context(&[], bounds);
    });
    assert!(!incomplete.is_replayable());
    assert!(!renderer.replay(&incomplete));
    assert!(!renderer.replay(&DisplayList::from_payload(vec![quad])));
    assert_eq!(renderer.output.0, []);
    assert!(list.is_replayable());
    assert!(renderer.replay(&list.clone()));
    assert_eq!(
        renderer.output.0,
        [
            Command::Clip(bounds),
            Command::Quad(quad, Box::new(Color::BLACK.into())),
            Command::EndClip,
        ]
    );

    #[cfg(feature = "tiny-skia")]
    {
        let mut stock = iced_texture_cache::testing::headless_tiny_skia();
        assert!(!stock.replay(&list));
        let native = stock.capture(|r| r.fill_quad(quad, Color::BLACK));
        assert!(!renderer.replay(&native));
        assert!(stock.replay(&native));
    }
}

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
#[test]
#[ignore = "needs a GPU adapter"]
fn stock_backends_reject_each_others_recordings() {
    use iced_core::renderer::Headless;
    use iced_texture_cache::Renderer as StockRenderer;

    let mut gpu = iced_test::futures::futures::executor::block_on(StockRenderer::new(
        iced_core::Font::DEFAULT,
        iced_core::Pixels(16.0),
        Some("wgpu"),
    ))
    .expect("a GPU adapter is available");
    let mut cpu = iced_texture_cache::testing::headless_tiny_skia();
    assert_eq!(gpu.backend(), Backend::Wgpu);
    let gpu_list = gpu.capture(|r| r.fill_quad(Quad::default(), Color::WHITE));
    let cpu_list = cpu.capture(|r| r.fill_quad(Quad::default(), Color::WHITE));
    assert!(!gpu.replay(&cpu_list));
    assert!(!cpu.replay(&gpu_list));
    assert!(gpu.replay(&gpu_list));
    assert!(cpu.replay(&cpu_list));
}
