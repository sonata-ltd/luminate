//! CSS `mask` tests: `Handle::Rgba`, encoded PNG `Handle::Bytes`,
//! Linear/Radial/Conic/Repeating `Gradient` + animated `GradientMix`,
//! `MaskMode::{Alpha, Luminance, MatchSource}` (Rec. 709 exact values and zero
//! dark fringe), `MaskSize::{Auto, Cover, Contain, Explicit}`,
//! `MaskRepeat::{Repeat, NoRepeat, Space, Round}` (including coupled-axis
//! aspect ratio preservation), `MaskPosition` percentages, `MaskClip::BorderBox`
//! vs `MaskClip::NoClip`, all 4 `MaskComposite` ops + bottom-to-top folding +
//! `MaskSource::None`, oversized/chunked masked layers, `mask` + `genie`,
//! `mask` + `Backdrop::of`, and transparent-mask pointer pass-through guarantee.

use std::time::Duration;

use iced::advanced::image;
use iced::widget::{button, space};
use iced::{Color, Degrees, Point, Size, Vector, mouse};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::gradient::{CircleSize, Gradient, LineOffset, RadialShape, Side};
use iced_animate::shadow::BoxShadow;
use iced_animate::values::{Length, LengthPercentage};
use iced_animate::{Curve, Motion, TimingFunction, key};
use iced_texture_cache::effect::Backdrop;
use iced_texture_cache::{
    Backend, BlendMode, Genie, GenieShape, Layer, MaskClip, MaskComposite, MaskDimension,
    MaskLayer, MaskList, MaskMode, MaskRepeat, MaskRepeatAxis, MaskSize, MaskSource, Position,
    Renderer, TextureCache, TextureRenderer as _, layer, stack,
};
use luminate_testkit::space::Space;
use luminate_testkit::tolerance::pixel;

#[cfg(feature = "image")]
use super::encode_rgba_png;
use super::{
    InteractiveWindow, RestoreForceTiles, RestoreMaxTextureSize, Window, assert_pixel_near, at,
    click_events, expected_rgba8_in, solid,
};

// ---------------------------------------------------------------------------
// 1. Sources (RGBA, PNG Bytes, Linear/Radial/Conic/Repeating Gradient,
//    animated GradientMix) & Modes (Alpha, Luminance, MatchSource + fringe)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
pub(super) fn assert_mask_sources_and_modes(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(80.0, 80.0);
    let bg = Color::from_rgb(1.0, 0.0, 0.0);
    let fg = Color::from_rgb(0.0, 0.0, 1.0);
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let full_size = MaskSize::explicit(
        LengthPercentage::fraction(1.0),
        LengthPercentage::fraction(1.0),
    );

    // 1a. `Handle::Rgba` with `MaskMode::Alpha` and `MaskMode::MatchSource`
    for (mode, label) in [
        (MaskMode::Alpha, "Alpha"),
        (MaskMode::MatchSource, "MatchSource"),
    ] {
        let pixels = vec![0, 0, 0, 255, 255, 255, 255, 0];
        let handle = image::Handle::from_rgba(2, 1, pixels);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::image(handle)
                    .with_mode(mode)
                    .with_size(full_size.clone()),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 10, 40),
            blue,
            3,
            &format!("{backend} mask image {label} left opaque"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 70, 40),
            red,
            3,
            &format!("{backend} mask image {label} right transparent"),
        );
    }

    // 1b. Encoded PNG `Handle::Bytes` (under `#[cfg(feature = "image")]`)
    #[cfg(feature = "image")]
    {
        let rgba = [255_u8, 255, 255, 255, 0, 0, 0, 0];
        let png_bytes = encode_rgba_png(2, 1, &rgba);
        let handle = image::Handle::from_bytes(png_bytes);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::image(handle)
                    .with_mode(MaskMode::Alpha)
                    .with_size(full_size.clone()),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 10, 40),
            blue,
            3,
            &format!("{backend} mask PNG Handle::Bytes left opaque"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 70, 40),
            red,
            3,
            &format!("{backend} mask PNG Handle::Bytes right transparent"),
        );
    }

    // 1c. `MaskMode::Luminance` exact encoded-sRGB Rec. 709 checks:
    //     - `#808080` (128/255 ≈ 0.50196) -> mask ≈ 0.502
    //     - `#0000ff` (0, 0, 1)           -> mask = 0.0722
    //     - `#ffffff` -> 1.0, `#000000` -> 0.0
    {
        for &(rgb, expected_mask, name) in &[
            ([128_u8, 128, 128, 255], 128.0_f32 / 255.0, "#808080"),
            ([0_u8, 0, 255, 255], 0.0722_f32, "#0000ff"),
            ([255_u8, 255, 255, 255], 1.0_f32, "#ffffff"),
            ([0_u8, 0, 0, 255], 0.0_f32, "#000000"),
        ] {
            let handle = image::Handle::from_rgba(1, 1, rgb.to_vec());
            let mut win = Window::new(make_renderer(), size, Color::BLACK);
            let space = Space::of(&win.renderer);
            let shot = win.frame(stack![
                solid(bg, 80.0, 80.0),
                layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                    MaskLayer::image(handle)
                        .with_mode(MaskMode::Luminance)
                        .with_size(full_size.clone()),
                )),
            ]);
            let want = expected_rgba8_in(BlendMode::Normal, bg, fg, expected_mask, space);
            assert_pixel_near(
                pixel(&shot, 80, 40, 40),
                want,
                3,
                &format!("{backend} mask Luminance {name} (~{expected_mask:.4})"),
            );
        }
    }

    // 1d. Luminance premultiplied bilinear filtering: zero dark fringe from
    //     transparent neighbours (`(0,0,0,0)` vs `(255,255,255,0)`).
    {
        let make_shot = |trans_rgb: u8, make_r: &mut dyn FnMut() -> Renderer| {
            let pixels = vec![255, 255, 255, 255, trans_rgb, trans_rgb, trans_rgb, 0];
            let handle = image::Handle::from_rgba(2, 1, pixels);
            let mut win = Window::new(make_r(), size, Color::BLACK);
            win.frame(stack![
                solid(bg, 80.0, 80.0),
                layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                    MaskLayer::image(handle)
                        .with_mode(MaskMode::Luminance)
                        .with_size(full_size.clone()),
                )),
            ])
        };
        let with_black_trans = make_shot(0, &mut make_renderer);
        let with_white_trans = make_shot(255, &mut make_renderer);
        assert_pixel_near(
            pixel(&with_black_trans, 80, 40, 40),
            pixel(&with_white_trans, 80, 40, 40),
            1,
            &format!("{backend} mask Luminance premul has zero transparent-neighbour fringe"),
        );
    }

    // 1e. Linear, Radial, Conic, and Repeating Gradient masks
    {
        // Linear: opaque left -> transparent right
        let linear = Gradient::linear(Side::Right)
            .stop(Color::WHITE)
            .stop(Color::TRANSPARENT);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let space = Space::of(&win.renderer);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::gradient(linear).with_mode(MaskMode::Alpha),
            )),
        ]);
        for &(x, label) in &[(2_u32, "left"), (40, "mid"), (77, "right")] {
            let expected_alpha = 1.0 - (x as f32 + 0.5) / 80.0;
            let want = expected_rgba8_in(BlendMode::Normal, bg, fg, expected_alpha, space);
            assert_pixel_near(
                pixel(&shot, 80, x, 40),
                want,
                3,
                &format!("{backend} linear gradient mask {label}"),
            );
        }

        // Radial: opaque centre (r <= 20px), transparent outside (r > 20px)
        let radial = Gradient::radial(RadialShape::circle(CircleSize::Radius(
            LengthPercentage::px(20.0),
        )))
        .stop_at(Color::WHITE, LineOffset::fraction(0.95))
        .stop_at(Color::TRANSPARENT, LineOffset::fraction(1.0));
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::gradient(radial).with_mode(MaskMode::Alpha),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            blue,
            2,
            &format!("{backend} radial gradient mask centre opaque"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 10, 10),
            red,
            2,
            &format!("{backend} radial gradient mask corner transparent"),
        );

        // Conic: first half (0..180° = right half) opaque, second half (180..360° = left half) transparent
        let conic = Gradient::conic(Degrees(0.0), Position::center())
            .stop_at(Color::WHITE, LineOffset::deg(0.0))
            .stop_at(Color::WHITE, LineOffset::deg(179.0))
            .stop_at(Color::TRANSPARENT, LineOffset::deg(181.0))
            .stop_at(Color::TRANSPARENT, LineOffset::deg(360.0));
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::gradient(conic).with_mode(MaskMode::Alpha),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 65, 40),
            blue,
            2,
            &format!("{backend} conic gradient mask right half opaque"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 15, 40),
            red,
            2,
            &format!("{backend} conic gradient mask left half transparent"),
        );

        // Repeating linear: 20px period (0..10px opaque, 10..20px transparent)
        let repeating = Gradient::linear(Side::Right)
            .with_repeating(true)
            .stop_at(Color::WHITE, LineOffset::px(0.0))
            .stop_at(Color::WHITE, LineOffset::px(9.5))
            .stop_at(Color::TRANSPARENT, LineOffset::px(10.5))
            .stop_at(Color::TRANSPARENT, LineOffset::px(20.0));
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::gradient(repeating).with_mode(MaskMode::Alpha),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 5, 40),
            blue,
            2,
            &format!("{backend} repeating gradient mask band 0 opaque"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 15, 40),
            red,
            2,
            &format!("{backend} repeating gradient mask band 0 transparent"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 45, 40),
            blue,
            2,
            &format!("{backend} repeating gradient mask band 2 opaque"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 55, 40),
            red,
            2,
            &format!("{backend} repeating gradient mask band 2 transparent"),
        );
    }

    // 1f. Animated `GradientMix` mask via `Motion::to` interpolating incompatible
    //     gradients (solid-opaque Linear -> solid-transparent Radial) at t = 0.5
    //     yields alpha ≈ 0.5!
    {
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
        let start = MaskList::from(
            MaskLayer::gradient(
                Gradient::linear(Side::Right)
                    .stop(Color::WHITE)
                    .stop(Color::WHITE),
            )
            .with_mode(MaskMode::Alpha),
        );
        let end = MaskList::from(
            MaskLayer::gradient(
                Gradient::radial(RadialShape::circle(CircleSize::Radius(
                    LengthPercentage::px(40.0),
                )))
                .stop(Color::TRANSPARENT)
                .stop(Color::TRANSPARENT),
            )
            .with_mode(MaskMode::Alpha),
        );
        let motion = Motion::new();
        let track = key!("grad-mix-mask");
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let space = Space::of(&win.renderer);
        let t0 = win.now;

        iced_animate::testing::declare_at(&motion, Some(t0));
        let _ = win.frame_at(
            t0,
            motion.host(stack![
                solid(bg, 80.0, 80.0),
                layer(solid(fg, 80.0, 80.0)).mask(motion.to(track, curve.clone(), start)),
            ]),
        );

        iced_animate::testing::declare_at(&motion, Some(t0));
        let anim_mask = motion.to(track, curve, end);
        let shot = win.frame_at(
            t0 + Duration::from_millis(50),
            motion.host(stack![
                solid(bg, 80.0, 80.0),
                layer(solid(fg, 80.0, 80.0)).mask(anim_mask.clone()),
            ]),
        );
        iced_animate::testing::declare_at(&motion, None);

        // Verify the live animated value actually carries a `MaskSource::GradientMix`.
        assert!(
            matches!(
                anim_mask.get().layers().first().map(MaskLayer::source),
                Some(MaskSource::GradientMix(_))
            ),
            "{backend} incompatible gradient mask transition must produce MaskSource::GradientMix"
        );
        let want_half = expected_rgba8_in(BlendMode::Normal, bg, fg, 0.5, space);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            want_half,
            3,
            &format!("{backend} animated GradientMix mask at t=0.5"),
        );
    }
}

// ---------------------------------------------------------------------------
// 2. MaskSize (Auto, Cover, Contain, Explicit), MaskRepeat (Repeat, NoRepeat,
//    Space, Round with coupled-axis aspect ratio), MaskPosition percentages
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
pub(super) fn assert_mask_sizing_repeat_and_position(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(80.0, 80.0);
    let bg = Color::from_rgb(1.0, 0.0, 0.0);
    let fg = Color::from_rgb(0.0, 0.0, 1.0);
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];

    // 2a. `MaskSize::{Auto, Contain, Cover, Explicit}` with a 40×20 opaque image
    //     centred in an 80×80 box with `NoRepeat`.
    {
        let rect_40x20 = image::Handle::from_rgba(40, 20, vec![255_u8; 40 * 20 * 4]);

        // Auto: 40×20 centred at [20..60, 30..50].
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::image(rect_40x20.clone())
                    .with_size(MaskSize::Auto)
                    .with_position(Position::center())
                    .with_repeat(MaskRepeat::NO_REPEAT),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            blue,
            2,
            &format!("{backend} MaskSize::Auto centre inside"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 10, 40),
            red,
            2,
            &format!("{backend} MaskSize::Auto outside horizontally"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 40, 20),
            red,
            2,
            &format!("{backend} MaskSize::Auto outside vertically"),
        );

        // Contain: 40×20 scaled uniformly to fit 80×80 -> 80×40 at [0..80, 20..60].
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::image(rect_40x20.clone())
                    .with_size(MaskSize::Contain)
                    .with_position(Position::center())
                    .with_repeat(MaskRepeat::NO_REPEAT),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 5, 40),
            blue,
            2,
            &format!("{backend} MaskSize::Contain fills full width"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 40, 10),
            red,
            2,
            &format!("{backend} MaskSize::Contain letterboxes vertically"),
        );

        // Cover: 40×20 scaled to cover 80×80 -> 160×80 -> fills entire 80×80 box!
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::image(rect_40x20.clone())
                    .with_size(MaskSize::Cover)
                    .with_position(Position::center())
                    .with_repeat(MaskRepeat::NO_REPEAT),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 5, 5),
            blue,
            2,
            &format!("{backend} MaskSize::Cover fills corner"),
        );

        // Explicit: 20px × 60px at 100% 100% (bottom-right [60..80, 20..80]).
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::image(rect_40x20)
                    .with_size(MaskSize::explicit(Length::px(20.0), Length::px(60.0)))
                    .with_position(Position::new(
                        LengthPercentage::fraction(1.0),
                        LengthPercentage::fraction(1.0),
                    ))
                    .with_repeat(MaskRepeat::NO_REPEAT),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 70, 50),
            blue,
            2,
            &format!("{backend} MaskSize::Explicit + Position 100% 100% inside"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 50, 50),
            red,
            2,
            &format!("{backend} MaskSize::Explicit + Position 100% 100% outside left"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 70, 10),
            red,
            2,
            &format!("{backend} MaskSize::Explicit + Position 100% 100% outside top"),
        );
    }

    // 2b. `MaskRepeat::Space`: 30×80 opaque tile in an 80×80 box -> 2 tiles at
    //     [0..30] and [50..80] with a 20px transparent gap at [30..50]!
    {
        let tile = image::Handle::from_rgba(30, 80, vec![255_u8; 30 * 80 * 4]);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::image(tile)
                    .with_size(MaskSize::Auto)
                    .with_repeat(MaskRepeat::new(
                        MaskRepeatAxis::Space,
                        MaskRepeatAxis::NoRepeat,
                    )),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 15, 40),
            blue,
            2,
            &format!("{backend} MaskRepeat::Space first tile"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            red,
            2,
            &format!("{backend} MaskRepeat::Space gap between tiles"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 65, 40),
            blue,
            2,
            &format!("{backend} MaskRepeat::Space second tile"),
        );
    }

    // 2c. `MaskRepeat::Round` with coupled-axis aspect ratio preservation:
    //     Intrinsic 30×30 square image (1:1 aspect ratio) with `size = Auto`,
    //     `repeat = (Round, NoRepeat)` in an 80×80 box.
    //     Horizontal rounds 80 / 30 = 2.667 -> 3 tiles of width 80/3 = 26.667 px.
    //     Because height is `Auto` and NOT `Round`, CSS Backgrounds 3 §3.9
    //     scales height proportionally to preserve the 1:1 aspect ratio ->
    //     tile height becomes 26.667 px (NOT 30 px)!
    //     At y = 28 (between 26.67 and 30): MUST be transparent (red), proving
    //     coupled-axis aspect ratio preservation!
    {
        let tile = image::Handle::from_rgba(30, 30, vec![255_u8; 30 * 30 * 4]);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::from(
                MaskLayer::image(tile)
                    .with_size(MaskSize::Explicit(MaskDimension::Auto, MaskDimension::Auto))
                    .with_repeat(MaskRepeat::new(
                        MaskRepeatAxis::Round,
                        MaskRepeatAxis::NoRepeat,
                    )),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 13, 13),
            blue,
            2,
            &format!("{backend} MaskRepeat::Round inside scaled tile (y=13 < 26.67)"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 66, 13),
            blue,
            2,
            &format!("{backend} MaskRepeat::Round third horizontal tile"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 13, 28),
            red,
            2,
            &format!(
                "{backend} MaskRepeat::Round coupled-axis auto height shrunk to 26.67px (y=28 transparent)"
            ),
        );
    }
}

// ---------------------------------------------------------------------------
// 3. MaskClip::BorderBox vs MaskClip::NoClip (NoClip masks outer box_shadow!)
// ---------------------------------------------------------------------------

pub(super) fn assert_mask_clip_border_box_vs_no_clip(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(80.0, 80.0);
    let bg = Color::from_rgb(1.0, 0.0, 0.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let red_px = [255, 0, 0, 255];
    let blue_px = [0, 0, 255, 255];

    // Layer [10..40, 25..55] (30×30) casts an opaque blue outer `box_shadow`
    // shifted (+30, 0) -> lands at [40..70, 25..55] outside the border box.
    // Mask is a 10×30 tile repeated horizontally (opaque on left 5px, transparent
    // on right 5px), so it repeats outside the border box under `NoClip`!
    let mut stripe = vec![0_u8; 10 * 4];
    for x in 0..5_usize {
        stripe[x * 4..x * 4 + 4].copy_from_slice(&[255, 255, 255, 255]);
    }
    let stripe_handle = image::Handle::from_rgba(10, 1, stripe);

    let make_scene = |clip: MaskClip| {
        stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(solid(green, 30.0, 30.0))
                    .box_shadow(BoxShadow::new(Vector::new(30.0, 0.0), blue))
                    .mask(MaskList::from(
                        MaskLayer::image(stripe_handle.clone())
                            .with_mode(MaskMode::Alpha)
                            .with_repeat(MaskRepeat::REPEAT)
                            .with_clip(clip),
                    )),
                10.0,
                25.0,
            ),
        ]
    };

    // BorderBox: shadow outside [10..40] is clipped completely to bg (red).
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(make_scene(MaskClip::BorderBox));
        assert_pixel_near(
            pixel(&shot, 80, 42, 40),
            red_px,
            2,
            &format!("{backend} MaskClip::BorderBox clips outer box_shadow"),
        );
    }

    // NoClip: shadow outside [10..40] is NOT clipped to border box, and IS
    // modulated by the repeating stripe mask!
    // Box origin is x=10, so local x=32 -> screen x=42 (32 % 10 = 2 < 5 -> opaque -> blue),
    // and local x=37 -> screen x=47 (37 % 10 = 7 >= 5 -> transparent -> red)!
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(make_scene(MaskClip::NoClip));
        assert_pixel_near(
            pixel(&shot, 80, 42, 40),
            blue_px,
            2,
            &format!("{backend} MaskClip::NoClip preserves outer box_shadow on opaque mask stripe"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 47, 40),
            red_px,
            2,
            &format!(
                "{backend} MaskClip::NoClip masks outer box_shadow on transparent mask stripe"
            ),
        );
    }
}

// ---------------------------------------------------------------------------
// 4. MaskComposite (Add, Subtract, Intersect, Exclude) + 3-layer bottom-to-top
//    folding + MaskSource::None inside a multi-layer list
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
pub(super) fn assert_mask_composite_and_none_source(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(80.0, 80.0);
    let bg = Color::from_rgb(1.0, 0.0, 0.0);
    let fg = Color::from_rgb(0.0, 0.0, 1.0);
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let full_size = MaskSize::explicit(
        LengthPercentage::fraction(1.0),
        LengthPercentage::fraction(1.0),
    );

    let rect_handle = |x0: usize, x1: usize| {
        let mut px = vec![0_u8; 80 * 4];
        for x in x0..x1 {
            let i = x * 4;
            px[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
        image::Handle::from_rgba(80, 1, px)
    };

    // 4a. All 4 two-layer ops
    {
        let top_h = rect_handle(20, 80);
        let bot_h = rect_handle(0, 60);
        let ops = [
            (MaskComposite::Add, blue, blue, blue),
            (MaskComposite::Subtract, red, red, blue),
            (MaskComposite::Intersect, red, blue, red),
            (MaskComposite::Exclude, blue, red, blue),
        ];
        for (op, want_bot, want_both, want_top) in ops {
            let mask_list = MaskList::new([
                MaskLayer::image(top_h.clone())
                    .with_mode(MaskMode::Alpha)
                    .with_size(full_size.clone())
                    .with_composite(op),
                MaskLayer::image(bot_h.clone())
                    .with_mode(MaskMode::Alpha)
                    .with_size(full_size.clone()),
            ]);
            let mut win = Window::new(make_renderer(), size, Color::BLACK);
            let shot = win.frame(stack![
                solid(bg, 80.0, 80.0),
                layer(solid(fg, 80.0, 80.0)).mask(mask_list),
            ]);
            assert_pixel_near(
                pixel(&shot, 80, 10, 40),
                want_bot,
                2,
                &format!("{backend} MaskComposite::{op:?} bottom-only"),
            );
            assert_pixel_near(
                pixel(&shot, 80, 40, 40),
                want_both,
                2,
                &format!("{backend} MaskComposite::{op:?} overlap"),
            );
            assert_pixel_near(
                pixel(&shot, 80, 70, 40),
                want_top,
                2,
                &format!("{backend} MaskComposite::{op:?} top-only"),
            );
        }
    }

    // 4b. 3-layer bottom-to-top folding order (CSS Masking 1 §7.8):
    //     Layer 2 (bottom): [0..80] (1 everywhere)
    //     Layer 1 (middle): [0..40] with `Subtract` -> src(1) - dst(1) = 0 on [0..40], 0 on [40..80] => acc = 0 everywhere!
    //     Layer 0 (top):    [40..80] with `Add`     -> acc becomes [40..80] = 1, [0..40] = 0.
    //     (If folded top-to-bottom instead, Layer 0 Add Layer 1 = [0..80], then Subtract Layer 2 = 0!)
    {
        let mask_list = MaskList::new([
            MaskLayer::image(rect_handle(40, 80))
                .with_size(full_size.clone())
                .with_composite(MaskComposite::Add),
            MaskLayer::image(rect_handle(0, 40))
                .with_size(full_size.clone())
                .with_composite(MaskComposite::Subtract),
            MaskLayer::image(rect_handle(0, 80)).with_size(full_size.clone()),
        ]);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(mask_list),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 20, 40),
            red,
            2,
            &format!("{backend} 3-layer bottom-to-top fold left transparent"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 60, 40),
            blue,
            2,
            &format!("{backend} 3-layer bottom-to-top fold right opaque"),
        );
    }

    // 4c. `MaskSource::None` entry inside a multi-layer list:
    //     - Top `None` with `Add` over opaque bottom -> preserves bottom (blue).
    //     - Top `None` with `Intersect` over opaque bottom -> zeroes out (red).
    {
        let opaque_full = MaskLayer::image(rect_handle(0, 80)).with_size(full_size.clone());

        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot_add = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::new([
                MaskLayer::none().with_composite(MaskComposite::Add),
                opaque_full.clone(),
            ])),
        ]);
        assert_pixel_near(
            pixel(&shot_add, 80, 40, 40),
            blue,
            2,
            &format!("{backend} MaskSource::None with Add preserves lower layer"),
        );

        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot_inter = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).mask(MaskList::new([
                MaskLayer::none().with_composite(MaskComposite::Intersect),
                opaque_full,
            ])),
        ]);
        assert_pixel_near(
            pixel(&shot_inter, 80, 40, 40),
            red,
            2,
            &format!("{backend} MaskSource::None with Intersect zeroes lower layer"),
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Oversized / chunked masked layer (force_tiles + small max_texture_size)
// ---------------------------------------------------------------------------

pub(super) fn assert_chunked_masked_layer(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(160.0, 160.0);
    let bg = Color::from_rgb(0.9, 0.2, 0.2);
    let fg = Color::from_rgb(0.1, 0.3, 0.9);
    let grad = Gradient::linear(Degrees(35.0))
        .stop(Color::WHITE)
        .stop(Color::TRANSPARENT);
    let scene = || {
        stack![
            solid(bg, 160.0, 160.0),
            layer(solid(fg, 160.0, 160.0)).mask(MaskList::from(
                MaskLayer::gradient(grad.clone()).with_mode(MaskMode::Alpha),
            )),
        ]
    };

    let unchunked = {
        let _t = RestoreForceTiles::set(false);
        let _m = RestoreMaxTextureSize::set(None);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        win.frame(scene())
    };
    let chunked = {
        let _t = RestoreForceTiles::set(true);
        let _m = RestoreMaxTextureSize::set(Some(64));
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        win.frame(scene())
    };

    let max_diff = unchunked
        .iter()
        .zip(&chunked)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "{backend} chunked masked layer diverged from unchunked by {max_diff} levels"
    );
}

// ---------------------------------------------------------------------------
// 6. `mask` + `genie` and `mask` + `Backdrop::of` named source
// ---------------------------------------------------------------------------

pub(super) fn assert_mask_with_genie_and_named_backdrop(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(80.0, 80.0);
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let red_px = [255, 0, 0, 255];
    let blue_px = [0, 0, 255, 255];
    let full_size = MaskSize::explicit(
        LengthPercentage::fraction(1.0),
        LengthPercentage::fraction(1.0),
    );

    // 6a. `mask` + `genie`: left-half opaque / right-half transparent mask on a
    //     warped genie(0.5) layer, sampled at exact mapped source coordinates.
    {
        let mut step_px = vec![0_u8; 80 * 4];
        for x in 0..40_usize {
            step_px[x * 4..x * 4 + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
        let half_mask = image::Handle::from_rgba(80, 1, step_px);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let is_wgpu = win.renderer.backend() == Backend::Wgpu;
        let genie = Genie::new(0.5, GenieShape::default());
        let map_uv = |u: f32, v: f32| -> (u32, u32) {
            let (dx, dy) = if is_wgpu {
                genie.destination(u, v).expect("point inside visible genie")
            } else {
                (u * 0.5, v * 0.5)
            };
            ((dx * 80.0).floor() as u32, (dy * 80.0).floor() as u32)
        };
        let shot = win.frame(stack![
            solid(red, 80.0, 80.0),
            layer(solid(blue, 80.0, 80.0))
                .mask(MaskList::from(
                    MaskLayer::image(half_mask)
                        .with_mode(MaskMode::Alpha)
                        .with_size(full_size.clone()),
                ))
                .genie(0.5, GenieShape::default()),
        ]);
        let (lx, ly) = map_uv(0.2, 0.8);
        assert_pixel_near(
            pixel(&shot, 80, lx, ly),
            blue_px,
            3,
            &format!("{backend} mask + genie opaque half visible at ({lx}, {ly})"),
        );
        let (rx, ry) = map_uv(0.8, 0.8);
        assert_pixel_near(
            pixel(&shot, 80, rx, ry),
            red_px,
            2,
            &format!("{backend} mask + genie transparent half hidden at ({rx}, {ry})"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 76, 76),
            red_px,
            2,
            &format!("{backend} mask + genie outside warp"),
        );
    }

    // 6b. `mask` + `Backdrop::of(source)` named source
    {
        let source = TextureCache::new();
        let half_mask = image::Handle::from_rgba(2, 1, vec![255, 255, 255, 255, 0, 0, 0, 0]);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let view = || {
            stack![
                Layer::with_cache(source.clone(), solid(green, 80.0, 80.0)),
                solid(red, 80.0, 80.0),
                layer(space().width(80.0).height(80.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .backdrop(Backdrop::of(source.clone()))
                    .mask(MaskList::from(
                        MaskLayer::image(half_mask.clone())
                            .with_mode(MaskMode::Alpha)
                            .with_size(full_size.clone()),
                    )),
            ]
        };
        let _ = win.frame(view());
        let shot = win.frame(view());
        // Left opaque side shows Invert(green) = magenta; right transparent side stays untouched red!
        assert_pixel_near(
            pixel(&shot, 80, 15, 40),
            [255, 0, 255, 255],
            3,
            &format!("{backend} mask + Backdrop::of opaque side shows inverted named source"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 65, 40),
            red_px,
            2,
            &format!("{backend} mask + Backdrop::of transparent side stays untouched bg"),
        );
    }
}

// ---------------------------------------------------------------------------
// 7. Pointer events NOT blocked by transparent mask (CSS Masking 1)
// ---------------------------------------------------------------------------

#[cfg(feature = "tiny-skia")]
#[test]
fn transparent_mask_does_not_block_pointer_events() {
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Msg {
        Back,
        Front,
    }

    let size = Size::new(80.0, 80.0);
    let mut win: InteractiveWindow<Msg> =
        InteractiveWindow::new(luminate_testkit::gpu::tiny_skia(), size, Color::WHITE);
    let back_cache = TextureCache::new();
    let front_cache = TextureCache::new();
    let transparent_mask = MaskList::from(
        MaskLayer::image(image::Handle::from_rgba(1, 1, vec![0, 0, 0, 0]))
            .with_mode(MaskMode::Alpha),
    );
    let view = || {
        stack![
            Layer::with_cache(
                back_cache.clone(),
                button(space().width(80.0).height(80.0)).on_press(Msg::Back),
            ),
            Layer::with_cache(
                front_cache.clone(),
                button(space().width(80.0).height(80.0)).on_press(Msg::Front),
            )
            .mask(transparent_mask.clone()),
        ]
    };
    let _ = win.frame(view());
    let pt = Point::new(10.0, 10.0);
    let (_, msgs) = win.run(view(), mouse::Cursor::Available(pt), &click_events(pt));
    assert_eq!(
        msgs,
        vec![Msg::Front],
        "transparent mask must NOT let pointer events pass through"
    );
}

// ---------------------------------------------------------------------------
// Fast tier (tiny-skia)
// ---------------------------------------------------------------------------

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_mask_sources_and_modes() {
    assert_mask_sources_and_modes(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_mask_sizing_repeat_and_position() {
    assert_mask_sizing_repeat_and_position(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_mask_clip_border_box_vs_no_clip() {
    assert_mask_clip_border_box_vs_no_clip(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_mask_composite_and_none_source() {
    assert_mask_composite_and_none_source(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_chunked_masked_layer() {
    assert_chunked_masked_layer(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_mask_with_genie_and_named_backdrop() {
    assert_mask_with_genie_and_named_backdrop(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}
