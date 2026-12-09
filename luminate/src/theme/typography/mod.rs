//! Type styles and the bundled font.
//!
//! A [`TextStyle`] is a size, a line height, a weight and a slant; build one
//! with [`TextStyle::text`] or [`TextStyle::display`] and turn it into an
//! iced font with [`TextStyle::font`]. Named roles such as body, label, and
//! heading are the [`TypographyTheme`] tokens.
//!
//! Every style requests the family [`FAMILY`]. With the default
//! `bundled-font` feature the two Inter faces are embedded as
//! `FONT_INTER` and `FONT_INTER_ITALIC`; register them with
//! [`Luminate::load_fonts`](crate::Luminate::load_fonts) and set [`FONT`] as the
//! application's default font. Without the feature, install Inter on the
//! system or the renderer falls back to its default sans-serif.
//!
//! Inter is © 2016 The Inter Project Authors and licensed under the SIL Open
//! Font License 1.1 (`assets/OFL.txt`).

use iced::advanced::text;
use iced::font::{Family, Stretch, Style, Weight};
use iced::widget::text::{LineHeight, Shaping, Text};
use iced::{Font, Pixels};

#[cfg(feature = "bundled-font")]
use std::sync::Arc;

#[cfg(feature = "bundled-font")]
use iced::advanced::graphics::text::cosmic_text::fontdb;

/// The upright Inter variable font (weights 100-900, optical sizes 14-32;
/// 880 KB). Family name [`FAMILY`]. See `assets/OFL.txt` for the OFL-1.1 licence.
///
/// A `static`, not a `const`: [`declare_faces`] hands the text stack these
/// very bytes, and a `const` may be inlined as a separate copy at each use.
#[cfg(feature = "bundled-font")]
pub static FONT_INTER: &[u8] = include_bytes!("./assets/InterVariable.ttf");

/// The italic Inter variable font (same axes; 910 KB). Family name
/// [`FAMILY`]; matched by [`TextStyle::italic`]. OFL-1.1, see
/// `assets/OFL.txt`.
#[cfg(feature = "bundled-font")]
pub static FONT_INTER_ITALIC: &[u8] = include_bytes!("./assets/InterVariable-Italic.ttf");

/// Family name every [`TextStyle`] requests: the `name` table entry of the
/// bundled files (`tests/fonts.rs` asserts it resolves).
pub const FAMILY: &str = "Inter Variable";

/// The extra weights the bundled faces are *declared* at, beyond the 400 a
/// variable font carries by default.
///
/// The text stack picks a face by exact declared weight, and only then by
/// family: it collects every installed face whose declared weight equals the
/// requested one and looks for the requested family among *those*. A
/// variable font declares one weight, so asking a bundled face for
/// [`Weight::Medium`] found no exact match and the text silently came out in
/// some system font that happens to ship a 500 face. (cosmic-text 0.15, which
/// iced 0.14 uses, takes the default family only at an exact weight:
/// `FontFallbackIter::default_font_match_key`. 0.19 matches the `wght` range
/// instead, and with it these entries become unnecessary.)
///
/// [`declare_faces`] therefore registers one extra entry per face for each
/// weight listed here, differing only in that field and reading the same
/// bytes. So an entry is still the variable font: selected at 500, it is
/// *also* the face that renders 437 or 612 when a weight is animated between
/// them. An entry costs a few hundred bytes; the file copies it replaced
/// cost 900 KB each, and iced kept two of every one.
///
/// Every round hundred is listed because those are the weights real fonts
/// declare: leave one out and it is the one weight of the nine at which the
/// kit's own family loses to whatever else is installed — `DejaVu Sans` at
/// 200, `Noto Sans` at 900. The weights *between* them need no copy for the opposite
/// reason: nothing anywhere declares 437, the exact-match set comes up empty
/// for every family at once, and the family query decides. So the gaps are
/// safe to animate through and the hundreds are the ones that must be
/// declared.
///
/// [`animated_text`](mod@crate::widget::animated_text) is what asks for a weight
/// between them: [`TextStyle`] carries [`Weight`], which names nine weights
/// and nothing in between, so animating along the axis needs a widget that
/// shapes its own buffer.
#[cfg(feature = "bundled-font")]
pub const DECLARED_WEIGHTS: [u16; 8] = [100, 200, 300, 500, 600, 700, 800, 900];

/// Registers the two bundled faces in `db`, and one entry per face for each
/// weight in [`DECLARED_WEIGHTS`] that reads the same bytes.
///
/// An entry is its face's metadata with only the declared weight changed.
/// That field is all the text stack matches on, so an entry is chosen exactly
/// where a copy of the file with a rewritten `OS/2.usWeightClass` would be.
/// Rendering never reads it: the requested weight drives the `wght` axis
/// (`tests/shaping.rs`). No byte is copied. Every entry shares its face's
/// `Source`, which borrows the bytes embedded in the binary.
///
/// [`Luminate::load_fonts`](crate::Luminate::load_fonts) calls this on iced's
/// font system. Call it directly to check the faces against a database of
/// your own.
#[cfg(feature = "bundled-font")]
pub fn declare_faces(db: &mut fontdb::Database) {
    for face in [FONT_INTER, FONT_INTER_ITALIC] {
        let ids = db.load_font_source(fontdb::Source::Binary(Arc::new(face)));
        let Some(info) = ids.first().and_then(|id| db.face(*id)).cloned() else {
            continue;
        };

        for weight in DECLARED_WEIGHTS {
            // `push_face_info` assigns the id.
            db.push_face_info(fontdb::FaceInfo {
                weight: fontdb::Weight(weight),
                ..info.clone()
            });
        }
    }
}

/// [`FAMILY`] at normal weight and slant: the application's default font
/// (`iced::application(..).default_font(FONT)`).
pub const FONT: Font = Font {
    family: Family::Name(FAMILY),
    weight: Weight::Normal,
    stretch: Stretch::Normal,
    style: Style::Normal,
};

/// The size and line height of one step of the scale, in logical pixels.
#[derive(Debug)]
pub struct Metrics {
    /// Font size.
    pub size: f32,
    /// Line height. Authored, not derived: see [`TextSize`].
    pub line_height: f32,
}

/// Body text sizes.
///
/// Each step's line height is authored, not computed from its size: the
/// ratios run from 1.43 to 1.56 and every one is rounded to a whole pixel,
/// because a fractional line box puts the baseline on a subpixel boundary
/// and softens the text (`tests::every_line_height_is_a_whole_pixel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextSize {
    /// 12 px, 18 px line height.
    Xs,
    /// 14 px, 20 px line height.
    Sm,
    /// 16 px, 24 px line height.
    Md,
    /// 18 px, 28 px line height.
    Lg,
    /// 20 px, 30 px line height.
    Xl,
}

impl TextSize {
    /// The metrics of this step.
    #[must_use]
    pub const fn metrics(self) -> Metrics {
        match self {
            Self::Xs => Metrics {
                size: 12.0,
                line_height: 18.0,
            },
            Self::Sm => Metrics {
                size: 14.0,
                line_height: 20.0,
            },
            Self::Md => Metrics {
                size: 16.0,
                line_height: 24.0,
            },
            Self::Lg => Metrics {
                size: 18.0,
                line_height: 28.0,
            },
            Self::Xl => Metrics {
                size: 20.0,
                line_height: 30.0,
            },
        }
    }
}

/// Display (heading) sizes.
///
/// The line heights are authored for the same reason [`TextSize`]'s are, on
/// a tighter set of ratios: display type is set at 1.2 to 1.33, where body
/// type needs closer to 1.5.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DisplaySize {
    /// 24 px, 32 px line height.
    Xs,
    /// 30 px, 38 px line height.
    Sm,
    /// 36 px, 44 px line height.
    Md,
    /// 48 px, 60 px line height.
    Lg,
    /// 60 px, 72 px line height.
    Xl,
    /// 72 px, 90 px line height.
    Xxl,
}

impl DisplaySize {
    /// The metrics of this step.
    #[must_use]
    pub const fn metrics(self) -> Metrics {
        match self {
            Self::Xs => Metrics {
                size: 24.0,
                line_height: 32.0,
            },
            Self::Sm => Metrics {
                size: 30.0,
                line_height: 38.0,
            },
            Self::Md => Metrics {
                size: 36.0,
                line_height: 44.0,
            },
            Self::Lg => Metrics {
                size: 48.0,
                line_height: 60.0,
            },
            Self::Xl => Metrics {
                size: 60.0,
                line_height: 72.0,
            },
            Self::Xxl => Metrics {
                size: 72.0,
                line_height: 90.0,
            },
        }
    }
}

/// A complete type style: size, line height, weight and slant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextStyle {
    /// Font size in logical pixels.
    pub size: f32,
    /// Line height in logical pixels.
    pub line_height: f32,
    /// Font weight.
    pub weight: Weight,
    /// Upright or italic.
    pub slant: Style,
}

impl TextStyle {
    /// A body text style.
    #[must_use]
    pub const fn text(size: TextSize, weight: Weight) -> Self {
        let Metrics { size, line_height } = size.metrics();
        Self {
            size,
            line_height,
            weight,
            slant: Style::Normal,
        }
    }

    /// A display (heading) style.
    #[must_use]
    pub const fn display(size: DisplaySize, weight: Weight) -> Self {
        let Metrics { size, line_height } = size.metrics();
        Self {
            size,
            line_height,
            weight,
            slant: Style::Normal,
        }
    }

    /// The same style with an italic slant (drawn with
    /// `FONT_INTER_ITALIC`).
    #[must_use]
    pub const fn italic(mut self) -> Self {
        self.slant = Style::Italic;
        self
    }

    /// The same style at `size`, with the line height the kit's scale gives
    /// that size.
    ///
    /// Between two steps of [`TextSize`] and [`DisplaySize`] the line height
    /// is interpolated, and beyond either end it keeps that end's ratio; it
    /// is then rounded to a whole pixel for the reason the scale authors
    /// whole pixels. So a size the scale names gets exactly the line height
    /// the scale gives it, and a size at rest between two steps still sits
    /// on a whole-pixel line box. A size that is *moving* wants
    /// [`resized_exact`](Self::resized_exact) instead.
    ///
    /// A style whose line height is off the scale keeps its distance from
    /// it, which is what makes `style.resized(style.size) == style`.
    #[must_use]
    pub fn resized(self, size: f32) -> Self {
        if size == self.size || !size.is_finite() || size <= 0.0 {
            return self;
        }

        let exact = self.resized_exact(size);

        Self {
            line_height: exact.line_height.round().max(1.0),
            ..exact
        }
    }

    /// [`resized`](Self::resized) without rounding the line height to a
    /// whole pixel.
    ///
    /// For a size in motion. Rounded, a line box grows a pixel at a time:
    /// between two sizes a few frames apart it stands still and then jumps,
    /// and everything laid out after it jumps with it, which reads as an
    /// animation running at a fraction of the frame rate. Unrounded, it grows
    /// with the size, frame by frame.
    ///
    /// On a step of the scale the two agree exactly, so a size that comes to
    /// rest there can switch to `resized` without a visible change.
    #[must_use]
    pub fn resized_exact(self, size: f32) -> Self {
        if size == self.size || !size.is_finite() || size <= 0.0 {
            return self;
        }

        let offset = self.line_height - scale_line_height(self.size);

        Self {
            size,
            line_height: (scale_line_height(size) + offset).max(1.0),
            ..self
        }
    }

    /// The `iced::Font` for this style (family [`FAMILY`]).
    #[must_use]
    pub const fn font(self) -> Font {
        Font {
            family: Family::Name(FAMILY),
            weight: self.weight,
            stretch: Stretch::Normal,
            style: self.slant,
        }
    }

    /// The line height as iced expects it.
    #[must_use]
    pub const fn line_height(self) -> LineHeight {
        LineHeight::Absolute(Pixels(self.line_height))
    }

    /// Applies this style to a text widget.
    ///
    /// The shaping is always [`Shaping::Advanced`]. iced's default,
    /// `Shaping::Auto`, drops to `Shaping::Basic` for ASCII, and the basic
    /// shaper reads advances from the font's *default* instance and skips
    /// `kern`. The kit ships one variable face per family, so that would set
    /// every weight on Regular's spacing, unkerned, however heavy the glyphs
    /// are drawn.
    #[must_use]
    pub fn apply<'a, Theme, Renderer>(
        self,
        text: Text<'a, Theme, Renderer>,
    ) -> Text<'a, Theme, Renderer>
    where
        Theme: iced::widget::text::Catalog + 'a,
        Renderer: text::Renderer<Font = Font>,
    {
        text.font(self.font())
            .size(self.size)
            .line_height(self.line_height())
            .shaping(Shaping::Advanced)
    }
}

/// Every step of the scale, body sizes then display sizes, as
/// `(size, line height)`: in ascending order, since the display steps start
/// above the largest body step.
const SCALE: [(f32, f32); 11] = {
    const fn step(Metrics { size, line_height }: Metrics) -> (f32, f32) {
        (size, line_height)
    }

    [
        step(TextSize::Xs.metrics()),
        step(TextSize::Sm.metrics()),
        step(TextSize::Md.metrics()),
        step(TextSize::Lg.metrics()),
        step(TextSize::Xl.metrics()),
        step(DisplaySize::Xs.metrics()),
        step(DisplaySize::Sm.metrics()),
        step(DisplaySize::Md.metrics()),
        step(DisplaySize::Lg.metrics()),
        step(DisplaySize::Xl.metrics()),
        step(DisplaySize::Xxl.metrics()),
    ]
};

/// The line height the scale gives `size`, before rounding: interpolated
/// between the two steps around it, or at the ratio of the nearest end.
fn scale_line_height(size: f32) -> f32 {
    let (first, last) = (SCALE[0], SCALE[SCALE.len() - 1]);

    if size <= first.0 {
        return size * first.1 / first.0;
    }

    if size >= last.0 {
        return size * last.1 / last.0;
    }

    SCALE
        .windows(2)
        .find(|pair| size <= pair[1].0)
        .map_or(size * last.1 / last.0, |pair| {
            let ((below, low), (above, high)) = (pair[0], pair[1]);

            (size - below).mul_add((high - low) / (above - below), low)
        })
}

/// A text widget in `style`.
#[must_use]
pub fn styled_text<'a, Theme, Renderer>(
    content: impl text::IntoFragment<'a>,
    style: TextStyle,
) -> Text<'a, Theme, Renderer>
where
    Theme: iced::widget::text::Catalog + 'a,
    Renderer: text::Renderer<Font = Font>,
{
    style.apply(iced::widget::text(content))
}

/// The named type roles a theme is built from.
///
/// The widget tokens ([`ButtonTheme::label`](crate::theme::ButtonTheme::label),
/// [`InputTheme::text_style`](crate::theme::InputTheme::text_style), …) are
/// copied from these when a [`Theme`](crate::theme::Theme) is constructed;
/// change a widget token to override one place, or build a theme from
/// [`Theme::light`](crate::theme::Theme::light) to change them all.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TypographyTheme {
    /// Running text and typed input.
    pub body: TextStyle,
    /// Body size with a medium weight: error messages, emphasised text.
    pub emphasis: TextStyle,
    /// Captions above controls and button labels.
    pub label: TextStyle,
    /// Hints below controls.
    pub caption: TextStyle,
    /// Card headers.
    pub heading: TextStyle,
}

impl TypographyTheme {
    /// The Luminate scale.
    pub const DEFAULT: Self = Self {
        body: TextStyle::text(TextSize::Md, Weight::Normal),
        emphasis: TextStyle::text(TextSize::Md, Weight::Medium),
        label: TextStyle::text(TextSize::Sm, Weight::Medium),
        caption: TextStyle::text(TextSize::Sm, Weight::Normal),
        heading: TextStyle::text(TextSize::Lg, Weight::Semibold),
    };
}

impl Default for TypographyTheme {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_style() -> Vec<TextStyle> {
        let text = [
            TextSize::Xs,
            TextSize::Sm,
            TextSize::Md,
            TextSize::Lg,
            TextSize::Xl,
        ]
        .into_iter()
        .map(|size| TextStyle::text(size, Weight::Normal));
        let display = [
            DisplaySize::Xs,
            DisplaySize::Sm,
            DisplaySize::Md,
            DisplaySize::Lg,
            DisplaySize::Xl,
            DisplaySize::Xxl,
        ]
        .into_iter()
        .map(|size| TextStyle::display(size, Weight::Normal));

        text.chain(display).collect()
    }

    /// A fractional line height puts the baseline on a subpixel boundary,
    /// which drops the text a pixel and softens it. Every line box the kit
    /// produces is a whole number of pixels tall.
    #[test]
    fn every_line_height_is_a_whole_pixel() {
        for style in every_style() {
            assert_eq!(
                style.line_height,
                style.line_height.trunc(),
                "{} px has a fractional line height {}",
                style.size,
                style.line_height
            );
        }
    }

    #[test]
    fn sizes_and_line_heights_follow_the_scale() {
        let label = TypographyTheme::DEFAULT.label;
        assert_eq!((label.size, label.line_height), (14.0, 20.0));
        assert_eq!(label.weight, Weight::Medium);

        let body = TypographyTheme::DEFAULT.body;
        assert_eq!((body.size, body.line_height), (16.0, 24.0));

        let heading = TypographyTheme::DEFAULT.heading;
        assert_eq!((heading.size, heading.line_height), (18.0, 28.0));

        let h = TextStyle::display(DisplaySize::Xxl, Weight::Bold);
        assert_eq!((h.size, h.line_height), (72.0, 90.0));
        assert_eq!(h.font().weight, Weight::Bold);
        assert_eq!(h.line_height(), LineHeight::Absolute(Pixels(90.0)));
    }

    /// Resizing onto a step of the scale lands on that step exactly, line
    /// height included: an animated size that settles there must match the
    /// style the scale would have built.
    #[test]
    fn resizing_onto_a_step_gives_its_line_height() {
        let from = TextStyle::text(TextSize::Sm, Weight::Medium);

        for style in every_style() {
            let resized = from.resized(style.size);

            assert_eq!(
                (resized.size, resized.line_height),
                (style.size, style.line_height),
                "{} px",
                style.size
            );
            assert_eq!(resized.weight, Weight::Medium, "only the metrics change");
        }
    }

    #[test]
    fn resizing_between_steps_keeps_a_whole_pixel_line_box() {
        let body = TextStyle::text(TextSize::Md, Weight::Normal);

        for tenth in 60..=1000 {
            let resized = body.resized(tenth as f32 / 10.0);

            assert_eq!(
                resized.line_height,
                resized.line_height.trunc(),
                "{} px has a fractional line height",
                resized.size
            );
            assert!(resized.line_height >= resized.size, "{} px", resized.size);
        }

        // 17 px sits halfway between 16/24 and 18/28.
        assert_eq!(body.resized(17.0).line_height, 26.0);
    }

    #[test]
    fn resizing_to_its_own_size_is_the_identity() {
        let custom = TextStyle {
            line_height: 22.0,
            ..TextStyle::text(TextSize::Md, Weight::Normal)
        };

        assert_eq!(custom.resized(16.0), custom);
        assert_eq!(custom.resized(f32::NAN), custom);
        assert_eq!(custom.resized(0.0), custom);
        assert_eq!(
            custom.resized(18.0).line_height,
            26.0,
            "a line height off the scale keeps its distance from it"
        );
    }

    /// A size that comes to rest on a step of the scale must be able to
    /// switch from the exact line box to the rounded one without a visible
    /// change.
    #[test]
    fn exact_and_rounded_resizing_agree_on_every_step() {
        let from = TextStyle::text(TextSize::Sm, Weight::Medium);

        for style in every_style() {
            assert_eq!(
                from.resized_exact(style.size),
                from.resized(style.size),
                "{} px",
                style.size
            );
        }
    }

    #[test]
    fn exact_resizing_keeps_the_fraction_of_a_pixel() {
        let body = TextStyle::text(TextSize::Md, Weight::Normal);

        // 16/24 and 18/28: a quarter of the way is half a pixel of line box.
        assert_eq!(body.resized_exact(16.25).line_height, 24.5);
        assert_eq!(body.resized(16.25).line_height, 25.0);
    }

    /// The point of the exact variant: an animated size moves its line box a
    /// little on every frame, never a whole pixel after several still ones.
    #[test]
    fn exact_resizing_grows_the_line_box_continuously() {
        let body = TextStyle::text(TextSize::Md, Weight::Normal);
        let mut previous = body.resized_exact(16.0).line_height;

        for hundredth in 1601..=2000 {
            let line_height = body.resized_exact(hundredth as f32 / 100.0).line_height;
            let grew = line_height - previous;

            assert!(
                (0.0..0.05).contains(&grew),
                "{} px: the line box grew by {grew}",
                hundredth as f32 / 100.0
            );
            previous = line_height;
        }
    }

    #[test]
    fn exact_resizing_to_its_own_size_is_the_identity() {
        let custom = TextStyle {
            line_height: 22.5,
            ..TextStyle::text(TextSize::Md, Weight::Normal)
        };

        assert_eq!(custom.resized_exact(16.0), custom);
        assert_eq!(custom.resized_exact(f32::NAN), custom);
        assert_eq!(custom.resized_exact(-1.0), custom);
    }

    #[test]
    fn italic_changes_only_the_slant() {
        let upright = TextStyle::text(TextSize::Md, Weight::Normal);
        let italic = upright.italic();
        assert_eq!(italic.font().style, Style::Italic);
        assert_eq!(upright.font().style, Style::Normal);
        assert_eq!(italic.font().family, FONT.family);
        assert_eq!(
            (italic.size, italic.line_height, italic.weight),
            (upright.size, upright.line_height, upright.weight)
        );
    }

    #[test]
    fn the_default_font_is_the_family_upright() {
        assert_eq!(FONT.family, Family::Name(FAMILY));
        assert_eq!(FONT, TextStyle::text(TextSize::Md, Weight::Normal).font());
    }

    /// Reads `OS/2.usWeightClass` back out of an sfnt, the same way the text
    /// stack's parser does.
    #[cfg(feature = "bundled-font")]
    fn declared_weight(font: &[u8]) -> u16 {
        let count = u16::from_be_bytes(font[4..6].try_into().unwrap()) as usize;
        let record = font[12..12 + count * 16]
            .as_chunks::<16>()
            .0
            .iter()
            .find(|record| record[..4] == *b"OS/2")
            .expect("the bundled faces have an OS/2 table");
        let table = u32::from_be_bytes(record[8..12].try_into().unwrap()) as usize;

        u16::from_be_bytes(font[table + 4..table + 6].try_into().unwrap())
    }

    #[cfg(feature = "bundled-font")]
    #[test]
    fn the_bundled_faces_declare_400() {
        assert_eq!(declared_weight(FONT_INTER), 400);
        assert_eq!(declared_weight(FONT_INTER_ITALIC), 400);
    }

    /// Every entry, declared weights included, reads the bytes embedded in
    /// the binary: two sources and no copies.
    #[cfg(feature = "bundled-font")]
    #[test]
    fn declared_faces_share_the_bundled_bytes() {
        let mut db = fontdb::Database::new();
        declare_faces(&mut db);

        assert_eq!(db.len(), 2 * (1 + DECLARED_WEIGHTS.len()));

        let mut sources: Vec<*const u8> = db
            .faces()
            .map(|face| match &face.source {
                fontdb::Source::Binary(data) => AsRef::<[u8]>::as_ref(&**data).as_ptr(),
                _ => panic!("{} is not an in-memory face", face.post_script_name),
            })
            .collect();
        sources.sort();
        sources.dedup();

        let mut bundled = vec![FONT_INTER.as_ptr(), FONT_INTER_ITALIC.as_ptr()];
        bundled.sort();
        assert_eq!(sources, bundled);
    }

    #[cfg(feature = "bundled-font")]
    #[test]
    fn both_faces_are_truetype() {
        // 0x00010000 is the TrueType sfnt version.
        assert_eq!(&FONT_INTER[..4], &[0, 1, 0, 0]);
        assert_eq!(&FONT_INTER_ITALIC[..4], &[0, 1, 0, 0]);
    }
}
