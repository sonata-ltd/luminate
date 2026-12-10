//! CSS Color 4 colour spaces, interpolation, conversion, and gamut mapping:
//! §13 (interpolation, missing components, premultiplication, hue fix-up)
//! and §14.2 (gamut mapping, the Ray Trace method).
//!
//! Shared by gradients, filters, and future CSS colour-bearing features.
//!
//! Two halves, kept apart on purpose:
//!
//! * Preparation, on the CPU in `f64`: a colour converted into the
//!   interpolation space, missing components carried forward and filled,
//!   hues fixed up, premultiplied. Done once per colour pair, not per pixel.
//! * Per-sample decoding, in `f32` ([`Decoder`]): an interpolated,
//!   premultiplied colour of the interpolation space to the destination's
//!   linear RGB, gamut mapped, encoded and premultiplied for storage. The
//!   GPU shader (`iced_texture_cache`'s `gradient.wgsl`) mirrors this code
//!   operation for operation; the two are tested against an independent
//!   `f64` reference, not against each other.
//!
//! The destination is sRGB: both of iced's backends store 8-bit sRGB.

// Colour arithmetic keeps the CSS sample code's names (`r`, `g`, `b`, `h`,
// `s`, `l`, …), and the `f32` half spells out `min`/`max` and `0.5·(a + b)`
// as the shader does: replacing them by `clamp` or `midpoint` would change
// the operations, and the two must compute alike.
#![allow(
    clippy::many_single_char_names,
    clippy::manual_clamp,
    clippy::manual_midpoint
)]

/// A colour space a stop's colour can be given in (CSS Color 4
/// `<color-space>`), and that a gradient can interpolate in.
///
/// Component conventions follow the CSS functions: RGB spaces and XYZ are
/// in `0..=1` (out-of-range values are kept), `lab`/`lch` lightness in
/// `0..=100`, `oklab`/`oklch` lightness in `0..=1`, `hsl` saturation and
/// lightness and `hwb` whiteness and blackness in `0..=100`, hues in
/// degrees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColorSpace {
    /// Gamma-encoded sRGB.
    Srgb,
    /// Linear-light sRGB.
    SrgbLinear,
    /// Display P3, gamma-encoded.
    DisplayP3,
    /// Display P3, linear light.
    DisplayP3Linear,
    /// Adobe RGB (1998) compatible.
    A98Rgb,
    /// `ProPhoto` RGB (D50).
    ProphotoRgb,
    /// ITU-R BT.2020.
    Rec2020,
    /// CIE Lab (D50).
    Lab,
    /// CIE LCH (D50): lightness, chroma, hue.
    Lch,
    /// Oklab.
    Oklab,
    /// Oklch: lightness, chroma, hue.
    Oklch,
    /// HSL over sRGB: hue, saturation, lightness.
    Hsl,
    /// HWB over sRGB: hue, whiteness, blackness.
    Hwb,
    /// CIE XYZ relative to D50.
    XyzD50,
    /// CIE XYZ relative to D65 (CSS `xyz` and `xyz-d65`).
    XyzD65,
}

/// A rectangular interpolation space (CSS `<rectangular-color-space>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RectangularSpace {
    /// Gamma-encoded sRGB.
    Srgb,
    /// Linear-light sRGB.
    SrgbLinear,
    /// Display P3.
    DisplayP3,
    /// Display P3, linear light.
    DisplayP3Linear,
    /// Adobe RGB (1998) compatible.
    A98Rgb,
    /// `ProPhoto` RGB.
    ProphotoRgb,
    /// BT.2020.
    Rec2020,
    /// CIE Lab.
    Lab,
    /// Oklab: CSS's default interpolation space.
    Oklab,
    /// XYZ (D50).
    XyzD50,
    /// XYZ (D65).
    XyzD65,
}

/// A polar interpolation space (CSS `<polar-color-space>`), whose hue is
/// interpolated by a [`HueMethod`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PolarSpace {
    /// HSL.
    Hsl,
    /// HWB.
    Hwb,
    /// CIE LCH.
    Lch,
    /// Oklch.
    Oklch,
}

/// How hues are interpolated in a polar space (CSS Color 4 §13.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HueMethod {
    /// The shorter arc (the default).
    #[default]
    Shorter,
    /// The longer arc; equal hues make a whole turn.
    Longer,
    /// Always increasing.
    Increasing,
    /// Always decreasing.
    Decreasing,
}

/// CSS `<color-interpolation-method>`, or the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Interpolation {
    /// CSS's default: gamma-encoded sRGB when every stop is a legacy sRGB
    /// colour (as every `iced::Color` is), Oklab otherwise.
    #[default]
    Default,
    /// `in <rectangular-color-space>`.
    Rectangular(RectangularSpace),
    /// `in <polar-color-space> <hue-interpolation-method>`.
    Polar(PolarSpace, HueMethod),
}

impl From<RectangularSpace> for ColorSpace {
    fn from(space: RectangularSpace) -> Self {
        match space {
            RectangularSpace::Srgb => Self::Srgb,
            RectangularSpace::SrgbLinear => Self::SrgbLinear,
            RectangularSpace::DisplayP3 => Self::DisplayP3,
            RectangularSpace::DisplayP3Linear => Self::DisplayP3Linear,
            RectangularSpace::A98Rgb => Self::A98Rgb,
            RectangularSpace::ProphotoRgb => Self::ProphotoRgb,
            RectangularSpace::Rec2020 => Self::Rec2020,
            RectangularSpace::Lab => Self::Lab,
            RectangularSpace::Oklab => Self::Oklab,
            RectangularSpace::XyzD50 => Self::XyzD50,
            RectangularSpace::XyzD65 => Self::XyzD65,
        }
    }
}

impl From<PolarSpace> for ColorSpace {
    fn from(space: PolarSpace) -> Self {
        match space {
            PolarSpace::Hsl => Self::Hsl,
            PolarSpace::Hwb => Self::Hwb,
            PolarSpace::Lch => Self::Lch,
            PolarSpace::Oklch => Self::Oklch,
        }
    }
}

/// One component of a colour: a number, or CSS's `none`.
///
/// A missing component is not an invalid one: it is carried forward and
/// filled from the other colour when interpolating (CSS Color 4 §13.4).
/// Non-finite numbers are invalid, and refused by [`StopColor::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Component {
    /// A number.
    Value(f32),
    /// `none`.
    Missing,
}

impl Component {
    fn value_or_zero(self) -> f64 {
        match self {
            Self::Value(v) => f64::from(v),
            Self::Missing => 0.0,
        }
    }

    /// Whether two components are bitwise identical (an equivalence relation
    /// suitable for cache keys; `0.0` and `-0.0` differ).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Value(a), Self::Value(b)) => a.to_bits() == b.to_bits(),
            (Self::Missing, Self::Missing) => true,
            _ => false,
        }
    }

    /// Feeds this component's variant and bits to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: std::hash::Hasher>(&self, state: &mut H) {
        use std::hash::Hash as _;
        match *self {
            Self::Value(v) => {
                0_u8.hash(state);
                v.to_bits().hash(state);
            }
            Self::Missing => {
                1_u8.hash(state);
            }
        }
    }
}

impl From<f32> for Component {
    fn from(value: f32) -> Self {
        Self::Value(value)
    }
}

/// Invalid input: a non-finite number, an empty `min()`, a negative size, a
/// list that is too long. See the variants' uses for where each arises.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Invalid {
    /// A number that is not finite.
    NotFinite,
    /// A length that must not be negative was.
    Negative,
    /// More items than a gradient can hold (see [`crate::gradient::MAX_ITEMS`]).
    TooManyItems,
    /// A gradient needs at least one colour stop.
    NoStops,
    /// A legacy colour was asked for in a space with no legacy syntax.
    NotLegacy,
}

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotFinite => "a number is not finite",
            Self::Negative => "a length is negative",
            Self::TooManyItems => "too many stops and hints",
            Self::NoStops => "no colour stops",
            Self::NotLegacy => "the space has no legacy syntax",
        })
    }
}

impl std::error::Error for Invalid {}

/// A gradient stop's colour, in any [`ColorSpace`], with missing
/// components.
///
/// Construction applies CSS Color 4's parse-time clamping and nothing
/// more: alpha to `0..=1`; Lab/LCH lightness to `0..=100`, Oklab/Oklch
/// lightness to `0..=1`, LCH/Oklch chroma and HSL saturation to at least
/// 0; legacy `rgb()` channels to `0..=1`. Every other value, out of gamut
/// or not, is kept as given and interpolated as-is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StopColor {
    space: ColorSpace,
    components: [Component; 3],
    alpha: Component,
    legacy: bool,
}

impl StopColor {
    /// A colour of `space`.
    ///
    /// # Errors
    /// [`Invalid::NotFinite`] when a component is not finite.
    pub fn new(
        space: ColorSpace,
        components: [Component; 3],
        alpha: Component,
    ) -> Result<Self, Invalid> {
        Self::make(space, components, alpha, false)
    }

    /// A colour of CSS's legacy syntaxes (`rgb()`, hex, named colours,
    /// `hsl()`), which interpolates in sRGB by default.
    ///
    /// # Errors
    /// [`Invalid::NotLegacy`] for a space other than [`ColorSpace::Srgb`]
    /// or [`ColorSpace::Hsl`]; [`Invalid::NotFinite`] for a non-finite
    /// component.
    pub fn legacy(
        space: ColorSpace,
        components: [Component; 3],
        alpha: Component,
    ) -> Result<Self, Invalid> {
        if !matches!(space, ColorSpace::Srgb | ColorSpace::Hsl) {
            return Err(Invalid::NotLegacy);
        }
        Self::make(space, components, alpha, true)
    }

    fn from_finite(space: ColorSpace, components: [f32; 3], alpha: f32) -> Self {
        let channel = |v: f32| Component::Value(if v.is_finite() { v } else { 0.0 });
        Self::make(space, components.map(channel), channel(alpha), false).expect("finite channels")
    }

    /// An opaque CSS `color(srgb r g b)` colour (non-legacy; out-of-gamut
    /// values are kept, and non-finite channels become `0.0`).
    ///
    /// For legacy `rgb()` colours (which clamp channels to `0..=1` and
    /// interpolate in sRGB by default), use [`StopColor::from`] with
    /// [`iced_core::Color`] or [`StopColor::legacy`].
    #[must_use]
    pub fn srgb(r: f32, g: f32, b: f32) -> Self {
        Self::from_finite(ColorSpace::Srgb, [r, g, b], 1.0)
    }

    /// A CSS `color(srgb r g b / a)` colour (non-legacy; `a` clamped to
    /// `0..=1`, non-finite channels become `0.0`).
    #[must_use]
    pub fn srgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self::from_finite(ColorSpace::Srgb, [r, g, b], a)
    }

    /// An opaque CSS `oklch(l c h)` colour (`l` in `0..=1`, `c >= 0`, `h` in
    /// degrees; non-finite values become `0.0`).
    #[must_use]
    pub fn oklch(l: f32, c: f32, h: f32) -> Self {
        Self::from_finite(ColorSpace::Oklch, [l, c, h], 1.0)
    }

    /// An opaque CSS `oklab(l a b)` colour (`l` in `0..=1`; non-finite values
    /// become `0.0`).
    #[must_use]
    pub fn oklab(l: f32, a: f32, b: f32) -> Self {
        Self::from_finite(ColorSpace::Oklab, [l, a, b], 1.0)
    }

    /// An opaque CSS `hsl(h s l)` colour (`h` in degrees, `s` and `l` in
    /// `0..=100`; non-finite values become `0.0`).
    #[must_use]
    pub fn hsl(h: f32, s: f32, l: f32) -> Self {
        Self::from_finite(ColorSpace::Hsl, [h, s, l], 1.0)
    }

    /// An opaque CSS `color(display-p3 r g b)` colour (channels typically in
    /// `0..=1`, out-of-gamut values kept; non-finite values become `0.0`).
    #[must_use]
    pub fn display_p3(r: f32, g: f32, b: f32) -> Self {
        Self::from_finite(ColorSpace::DisplayP3, [r, g, b], 1.0)
    }

    /// The same colour with alpha replaced by `alpha` (clamped to `0..=1`;
    /// non-finite becomes `0.0`).
    #[must_use]
    pub fn with_alpha(mut self, alpha: f32) -> Self {
        let a = if alpha.is_finite() {
            alpha.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.alpha = Component::Value(a);
        self
    }

    /// Whether two stop colours are bitwise identical in every field (suitable
    /// for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.space == other.space
            && self.legacy == other.legacy
            && self.alpha.exact_eq(&other.alpha)
            && self
                .components
                .iter()
                .zip(&other.components)
                .all(|(a, b)| a.exact_eq(b))
    }

    /// Feeds every field's bits to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: std::hash::Hasher>(&self, state: &mut H) {
        use std::hash::Hash as _;
        self.space.hash(state);
        self.legacy.hash(state);
        for component in self.components {
            component.hash_exact(state);
        }
        self.alpha.hash_exact(state);
    }

    fn make(
        space: ColorSpace,
        mut components: [Component; 3],
        alpha: Component,
        legacy: bool,
    ) -> Result<Self, Invalid> {
        let finite = |c: Component| match c {
            Component::Value(v) => v.is_finite(),
            Component::Missing => true,
        };
        if !components.iter().copied().all(finite) || !finite(alpha) {
            return Err(Invalid::NotFinite);
        }
        let clamp = |c: &mut Component, low: f32, high: f32| {
            if let Component::Value(v) = c {
                *v = v.clamp(low, high);
            }
        };
        match space {
            ColorSpace::Lab => clamp(&mut components[0], 0.0, 100.0),
            ColorSpace::Lch => {
                clamp(&mut components[0], 0.0, 100.0);
                clamp(&mut components[1], 0.0, f32::INFINITY);
            }
            ColorSpace::Oklab => clamp(&mut components[0], 0.0, 1.0),
            ColorSpace::Oklch => {
                clamp(&mut components[0], 0.0, 1.0);
                clamp(&mut components[1], 0.0, f32::INFINITY);
            }
            ColorSpace::Hsl => clamp(&mut components[1], 0.0, f32::INFINITY),
            ColorSpace::Srgb if legacy => {
                for c in &mut components {
                    clamp(c, 0.0, 1.0);
                }
            }
            _ => {}
        }
        let mut alpha = alpha;
        clamp(&mut alpha, 0.0, 1.0);
        Ok(Self {
            space,
            components,
            alpha,
            legacy,
        })
    }

    /// The space it is given in.
    #[must_use]
    pub fn space(&self) -> ColorSpace {
        self.space
    }

    /// Its three components, in the space's order.
    #[must_use]
    pub fn components(&self) -> [Component; 3] {
        self.components
    }

    /// Its alpha.
    #[must_use]
    pub fn alpha(&self) -> Component {
        self.alpha
    }

    /// Whether it is a legacy sRGB colour (see [`legacy`](Self::legacy)).
    #[must_use]
    pub fn is_legacy(&self) -> bool {
        self.legacy
    }
}

impl From<iced_core::Color> for StopColor {
    /// A legacy sRGB colour (CSS `rgb()`), channels clamped to `0..=1`. A
    /// non-finite channel becomes `0` (an `iced::Color` has no `none`);
    /// [`StopColor::legacy`] reports it instead.
    fn from(color: iced_core::Color) -> Self {
        let channel = |v: f32| Component::Value(if v.is_finite() { v } else { 0.0 });
        Self::make(
            ColorSpace::Srgb,
            [channel(color.r), channel(color.g), channel(color.b)],
            channel(color.a),
            true,
        )
        .expect("finite channels")
    }
}

// ---------------------------------------------------------------------------
// f64 conversions (CSS Color 4 §19 sample code)
// ---------------------------------------------------------------------------

type M3 = [[f64; 3]; 3];

fn mul(m: &M3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mul_m(a: &M3, b: &M3) -> M3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

pub(crate) const SRGB_TO_XYZ: M3 = [
    [
        506_752.0 / 1_228_815.0,
        87_881.0 / 245_763.0,
        12_673.0 / 70_218.0,
    ],
    [
        87_098.0 / 409_605.0,
        175_762.0 / 245_763.0,
        12_673.0 / 175_545.0,
    ],
    [
        7_918.0 / 409_605.0,
        87_881.0 / 737_289.0,
        1_001_167.0 / 1_053_270.0,
    ],
];
pub(crate) const XYZ_TO_SRGB: M3 = [
    [12_831.0 / 3_959.0, -329.0 / 214.0, -1_974.0 / 3_959.0],
    [
        -851_781.0 / 878_810.0,
        1_648_619.0 / 878_810.0,
        36_519.0 / 878_810.0,
    ],
    [705.0 / 12_673.0, -2_585.0 / 12_673.0, 705.0 / 667.0],
];
const P3_TO_XYZ: M3 = [
    [
        608_311.0 / 1_250_200.0,
        189_793.0 / 714_400.0,
        198_249.0 / 1_000_160.0,
    ],
    [
        35_783.0 / 156_275.0,
        247_089.0 / 357_200.0,
        198_249.0 / 2_500_400.0,
    ],
    [0.0, 32_229.0 / 714_400.0, 5_220_557.0 / 5_000_800.0],
];
const XYZ_TO_P3: M3 = [
    [
        446_124.0 / 178_915.0,
        -333_277.0 / 357_830.0,
        -72_051.0 / 178_915.0,
    ],
    [-14_852.0 / 17_905.0, 63_121.0 / 35_810.0, 423.0 / 17_905.0],
    [
        11_844.0 / 330_415.0,
        -50_337.0 / 660_830.0,
        316_169.0 / 330_415.0,
    ],
];
const PROPHOTO_TO_XYZ_D50: M3 = [
    [
        0.797_766_644_900_642_3,
        0.135_181_297_400_533_08,
        0.031_347_734_128_392_2,
    ],
    [
        0.288_074_828_819_401_3,
        0.711_835_234_241_873,
        0.000_089_936_938_725_64,
    ],
    [0.0, 0.0, 0.825_104_602_510_460_2],
];
const XYZ_D50_TO_PROPHOTO: M3 = [
    [
        1.345_786_881_647_158_3,
        -0.255_572_087_379_794_64,
        -0.051_101_864_975_545_26,
    ],
    [
        -0.544_630_705_124_901_9,
        1.508_247_742_845_146_8,
        0.020_527_447_436_421_39,
    ],
    [0.0, 0.0, 1.211_967_545_638_945_2],
];
const A98_TO_XYZ: M3 = [
    [
        573_536.0 / 994_567.0,
        263_643.0 / 1_420_810.0,
        187_206.0 / 994_567.0,
    ],
    [
        591_459.0 / 1_989_134.0,
        6_239_551.0 / 9_945_670.0,
        374_412.0 / 4_972_835.0,
    ],
    [
        53_769.0 / 1_989_134.0,
        351_524.0 / 4_972_835.0,
        4_929_758.0 / 4_972_835.0,
    ],
];
const XYZ_TO_A98: M3 = [
    [
        1_829_569.0 / 896_150.0,
        -506_331.0 / 896_150.0,
        -308_931.0 / 896_150.0,
    ],
    [
        -851_781.0 / 878_810.0,
        1_648_619.0 / 878_810.0,
        36_519.0 / 878_810.0,
    ],
    [
        16_779.0 / 1_248_040.0,
        -147_721.0 / 1_248_040.0,
        1_266_979.0 / 1_248_040.0,
    ],
];
const REC2020_TO_XYZ: M3 = [
    [
        63_426_534.0 / 99_577_255.0,
        20_160_776.0 / 139_408_157.0,
        47_086_771.0 / 278_816_314.0,
    ],
    [
        26_158_966.0 / 99_577_255.0,
        472_592_308.0 / 697_040_785.0,
        8_267_143.0 / 139_408_157.0,
    ],
    [
        0.0,
        19_567_812.0 / 697_040_785.0,
        295_819_943.0 / 278_816_314.0,
    ],
];
const XYZ_TO_REC2020: M3 = [
    [
        30_757_411.0 / 17_917_100.0,
        -6_372_589.0 / 17_917_100.0,
        -4_539_589.0 / 17_917_100.0,
    ],
    [
        -19_765_991.0 / 29_648_200.0,
        47_925_759.0 / 29_648_200.0,
        467_509.0 / 29_648_200.0,
    ],
    [
        792_561.0 / 44_930_125.0,
        -1_921_689.0 / 44_930_125.0,
        42_328_811.0 / 44_930_125.0,
    ],
];
const D65_TO_D50: M3 = [
    [
        1.047_929_792_544_996_9,
        0.022_946_870_601_609_652,
        -0.050_192_266_289_205_24,
    ],
    [
        0.029_627_808_770_055_99,
        0.990_434_426_753_879_9,
        -0.017_073_799_063_418_826,
    ],
    [
        -0.009_243_040_646_204_504,
        0.015_055_191_490_298_152,
        0.751_874_281_428_137_1,
    ],
];
const D50_TO_D65: M3 = [
    [
        0.955_473_421_488_075,
        -0.023_098_454_948_764_71,
        0.063_259_243_200_570_72,
    ],
    [
        -0.028_369_709_333_863_7,
        1.009_995_398_081_304_1,
        0.021_041_441_191_917_323,
    ],
    [
        0.012_314_014_864_481_998,
        -0.020_507_649_298_898_964,
        1.330_365_926_242_124,
    ],
];
pub(crate) const XYZ_TO_LMS: M3 = [
    [
        0.819_022_437_996_703,
        0.361_906_260_052_890_4,
        -0.128_873_781_520_987_9,
    ],
    [
        0.032_983_653_932_388_5,
        0.929_286_861_586_343_4,
        0.036_144_666_350_642_4,
    ],
    [
        0.048_177_189_359_624_2,
        0.264_239_531_752_730_8,
        0.633_547_828_469_430_9,
    ],
];
pub(crate) const LMS_TO_OKLAB: M3 = [
    [
        0.210_454_268_309_314,
        0.793_617_774_702_305_4,
        -0.004_072_043_011_619_3,
    ],
    [
        1.977_998_532_431_168_4,
        -2.428_592_242_048_58,
        0.450_593_709_617_411,
    ],
    [
        0.025_904_042_465_547_8,
        0.782_771_712_457_529_6,
        -0.808_675_754_923_077_4,
    ],
];
pub(crate) const LMS_TO_XYZ: M3 = [
    [
        1.226_879_875_845_924_3,
        -0.557_814_994_460_217_1,
        0.281_391_045_665_964_7,
    ],
    [
        -0.040_575_745_214_800_8,
        1.112_286_803_280_317,
        -0.071_711_058_065_516_4,
    ],
    [
        -0.076_372_936_674_660_1,
        -0.421_493_332_402_243_2,
        1.586_924_019_836_781_6,
    ],
];
pub(crate) const OKLAB_TO_LMS: M3 = [
    [1.0, 0.396_337_777_376_174_9, 0.215_803_757_309_913_6],
    [1.0, -0.105_561_345_815_658_6, -0.063_854_172_825_813_3],
    [1.0, -0.089_484_177_529_811_9, -1.291_485_548_019_409_2],
];
const D50_WHITE: [f64; 3] = [0.3457 / 0.3585, 1.0, (1.0 - 0.3457 - 0.3585) / 0.3585];

fn sign_pow(v: f64, e: f64) -> f64 {
    v.signum() * v.abs().powf(e)
}

pub(crate) fn srgb_to_linear(v: f64) -> f64 {
    if v.abs() <= 0.040_45 {
        v / 12.92
    } else {
        v.signum() * ((v.abs() + 0.055) / 1.055).powf(2.4)
    }
}

pub(crate) fn linear_to_srgb(v: f64) -> f64 {
    if v.abs() > 0.003_130_8 {
        v.signum() * (1.055 * v.abs().powf(1.0 / 2.4) - 0.055)
    } else {
        12.92 * v
    }
}

fn hsl_to_srgb(h: f64, s: f64, l: f64) -> [f64; 3] {
    let (s, l) = (s / 100.0, l / 100.0);
    let f = |n: f64| {
        let k = (n + h / 30.0).rem_euclid(12.0);
        let a = s * l.min(1.0 - l);
        l - a * (k - 3.0).min(9.0 - k).min(1.0).max(-1.0)
    };
    [f(0.0), f(8.0), f(4.0)]
}

fn hwb_to_srgb(h: f64, w: f64, b: f64) -> [f64; 3] {
    let (w, b) = (w / 100.0, b / 100.0);
    if w + b >= 1.0 {
        let gray = w / (w + b);
        return [gray; 3];
    }
    hsl_to_srgb(h, 100.0, 50.0).map(|c| c * (1.0 - w - b) + w)
}

/// CSS Color 4's powerless-hue thresholds (on the `0..=1` scale for sRGB
/// polar spaces; `0..=100` for CIE LCH chroma; `0..=1` for Oklch chroma).
const SRGB_POLAR_EPSILON: f64 = 1.0 / 100_000.0;
const LCH_CHROMA_EPSILON: f64 = 0.0015;
const OKLCH_CHROMA_EPSILON: f64 = 0.000_004;

/// Whether the hue of `c` in `space` is powerless (CSS Color 4 §9.5 / §19):
/// near-achromatic colours carry no hue. Components follow `space`'s
/// conventions (`0..=100` for HSL saturation/lightness and HWB
/// whiteness/blackness).
pub(crate) fn is_powerless(space: ColorSpace, c: [f64; 3]) -> bool {
    let pct_eps = SRGB_POLAR_EPSILON * 100.0;
    match space {
        ColorSpace::Oklch => c[1] <= OKLCH_CHROMA_EPSILON,
        ColorSpace::Lch => c[1] <= LCH_CHROMA_EPSILON,
        // CSS Color 4: the hue is powerless only when the saturation is 0%.
        ColorSpace::Hsl => c[1] <= pct_eps,
        ColorSpace::Hwb => c[1] + c[2] >= 100.0 - pct_eps,
        _ => false,
    }
}

/// `[hue or NaN, saturation, lightness]`, CSS's `rgbToHsl`.
fn srgb_to_hsl(rgb: [f64; 3]) -> [f64; 3] {
    let [r, g, b] = rgb;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let (mut hue, mut sat, light) = (f64::NAN, 0.0, f64::midpoint(min, max));
    let d = max - min;
    let epsilon = SRGB_POLAR_EPSILON;
    if d != 0.0 {
        sat = if light.abs() <= epsilon || (1.0 - light).abs() < epsilon {
            0.0
        } else {
            (max - light) / light.min(1.0 - light)
        };
        hue = if max == r {
            (g - b) / d + if g < b { 6.0 } else { 0.0 }
        } else if max == g {
            (b - r) / d + 2.0
        } else {
            (r - g) / d + 4.0
        } * 60.0;
    }
    if sat < 0.0 {
        hue += 180.0;
        sat = sat.abs();
    }
    if hue >= 360.0 {
        hue -= 360.0;
    }
    if sat <= epsilon {
        hue = f64::NAN;
        sat = 0.0;
    }
    [hue, sat * 100.0, light * 100.0]
}

fn srgb_to_hwb(rgb: [f64; 3]) -> [f64; 3] {
    let epsilon = SRGB_POLAR_EPSILON;
    let white = rgb[0].min(rgb[1]).min(rgb[2]);
    let black = 1.0 - rgb[0].max(rgb[1]).max(rgb[2]);
    let hue = if white + black >= 1.0 - epsilon {
        f64::NAN
    } else {
        // `rgbToHue`: the hue even where `rgbToHsl` calls it powerless.
        hue_of(rgb)
    };
    [hue, white * 100.0, black * 100.0]
}

fn hue_of(rgb: [f64; 3]) -> f64 {
    let [r, g, b] = rgb;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    if d == 0.0 {
        return f64::NAN;
    }
    let mut hue = if max == r {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    } * 60.0;
    if hue >= 360.0 {
        hue -= 360.0;
    }
    hue
}

fn lab_to_xyz_d50(lab: [f64; 3]) -> [f64; 3] {
    let kappa = 24_389.0 / 27.0;
    let epsilon = 216.0 / 24_389.0;
    let l116 = lab[0] / 116.0;
    let a500 = lab[1] / 500.0;
    let b200 = lab[2] / 200.0;
    let f1 = l116 + 16.0 / 116.0;
    let f0 = f1 + a500;
    let f2 = f1 - b200;
    let xyz = [
        if f0.powi(3) > epsilon {
            f0.powi(3)
        } else {
            (l116 + a500) * (116.0 / kappa)
        },
        if lab[0] > kappa * epsilon {
            ((lab[0] + 16.0) / 116.0).powi(3)
        } else {
            lab[0] / kappa
        },
        if f2.powi(3) > epsilon {
            f2.powi(3)
        } else {
            (l116 - b200) * (116.0 / kappa)
        },
    ];
    [
        xyz[0] * D50_WHITE[0],
        xyz[1] * D50_WHITE[1],
        xyz[2] * D50_WHITE[2],
    ]
}

fn xyz_d50_to_lab(xyz: [f64; 3]) -> [f64; 3] {
    let epsilon = 216.0 / 24_389.0;
    let kappa = 24_389.0 / 27.0;
    let f = [0, 1, 2].map(|i| {
        let v = xyz[i] / D50_WHITE[i];
        if v > epsilon {
            v.cbrt()
        } else {
            (kappa * v + 16.0) / 116.0
        }
    });
    [
        116.0 * f[1] - 16.0,
        500.0 * (f[0] - f[1]),
        200.0 * (f[1] - f[2]),
    ]
}

fn polar_from(rect: [f64; 3], epsilon: f64) -> [f64; 3] {
    let chroma = rect[1].hypot(rect[2]);
    let mut hue = rect[2].atan2(rect[1]).to_degrees();
    if hue < 0.0 {
        hue += 360.0;
    }
    if chroma <= epsilon {
        hue = f64::NAN;
    }
    [rect[0], chroma, hue]
}

fn rect_from(polar: [f64; 3]) -> [f64; 3] {
    let h = polar[2].to_radians();
    [polar[0], polar[1] * h.cos(), polar[1] * h.sin()]
}

/// A colour of `space` to XYZ relative to D65. Polar inputs with a `NaN`
/// hue are treated as hue 0 (their chroma is what matters).
pub(crate) fn to_xyz(space: ColorSpace, c: [f64; 3]) -> [f64; 3] {
    let hue0 = |c: [f64; 3]| [c[0], c[1], if c[2].is_nan() { 0.0 } else { c[2] }];
    match space {
        ColorSpace::Srgb => mul(&SRGB_TO_XYZ, c.map(srgb_to_linear)),
        ColorSpace::SrgbLinear => mul(&SRGB_TO_XYZ, c),
        ColorSpace::DisplayP3 => mul(&P3_TO_XYZ, c.map(srgb_to_linear)),
        ColorSpace::DisplayP3Linear => mul(&P3_TO_XYZ, c),
        ColorSpace::A98Rgb => mul(&A98_TO_XYZ, c.map(|v| sign_pow(v, 563.0 / 256.0))),
        ColorSpace::ProphotoRgb => {
            let lin = c.map(|v| {
                if v.abs() <= 16.0 / 512.0 {
                    v / 16.0
                } else {
                    sign_pow(v, 1.8)
                }
            });
            mul(&D50_TO_D65, mul(&PROPHOTO_TO_XYZ_D50, lin))
        }
        ColorSpace::Rec2020 => mul(&REC2020_TO_XYZ, c.map(|v| sign_pow(v, 2.4))),
        ColorSpace::Lab => mul(&D50_TO_D65, lab_to_xyz_d50(c)),
        ColorSpace::Lch => mul(&D50_TO_D65, lab_to_xyz_d50(rect_from(hue0(c)))),
        ColorSpace::Oklab => mul(&LMS_TO_XYZ, mul(&OKLAB_TO_LMS, c).map(|v| v * v * v)),
        ColorSpace::Oklch => to_xyz(ColorSpace::Oklab, rect_from(hue0(c))),
        ColorSpace::Hsl => {
            let c = hue0(c);
            to_xyz(ColorSpace::Srgb, hsl_to_srgb(c[0], c[1], c[2]))
        }
        ColorSpace::Hwb => {
            let c = hue0(c);
            to_xyz(ColorSpace::Srgb, hwb_to_srgb(c[0], c[1], c[2]))
        }
        ColorSpace::XyzD50 => mul(&D50_TO_D65, c),
        ColorSpace::XyzD65 => c,
    }
}

/// XYZ (D65) to `space`. A polar result's hue is `NaN` where CSS calls it
/// powerless (its chroma is then 0).
pub(crate) fn from_xyz(space: ColorSpace, xyz: [f64; 3]) -> [f64; 3] {
    match space {
        ColorSpace::Srgb => mul(&XYZ_TO_SRGB, xyz).map(linear_to_srgb),
        ColorSpace::SrgbLinear => mul(&XYZ_TO_SRGB, xyz),
        ColorSpace::DisplayP3 => mul(&XYZ_TO_P3, xyz).map(linear_to_srgb),
        ColorSpace::DisplayP3Linear => mul(&XYZ_TO_P3, xyz),
        ColorSpace::A98Rgb => mul(&XYZ_TO_A98, xyz).map(|v| sign_pow(v, 256.0 / 563.0)),
        ColorSpace::ProphotoRgb => mul(&XYZ_D50_TO_PROPHOTO, mul(&D65_TO_D50, xyz)).map(|v| {
            if v.abs() >= 1.0 / 512.0 {
                sign_pow(v, 1.0 / 1.8)
            } else {
                16.0 * v
            }
        }),
        ColorSpace::Rec2020 => mul(&XYZ_TO_REC2020, xyz).map(|v| sign_pow(v, 1.0 / 2.4)),
        ColorSpace::Lab => xyz_d50_to_lab(mul(&D65_TO_D50, xyz)),
        ColorSpace::Lch => {
            let mut polar = polar_from(xyz_d50_to_lab(mul(&D65_TO_D50, xyz)), LCH_CHROMA_EPSILON);
            if polar[2].is_nan() {
                polar[1] = 0.0;
            }
            polar
        }
        ColorSpace::Oklab => mul(&LMS_TO_OKLAB, mul(&XYZ_TO_LMS, xyz).map(f64::cbrt)),
        ColorSpace::Oklch => {
            let mut polar = polar_from(from_xyz(ColorSpace::Oklab, xyz), OKLCH_CHROMA_EPSILON);
            if polar[2].is_nan() {
                polar[1] = 0.0;
            }
            polar
        }
        ColorSpace::Hsl => srgb_to_hsl(from_xyz(ColorSpace::Srgb, xyz)),
        ColorSpace::Hwb => srgb_to_hwb(from_xyz(ColorSpace::Srgb, xyz)),
        ColorSpace::XyzD50 => mul(&D65_TO_D50, xyz),
        ColorSpace::XyzD65 => xyz,
    }
}

/// The analogous-component category of each component of `space` (CSS
/// Color 4 §13.4), `None` for one with no analogue (HWB's whiteness and
/// blackness).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Category {
    Red,
    Green,
    Blue,
    Lightness,
    Colorfulness,
    Hue,
    OpponentA,
    OpponentB,
}

fn categories(space: ColorSpace) -> [Option<Category>; 3] {
    use Category::{Blue, Colorfulness, Green, Hue, Lightness, OpponentA, OpponentB, Red};
    match space {
        ColorSpace::Srgb
        | ColorSpace::SrgbLinear
        | ColorSpace::DisplayP3
        | ColorSpace::DisplayP3Linear
        | ColorSpace::A98Rgb
        | ColorSpace::ProphotoRgb
        | ColorSpace::Rec2020
        | ColorSpace::XyzD50
        | ColorSpace::XyzD65 => [Some(Red), Some(Green), Some(Blue)],
        ColorSpace::Lab | ColorSpace::Oklab => [Some(Lightness), Some(OpponentA), Some(OpponentB)],
        ColorSpace::Lch | ColorSpace::Oklch => [Some(Lightness), Some(Colorfulness), Some(Hue)],
        ColorSpace::Hsl => [Some(Hue), Some(Colorfulness), Some(Lightness)],
        ColorSpace::Hwb => [Some(Hue), None, None],
    }
}

/// Which component of a polar space is its hue.
pub(crate) fn hue_index(space: ColorSpace) -> Option<usize> {
    match space {
        ColorSpace::Lch | ColorSpace::Oklch => Some(2),
        ColorSpace::Hsl | ColorSpace::Hwb => Some(0),
        _ => None,
    }
}

/// A colour in the interpolation space: components (missing as `None`)
/// and alpha (missing as `None`), not yet premultiplied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct InSpace {
    pub(crate) components: [Option<f64>; 3],
    pub(crate) alpha: Option<f64>,
}

/// Applies CSS Color 4 §13.4 analogous missing-component carry-forward when
/// converting from `source` to `space`.
pub(crate) fn carry_forward_missing(
    source: ColorSpace,
    missing: [bool; 3],
    space: ColorSpace,
) -> [bool; 3] {
    if source == space {
        return missing;
    }
    let mut out = [false; 3];
    let (from_cats, to_cats) = (categories(source), categories(space));
    // Carried forward: individually analogous components…
    for (j, to_cat) in to_cats.iter().enumerate() {
        if let Some(cat) = to_cat
            && let Some(i) = from_cats.iter().position(|c| c == &Some(*cat))
            && missing[i]
        {
            out[j] = true;
        }
    }
    // …and the analogous set of what remains.
    let mut has_remaining_from = false;
    let mut all_remaining_missing = true;
    for i in 0..3 {
        if from_cats[i].is_none_or(|c| !to_cats.contains(&Some(c))) {
            has_remaining_from = true;
            all_remaining_missing &= missing[i];
        }
    }
    if has_remaining_from && all_remaining_missing {
        for (j, slot) in out.iter_mut().enumerate() {
            if to_cats[j].is_none_or(|c| !from_cats.contains(&Some(c))) {
                *slot = true;
            }
        }
    }
    out
}

/// `color` converted to `space`, with CSS Color 4 §13.4's carried-forward
/// missing components and powerless hues as missing.
pub(crate) fn convert(color: &StopColor, space: ColorSpace) -> InSpace {
    let source = color.space();
    let given = color.components();
    let values = given.map(Component::value_or_zero);
    let alpha = match color.alpha() {
        Component::Value(a) => Some(f64::from(a)),
        Component::Missing => None,
    };
    let converted = if source == space {
        values
    } else {
        from_xyz(space, to_xyz(source, values))
    };
    let mut out = converted.map(|v| if v.is_nan() { None } else { Some(v) });
    let carried = carry_forward_missing(source, given.map(|c| c == Component::Missing), space);
    for (slot, is_missing) in out.iter_mut().zip(carried) {
        if is_missing {
            *slot = None;
        }
    }
    InSpace {
        components: out,
        alpha,
    }
}

/// Fixes up two hues (degrees) for `method`, CSS Color 4 §13.6.
pub(crate) fn fix_hues(a: f64, b: f64, method: HueMethod) -> (f64, f64) {
    let (mut a, mut b) = (a.rem_euclid(360.0), b.rem_euclid(360.0));
    let d = b - a;
    match method {
        HueMethod::Shorter => {
            if d > 180.0 {
                a += 360.0;
            } else if d < -180.0 {
                b += 360.0;
            }
        }
        HueMethod::Longer => {
            if 0.0 < d && d < 180.0 {
                a += 360.0;
            } else if -180.0 < d && d <= 0.0 {
                b += 360.0;
            }
        }
        HueMethod::Increasing => {
            if b < a {
                b += 360.0;
            }
        }
        HueMethod::Decreasing => {
            if a < b {
                a += 360.0;
            }
        }
    }
    (a, b)
}

/// The two ends of one interpolation, ready to interpolate: in the space,
/// missing components filled from the other end (both missing: 0), hues
/// fixed up, premultiplied (polar spaces premultiply all but the hue).
/// An alpha missing at one end is taken from the other; missing at both,
/// the colours are left as they are and the alpha is 0, CSS's value for
/// `none`, so the result is fully transparent. `[c0, c1, c2, alpha]`.
pub(crate) fn pair(
    a: &InSpace,
    b: &InSpace,
    space: ColorSpace,
    method: HueMethod,
) -> ([f64; 4], [f64; 4]) {
    let mut ca = [0.0; 3];
    let mut cb = [0.0; 3];
    for i in 0..3 {
        let (x, y) = match (a.components[i], b.components[i]) {
            (Some(x), Some(y)) => (x, y),
            (Some(x), None) => (x, x),
            (None, Some(y)) => (y, y),
            (None, None) => (0.0, 0.0),
        };
        ca[i] = x;
        cb[i] = y;
    }
    if let Some(h) = hue_index(space) {
        let (x, y) = fix_hues(ca[h], cb[h], method);
        ca[h] = x;
        cb[h] = y;
    }
    let (alpha_a, alpha_b) = match (a.alpha, b.alpha) {
        (Some(x), Some(y)) => (Some(x), Some(y)),
        (Some(x), None) => (Some(x), Some(x)),
        (None, Some(y)) => (Some(y), Some(y)),
        (None, None) => (None, None),
    };
    let premultiply = |c: [f64; 3], alpha: Option<f64>| -> [f64; 4] {
        let Some(alpha) = alpha else {
            return [c[0], c[1], c[2], 0.0];
        };
        let mut out = [c[0] * alpha, c[1] * alpha, c[2] * alpha, alpha];
        if let Some(h) = hue_index(space) {
            out[h] = c[h];
        }
        out
    };
    (premultiply(ca, alpha_a), premultiply(cb, alpha_b))
}

// ---------------------------------------------------------------------------
// f32 per-sample decoding, mirrored by the WGSL
// ---------------------------------------------------------------------------

/// How a sample of the interpolation space is turned into linear
/// destination RGB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Kind {
    /// sRGB-curve RGB (sRGB, Display P3): decode, then the matrix.
    SrgbCurve = 0,
    /// Linear RGB or XYZ: the matrix only.
    Linear = 1,
    /// A98: `|v|^(563/256)`, then the matrix.
    A98 = 2,
    /// `ProPhoto`: its curve, then the matrix (which includes D50 → D65).
    Prophoto = 3,
    /// Rec. 2020: `|v|^2.4`, then the matrix.
    Rec2020 = 4,
    /// Lab: to XYZ D50, then the matrix (D50 → D65 → sRGB).
    Lab = 5,
    /// LCH: to Lab first.
    Lch = 6,
    /// Oklab: to LMS, cubed, then the matrix (LMS → sRGB).
    Oklab = 7,
    /// Oklch: to Oklab first.
    Oklch = 8,
    /// HSL: to gamma-encoded sRGB, decoded; the matrix is the identity.
    Hsl = 9,
    /// HWB: likewise.
    Hwb = 10,
}

/// What a per-sample decode needs: CPU-computed in `f64`, stored as the
/// `f32`s both backends use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decoder {
    pub(crate) kind: Kind,
    /// Row-major, to linear sRGB.
    pub(crate) matrix: [f32; 9],
    /// Whether to gamma-encode the output (`web-colors`); otherwise it is
    /// stored linear (a gamma-correcting target).
    pub(crate) encode: bool,
    /// The space is the storage encoding itself (sRGB stored encoded,
    /// linear sRGB stored linear): an in-gamut sample is stored unchanged,
    /// with no transfer-function round trip.
    pub(crate) passthrough: bool,
}

fn to_f32(m: &M3) -> [f32; 9] {
    [
        m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
    ]
    .map(|v| v as f32)
}

impl Decoder {
    /// The decoder for colours interpolated in `space`, stored gamma-encoded
    /// when `encode`.
    #[must_use]
    pub(crate) fn new(space: ColorSpace, encode: bool) -> Self {
        let identity: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let to_srgb = |m: &M3| mul_m(&XYZ_TO_SRGB, m);
        let (kind, matrix) = match space {
            ColorSpace::Srgb => (Kind::SrgbCurve, identity),
            ColorSpace::SrgbLinear => (Kind::Linear, identity),
            ColorSpace::DisplayP3 => (Kind::SrgbCurve, to_srgb(&P3_TO_XYZ)),
            ColorSpace::DisplayP3Linear => (Kind::Linear, to_srgb(&P3_TO_XYZ)),
            ColorSpace::A98Rgb => (Kind::A98, to_srgb(&A98_TO_XYZ)),
            ColorSpace::ProphotoRgb => (
                Kind::Prophoto,
                to_srgb(&mul_m(&D50_TO_D65, &PROPHOTO_TO_XYZ_D50)),
            ),
            ColorSpace::Rec2020 => (Kind::Rec2020, to_srgb(&REC2020_TO_XYZ)),
            ColorSpace::Lab => (Kind::Lab, to_srgb(&D50_TO_D65)),
            ColorSpace::Lch => (Kind::Lch, to_srgb(&D50_TO_D65)),
            ColorSpace::Oklab => (Kind::Oklab, to_srgb(&LMS_TO_XYZ)),
            ColorSpace::Oklch => (Kind::Oklch, to_srgb(&LMS_TO_XYZ)),
            ColorSpace::Hsl => (Kind::Hsl, identity),
            ColorSpace::Hwb => (Kind::Hwb, identity),
            ColorSpace::XyzD50 => (Kind::Linear, to_srgb(&D50_TO_D65)),
            ColorSpace::XyzD65 => (Kind::Linear, to_srgb(&identity)),
        };
        let passthrough = matches!(
            (space, encode),
            (ColorSpace::Srgb, true) | (ColorSpace::SrgbLinear, false)
        );
        Self {
            kind,
            matrix: to_f32(&matrix),
            encode,
            passthrough,
        }
    }

    /// The hue's index for a polar kind.
    pub(crate) fn hue_index(&self) -> Option<usize> {
        match self.kind {
            Kind::Lch | Kind::Oklch => Some(2),
            Kind::Hsl | Kind::Hwb => Some(0),
            _ => None,
        }
    }

    /// A premultiplied sample of the interpolation space to premultiplied
    /// storage RGBA: unpremultiply, decode to linear sRGB, gamut map
    /// (Ray Trace), encode, premultiply.
    #[must_use]
    pub(crate) fn decode(&self, sample: [f32; 4]) -> [f32; 4] {
        let alpha = sample[3];
        if alpha <= 0.0 {
            return [0.0; 4];
        }
        if self.passthrough && alpha <= 1.0 && sample[..3].iter().all(|v| (0.0..=alpha).contains(v))
        {
            return sample;
        }
        let mut c = [sample[0], sample[1], sample[2]];
        let hue = self.hue_index();
        for (i, v) in c.iter_mut().enumerate() {
            if Some(i) != hue {
                *v /= alpha;
            }
        }
        let linear = gamut_map(self.to_linear(c));
        let alpha = alpha.min(1.0);
        let out = if self.encode {
            linear.map(encode_srgb)
        } else {
            linear
        };
        [out[0] * alpha, out[1] * alpha, out[2] * alpha, alpha]
    }

    /// Decodes an unpremultiplied colour of the space to linear sRGB.
    pub(crate) fn to_linear(self, c: [f32; 3]) -> [f32; 3] {
        let m = &self.matrix;
        let mat = |v: [f32; 3]| {
            [
                m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
                m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
                m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
            ]
        };
        match self.kind {
            Kind::SrgbCurve => mat(c.map(decode_srgb)),
            Kind::Linear => mat(c),
            Kind::A98 => mat(c.map(|v| sign_powf(v, A98_GAMMA))),
            Kind::Prophoto => mat(c.map(|v| {
                if v.abs() <= PROPHOTO_KNEE {
                    v / 16.0
                } else {
                    sign_powf(v, 1.8)
                }
            })),
            Kind::Rec2020 => mat(c.map(|v| sign_powf(v, 2.4))),
            Kind::Lab => mat(lab_to_xyz_d50_f32(c)),
            Kind::Lch => mat(lab_to_xyz_d50_f32(polar_to_rect_f32(c))),
            Kind::Oklab => mat(oklab_to_lms_cubed(c)),
            Kind::Oklch => mat(oklab_to_lms_cubed(polar_to_rect_f32(c))),
            Kind::Hsl => mat(hsl_to_srgb_f32(c[0], c[1], c[2]).map(decode_srgb)),
            Kind::Hwb => mat(hwb_to_srgb_f32(c[0], c[1], c[2]).map(decode_srgb)),
        }
    }
}

/// `f32` constants of the per-sample colour decoding code.
pub(crate) const RADIANS: f32 = std::f32::consts::PI / 180.0;
const KAPPA: f32 = 24_389.0 / 27.0;
const EPSILON: f32 = 216.0 / 24_389.0;
const SIXTEEN_116: f32 = 16.0 / 116.0;
const K116: f32 = 116.0 / KAPPA;
const INV_2_4: f32 = 1.0 / 2.4;
const A98_GAMMA: f32 = 563.0 / 256.0;
const PROPHOTO_KNEE: f32 = 16.0 / 512.0;
const THIRD: f32 = 1.0 / 3.0;

fn sign_powf(v: f32, e: f32) -> f32 {
    if v == 0.0 {
        return 0.0;
    }
    v.signum() * v.abs().powf(e)
}

/// The sRGB transfer function, extended to negative values.
#[must_use]
pub(crate) fn decode_srgb(v: f32) -> f32 {
    let a = v.abs();
    if a <= 0.040_45 {
        v / 12.92
    } else {
        v.signum() * ((a + 0.055) / 1.055).powf(2.4)
    }
}

/// The inverse sRGB transfer function, extended to negative values.
#[must_use]
pub(crate) fn encode_srgb(v: f32) -> f32 {
    let a = v.abs();
    if a > 0.003_130_8 {
        v.signum() * (1.055 * a.powf(INV_2_4) - 0.055)
    } else {
        12.92 * v
    }
}

fn polar_to_rect_f32(c: [f32; 3]) -> [f32; 3] {
    let h = c[2] * RADIANS;
    [c[0], c[1] * h.cos(), c[1] * h.sin()]
}

fn lab_to_xyz_d50_f32(lab: [f32; 3]) -> [f32; 3] {
    let (kappa, epsilon) = (KAPPA, EPSILON);
    let l116 = lab[0] / 116.0;
    let a500 = lab[1] / 500.0;
    let b200 = lab[2] / 200.0;
    let f1 = l116 + SIXTEEN_116;
    let f0 = f1 + a500;
    let f2 = f1 - b200;
    let x = if f0 * f0 * f0 > epsilon {
        f0 * f0 * f0
    } else {
        (l116 + a500) * K116
    };
    let y = if lab[0] > kappa * epsilon {
        f1 * f1 * f1
    } else {
        lab[0] / kappa
    };
    let z = if f2 * f2 * f2 > epsilon {
        f2 * f2 * f2
    } else {
        (l116 - b200) * K116
    };
    let white = D50_WHITE.map(|v| v as f32);
    [x * white[0], y * white[1], z * white[2]]
}

/// Oklab's LMS matrix (f32) and the cube; the caller's matrix takes LMS to
/// linear sRGB.
fn oklab_to_lms_cubed(lab: [f32; 3]) -> [f32; 3] {
    let m = to_f32(&OKLAB_TO_LMS);
    let lms = [
        m[0] * lab[0] + m[1] * lab[1] + m[2] * lab[2],
        m[3] * lab[0] + m[4] * lab[1] + m[5] * lab[2],
        m[6] * lab[0] + m[7] * lab[1] + m[8] * lab[2],
    ];
    lms.map(|v| v * v * v)
}

fn hsl_to_srgb_f32(h: f32, s: f32, l: f32) -> [f32; 3] {
    let (s, l) = (s / 100.0, l / 100.0);
    let f = |n: f32| {
        let k = (n + h / 30.0).rem_euclid(12.0);
        let a = s * l.min(1.0 - l);
        l - a * (k - 3.0).min(9.0 - k).min(1.0).max(-1.0)
    };
    [f(0.0), f(8.0), f(4.0)]
}

fn hwb_to_srgb_f32(h: f32, w: f32, b: f32) -> [f32; 3] {
    let (w, b) = (w / 100.0, b / 100.0);
    if w + b >= 1.0 {
        let gray = w / (w + b);
        return [gray; 3];
    }
    hsl_to_srgb_f32(h, 100.0, 50.0).map(|c| c * (1.0 - w - b) + w)
}

/// Cube root with the sign kept: `powf` then one Newton step, so the GPU's
/// `pow` (whose accuracy WGSL inherits from `exp2`/`log2`) and the CPU's
/// agree closely.
#[must_use]
pub(crate) fn cbrt_f32(v: f32) -> f32 {
    if v == 0.0 {
        return 0.0;
    }
    let y = v.signum() * v.abs().powf(THIRD);
    y - (y * y * y - v) / (3.0 * y * y)
}

fn srgb_to_lms_f32() -> [f32; 9] {
    to_f32(&mul_m(&XYZ_TO_LMS, &SRGB_TO_XYZ))
}

fn lms_to_srgb_f32() -> [f32; 9] {
    to_f32(&mul_m(&XYZ_TO_SRGB, &LMS_TO_XYZ))
}

fn mat3(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

pub(crate) fn linear_srgb_to_oklab_f32(rgb: [f32; 3]) -> [f32; 3] {
    let lms = mat3(&srgb_to_lms_f32(), rgb).map(cbrt_f32);
    mat3(&to_f32(&LMS_TO_OKLAB), lms)
}

pub(crate) fn oklab_to_linear_srgb_f32(lab: [f32; 3]) -> [f32; 3] {
    mat3(&lms_to_srgb_f32(), oklab_to_lms_cubed(lab))
}

/// The ray from `start` to `end` met with the unit cube's surface (CSS
/// Color 4 §14.2.6's "cast a ray"), `None` when it is not found.
fn cast_ray(start: [f32; 3], end: [f32; 3]) -> Option<[f32; 3]> {
    let mut tfar = f32::INFINITY;
    let mut tnear = f32::NEG_INFINITY;
    let mut direction = [0.0; 3];
    let mut length = 0.0_f32;
    let mut magnitude = 0.0_f32;
    for i in 0..3 {
        let a = start[i];
        let d = end[i] - a;
        direction[i] = d;
        length = length.max(d.abs());
        magnitude = magnitude.max(a.abs()).max(end[i].abs());
        if d != 0.0 {
            let t1 = (0.0 - a) / d;
            let t2 = (1.0 - a) / d;
            tnear = t1.min(t2).max(tnear);
            tfar = t1.max(t2).min(tfar);
        } else if !(0.0..=1.0).contains(&a) {
            return None;
        }
    }
    // §14.2.6.1: 1e-5 for 32-bit arithmetic.
    if length <= magnitude * 1e-5 {
        return None;
    }
    if tnear > tfar || tfar < 0.0 {
        return None;
    }
    if tnear < 0.0 {
        tnear = tfar;
    }
    if !tnear.is_finite() {
        return None;
    }
    Some([0, 1, 2].map(|i| start[i] + direction[i] * tnear))
}

/// CSS Color 4 §14.2.5–6, Ray Trace gamut mapping to the sRGB cube, of a
/// linear sRGB colour. In-gamut colours are returned unchanged.
#[must_use]
pub(crate) fn gamut_map(rgb: [f32; 3]) -> [f32; 3] {
    if rgb.iter().all(|v| (0.0..=1.0).contains(v)) {
        return rgb;
    }
    if rgb.iter().any(|v| !v.is_finite()) {
        return rgb.map(|v| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
    }
    let lab = linear_srgb_to_oklab_f32(rgb);
    let lightness = lab[0];
    if lightness >= 1.0 {
        return [1.0; 3];
    }
    if lightness <= 0.0 {
        return [0.0; 3];
    }
    let chroma = lab[1].hypot(lab[2]);
    if chroma == 0.0 {
        return rgb.map(|v| v.clamp(0.0, 1.0));
    }
    let hue = [lab[1] / chroma, lab[2] / chroma];
    let mut anchor = oklab_to_linear_srgb_f32([lightness, 0.0, 0.0]).map(|v| v.clamp(0.0, 1.0));
    let (low, high) = (1e-5_f32, 1.0 - 1e-5_f32);
    let mut current = rgb;
    let mut last = rgb;
    for i in 0..4 {
        if i > 0 {
            // Back onto the constant-lightness, constant-hue line.
            let here = linear_srgb_to_oklab_f32(current);
            let c = here[1].hypot(here[2]);
            current = oklab_to_linear_srgb_f32([lightness, c * hue[0], c * hue[1]]);
        }
        let Some(intersection) = cast_ray(anchor, current) else {
            current = last;
            break;
        };
        if i > 0 && current.iter().all(|v| low < *v && *v < high) {
            anchor = current;
        }
        current = intersection;
        last = intersection;
    }
    current.map(|v| v.clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests;
