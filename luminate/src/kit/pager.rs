//! [`Luminate::pager`].

use std::time::Duration;

use iced_animate::{Curve, SpringParams};
use iced_texture_cache::{Pager, PixelSnap};

use crate::Element;
use crate::kit::Luminate;
use crate::{Renderer, Theme};

/// The page slide: `curves::STRUCTURAL` at the kit's brisker desktop pace
/// (critically damped, 99 % there at 0.45 s).
const PAGE_CURVE: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_micros(282_743)));

impl Luminate {
    /// A sliding page stack of `pages` showing the first, on the kit's
    /// engine with the kit's structural curve. Every builder method called
    /// on it afterwards overrides the kit's choice.
    #[must_use]
    pub fn pager<'a, M: 'a>(
        &self,
        pages: impl IntoIterator<Item = impl Into<Element<'a, M>>>,
    ) -> Pager<'a, M, Theme, Renderer> {
        Pager::new(pages.into_iter().map(Into::into))
            .motion(self.motion.clone())
            .curve(PAGE_CURVE)
            .pixel_snap(PixelSnap::LayoutOnly)
    }
}
