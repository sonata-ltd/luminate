//! [`Luminate::progress_bar`] and its builder.

use std::ops::RangeInclusive;

use iced::Length;
use iced::widget::{column, row};
use iced_animate::{Curve, Motion, curves};

use crate::theme::ProgressBarTheme;
use crate::theme::typography::styled_text;
use crate::widget::progress_bar::{self, fraction};
use crate::{Element, Luminate};

/// A Luminate progress bar, from [`Luminate::progress_bar`], optionally with
/// a styled percentage beside it. An error without the percentage fills the
/// track, as in the design system.
///
/// ```
/// use iced_luminate::{Element, Luminate};
///
/// let kit = Luminate::new();
/// let bar: Element<'_, ()> = kit.progress_bar(0.0..=100.0, 30.0).show_progress(true).into();
/// # let _ = bar;
/// ```
#[derive(Debug, Clone)]
pub struct ProgressBar {
    tokens: ProgressBarTheme,
    motion: Motion,
    range: RangeInclusive<f32>,
    value: f32,
    length: Length,
    girth: Length,
    vertical: bool,
    indeterminate: bool,
    errored: bool,
    show_progress: bool,
    smoothed: bool,
    smoothing_curve: Curve,
}

impl Luminate {
    /// A determinate bar at `value` within `range` (iced's range/value API),
    /// as thick as the progress-bar tokens say.
    #[must_use]
    pub fn progress_bar(&self, range: RangeInclusive<f32>, value: f32) -> ProgressBar {
        let tokens = self.theme.progress_bar;

        ProgressBar {
            tokens,
            motion: self.motion.clone(),
            range,
            value,
            length: Length::Fill,
            girth: tokens.girth.into(),
            vertical: false,
            indeterminate: false,
            errored: false,
            show_progress: false,
            smoothed: false,
            smoothing_curve: curves::QUICK,
        }
    }
}

impl ProgressBar {
    /// Sets the length along the direction of progress (default `Fill`).
    #[must_use]
    pub fn length(mut self, length: impl Into<Length>) -> Self {
        self.length = length.into();
        self
    }

    /// Sets the thickness (default from the progress-bar tokens).
    #[must_use]
    pub fn girth(mut self, girth: impl Into<Length>) -> Self {
        self.girth = girth.into();
        self
    }

    /// Makes progress travel bottom to top; the label sits below the bar.
    #[must_use]
    pub fn vertical(mut self) -> Self {
        self.vertical = true;
        self
    }

    /// Enables the indeterminate animation and hides the percentage.
    #[must_use]
    pub fn indeterminate(mut self, enabled: bool) -> Self {
        self.indeterminate = enabled;
        self
    }

    /// Enables the error variant, taking precedence over indeterminate mode.
    #[must_use]
    pub fn errored(mut self, enabled: bool) -> Self {
        self.errored = enabled;
        self
    }

    /// Shows the clamped, normalized percentage beside the bar.
    #[must_use]
    pub fn show_progress(mut self, enabled: bool) -> Self {
        self.show_progress = enabled;
        self
    }

    /// Smooths changes of the filled fraction on the kit's engine. The
    /// initial value appears immediately; the percentage shows the target.
    #[must_use]
    pub fn smoothed(mut self) -> Self {
        self.smoothed = true;
        self
    }

    /// Sets the smoothing curve (default [`curves::QUICK`]). Call
    /// [`smoothed`](Self::smoothed) to enable smoothing.
    #[must_use]
    pub fn smoothing_curve(mut self, curve: Curve) -> Self {
        self.smoothing_curve = curve;
        self
    }
}

impl<'a, M: 'a> From<ProgressBar> for Element<'a, M> {
    fn from(builder: ProgressBar) -> Self {
        let ProgressBar {
            tokens,
            motion,
            range,
            value,
            length,
            girth,
            vertical,
            indeterminate,
            errored,
            show_progress,
            smoothed,
            smoothing_curve,
        } = builder;

        let show = show_progress && (!indeterminate || errored);
        let amount = fraction(&range, value);
        let (range, value) = if errored && !show {
            (0.0..=1.0, 1.0)
        } else {
            (range, value)
        };
        let mut bar = progress_bar::ProgressBar::new(range, value)
            .length(if show { Length::Fill } else { length })
            .girth(girth)
            .indeterminate(indeterminate)
            .errored(errored);
        if smoothed {
            bar = bar
                .smoothed()
                .smoothing_curve(smoothing_curve)
                .motion(motion);
        }
        if vertical {
            bar = bar.vertical();
        }
        if !show {
            return bar.into();
        }
        let label = styled_text(format!("{:.0}%", amount * 100.0), tokens.text_style).style(
            |theme: &crate::Theme| iced::widget::text::Style {
                color: Some(theme.progress_bar.text),
            },
        );
        if vertical {
            column![bar, label]
                .height(length)
                .spacing(tokens.spacing)
                .align_x(iced::Center)
                .into()
        } else {
            row![bar, label]
                .width(length)
                .spacing(tokens.spacing)
                .align_y(iced::Center)
                .into()
        }
    }
}
