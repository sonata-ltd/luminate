//! The sanitising every widget applies to the metrics it is given, so that
//! NaN and infinities never reach a layout.

use iced::Padding;

/// `value` if it is finite, at least zero; zero otherwise.
pub(crate) fn non_negative(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

/// `padding` with every side made [`non_negative`].
pub(crate) fn padding(padding: Padding) -> Padding {
    Padding {
        top: non_negative(padding.top),
        right: non_negative(padding.right),
        bottom: non_negative(padding.bottom),
        left: non_negative(padding.left),
    }
}

/// How many whole items of `item_height` a Page Up or Page Down moves over
/// in `visible` pixels: at least one, at most `count` (or one when empty).
pub(crate) fn page_size(visible: f32, item_height: f32, count: usize) -> usize {
    if !visible.is_finite() || visible <= 0.0 || !item_height.is_finite() || item_height <= 0.0 {
        return 1;
    }

    let rows = (visible / item_height).floor();
    if !rows.is_finite() || rows <= 1.0 {
        1
    } else {
        (rows.min(count.max(1) as f32) as usize).max(1)
    }
}
