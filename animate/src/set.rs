//! Named property sets are the main way to declare an animation.
//!
//! A transition in a real interface is rarely one property. Showing a progress
//! row grows the label, opens the bar, and adds vertical padding; those are
//! three properties but *one* state change. Declaring them one call at a time
//! makes the call site grow with the animation and scatters a single idea
//! across the view.
//!
//! A [`MotionSet`] is that idea as a value: a plain struct of target values,
//! declared once as a constant, per state. The view names a state; the engine
//! animates every field toward it under one curve.
//!
//! ```
//! use iced::Padding;
//! use iced_animate::{curves::SMOOTH, key, motion_set, Motion};
//!
//! motion_set! {
//!     /// Geometry of one progress row.
//!     pub struct ItemStyle -> ItemStyleAnim {
//!         pub name_size: f32,
//!         pub item_pad: Padding,
//!         pub bar_height: f32,
//!     }
//! }
//!
//! const COLLAPSED: ItemStyle = ItemStyle { name_size: 14.0, item_pad: Padding::ZERO, bar_height: 0.0 };
//! const EXPANDED: ItemStyle = ItemStyle { name_size: 18.0, item_pad: Padding::new(8.0), bar_height: 6.0 };
//!
//! let m = Motion::new();
//! let shown = true;
//! let s: ItemStyleAnim = m.to_set(key!(), SMOOTH, if shown { EXPANDED } else { COLLAPSED });
//! assert_eq!(s.bar_height.get(), 6.0);
//! ```
//!
//! `s` is the generated twin of `ItemStyle` with every field wrapped in
//! [`Anim`], ready to hand to widgets that read their values in `layout`
//! and `draw`. The macro derives `Debug, Clone, PartialEq` on the source
//! struct; do not add those derives yourself. Any [`Target`](crate::Target)
//! type — scalars, iced primitives, [`TransformList`](crate::transform::TransformList),
//! [`Gradient`](crate::gradient::Gradient), [`FilterList`](crate::filter::FilterList),
//! [`LengthPercentage`](crate::values::LengthPercentage), and
//! [`TransformOrigin`](crate::transform::TransformOrigin) — can be a field
//! in a motion set.
//!
//! [`Anim`]: crate::Anim

use crate::{Curve, Motion, MotionKey};

/// A struct of target values that animate together under one curve.
///
/// Implemented by the [`motion_set!`] macro; there is little reason to write
/// it by hand.
///
/// [`motion_set!`]: crate::motion_set
pub trait MotionSet: Clone + 'static {
    /// The same struct with every field wrapped in [`Anim`].
    ///
    /// [`Anim`]: crate::Anim
    type Animated;

    /// Registers a track per field and returns the animated twin.
    ///
    /// Each field derives its own key from `key` via [`MotionKey::salted`],
    /// so the fields stay independent tracks while sharing one identity.
    /// Called by [`Motion::to_set`]; prefer that.
    fn bind(self, motion: &Motion, key: MotionKey, curve: &Curve) -> Self::Animated;
}

/// Declares a property set, its animated twin, and the wiring between them.
///
/// The twin is named explicitly rather than derived, so the generated type is
/// greppable and the macro needs no identifier-concatenation dependency.
///
/// Each field keeps the visibility written on it, in the set and its twin.
/// A field may name its [`Target::Options`](crate::Target::Options) after
/// `=>` (a [`TransformList`](crate::transform::TransformList)'s reference
/// box, a [`Gradient`](crate::gradient::Gradient)'s colour animation);
/// without, the defaults apply, as for [`Motion::to`].
///
/// ```
/// use iced::Padding;
/// use iced_animate::motion_set;
///
/// motion_set! {
///     /// Geometry of one progress row.
///     pub struct ItemStyle -> ItemStyleAnim {
///         /// Text size of the name.
///         pub name_size: f32,
///         /// Padding around the row.
///         pub item_pad: Padding,
///     }
/// }
/// ```
///
/// The macro adds `#[derive(Debug, Clone, PartialEq)]` to the source struct;
/// the twin derives `Debug, Clone` and implements `Default`, with each field
/// typed as `Anim<<FieldTy as Target>::Output>`, so **every field's
/// `Anim<<FieldTy as Target>::Output>` must implement `Default`** (all
/// built-in [`Target`](crate::Target) types do). Field attributes, including
/// doc comments, are forwarded to the twin's fields, so a `pub` set
/// documents its twin too.
///
/// [`Anim`]: crate::Anim
#[macro_export]
macro_rules! motion_set {
    (@options) => {
        ::core::default::Default::default()
    };
    (@options $options:expr) => {
        $options
    };
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident -> $animated:ident {
            $(
                $(#[$field_meta:meta])*
                $field_vis:vis $field:ident : $ty:ty $(=> $options:expr)?
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq)]
        $vis struct $name {
            $(
                $(#[$field_meta])*
                $field_vis $field: $ty,
            )*
        }

        #[doc = concat!(
            "Animated twin of [`", stringify!($name), "`]: the same fields, \
             each resolved on read rather than at view-build time."
        )]
        #[derive(Debug, Clone)]
        $vis struct $animated {
            $(
                $(#[$field_meta])*
                $field_vis $field: $crate::Anim<<$ty as $crate::Target>::Output>,
            )*
        }

        impl ::core::default::Default for $animated {
            fn default() -> Self {
                Self {
                    $($field: ::core::default::Default::default(),)*
                }
            }
        }

        impl $crate::MotionSet for $name {
            type Animated = $animated;

            fn bind(
                self,
                motion: &$crate::Motion,
                key: $crate::MotionKey,
                curve: &$crate::Curve,
            ) -> Self::Animated {
                $animated {
                    $(
                        $field: motion.to_with(
                            key.salted(const {
                                $crate::__private::site_hash(
                                    ::core::stringify!($field),
                                    0,
                                    0,
                                )
                            }),
                            curve,
                            self.$field,
                            $crate::motion_set!(@options $($options)?),
                        ),
                    )*
                }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use iced::Padding;

    use crate::testing::FrameClock;
    use crate::{Curve, Motion, SpringParams, key};

    /// A fast spring for tests; not the shipped `curves::SMOOTH`.
    const FAST: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)));

    crate::motion_set! {
        /// Fixture for the [`crate::motion_set!`] expansion.
        struct RowStyle -> RowStyleAnim {
            /// Row height in logical pixels.
            height: f32,
            /// Inner padding.
            pad: Padding,
        }
    }

    #[test]
    fn a_motion_set_twin_defaults_to_its_field_defaults() {
        let twin = RowStyleAnim::default();
        assert_eq!(twin.height.get(), 0.0);
        assert_eq!(twin.pad.get(), Padding::ZERO);
        assert!(!twin.height.is_live());
    }

    #[test]
    fn a_motion_set_animates_every_field_under_one_curve() {
        const COLLAPSED: RowStyle = RowStyle {
            height: 0.0,
            pad: Padding {
                top: 0.0,
                right: 0.0,
                bottom: 0.0,
                left: 0.0,
            },
        };

        const EXPANDED: RowStyle = RowStyle {
            height: 48.0,
            pad: Padding {
                top: 8.0,
                right: 12.0,
                bottom: 8.0,
                left: 12.0,
            },
        };

        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let _ = m.to_set(key, FAST, COLLAPSED);
        let s = m.to_set(key, FAST, EXPANDED);

        assert_eq!(m.track_count(), 2, "one track per field, not per component");
        assert!(s.height.is_animating());
        assert!(s.pad.is_animating());

        let _ = clock.run(120);

        assert_eq!(s.height.get(), 48.0);
        assert_eq!(s.pad.get().left, 12.0);
        assert_eq!(s.pad.get().top, 8.0);
    }

    #[test]
    fn set_fields_keep_independent_identities() {
        let m = Motion::new();

        // Two different keys over the same set must not share tracks.
        let _ = m.to_set(
            key!("a"),
            FAST,
            RowStyle {
                height: 1.0,
                pad: Padding::ZERO,
            },
        );
        let _ = m.to_set(
            key!("b"),
            FAST,
            RowStyle {
                height: 2.0,
                pad: Padding::ZERO,
            },
        );

        assert_eq!(m.track_count(), 4);
    }

    mod scoped {
        crate::motion_set! {
            /// Fields keep their written visibility, and may carry options.
            pub(super) struct Scoped -> ScopedAnim {
                pub(super) shown: f32,
                pub(super) transform: crate::transform::TransformList
                    => Some(iced::Size::new(100.0, 50.0)),
                hidden: f32,
            }
        }

        impl Scoped {
            pub(super) fn new(transform: crate::transform::TransformList) -> Self {
                Self {
                    shown: 1.0,
                    transform,
                    hidden: 2.0,
                }
            }
        }

        impl ScopedAnim {
            /// A private field stays private: read through the type.
            pub(super) fn hidden(&self) -> f32 {
                self.hidden.get()
            }
        }
    }

    #[test]
    fn a_set_field_carries_its_options() {
        use crate::transform::TransformList;
        use crate::values::LengthPercentage;

        // Compiles: the options expression is typed as the field's
        // `Target::Options`, and `pub(super)` fields read from here.
        let m = Motion::new();
        let pct = |p| TransformList::new().translate_x(LengthPercentage::fraction(p));
        let curve = Curve::ease(crate::TimingFunction::Linear, Duration::from_secs(1));
        let s = m.to_set(key!("scoped"), curve.clone(), scoped::Scoped::new(pct(0.0)));
        assert_eq!(s.shown.get(), 1.0);
        let _ = s.transform;
        assert_eq!(s.hidden(), 2.0);
        let _ = m.to_set(key!("scoped"), curve, scoped::Scoped::new(pct(1.0)));
    }

    crate::motion_set! {
        struct MixedStyle -> AnimatedMixedStyle {
            opacity: f32,
            transform: crate::transform::TransformList,
            filter: crate::filter::FilterList,
            background: crate::gradient::Gradient,
            offset: crate::values::LengthPercentage,
            origin: crate::transform::TransformOrigin,
        }
    }

    #[test]
    fn motion_set_supports_mixed_target_types() {
        use crate::filter::FilterList;
        use crate::gradient::{Gradient, Side};
        use crate::transform::{TransformList, TransformOrigin};
        use crate::values::LengthPercentage;
        use iced::{Color, Degrees, Size};

        // Twin implements Default even for non-Copy structured Target outputs.
        let default_twin = AnimatedMixedStyle::default();
        assert_eq!(default_twin.opacity.get(), 0.0);
        assert!(default_twin.filter.get().is_identity());

        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let curve = crate::Curve::ease(
            crate::TimingFunction::Linear,
            std::time::Duration::from_millis(100),
        );

        let start = MixedStyle {
            opacity: 0.0,
            transform: TransformList::new().rotate(Degrees(0.0)),
            filter: FilterList::none().blur(0.0),
            background: Gradient::linear(Side::Right)
                .stop(Color::BLACK)
                .stop(Color::WHITE),
            offset: LengthPercentage::px(0.0),
            origin: TransformOrigin::CENTER,
        };
        let end = MixedStyle {
            opacity: 1.0,
            transform: TransformList::new().rotate(Degrees(90.0)),
            filter: FilterList::none().blur(10.0),
            background: Gradient::linear(Side::Right)
                .stop(Color::from_rgb(1.0, 0.0, 0.0))
                .stop(Color::from_rgb(0.0, 0.0, 1.0)),
            offset: LengthPercentage::px(40.0),
            origin: TransformOrigin::TOP_LEFT,
        };

        let _ = m.to_set(key, &curve, start);
        let animated = m.to_set(key, &curve, end.clone());

        let _ = clock.run(1);
        let _ = clock.run(3);
        assert!(animated.opacity.get() > 0.0 && animated.opacity.get() < 1.0);
        assert!(animated.transform.is_animating());
        assert!(animated.filter.is_animating());
        assert!(animated.background.is_animating());
        assert!(animated.offset.is_animating());
        assert!(animated.origin.is_animating());

        let _ = clock.run_until_settled();
        assert_eq!(animated.opacity.get(), 1.0);
        assert_eq!(
            animated.transform.get().resolve(Size::UNIT),
            crate::transform::TransformPose::from(end.transform.clone()).resolve(Size::UNIT)
        );
        assert_eq!(animated.filter.get(), end.filter);
        assert_eq!(animated.background.get().as_single(), Some(&end.background));
        assert_eq!(animated.offset.get(), end.offset);
        assert_eq!(animated.origin.get(), end.origin);
    }
}
