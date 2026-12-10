//! What the engine can interpolate, and how a widget reads it back.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};

use iced_core::{Color, Padding, Pixels, Point, Radians, Rectangle, Size, Vector, border::Radius};

use crate::compose::Compose;
use crate::interpolate::Interpolate;
use crate::keyframes::Keyframes;
use crate::structured::Source;
use crate::timeline::{Timeline, TimelineOptions, TimelineSample};
use crate::track::{Fill, Tier, Track, UNMARKED};

/// How many scalar components an engine track stores inline.
///
/// Four covers most types this crate animates (a colour, a padding, a corner
/// radius, a rectangle): such a value's track allocates nothing. A value with
/// more components — a 3D [`TransformOrigin`](crate::transform::TransformOrigin),
/// say — is still one track, with one timeline, phase and repeat cycle and a
/// spring (and so a velocity) per component; its components are stored on
/// the heap.
pub const INLINE_COMPONENTS: usize = crate::slots::INLINE;

/// Components read on the stack: a read of a value up to this size
/// allocates nothing.
const STACK_COMPONENTS: usize = 16;

/// A value the motion engine can interpolate.
///
/// Implementors decompose into [`COMPONENTS`] scalars that share a single
/// curve, so the parts of a colour or a padding move together. Any number
/// is allowed; up to [`INLINE_COMPONENTS`] are stored with no allocation.
/// Components are interpolated without range knowledge: a bouncy spring can
/// overshoot a colour channel past `1.0` or a length below `0.0`, so
/// consumers clamp where the type demands it.
///
/// `write` is handed exactly [`COMPONENTS`] slots, or more, and fills the
/// first [`COMPONENTS`]; `read` reads them back from at least that many.
///
/// [`COMPONENTS`]: Self::COMPONENTS
pub trait Animatable: Copy + 'static {
    /// How many scalars this type occupies.
    const COMPONENTS: usize;

    /// Writes this value's scalars into the first [`Self::COMPONENTS`] slots
    /// of `out`, which holds at least that many.
    fn write(self, out: &mut [f32]);

    /// Rebuilds a value from the first [`Self::COMPONENTS`] slots of `src`,
    /// which holds at least that many.
    fn read(src: &[f32]) -> Self;

    /// Adds `count` copies of `underlying` onto `self`, component by component
    /// (saturated in `f64`). Overridden by [`Color`] for premultiplied sRGB
    /// channel addition.
    #[doc(hidden)]
    #[must_use]
    fn __compose_add_scaled(self, underlying: Self, count: u32) -> Self {
        if count == 0 {
            return self;
        }
        let mut a = crate::slots::Slots::zeroed(Self::COMPONENTS);
        let mut b = crate::slots::Slots::zeroed(Self::COMPONENTS);
        self.write(&mut a);
        underlying.write(&mut b);
        let n = f64::from(count);
        for (slot, under) in a.iter_mut().zip(b.iter()) {
            *slot = crate::spring::saturate(f64::from(*slot) + n * f64::from(*under));
        }
        Self::read(&a)
    }
}

impl Animatable for f32 {
    const COMPONENTS: usize = 1;

    fn write(self, out: &mut [f32]) {
        out[0] = self;
    }

    fn read(src: &[f32]) -> Self {
        src[0]
    }
}

impl Animatable for Pixels {
    const COMPONENTS: usize = 1;

    fn write(self, out: &mut [f32]) {
        out[0] = self.0;
    }

    fn read(src: &[f32]) -> Self {
        Pixels(src[0])
    }
}

impl Animatable for Vector {
    const COMPONENTS: usize = 2;

    fn write(self, out: &mut [f32]) {
        out[0] = self.x;
        out[1] = self.y;
    }

    fn read(src: &[f32]) -> Self {
        Vector::new(src[0], src[1])
    }
}

impl Animatable for Size {
    const COMPONENTS: usize = 2;

    fn write(self, out: &mut [f32]) {
        out[0] = self.width;
        out[1] = self.height;
    }

    fn read(src: &[f32]) -> Self {
        Size::new(src[0], src[1])
    }
}

/// A colour blends premultiplied, as CSS interpolates colours (Color 4
/// §12.3): its components are `r·a, g·a, b·a, a`, so a fade between a
/// colour and transparent never darkens through grey. Read back, the
/// channels are divided by the alpha (in `f64`), and the alpha is clamped
/// to `[0, 1]` (an overshooting spring); a colour with no alpha left reads
/// as transparent black. An opaque colour comes back exactly; a translucent
/// one to within an `f32` rounding of its channels.
impl Animatable for Color {
    const COMPONENTS: usize = 4;

    fn write(self, out: &mut [f32]) {
        let a = f64::from(self.a);
        out[0] = (f64::from(self.r) * a) as f32;
        out[1] = (f64::from(self.g) * a) as f32;
        out[2] = (f64::from(self.b) * a) as f32;
        out[3] = self.a;
    }

    fn read(src: &[f32]) -> Self {
        let a = src[3];
        if a <= 0.0 || a.is_nan() {
            return Color::TRANSPARENT;
        }
        let divide = |c: f32| (f64::from(c) / f64::from(a)) as f32;
        Color {
            r: divide(src[0]),
            g: divide(src[1]),
            b: divide(src[2]),
            a: a.min(1.0),
        }
    }

    fn __compose_add_scaled(self, underlying: Self, count: u32) -> Self {
        crate::compose::add_srgb_color(self, underlying, count)
    }
}

impl Animatable for Padding {
    const COMPONENTS: usize = 4;

    fn write(self, out: &mut [f32]) {
        out[0] = self.top;
        out[1] = self.right;
        out[2] = self.bottom;
        out[3] = self.left;
    }

    fn read(src: &[f32]) -> Self {
        Padding {
            top: src[0],
            right: src[1],
            bottom: src[2],
            left: src[3],
        }
    }
}

impl Animatable for Radius {
    const COMPONENTS: usize = 4;

    fn write(self, out: &mut [f32]) {
        out[0] = self.top_left;
        out[1] = self.top_right;
        out[2] = self.bottom_right;
        out[3] = self.bottom_left;
    }

    fn read(src: &[f32]) -> Self {
        Radius {
            top_left: src[0],
            top_right: src[1],
            bottom_right: src[2],
            bottom_left: src[3],
        }
    }
}

impl Animatable for Point {
    const COMPONENTS: usize = 2;

    fn write(self, out: &mut [f32]) {
        out[0] = self.x;
        out[1] = self.y;
    }

    fn read(src: &[f32]) -> Self {
        Point::new(src[0], src[1])
    }
}

impl Animatable for Rectangle {
    const COMPONENTS: usize = 4;

    fn write(self, out: &mut [f32]) {
        out[0] = self.x;
        out[1] = self.y;
        out[2] = self.width;
        out[3] = self.height;
    }

    fn read(src: &[f32]) -> Self {
        Rectangle {
            x: src[0],
            y: src[1],
            width: src[2],
            height: src[3],
        }
    }
}

impl Animatable for Radians {
    const COMPONENTS: usize = 1;

    fn write(self, out: &mut [f32]) {
        out[0] = self.0;
    }

    fn read(src: &[f32]) -> Self {
        Radians(src[0])
    }
}

/// A value that may be animated, resolved at the moment it is used.
///
/// `T` converts into `Anim<T>` for free, so a call site reads identically
/// whether the value is constant or animated:
///
/// ```
/// use iced_animate::Anim;
/// let constant: Anim<f32> = 16.0.into();
/// assert_eq!(constant.get(), 16.0);
/// ```
///
/// The distinction that matters is *when* [`get`] is called. A value read
/// while building the view freezes until the next rebuild; a value read inside
/// a widget's `layout` or `draw` follows the animation frame by frame. Widgets
/// therefore store the `Anim<T>` and resolve it themselves.
///
/// # Lifetime
///
/// A handle is a reference: the engine never collects a track while an
/// `Anim` for it exists, and a track re-declared with [`Motion::to`] (or
/// read with [`get`]) in a build is kept for a few builds after. A key that
/// is neither declared nor held is collected once its track has settled; the
/// next `to` for that key then creates a fresh track sitting at its target.
/// So either store the handle (a widget's `tree::State`, for instance) or
/// re-declare the key on every rebuild, both are fine, holding nothing is
/// not. A read ([`get`]) touches the track, so a settled track whose last
/// handle is dropped still gets a grace period of a few builds
/// (`GC_IDLE_BUILDS`, currently 3) after the build in which it was last read;
/// an unreferenced running [`Repeat::forever`](crate::Repeat::forever) track
/// is collected as soon as the next build closes.
///
/// A handle made with [`map`](Self::map) holds the same track and counts
/// as a handle on it.
///
/// [`get`]: Self::get
/// [`Motion::to`]: crate::Motion::to
#[derive(Debug, Clone)]
pub struct Anim<T> {
    inner: Inner<T>,
}

/// Which of a track's two published states a handle is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reading {
    /// Where it is now: [`Anim::get`].
    Value,
    /// Where it is headed: [`Anim::target`].
    Target,
}

impl Reading {
    /// Reads `track` through `read`, its components gathered on the stack
    /// (on the heap only past [`STACK_COMPONENTS`]).
    pub(crate) fn read<T>(self, track: &Track, read: fn(&[f32]) -> T) -> T {
        let components = track.components();
        let mut stack = [0.0; STACK_COMPONENTS];
        let mut heap = Vec::new();
        let slots: &mut [f32] = if components <= STACK_COMPONENTS {
            &mut stack[..components]
        } else {
            heap.resize(components, 0.0);
            &mut heap
        };
        match self {
            Self::Value => track.value_into(slots),
            Self::Target => track.target_into(slots),
        }
        read(slots)
    }
}

/// A projection from a track to the value a derived handle reads.
///
/// It is handed the track itself rather than a copy of its slots, so that
/// a projection which reads more than the slots — a transition's ends —
/// can order its loads against the track's (see
/// [`Track::restart_with`]).
type Project<T> = Arc<dyn Fn(&Track, Reading) -> T + Send + Sync>;

/// A live driver backing one layer of a composed [`Anim`] stack.
#[derive(Clone)]
pub(crate) enum Driver {
    Track(Arc<Track>),
    Group(Arc<dyn Source>),
    Progress(Progress),
    Timeline(Arc<Timeline>),
    Stack(Arc<StackDrivers>),
}

/// All live drivers held by an [`Inner::Stack`] handle (tracks, structured
/// groups, manual progresses, scroll/view timelines, and nested stacks).
pub(crate) struct StackDrivers {
    drivers: Box<[Driver]>,
}

impl StackDrivers {
    pub(crate) fn new(drivers: Vec<Driver>) -> Arc<Self> {
        Arc::new(Self {
            drivers: drivers.into_boxed_slice(),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.drivers.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.drivers.is_empty()
    }

    pub(crate) fn touch(&self) {
        for driver in &self.drivers {
            match driver {
                Driver::Track(track) => track.touch(),
                Driver::Group(source) => crate::structured::touch(&**source),
                Driver::Stack(stack) => stack.touch(),
                Driver::Progress(_) | Driver::Timeline(_) => {}
            }
        }
    }

    pub(crate) fn is_animating(&self) -> bool {
        self.drivers.iter().any(|driver| match driver {
            Driver::Track(track) => track.is_moving(),
            Driver::Group(source) => !crate::structured::settled(&**source),
            Driver::Stack(stack) => stack.is_animating(),
            Driver::Progress(_) | Driver::Timeline(_) => false,
        })
    }

    pub(crate) fn mark_tier(&self, tier: Tier) {
        for driver in &self.drivers {
            match driver {
                Driver::Track(track) => track.mark_tier(tier),
                Driver::Group(source) => source.mark_tier(tier),
                Driver::Progress(progress) => progress.mark_tier(tier),
                Driver::Timeline(timeline) => timeline.mark_tier(tier),
                Driver::Stack(stack) => stack.mark_tier(tier),
            }
        }
    }

    pub(crate) fn tier(&self) -> Option<Tier> {
        self.drivers
            .iter()
            .filter_map(|driver| match driver {
                Driver::Track(track) => track.tier(),
                Driver::Group(source) => source.tier(),
                Driver::Progress(progress) => progress.tier(),
                Driver::Timeline(timeline) => timeline.tier(),
                Driver::Stack(stack) => stack.tier(),
            })
            .max()
    }

    pub(crate) fn driven_version(&self) -> Option<u64> {
        let mut acc: Option<u64> = None;
        let mut idx = 0_u64;
        self.mix_driven_versions(&mut acc, &mut idx);
        acc
    }

    fn mix_driven_versions(&self, acc: &mut Option<u64>, idx: &mut u64) {
        for driver in &self.drivers {
            match driver {
                Driver::Progress(progress) => {
                    mix_version(acc, *idx, progress.version());
                    *idx = idx.wrapping_add(1);
                }
                Driver::Timeline(timeline) => {
                    mix_version(acc, *idx, timeline.version());
                    *idx = idx.wrapping_add(1);
                }
                Driver::Stack(stack) => stack.mix_driven_versions(acc, idx),
                Driver::Track(_) | Driver::Group(_) => {}
            }
        }
    }
}

#[derive(Clone)]
enum Inner<T> {
    Const(T),
    /// A track read as `T`: the projection is the type's own
    /// [`Animatable::read`], kept as a plain function pointer so that the
    /// variant needs no bound on `T` and allocates nothing.
    Live(Arc<Track>, fn(&[f32]) -> T),
    /// A value computed from another track's, every time it is read: a point
    /// on a path from a progress, say. See [`Anim::map`].
    Derived(Arc<Track>, Project<T>),
    /// A structured value read from a group of tracks, one per leaf (see
    /// `crate::structured`).
    Group(Arc<dyn Source>, GroupProject<T>),
    /// A value computed from a progress someone else drives (a scroll
    /// timeline): see [`Anim::driven`].
    Driven(Progress, Arc<dyn Fn(f32) -> T + Send + Sync>),
    /// A value computed from a scroll, view, or progress [`Timeline`]: see
    /// [`Anim::from_timeline`], [`Anim::from_timeline_with`], and
    /// [`Anim::on_timeline`].
    Timeline(Arc<Timeline>, Arc<dyn Fn() -> T + Send + Sync>),
    /// A value composed from a stack of animation layers (clock tracks,
    /// timelines, and/or nested [`Anim`] handles): see [`Anim::compose`].
    Stack(Arc<StackDrivers>, GroupProject<T>),
}

/// A projection from a group of tracks.
type GroupProject<T> = Arc<dyn Fn(Reading) -> T + Send + Sync>;

impl<T: std::fmt::Debug> std::fmt::Debug for Inner<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Const(value) => f.debug_tuple("Const").field(value).finish(),
            Self::Live(track, _) => f.debug_tuple("Live").field(track).finish(),
            Self::Derived(track, _) => f
                .debug_tuple("Derived")
                .field(track)
                .finish_non_exhaustive(),
            Self::Group(source, _) => f
                .debug_struct("Group")
                .field("leaves", &source.leaf_count())
                .finish_non_exhaustive(),
            Self::Driven(progress, _) => f
                .debug_tuple("Driven")
                .field(&progress.get())
                .finish_non_exhaustive(),
            Self::Timeline(timeline, _) => f
                .debug_tuple("Timeline")
                .field(timeline)
                .finish_non_exhaustive(),
            Self::Stack(drivers, _) => f
                .debug_struct("Stack")
                .field("drivers", &drivers.len())
                .finish_non_exhaustive(),
        }
    }
}

impl<T: Animatable> Anim<T> {
    pub(crate) fn live(track: Arc<Track>) -> Self {
        Self {
            inner: Inner::Live(track, T::read),
        }
    }

    /// Re-types a single-component handle by reinterpreting its scalar slot
    /// (`T::write` followed by `U::read`).
    ///
    /// Both `T` and `U` must have `COMPONENTS == 1` and agree on the meaning of
    /// slot `0` (such as [`Pixels`](iced_core::Pixels) and `f32`). Every handle
    /// variant — constant, live, derived, or grouped — performs the same
    /// slot-preserving conversion; a live handle shares the underlying track
    /// with zero extra allocation.
    pub(crate) fn retype<U: Animatable>(self) -> Anim<U> {
        fn cast<T: Animatable, U: Animatable>(value: T) -> U {
            let mut slot = [0.0];
            value.write(&mut slot);
            U::read(&slot)
        }

        const { assert!(T::COMPONENTS == 1 && U::COMPONENTS == 1) };

        match self.inner {
            Inner::Const(value) => Anim::constant(cast(value)),
            Inner::Live(track, _) => Anim::live(track),
            Inner::Derived(track, project) => Anim {
                inner: Inner::Derived(
                    track,
                    Arc::new(move |track, reading| cast(project(track, reading))),
                ),
            },
            Inner::Group(source, project) => Anim {
                inner: Inner::Group(source, Arc::new(move |reading| cast(project(reading)))),
            },
            Inner::Driven(progress, project) => Anim {
                inner: Inner::Driven(progress, Arc::new(move |p| cast(project(p)))),
            },
            Inner::Timeline(timeline, project) => Anim {
                inner: Inner::Timeline(timeline, Arc::new(move || cast(project()))),
            },
            Inner::Stack(drivers, project) => Anim {
                inner: Inner::Stack(drivers, Arc::new(move |reading| cast(project(reading)))),
            },
        }
    }
}

impl<T: Clone + 'static> Anim<T> {
    /// A value that never moves.
    #[must_use]
    pub const fn constant(value: T) -> Self {
        Self {
            inner: Inner::Const(value),
        }
    }

    /// A handle whose value is `project` of `track`, computed on every
    /// read: how a structured value is read through a progress.
    pub(crate) fn derived(
        track: Arc<Track>,
        project: impl Fn(&Track, Reading) -> T + Send + Sync + 'static,
    ) -> Self {
        Self {
            inner: Inner::Derived(track, Arc::new(project)),
        }
    }

    /// A handle on a group of tracks, its value `project` of them.
    pub(crate) fn group(
        source: Arc<dyn Source>,
        project: impl Fn(Reading) -> T + Send + Sync + 'static,
    ) -> Self {
        Self {
            inner: Inner::Group(source, Arc::new(project)),
        }
    }

    /// A handle on a stack of animation layers, its value `project` of them.
    pub(crate) fn stack(
        drivers: Arc<StackDrivers>,
        project: impl Fn(Reading) -> T + Send + Sync + 'static,
    ) -> Self {
        Self {
            inner: Inner::Stack(drivers, Arc::new(project)),
        }
    }

    /// The live driver backing this handle, or `None` for a constant.
    pub(crate) fn driver(&self) -> Option<Driver> {
        match &self.inner {
            Inner::Const(_) => None,
            Inner::Live(track, _) | Inner::Derived(track, _) => {
                Some(Driver::Track(Arc::clone(track)))
            }
            Inner::Group(source, _) => Some(Driver::Group(Arc::clone(source))),
            Inner::Driven(progress, _) => Some(Driver::Progress(progress.clone())),
            Inner::Timeline(timeline, _) => Some(Driver::Timeline(Arc::clone(timeline))),
            Inner::Stack(drivers, _) => Some(Driver::Stack(Arc::clone(drivers))),
        }
    }

    /// A handle whose value is `f` of this one's, computed on every read.
    ///
    /// This is how one track drives a value of another type: a progress
    /// becomes a point on a path, a pose, a colour from a ramp.
    ///
    /// ```
    /// use iced_animate::Anim;
    /// let progress: Anim<f32> = 0.5.into();
    /// let width = progress.map(|t| 40.0 + 200.0 * t);
    /// assert_eq!(width.get(), 140.0);
    /// ```
    ///
    /// The mapped handle *is* a handle on the same track: it keeps the track
    /// alive exactly as the original does, it animates while the track
    /// moves, and [`mark_tier`](Self::mark_tier) on it raises the track's
    /// tier. A track read through two handles pays for the most expensive of
    /// them — map a progress into a `Cached::translate` and also into a
    /// width, and the whole track is `Tier::Layout`.
    ///
    /// `f` runs on every [`get`](Self::get) and [`target`](Self::target),
    /// inside `draw` or `layout`: keep it cheap, and precompute anything
    /// heavy (a path's length table) outside it.
    ///
    /// `U` need not be [`Animatable`]: a progress can be mapped into any
    /// value at all, such as a
    /// [`TransformList`](crate::transform::TransformList) blended by it.
    #[must_use]
    pub fn map<U: Clone + 'static>(&self, f: impl Fn(T) -> U + Send + Sync + 'static) -> Anim<U> {
        match &self.inner {
            Inner::Const(value) => Anim::constant(f(value.clone())),
            Inner::Live(track, read) => {
                let read = *read;
                Anim {
                    inner: Inner::Derived(
                        Arc::clone(track),
                        Arc::new(move |track, reading| f(reading.read(track, read))),
                    ),
                }
            }
            Inner::Derived(track, project) => {
                let project = Arc::clone(project);
                Anim {
                    inner: Inner::Derived(
                        Arc::clone(track),
                        Arc::new(move |track, reading| f(project(track, reading))),
                    ),
                }
            }
            Inner::Group(source, project) => {
                let project = Arc::clone(project);
                Anim {
                    inner: Inner::Group(
                        Arc::clone(source),
                        Arc::new(move |reading| f(project(reading))),
                    ),
                }
            }
            Inner::Driven(progress, project) => {
                let project = Arc::clone(project);
                Anim {
                    inner: Inner::Driven(progress.clone(), Arc::new(move |p| f(project(p)))),
                }
            }
            Inner::Timeline(timeline, project) => {
                let project = Arc::clone(project);
                Anim {
                    inner: Inner::Timeline(Arc::clone(timeline), Arc::new(move || f(project()))),
                }
            }
            Inner::Stack(drivers, project) => {
                let project = Arc::clone(project);
                Anim {
                    inner: Inner::Stack(
                        Arc::clone(drivers),
                        Arc::new(move |reading| f(project(reading))),
                    ),
                }
            }
        }
    }

    /// Resolves the current value.
    ///
    /// Call this inside `layout` or `draw`, not while building the view.
    /// Reads take no lock: the tick publishes each component into an atomic.
    ///
    /// **Not for cross-thread use.** `Anim` is `Send + Sync` so that every
    /// engine method can take `&self`, but a multi-component value read from
    /// another thread while the engine ticks may tear (one channel from this
    /// frame, another from the next). The engine is single-threaded by
    /// design. A [`Motion::transition`](crate::Motion::transition) handle
    /// is the exception: it reads one progress against the ends it belongs
    /// to, from any thread.
    #[must_use]
    pub fn get(&self) -> T {
        match &self.inner {
            Inner::Const(value) => value.clone(),
            Inner::Live(track, read) => {
                track.touch();
                Reading::Value.read(track, *read)
            }
            Inner::Derived(track, project) => {
                track.touch();
                project(track, Reading::Value)
            }
            Inner::Group(source, project) => {
                crate::structured::touch(&**source);
                project(Reading::Value)
            }
            Inner::Driven(progress, project) => project(progress.get()),
            Inner::Timeline(_, project) => project(),
            Inner::Stack(drivers, project) => {
                drivers.touch();
                project(Reading::Value)
            }
        }
    }

    /// Resolves the value this handle is heading for: the target the view
    /// last gave [`Motion::to`], or the resting value once it has arrived.
    ///
    /// Read it where a widget needs the end of an animation before the
    /// animation gets there — laying text out at its final font weight, say,
    /// so the line does not change width while the weight moves. Like
    /// [`get`], the read takes no lock.
    ///
    /// [`get`]: Self::get
    /// [`Motion::to`]: crate::Motion::to
    #[must_use]
    pub fn target(&self) -> T {
        match &self.inner {
            Inner::Const(value) => value.clone(),
            Inner::Live(track, read) => {
                track.touch();
                Reading::Target.read(track, *read)
            }
            Inner::Derived(track, project) => {
                track.touch();
                project(track, Reading::Target)
            }
            Inner::Group(source, project) => {
                crate::structured::touch(&**source);
                project(Reading::Target)
            }
            Inner::Driven(progress, project) => project(progress.get()),
            Inner::Timeline(_, project) => project(),
            Inner::Stack(drivers, project) => {
                drivers.touch();
                project(Reading::Target)
            }
        }
    }

    /// Returns `true` if this value is currently in motion.
    #[must_use]
    pub fn is_animating(&self) -> bool {
        match &self.inner {
            Inner::Const(_) | Inner::Driven(..) | Inner::Timeline(..) => false,
            Inner::Live(track, _) | Inner::Derived(track, _) => track.is_moving(),
            Inner::Group(source, _) => !crate::structured::settled(&**source),
            Inner::Stack(drivers, _) => drivers.is_animating(),
        }
    }

    /// Returns `true` if this value is bound to an engine track or external
    /// driver (whether or not it is moving right now).
    #[must_use]
    pub fn is_live(&self) -> bool {
        match &self.inner {
            Inner::Const(_) => false,
            Inner::Live(..)
            | Inner::Derived(..)
            | Inner::Group(..)
            | Inner::Driven(..)
            | Inner::Timeline(..) => true,
            Inner::Stack(drivers, _) => !drivers.is_empty(),
        }
    }

    /// Raises the presentation cost of the underlying track or timeline to at
    /// least `tier`. A no-op for a constant.
    ///
    /// Called by the widget that binds the value, since only the consumer
    /// knows whether it reads the value in `layout`, in `draw`, or hands it
    /// to the compositor.
    pub fn mark_tier(&self, tier: Tier) {
        match &self.inner {
            Inner::Const(_) => {}
            Inner::Live(track, _) | Inner::Derived(track, _) => track.mark_tier(tier),
            Inner::Group(source, _) => source.mark_tier(tier),
            Inner::Driven(progress, _) => progress.mark_tier(tier),
            Inner::Timeline(timeline, _) => timeline.mark_tier(tier),
            Inner::Stack(drivers, _) => drivers.mark_tier(tier),
        }
    }

    /// The presentation tier of the underlying track or timeline: `None` for a
    /// constant and for a live value no widget has marked yet (the engine then
    /// treats it as [`Tier::Paint`]).
    #[must_use]
    pub fn tier(&self) -> Option<Tier> {
        match &self.inner {
            Inner::Const(_) => None,
            Inner::Live(track, _) | Inner::Derived(track, _) => track.tier(),
            Inner::Group(source, _) => source.tier(),
            Inner::Driven(progress, _) => progress.tier(),
            Inner::Timeline(timeline, _) => timeline.tier(),
            Inner::Stack(drivers, _) => drivers.tier(),
        }
    }

    /// The monotonic version of the external driver ([`Progress`] or
    /// [`Timeline`]) backing this handle, or `None` for constants and
    /// clock-driven engine tracks.
    ///
    /// Widgets poll this in `update` to detect scroll- or progress-driven
    /// changes and invalidate layout or request a redraw only when the driver
    /// actually changed.
    #[must_use]
    pub fn driven_version(&self) -> Option<u64> {
        match &self.inner {
            Inner::Driven(progress, _) => Some(progress.version()),
            Inner::Timeline(timeline, _) => Some(timeline.version()),
            Inner::Stack(drivers, _) => drivers.driven_version(),
            Inner::Const(_) | Inner::Live(..) | Inner::Derived(..) | Inner::Group(..) => None,
        }
    }
}

struct ProgressInner {
    value: AtomicU32,
    version: AtomicU64,
    tier: AtomicU8,
}

/// A progress someone other than the engine drives: a scroll timeline's
/// position, a gesture, a slider. Cheap to clone: every clone is the same
/// progress.
///
/// The host writes it ([`set`](Self::set)) and requests the redraw the
/// change needs; handles made with [`Anim::driven`] read it on every
/// [`get`](Anim::get). The engine never ticks it, so a driven handle never
/// asks for frames ([`Anim::is_animating`] is `false`).
///
/// ```
/// use iced_animate::{Anim, Keyframes, Progress};
///
/// let scroll = Progress::new(0.0);
/// let fade = Keyframes::between(0.0_f32, 1.0);
/// let opacity = Anim::driven(&scroll, move |p| fade.at(p));
/// scroll.set(0.25);
/// assert_eq!(opacity.get(), 0.25);
/// ```
#[derive(Clone)]
pub struct Progress(Arc<ProgressInner>);

impl std::fmt::Debug for Progress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Progress")
            .field("value", &self.get())
            .field("version", &self.version())
            .field("tier", &self.tier())
            .finish()
    }
}

impl Progress {
    /// A progress starting at `value`.
    #[must_use]
    pub fn new(value: f32) -> Self {
        Self(Arc::new(ProgressInner {
            value: AtomicU32::new(Self::sanitise(value).to_bits()),
            version: AtomicU64::new(0),
            tier: AtomicU8::new(UNMARKED),
        }))
    }

    fn sanitise(value: f32) -> f32 {
        if value.is_finite() { value } else { 0.0 }
    }

    /// Moves the progress to `value` (a non-finite one counts as `0`),
    /// advancing [`version`](Self::version) when the sanitised bit pattern
    /// changes.
    pub fn set(&self, value: f32) {
        let _ = self.set_checked(value);
    }

    /// Moves the progress to `value` (a non-finite one counts as `0`) and
    /// returns `true` if and only if the stored value bitwise-changed.
    #[allow(clippy::must_use_candidate)]
    pub fn set_checked(&self, value: f32) -> bool {
        let next = Self::sanitise(value).to_bits();
        let prev = self.0.value.swap(next, Ordering::AcqRel);
        if prev == next {
            false
        } else {
            let _ = self.0.version.fetch_add(1, Ordering::Release);
            true
        }
    }

    /// The progress now.
    #[must_use]
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.value.load(Ordering::Acquire))
    }

    /// Monotonic counter incremented whenever [`set`](Self::set) or
    /// [`set_checked`](Self::set_checked) changes the stored value.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.0.version.load(Ordering::Acquire)
    }

    /// Highest presentation [`Tier`] marked by any widget bound to this
    /// progress, or `None` if unmarked.
    #[must_use]
    pub fn tier(&self) -> Option<Tier> {
        Tier::from_mark(self.0.tier.load(Ordering::Relaxed))
    }

    /// Raises the presentation tier of this progress to at least `tier`.
    pub fn mark_tier(&self, tier: Tier) {
        let _ = self.0.tier.fetch_max(tier.mark(), Ordering::Relaxed);
    }
}

impl Default for Progress {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl<T: Interpolate> Anim<T> {
    /// A handle that samples `keyframes` along `timeline` with
    /// [`Fill::Both`] and linear timing.
    ///
    /// Because no separate underlying value is supplied, the base value (used
    /// while `timeline` is inactive) defaults to `keyframes.at(0.0)`, and
    /// [`Fill::Both`] holds the first keyframe before the active range and the
    /// last keyframe after it. Use [`from_timeline_with`](Self::from_timeline_with)
    /// when you need an explicit underlying value or CSS's default
    /// [`Fill::None`].
    #[must_use]
    pub fn from_timeline(timeline: impl Into<Timeline>, keyframes: Keyframes<T>) -> Self {
        let base = keyframes.at(0.0);
        let options = TimelineOptions::default().with_fill(Fill::Both);
        Self::from_timeline_with(timeline, keyframes, base, options)
    }

    /// A handle that samples `keyframes` along `timeline` with an explicit
    /// underlying `base` value and [`TimelineOptions`].
    ///
    /// While `timeline` is inactive, or outside its active range where
    /// `options.fill` does not cover the phase, [`get`](Self::get) returns
    /// `base`.
    #[must_use]
    pub fn from_timeline_with(
        timeline: impl Into<Timeline>,
        keyframes: Keyframes<T>,
        base: T,
        options: TimelineOptions,
    ) -> Self {
        let timeline = Arc::new(timeline.into());
        let read = Arc::clone(&timeline);
        Self {
            inner: Inner::Timeline(
                timeline,
                Arc::new(move || read.evaluate(&keyframes, &base, &options)),
            ),
        }
    }
}

impl<T: Compose> Anim<T> {
    /// A handle that samples `keyframes` along `timeline` with Web Animations
    /// composition ([`CompositeOperation`](crate::CompositeOperation),
    /// [`IterationCompositeOperation`](crate::IterationCompositeOperation), and
    /// implicit neutral endpoints from [`Keyframes::partial`]) against `base`.
    ///
    /// While `timeline` is inactive, or outside its active range where
    /// `options.fill` does not cover the phase, [`get`](Self::get) returns
    /// `base`.
    #[must_use]
    pub fn from_timeline_composed(
        timeline: impl Into<Timeline>,
        keyframes: Keyframes<T>,
        base: T,
        options: TimelineOptions,
    ) -> Self {
        let timeline = Arc::new(timeline.into());
        let read = Arc::clone(&timeline);
        Self {
            inner: Inner::Timeline(
                timeline,
                Arc::new(move || read.evaluate_composed(&keyframes, &base, &options)),
            ),
        }
    }
}

impl<T: Clone + 'static> Anim<T> {
    /// A handle whose value is `f` of `progress`, computed on every read:
    /// how a value follows a progress the host drives (CSS scroll-driven
    /// animations). Sample a [`Keyframes`](crate::Keyframes) list, or
    /// [`Interpolate`](crate::Interpolate) two ends, in `f`.
    #[must_use]
    pub fn driven(progress: &Progress, f: impl Fn(f32) -> T + Send + Sync + 'static) -> Self {
        Self {
            inner: Inner::Driven(progress.clone(), Arc::new(f)),
        }
    }

    /// A handle whose value is `f` of `timeline.sample()`, computed on every
    /// read.
    ///
    /// `f` receives `None` while `timeline` is inactive and `Some(sample)`
    /// while active.
    #[must_use]
    pub fn on_timeline(
        timeline: impl Into<Timeline>,
        f: impl Fn(Option<TimelineSample>) -> T + Send + Sync + 'static,
    ) -> Self {
        let timeline = Arc::new(timeline.into());
        let read = Arc::clone(&timeline);
        Self {
            inner: Inner::Timeline(timeline, Arc::new(move || f(read.sample()))),
        }
    }
}

/// Mixes one externally driven version `version` at slot `idx` into `acc`.
fn mix_version(acc: &mut Option<u64>, idx: u64, version: u64) {
    let state = acc.unwrap_or(0x9E37_79B9_7F4A_7C15);
    let mixed = (state ^ version.wrapping_add(idx)).wrapping_mul(0x517C_C1B7_2722_0A95);
    *acc = Some(mixed ^ (mixed >> 32));
}

/// Combines the optional driven versions of a widget's handles into a single
/// digest, or `None` when none of the handles is externally driven.
pub(crate) fn combine_driven_versions(versions: &[Option<u64>]) -> Option<u64> {
    let mut acc: Option<u64> = None;
    for (idx, version) in versions.iter().enumerate() {
        if let Some(v) = version {
            mix_version(&mut acc, idx as u64, *v);
        }
    }
    acc
}

/// Tracks the last-seen versions of externally driven ([`Progress`] /
/// [`Timeline`]) handles on a widget so `Widget::update` invalidates layout or
/// requests a redraw only when a driver actually changed.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct DrivenTracker {
    seeded: bool,
    layout: Option<u64>,
    paint: Option<u64>,
}

impl DrivenTracker {
    /// Seeds initial versions during the first `layout` pass (if not yet
    /// seeded) so a driver update occurring before the first `update` is not
    /// missed.
    pub(crate) fn seed_if_unseeded(&mut self, layout: Option<u64>, paint: Option<u64>) {
        if !self.seeded {
            self.seeded = true;
            self.layout = layout;
            self.paint = paint;
        }
    }

    /// Compares current `layout` and `paint` driven versions against the last
    /// seen values, invalidating `shell` only on an actual change.
    ///
    /// On the first call (if not already seeded by `layout`), stores the
    /// current versions without requesting a spurious redraw or relayout.
    pub(crate) fn check<Message>(
        &mut self,
        layout: Option<u64>,
        paint: Option<u64>,
        shell: &mut iced_core::Shell<'_, Message>,
    ) {
        if !self.seeded {
            self.seeded = true;
            self.layout = layout;
            self.paint = paint;
            return;
        }
        if layout != self.layout {
            self.layout = layout;
            self.paint = paint;
            shell.invalidate_layout();
            shell.request_redraw();
        } else if paint != self.paint {
            self.paint = paint;
            shell.request_redraw();
        }
    }
}

impl<T: Animatable> From<T> for Anim<T> {
    fn from(value: T) -> Self {
        Self::constant(value)
    }
}

/// A borrowed handle converts into a clone of it, for any value a handle
/// can be read as — a structured one such as a
/// [`TransformList`](crate::transform::TransformList) included — so a
/// setter taking `impl Into<Anim<T>>` accepts `&handle` as it accepts
/// `handle.clone()`.
impl<T: Clone + 'static> From<&Anim<T>> for Anim<T> {
    fn from(value: &Anim<T>) -> Self {
        value.clone()
    }
}

impl<T: Clone + Default + 'static> Default for Anim<T> {
    fn default() -> Self {
        Self::constant(T::default())
    }
}

#[cfg(test)]
mod borrowed_conversion {
    use crate::Anim;
    use crate::filter::FilterList;
    use crate::transform::{TransformList, TransformOrigin};
    use crate::values::LengthPercentage;

    /// A setter taking `impl Into<Anim<T>>` accepts a borrowed handle of any
    /// readable `T`, structured values included, as it accepts a clone.
    #[test]
    fn a_borrowed_handle_of_a_structured_value_converts() {
        fn take(value: impl Into<Anim<TransformList>>) -> Anim<TransformList> {
            value.into()
        }
        let handle = Anim::constant(TransformList::new().scale(2.0, 1.0));
        assert_eq!(take(&handle).get(), handle.get());
    }

    #[test]
    fn structured_values_convert_and_default_into_anim() {
        fn take_lp(value: impl Into<Anim<LengthPercentage>>) -> Anim<LengthPercentage> {
            value.into()
        }
        assert_eq!(
            take_lp(LengthPercentage::px(10.0)).get(),
            LengthPercentage::px(10.0)
        );
        assert_eq!(
            Anim::<LengthPercentage>::from(LengthPercentage::px(10.0)).get(),
            LengthPercentage::px(10.0)
        );
        assert_eq!(
            Anim::<LengthPercentage>::default().get(),
            LengthPercentage::ZERO
        );
        assert_eq!(
            Anim::<TransformOrigin>::default().get(),
            TransformOrigin::CENTER
        );
        assert_eq!(Anim::<FilterList>::default().get(), FilterList::none());
    }
}

#[cfg(test)]
mod tests {
    use iced_core::{Point, Radians, Rectangle};

    use super::{Animatable, INLINE_COMPONENTS};
    use std::time::Duration;

    use iced::Color;

    use crate::testing::FrameClock;
    use crate::{Anim, Curve, Motion, SpringParams, Tier, key};

    fn round_trip<T: Animatable + PartialEq + std::fmt::Debug>(value: T) {
        let mut slots = [f32::NAN; INLINE_COMPONENTS];
        value.write(&mut slots);
        assert!(
            slots[..T::COMPONENTS].iter().all(|v| v.is_finite()),
            "every declared component is written"
        );
        assert_eq!(T::read(&slots), value);
    }

    #[test]
    fn iced_geometry_types_round_trip() {
        round_trip(Point::new(1.0, -2.0));
        round_trip(Rectangle::new(
            Point::new(1.0, 2.0),
            iced_core::Size::new(3.0, 4.0),
        ));
        round_trip(Radians(1.5));
    }

    #[test]
    fn a_handle_converts_from_a_reference_and_defaults_to_the_type_default() {
        let a: crate::Anim<f32> = 3.0.into();
        let b = crate::Anim::from(&a);
        assert_eq!(b.get(), 3.0);
        assert_eq!(
            crate::Anim::<iced_core::Padding>::default().get(),
            iced_core::Padding::ZERO
        );
    }

    #[test]
    #[allow(clippy::assertions_on_constants)] // pins the public constant
    fn the_inline_size_is_public_and_four() {
        assert_eq!(INLINE_COMPONENTS, 4);
        assert!(<Rectangle as Animatable>::COMPONENTS <= INLINE_COMPONENTS);
    }

    /// Six numbers: more than a track stores inline.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Six([f32; 6]);

    impl Animatable for Six {
        const COMPONENTS: usize = 6;

        fn write(self, out: &mut [f32]) {
            out[..6].copy_from_slice(&self.0);
        }

        fn read(src: &[f32]) -> Self {
            Self(std::array::from_fn(|i| src[i]))
        }
    }

    #[test]
    fn a_value_stored_on_the_heap_animates_every_component() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let _ = m.to(k, FAST, Six([0.0; 6]));
        let value = m.to(k, FAST, Six([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        assert!(value.is_animating());
        assert_eq!(value.target(), Six([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let _ = clock.run(3);
        let mid = value.get().0;
        assert!(
            mid.iter()
                .zip(1..=6)
                .all(|(v, end)| *v > 0.0 && *v < end as f32),
            "{mid:?}"
        );
        // The components move together under one curve: every one has come
        // the same share of its way.
        assert!((mid[5] / 6.0 - mid[0]).abs() < 1e-4, "{mid:?}");
        let _ = clock.run_until_settled();
        assert_eq!(value.get(), Six([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        assert!(!value.is_animating());
        value.mark_tier(Tier::Composite);
        assert_eq!(value.tier(), Some(Tier::Composite));
        assert_eq!(value.map(|six| six.0[5]).get(), 6.0);
    }

    /// A retarget keeps every component's velocity, a heap-stored one's too: a
    /// spring sent back mid-flight carries on forward for a moment.
    #[test]
    fn a_retarget_keeps_the_velocity_of_every_component() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let _ = m.to(k, FAST, Six([0.0; 6]));
        let _ = m.to(k, FAST, Six([10.0; 6]));
        let _ = clock.run(3);
        let before = m.get::<Six>(k).expect("declared").get().0;
        let value = m.to(k, FAST, Six([0.0; 6]));
        let _ = clock.run(1);
        let after = value.get().0;
        for i in 0..6 {
            assert!(
                after[i] > before[i],
                "component {i} kept moving on: {before:?} {after:?}"
            );
        }
    }

    /// A wide value's exit is over only when every component
    /// has settled; so is its entrance.
    #[test]
    fn presence_waits_for_every_component() {
        use crate::Presence;
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let leaving = key!();
        let _ = m.to(leaving, FAST, Six([0.0; 6]));
        let value = m.retire(leaving, FAST, Six([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]));
        assert!(value.is_animating());
        assert_eq!(
            m.presence(leaving),
            Presence::Exiting,
            "the last components still move"
        );

        let entering = key!();
        let entered = m.enter(
            entering,
            FAST,
            Six([0.0; 6]),
            Six([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
        );
        assert!(entered.is_animating());
        assert_eq!(m.presence(entering), Presence::Entering);

        let _ = clock.run_until_settled();
        assert_eq!(m.presence(leaving), Presence::Gone);
        assert_eq!(m.presence(entering), Presence::Present);
    }

    /// No part of a wide value is collected while another still moves:
    /// re-declaring the key later must find all of it where it was.
    #[test]
    fn a_wide_value_is_collected_whole() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        // Only the last components move; nothing holds or re-declares the
        // value.
        let _ = m.to(k, FAST, Six([0.0; 6]));
        drop(m.to(k, FAST, Six([0.0, 0.0, 0.0, 0.0, 9.0, 9.0])));
        for _ in 0..=crate::engine::GC_IDLE_BUILDS + 1 {
            m.end_build();
            let _ = clock.run(1);
            m.collect();
        }
        // The first components settled long ago; the last are still moving,
        // so the value is still there, all of it.
        let found = m
            .get::<Six>(k)
            .expect("nothing collected while part of it moves");
        assert!(found.is_animating());
    }

    /// Retargeting one component of a wide value retimes the
    /// whole value, so components with the same history and target stay
    /// together.
    #[test]
    fn a_partial_retarget_keeps_the_components_in_step() {
        let linear = Curve::ease(crate::TimingFunction::Linear, Duration::from_millis(100));
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let _ = m.to(k, &linear, Six([0.0; 6]));
        let _ = m.to(k, &linear, Six([10.0; 6]));
        let _ = clock.run(3);
        let value = m.to(k, &linear, Six([10.0, 10.0, 10.0, 10.0, 10.0, 20.0]));
        let _ = clock.run(1);
        let now = value.get().0;
        assert_eq!(now[0], now[4], "{now:?}");
        assert_eq!(now[3], now[4], "{now:?}");
    }

    /// A wide entrance is still an entrance while any
    /// component of it moves.
    #[test]
    fn a_wide_entrance_is_entering_until_it_has_finished() {
        use crate::Presence;
        let spring = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)));
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let value = m.enter(
            k,
            spring,
            Six([0.0; 6]),
            Six([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
        );
        let _ = clock.run(3);
        assert!(value.is_animating());
        assert_eq!(m.presence(k), Presence::Entering);
    }

    /// A repeating wide value turns round as one, so
    /// components with the same history and target stay identical however
    /// long another component takes to settle.
    #[test]
    fn a_repeating_wide_value_turns_round_as_one() {
        let spring = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)))
            .repeat(crate::Repeat::times(3).alternate());
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let value = m.play(
            key!(),
            spring,
            Six([0.0; 6]),
            Six([0.1, 0.1, 0.1, 0.1, 0.1, 1000.0]),
        );
        for frame in 0..200 {
            let now = value.get().0;
            assert!(
                now[..5].iter().all(|v| v.to_bits() == now[0].to_bits()),
                "frame {frame}: {now:?}"
            );
            let _ = clock.run(1);
        }
    }

    /// Randomised wide-value histories: entrances, exits, retargets of some
    /// components or all, one-shot plays with alternating repeats, eases and
    /// springs, delays. Components 0 to 4 are always given the same values,
    /// component 5 others; at every frame the five must be identical, and an
    /// entrance or exit must be reported exactly while the value moves.
    #[test]
    fn wide_values_move_as_one_whatever_happens_to_them() {
        use crate::{Presence, Repeat, TimingFunction};
        #[derive(Clone, Copy, PartialEq)]
        enum Phase {
            Present,
            Entering,
            Exiting,
        }

        let mut seed = 0x9e37_79b9_u32;
        let mut next = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % n
        };
        for scenario in 0..40 {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!(scenario);
            // The phase the engine's documented rules give: an entrance on
            // a new key enters; one on an existing key cancels an exit and
            // otherwise keeps its phase; an exit exits; `to` and `play` are
            // present.
            let mut phase: Option<Phase> = None;
            for step in 0..12 {
                let shared = next(5) as f32;
                let last = next(5) as f32 * 3.0;
                let goal = Six([shared, shared, shared, shared, shared, last]);
                let from = Six([last, last, last, last, last, shared]);
                let base = if next(2) == 0 {
                    Curve::spring(SpringParams::new(
                        0.0,
                        Duration::from_millis(100 + 100 * u64::from(next(3))),
                    ))
                } else {
                    Curve::ease(
                        TimingFunction::EASE_IN_OUT,
                        Duration::from_millis(50 + 50 * u64::from(next(4))),
                    )
                };
                let curve = base.delayed(Duration::from_millis(16 * u64::from(next(3))));
                let value = match next(5) {
                    0 => {
                        phase = Some(match phase {
                            None => Phase::Entering,
                            Some(Phase::Exiting) => Phase::Present,
                            Some(other) => other,
                        });
                        m.enter(k, curve, from, goal)
                    }
                    1 => {
                        phase = Some(Phase::Exiting);
                        m.retire(k, curve, goal)
                    }
                    2 => {
                        phase = Some(Phase::Present);
                        let repeat = Repeat::times(1 + next(3)).alternate();
                        m.play(k, curve.repeat(repeat), from, goal)
                    }
                    _ => {
                        phase = Some(Phase::Present);
                        m.to(k, curve, goal)
                    }
                };
                for _ in 0..next(8) {
                    let _ = clock.run(1);
                    let now = value.get().0;
                    assert!(
                        now[..5].iter().all(|v| v.to_bits() == now[0].to_bits()),
                        "scenario {scenario}, step {step}: {now:?}"
                    );
                    // An entrance ends when it settles, so the model's
                    // entering phase becomes present then, as the engine's
                    // does.
                    let animating = value.is_animating();
                    if phase == Some(Phase::Entering) && !animating {
                        phase = Some(Phase::Present);
                    }
                    let expected = match (phase, animating) {
                        (Some(Phase::Exiting), false) => Presence::Gone,
                        (Some(Phase::Exiting), true) => Presence::Exiting,
                        (Some(Phase::Entering), _) => Presence::Entering,
                        _ => Presence::Present,
                    };
                    assert_eq!(
                        m.presence(k),
                        expected,
                        "scenario {scenario}, step {step}: animating = {animating}"
                    );
                }
            }
        }
    }

    #[test]
    fn play_enter_and_retire_take_wide_values_too() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let played = m.play(key!(), FAST, Six([0.0; 6]), Six([6.0; 6]));
        let entered = m.enter(key!(), FAST, Six([6.0; 6]), Six([0.0; 6]));
        let retired = m.retire(key!(), FAST, Six([2.0; 6]));
        let _ = clock.run_until_settled();
        assert_eq!(played.get(), Six([6.0; 6]));
        assert_eq!(entered.get(), Six([0.0; 6]));
        assert_eq!(retired.get(), Six([2.0; 6]));
    }

    /// A fast spring for tests; not the shipped `curves::SMOOTH`.
    const FAST: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)));

    #[test]
    fn multi_component_values_move_together() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let _ = m.to(key, FAST, Color::from_rgba(0.0, 0.0, 0.0, 0.0));
        let color = m.to(key, FAST, Color::from_rgba(1.0, 0.5, 0.25, 1.0));

        let _ = clock.run(120);

        let settled = color.get();

        assert_eq!(settled.r, 1.0);
        assert_eq!(settled.g, 0.5);
        assert_eq!(settled.b, 0.25);
        assert_eq!(settled.a, 1.0);
    }

    #[test]
    fn anim_marks_tier_without_exposing_the_track() {
        let m = Motion::new();
        let key = key!();
        let _ = m.to(key, FAST, 0.0_f32);
        let live = m.to(key, FAST, 10.0_f32);
        live.mark_tier(Tier::Layout);
        assert_eq!(live.tier(), Some(Tier::Layout));
        assert!(live.is_live());

        let constant: Anim<f32> = 3.0.into();
        constant.mark_tier(Tier::Layout);
        assert_eq!(constant.tier(), None, "a constant has no track and no tier");
        assert!(!constant.is_animating());
        assert!(!constant.is_live());
    }

    #[test]
    fn anim_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Motion>();
        assert_send_sync::<Anim<Color>>();
    }

    #[test]
    fn an_unmarked_track_is_unknown_to_its_handle_and_paint_to_the_engine() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let _ = m.to(key, FAST, 0.0_f32);
        let value = m.to(key, FAST, 1.0_f32);

        assert_eq!(
            value.tier(),
            None,
            "nobody has said where this value is read"
        );

        let _ = clock.run(1);
        let status = clock.run(1);
        assert!(status.animating);
        assert!(
            !status.layout_invalid,
            "an unmarked track costs a redraw, never a relayout"
        );
    }

    #[test]
    fn a_target_is_readable_before_the_track_arrives() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let _ = m.to(key, FAST, 500.0_f32);
        let value = m.to(key, FAST, 600.0_f32);

        assert_eq!(
            value.target(),
            600.0,
            "the target is known the moment the view retargets the track"
        );

        let _ = clock.run(1);
        assert!(value.is_animating(), "the track is still on its way");
        assert!(
            value.get() < 600.0,
            "and its current value has not arrived yet"
        );
        assert_eq!(value.target(), 600.0, "which does not move the target");
    }

    #[test]
    fn an_entrance_targets_where_it_is_going_not_where_it_starts() {
        let m = Motion::new();
        let key = key!();

        let value = m.enter(key, FAST, 400.0_f32, 0.0_f32);

        assert_eq!(value.get(), 400.0, "an entrance starts at `from`");
        assert_eq!(
            value.target(),
            0.0,
            "and is known to be headed for `to` from the start"
        );
    }

    #[test]
    fn a_settled_track_targets_where_it_rests() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let _ = m.to(key, FAST, 0.0_f32);
        let value = m.to(key, FAST, 1.0_f32);

        let _ = clock.run(120);
        assert!(!value.is_animating(), "120 frames settle a fast spring");
        assert_eq!(value.target(), value.get());
    }

    #[test]
    fn a_constant_targets_itself() {
        let value: Anim<f32> = 16.0.into();

        assert_eq!(value.target(), 16.0);
        assert_eq!(value.target(), value.get());
    }

    const LINEAR_100: Curve =
        Curve::ease(crate::TimingFunction::Linear, Duration::from_millis(100));

    #[test]
    fn a_mapped_constant_is_a_constant_and_a_mapped_track_follows_it() {
        let constant: Anim<f32> = 3.0.into();
        let doubled = constant.map(|v| v * 2.0);
        assert_eq!(doubled.get(), 6.0);
        assert!(!doubled.is_live());

        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let base = m.play(key!(), LINEAR_100, 0.0_f32, 10.0);
        let point = base.map(|v| Point::new(v, -v));
        assert!(point.is_live());
        assert_eq!(
            point.target(),
            Point::new(10.0, -10.0),
            "target goes through the map too"
        );

        let _ = clock.run(4);
        assert_eq!(point.get(), Point::new(base.get(), -base.get()));
        assert!(point.is_animating());
        let _ = clock.run_until_settled();
        assert!(!point.is_animating());
        assert_eq!(point.get(), Point::new(10.0, -10.0));
    }

    #[test]
    fn two_maps_compose_into_one() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let base = m.play(key!(), LINEAR_100, 0.0_f32, 10.0);
        let twice = base.map(|v| v + 1.0).map(|v| v * 3.0);
        let _ = clock.run(3);
        assert_eq!(twice.get(), (base.get() + 1.0) * 3.0);
    }

    #[test]
    fn a_mapped_handle_marks_the_source_track_and_keeps_it_alive() {
        let m = Motion::new();
        let base = m.to(key!(), LINEAR_100, 1.0_f32);
        let mapped = base.map(|v| v * 2.0);

        mapped.mark_tier(Tier::Composite);
        assert_eq!(base.tier(), Some(Tier::Composite));
        mapped.mark_tier(Tier::Layout);
        assert_eq!(base.tier(), Some(Tier::Layout), "the highest tier wins");

        drop(base);
        for _ in 0..=crate::engine::GC_IDLE_BUILDS {
            m.end_build();
            m.collect();
        }
        assert_eq!(m.track_count(), 1, "the mapped handle holds the track");

        drop(mapped);
        m.collect();
        assert_eq!(m.track_count(), 0, "and releases it when dropped");
    }

    #[test]
    fn composite_is_reachable_and_marks_only_ever_raise() {
        let m = Motion::new();
        let key = key!();
        let _ = m.to(key, FAST, 0.0_f32);
        let value = m.to(key, FAST, 1.0_f32);

        value.mark_tier(Tier::Composite);
        assert_eq!(
            value.tier(),
            Some(Tier::Composite),
            "a compositor widget opts in"
        );

        value.mark_tier(Tier::Layout);
        assert_eq!(value.tier(), Some(Tier::Layout), "the max over marks wins");

        value.mark_tier(Tier::Composite);
        assert_eq!(
            value.tier(),
            Some(Tier::Layout),
            "and cannot be lowered again"
        );
    }

    #[test]
    fn retype_is_consistent_across_const_live_derived_and_group() {
        use iced_core::Pixels;

        use crate::values::LengthPercentage;

        /// A 1-component `Animatable` with a non-identity slot encoding
        /// (`slot = value * 2`), proving `Const`, `Live`, `Derived`, and
        /// `Group` all apply the same `T::write` -> `U::read` conversion.
        #[derive(Debug, Clone, Copy, PartialEq)]
        struct Scaled(f32);

        impl Animatable for Scaled {
            const COMPONENTS: usize = 1;

            fn write(self, out: &mut [f32]) {
                out[0] = self.0 * 2.0;
            }

            fn read(src: &[f32]) -> Self {
                Self(src[0] * 0.5)
            }
        }

        let m = Motion::new();
        let mut clock = FrameClock::new(&m);

        // 1. Non-identity slot encoding across all four `Inner` variants.
        let c = Anim::constant(Scaled(5.0)).retype::<f32>();
        assert_eq!(c.get(), 10.0);
        assert_eq!(c.target(), 10.0);
        assert!(!c.is_live());

        let k_live = key!();
        let _ = m.to(k_live, LINEAR_100, Scaled(5.0));
        let live = m.to(k_live, LINEAR_100, Scaled(20.0)).retype::<f32>();
        assert!(live.is_live());
        assert_eq!(live.get(), 10.0);
        assert_eq!(live.target(), 40.0);

        let k_derived = key!();
        let _ = m.to(k_derived, LINEAR_100, 5.0_f32);
        let derived = m
            .to(k_derived, LINEAR_100, 20.0_f32)
            .map(Scaled)
            .retype::<f32>();
        assert!(derived.is_live());
        assert_eq!(derived.get(), 10.0);
        assert_eq!(derived.target(), 40.0);

        let k_group = key!();
        let _ = m.to(k_group, LINEAR_100, LengthPercentage::px(5.0));
        let group = m
            .to(k_group, LINEAR_100, LengthPercentage::px(20.0))
            .map(|lp| Scaled(lp.resolve(0.0)))
            .retype::<f32>();
        assert!(group.is_live());
        assert_eq!(group.get(), 10.0);
        assert_eq!(group.target(), 40.0);

        // Mid-flight, all three live variants track identically.
        let _ = clock.run(3);
        let mid = live.get();
        assert!(mid > 10.0 && mid < 40.0, "{mid}");
        assert!(
            (derived.get() - mid).abs() < 1e-4,
            "{mid} vs {}",
            derived.get()
        );
        assert!((group.get() - mid).abs() < 1e-4, "{mid} vs {}", group.get());

        let _ = clock.run_until_settled();
        assert_eq!(live.get(), 40.0);
        assert_eq!(derived.get(), 40.0);
        assert_eq!(group.get(), 40.0);

        // 2. Newtype cast (`Pixels` -> `f32`) across all four variants.
        let k_px = key!();
        let _ = m.to(k_px, LINEAR_100, Pixels(12.0));
        let px_live = m.to(k_px, LINEAR_100, Pixels(12.0)).retype::<f32>();
        px_live.mark_tier(Tier::Layout);
        assert_eq!(px_live.get(), 12.0);
        assert_eq!(px_live.tier(), Some(Tier::Layout));

        let px_const = Anim::constant(Pixels(7.5)).retype::<f32>();
        assert_eq!(px_const.get(), 7.5);
        let px_derived = m
            .to(key!(), LINEAR_100, 3.5_f32)
            .map(Pixels)
            .retype::<f32>();
        assert_eq!(px_derived.get(), 3.5);
        let px_group = m
            .to(key!(), LINEAR_100, LengthPercentage::px(9.25))
            .map(|lp| Pixels(lp.resolve(0.0)))
            .retype::<f32>();
        assert_eq!(px_group.get(), 9.25);
    }
}
