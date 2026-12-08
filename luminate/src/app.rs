//! Luminate's entry points: iced's [`application`](iced::application()) and
//! [`daemon`](iced::daemon()), with every window's view in its publication
//! scope, so textures published in one window wake the windows reading them.
//!
//! Both return iced's own builder: every option of it applies.
//! [`Luminate::application`] goes one step further and also does the kit's
//! wiring (fonts, theme, default font and the engine's host).

use iced::application::{self, BootFn, UpdateFn};
use iced::daemon::ViewFn as DaemonViewFn;
use iced::{Element, Task, theme, window};
use iced_animate::Motion;

use crate::{Luminate, Renderer};

/// [`iced::application()`], with the window's view in the application's
/// publication scope.
///
/// The view of an application is given no window id (iced's `application`
/// does not pass it), so its publisher identity is one stable
/// application-window identity: applications that deliberately manage
/// several independently addressable windows use [`daemon`], whose
/// publishers are keyed by the actual window id.
///
/// An unscoped [`iced_texture_cache::effect::Publisher`] used inside this
/// application resolves in this application's scope, not in a process or
/// compositor default. Wrapping the same renderer in `publishing` under a
/// different identity therefore creates an explicit ambiguity (transparent
/// reads plus a diagnostic), never a registration-order winner.
///
/// ```no_run
/// # #[derive(Debug, Clone)] enum Message {}
/// # #[derive(Default)] struct App;
/// # impl App {
/// #     fn update(&mut self, _: Message) {}
/// #     fn view(&self) -> iced_luminate::Element<'_, Message> { iced_luminate::widget::text("").into() }
/// # }
/// fn main() -> iced::Result {
///     iced_luminate::application(App::default, App::update, App::view)
///         .title("an app")
///         .run()
/// }
/// ```
pub fn application<State, Message, Theme>(
    boot: impl BootFn<State, Message>,
    update: impl UpdateFn<State, Message>,
    view: impl for<'a> application::ViewFn<'a, State, Message, Theme, Renderer>,
) -> iced::Application<impl iced::Program<State = State, Message = Message, Theme = Theme>>
where
    State: 'static,
    Message: Send + 'static,
    Theme: theme::Base + 'static,
{
    let scope = iced_texture_cache::PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    iced::application(
        Woken {
            boot,
            scope: scope.clone(),
        },
        update,
        Scoped {
            view,
            scope,
            application: Some(publisher),
        },
    )
}

/// [`iced::daemon()`], with every window's view in the daemon's publication
/// scope under a publisher keyed by the window's `window::Id`.
pub fn daemon<State, Message, Theme>(
    boot: impl BootFn<State, Message>,
    update: impl UpdateFn<State, Message>,
    view: impl for<'a> DaemonViewFn<'a, State, Message, Theme, Renderer>,
) -> iced::Daemon<impl iced::Program<State = State, Message = Message, Theme = Theme>>
where
    State: 'static,
    Message: Send + 'static,
    Theme: theme::Base + 'static,
{
    let scope = iced_texture_cache::PublicationScope::new();
    iced::daemon(
        Woken {
            boot,
            scope: scope.clone(),
        },
        update,
        Scoped {
            view,
            scope,
            application: None,
        },
    )
}

impl Luminate {
    /// [`application`](crate::application()) with the kit's whole wiring
    /// done: the bundled fonts registered ([`Luminate::load_fonts`]), this
    /// kit's theme as the application theme, Inter as the default font, and
    /// the view inside this kit's [`host`](Luminate::host), so its engine
    /// advances every frame.
    ///
    /// It takes the kit by value (the builder outlives this call): keep a
    /// clone in the application state and build the view with it, as clones
    /// share the engine and the theme.
    ///
    /// ```no_run
    /// use iced_luminate::{Element, Luminate};
    ///
    /// # #[derive(Debug, Clone)] enum Message { Pressed }
    /// struct App {
    ///     luminate: Luminate,
    /// }
    ///
    /// impl App {
    ///     fn update(&mut self, _: Message) {}
    ///     fn view(&self) -> Element<'_, Message> {
    ///         self.luminate.button("Press").on_press(Message::Pressed).into()
    ///     }
    /// }
    ///
    /// fn main() -> iced::Result {
    ///     let luminate = Luminate::new();
    ///     let kit = luminate.clone();
    ///     luminate
    ///         .application(move || App { luminate: kit.clone() }, App::update, App::view)
    ///         .title("an app")
    ///         .run()
    /// }
    /// ```
    pub fn application<State, Message>(
        self,
        boot: impl BootFn<State, Message>,
        update: impl UpdateFn<State, Message>,
        view: impl for<'a> application::ViewFn<'a, State, Message, crate::Theme, Renderer>,
    ) -> iced::Application<impl iced::Program<State = State, Message = Message, Theme = crate::Theme>>
    where
        State: 'static,
        Message: Send + 'static,
    {
        Self::load_fonts();
        let theme = *self.theme();

        application(
            boot,
            update,
            Hosted {
                view,
                motion: self.motion().clone(),
            },
        )
        .theme(move |_: &State| theme)
        .default_font(crate::theme::typography::FONT)
    }
}

/// A view inside the kit's engine host.
struct Hosted<View> {
    view: View,
    motion: Motion,
}

impl<'a, State, Message, View> application::ViewFn<'a, State, Message, crate::Theme, Renderer>
    for Hosted<View>
where
    View: application::ViewFn<'a, State, Message, crate::Theme, Renderer>,
    Message: 'a,
{
    fn view(&self, state: &'a State) -> Element<'a, Message, crate::Theme, Renderer> {
        self.motion.host(self.view.view(state)).into()
    }
}

/// An application's `boot`, its task batched with the publication scope's
/// wake task so foreign published textures redraw readers when ready. A task,
/// not a subscription: iced's builder replaces the program's subscription
/// with the application's own `.subscription(..)`, so one added here would
/// not survive it.
struct Woken<Boot> {
    boot: Boot,
    scope: iced_texture_cache::PublicationScope,
}

impl<State, Message, Boot> BootFn<State, Message> for Woken<Boot>
where
    Boot: BootFn<State, Message>,
    Message: Send + 'static,
{
    fn boot(&self) -> (State, Task<Message>) {
        let (state, task) = self.boot.boot();
        (state, Task::batch([task, self.scope.wake_task()]))
    }
}

/// A view in its window's publication scope.
struct Scoped<View> {
    view: View,
    scope: iced_texture_cache::PublicationScope,
    /// The application window's publisher; a daemon keys one per window
    /// from `scope` instead.
    application: Option<iced_texture_cache::effect::Publisher>,
}

impl<'a, State, Message, Theme, View> application::ViewFn<'a, State, Message, Theme, Renderer>
    for Scoped<View>
where
    View: application::ViewFn<'a, State, Message, Theme, Renderer>,
    Message: 'a,
    Theme: 'a,
{
    fn view(&self, state: &'a State) -> Element<'a, Message, Theme, Renderer> {
        let view = self.view.view(state);
        match self.application {
            Some(publisher) => iced_texture_cache::publishing(publisher, view).into(),
            None => view,
        }
    }
}

impl<'a, State, Message, Theme, View> DaemonViewFn<'a, State, Message, Theme, Renderer>
    for Scoped<View>
where
    View: DaemonViewFn<'a, State, Message, Theme, Renderer>,
    Message: 'a,
    Theme: 'a,
{
    fn view(&self, state: &'a State, window: window::Id) -> Element<'a, Message, Theme, Renderer> {
        iced_texture_cache::publishing(self.scope.publisher(window), self.view.view(state, window))
            .into()
    }
}
