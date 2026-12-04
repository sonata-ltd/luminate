//! Luminate's entry points: iced's [`application`](iced::application()) and
//! [`daemon`](iced::daemon()), with every window's view under its settling
//! root ([`iced_animate::settle`]).
//!
//! A frame that draws something soft-edged as moving asks for the frame
//! after, which draws it at rest; the root of the window serves those asks,
//! one frame at most per frame, and never in a frame that only settling
//! asked for. Started from here, an application has that mechanism with no
//! wiring of its own: each window's complete view is wrapped in a root (for
//! a daemon, keyed by the window's `window::Id`), and every message the
//! application processes counts as work for every window it did not come
//! from. It is as complete as what the root can observe: redraws iced's
//! runtime makes without telling the interface stay unobserved (see
//! [`iced_animate::settle`]). Started from `iced::application` instead, an
//! application puts [`iced_animate::settle::root`] around its complete view
//! itself (or an [`iced_animate` host](iced_animate::widget::Host) wrapping
//! it); with neither, its windows draw no settling frame (warned once).
//!
//! iced adds nothing of its own around the view these entry points build,
//! except its devtools (iced's `debug` feature), which wrap the program
//! outside any view: their widgets are outside the root.
//!
//! Both also start [`iced_texture_cache::wake_on_pipelines`] with the
//! application: a window's gradient whose `wgpu` pipeline is built in the
//! background is drawn from the CPU's raster meanwhile, and every window
//! draws again when the pipeline is ready. An application started
//! otherwise batches that task with its boot task, or adds
//! [`iced_texture_cache::pipeline_wakes`] to its subscription.
//!
//! Both return iced's own builder: every option of it applies.

use iced::application::{self, BootFn, UpdateFn};
use iced::daemon::ViewFn as DaemonViewFn;
use iced::{Element, Task, theme, window};
use iced_animate::settle;

use crate::Renderer;

/// [`iced::application()`], with the window's view under its settling root
/// ([`iced_animate::settle`]), and the messages `update` processes counted
/// as work for the window's frames.
///
/// The view of an application is given no window id (iced's
/// `application` does not pass it), so its root is identified by its
/// widget state alone, which iced keeps per window (keyed by `window::Id`)
/// and drops with it. Its publisher identity is likewise one stable
/// application-window identity: applications that deliberately manage
/// several independently addressable windows use [`daemon`], whose roots
/// and publishers are keyed by the actual window id.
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
        Counted(update),
        Rooted {
            view,
            scope,
            application: publisher,
        },
    )
}

/// [`iced::daemon()`], with every window's view under its settling root
/// keyed by the window's `window::Id` ([`iced_animate::settle`]), and the
/// messages `update` processes counted as work for the windows' frames.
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
    let application = scope.publisher(window::Id::unique());
    iced::daemon(
        Woken {
            boot,
            scope: scope.clone(),
        },
        Counted(update),
        Rooted {
            view,
            scope,
            application,
        },
    )
}

/// An application's `boot`, its task batched with
/// [`iced_texture_cache::wake_on_pipelines`]: every window draws again when
/// a gradient pipeline built in the background is ready, so a gradient
/// drawn from the CPU's raster meanwhile is drawn by its pipeline. A task,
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
        (
            state,
            Task::batch([
                task,
                iced_texture_cache::wake_on_pipelines(),
                self.scope.wake_task(),
            ]),
        )
    }
}

/// An application's `update`, each message counted ([`settle::message`]).
struct Counted<Update>(Update);

impl<State, Message, Update> UpdateFn<State, Message> for Counted<Update>
where
    Update: UpdateFn<State, Message>,
{
    fn update(&self, state: &mut State, message: Message) -> Task<Message> {
        settle::message();
        self.0.update(state, message)
    }
}

/// A view under its window's settling root.
struct Rooted<View> {
    view: View,
    scope: iced_texture_cache::PublicationScope,
    application: iced_texture_cache::effect::Publisher,
}

impl<'a, State, Message, Theme, View> application::ViewFn<'a, State, Message, Theme, Renderer>
    for Rooted<View>
where
    View: application::ViewFn<'a, State, Message, Theme, Renderer>,
    Message: 'a,
    Theme: 'a,
{
    fn view(&self, state: &'a State) -> Element<'a, Message, Theme, Renderer> {
        iced_texture_cache::publishing(
            self.application,
            settle::root(None::<window::Id>, self.view.view(state)),
        )
        .into()
    }
}

impl<'a, State, Message, Theme, View> DaemonViewFn<'a, State, Message, Theme, Renderer>
    for Rooted<View>
where
    View: DaemonViewFn<'a, State, Message, Theme, Renderer>,
    Message: 'a,
    Theme: 'a,
{
    fn view(&self, state: &'a State, window: window::Id) -> Element<'a, Message, Theme, Renderer> {
        iced_texture_cache::publishing(
            self.scope.publisher(window),
            settle::root(window, self.view.view(state, window)),
        )
        .into()
    }
}
