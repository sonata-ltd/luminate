//! Coalesced notifications with one cancellable registration per pending future.

use std::collections::BTreeMap;
use std::future::poll_fn;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::task::{Poll, Waker};

pub(crate) struct WakeSignal(Mutex<State>);

struct State {
    revision: u64,
    closed: bool,
    next_waiter: u64,
    waiting: BTreeMap<u64, Waker>,
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl WakeSignal {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(State {
            revision: 0,
            closed: false,
            next_waiter: 0,
            waiting: BTreeMap::new(),
        }))
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock_unpoisoned(&self.0)
    }

    pub(crate) fn revision(&self) -> u64 {
        self.state().revision
    }

    pub(crate) fn notify(&self) {
        let waiting = {
            let mut state = self.state();
            state.revision = state
                .revision
                .checked_add(1)
                .expect("wake revision exhausted");
            std::mem::take(&mut state.waiting)
        };
        for waker in waiting.into_values() {
            waker.wake();
        }
    }

    /// Marks the signal closed and wakes every pending waiter so streams
    /// observing it terminate cleanly.
    pub(crate) fn close(&self) {
        let waiting = {
            let mut state = self.state();
            state.closed = true;
            std::mem::take(&mut state.waiting)
        };
        for waker in waiting.into_values() {
            waker.wake();
        }
    }

    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) async fn changed_after(&self, seen: u64) -> u64 {
        let mut registration = Registration {
            signal: self,
            id: None,
        };
        poll_fn(|cx| {
            // A custom waker may call user code when cloned or dropped.
            // Keep those calls outside the signal lock, including on early return.
            let waker = cx.waker().clone();
            let mut state = self.state();
            if state.revision != seen {
                return Poll::Ready(state.revision);
            }
            let id = *registration.id.get_or_insert_with(|| {
                let id = state.next_waiter;
                state.next_waiter = id.checked_add(1).expect("wake registration exhausted");
                id
            });
            let previous = state.waiting.insert(id, waker);
            drop(state);
            drop(previous);
            Poll::Pending
        })
        .await
    }

    /// Waits for `revision` to advance past `seen`, returning `None` if the
    /// signal is closed before or after this wait starts.
    pub(crate) async fn changed_after_or_closed(&self, seen: u64) -> Option<u64> {
        let mut registration = Registration {
            signal: self,
            id: None,
        };
        poll_fn(|cx| {
            // A custom waker may call user code when cloned or dropped.
            // Keep those calls outside the signal lock, including on early return.
            let waker = cx.waker().clone();
            let mut state = self.state();
            if state.closed {
                return Poll::Ready(None);
            }
            if state.revision != seen {
                return Poll::Ready(Some(state.revision));
            }
            let id = *registration.id.get_or_insert_with(|| {
                let id = state.next_waiter;
                state.next_waiter = id.checked_add(1).expect("wake registration exhausted");
                id
            });
            let previous = state.waiting.insert(id, waker);
            drop(state);
            drop(previous);
            Poll::Pending
        })
        .await
    }
}

struct Registration<'a> {
    signal: &'a WakeSignal,
    id: Option<u64>,
}

impl Drop for Registration<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            let removed = self.signal.state().waiting.remove(&id);
            drop(removed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Wake};

    #[derive(Default)]
    struct Counter(AtomicUsize);

    impl Wake for Counter {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn pending_wakes_are_independently_replaced_removed_and_notified() {
        fn poll(
            future: &mut std::pin::Pin<Box<impl Future<Output = u64>>>,
            task: &Arc<Counter>,
        ) -> Poll<u64> {
            Future::poll(
                future.as_mut(),
                &mut Context::from_waker(&Waker::from(task.clone())),
            )
        }

        let signal = WakeSignal::new();
        let mut first = Box::pin(signal.changed_after(0));
        let mut second = Box::pin(signal.changed_after(0));
        let old = Arc::new(Counter::default());
        let current = Arc::new(Counter::default());
        assert!(poll(&mut first, &old).is_pending());
        assert!(poll(&mut first, &current).is_pending());
        assert_eq!(Arc::strong_count(&old), 1);
        assert!(poll(&mut second, &current).is_pending());
        drop(first);
        assert_eq!(Arc::strong_count(&current), 2);
        signal.notify();
        signal.notify();
        assert_eq!(current.0.load(Ordering::Relaxed), 1);
        assert_eq!(poll(&mut second, &current), Poll::Ready(2));
        assert_eq!(Arc::strong_count(&current), 1);
    }

    #[test]
    fn poisoned_signal_recovers_without_aborting_on_registration_drop() {
        let signal = Arc::new(WakeSignal::new());
        let mut pending = Box::pin(signal.changed_after(0));
        let task = Arc::new(Counter::default());
        assert!(
            Future::poll(
                pending.as_mut(),
                &mut Context::from_waker(&Waker::from(task.clone())),
            )
            .is_pending()
        );

        let poison = Arc::clone(&signal);
        let handle = std::thread::spawn(move || {
            let _guard = poison.0.lock().unwrap();
            panic!("poison wake signal mutex");
        });
        assert!(handle.join().is_err());
        assert!(signal.0.is_poisoned());

        // Dropping a registered future must not double-panic / SIGABRT.
        drop(pending);
        assert_eq!(Arc::strong_count(&task), 1);
        assert_eq!(signal.revision(), 0);
        signal.notify();
        assert_eq!(signal.revision(), 1);
    }
}
