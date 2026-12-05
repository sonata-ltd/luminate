//! Coalesced notifications with one cancellable registration per pending future.

use std::collections::BTreeMap;
use std::future::poll_fn;
use std::sync::Mutex;
use std::task::{Poll, Waker};

pub(crate) struct WakeSignal(Mutex<State>);

struct State {
    revision: u64,
    next_waiter: u64,
    waiting: BTreeMap<u64, Waker>,
}

impl WakeSignal {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(State {
            revision: 0,
            next_waiter: 0,
            waiting: BTreeMap::new(),
        }))
    }

    pub(crate) fn revision(&self) -> u64 {
        self.0.lock().unwrap().revision
    }

    pub(crate) fn notify(&self) {
        let waiting = {
            let mut state = self.0.lock().unwrap();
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

    pub(crate) async fn changed_after(&self, seen: u64) -> u64 {
        let mut registration = Registration {
            signal: self,
            id: None,
        };
        poll_fn(|cx| {
            // A custom waker may call user code when cloned or dropped.
            // Keep those calls outside the signal lock, including on early return.
            let waker = cx.waker().clone();
            let mut state = self.0.lock().unwrap();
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
}

struct Registration<'a> {
    signal: &'a WakeSignal,
    id: Option<u64>,
}

impl Drop for Registration<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            let removed = self.signal.0.lock().unwrap().waiting.remove(&id);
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
}
