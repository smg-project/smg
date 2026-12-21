//! Counts requests in flight across the process for the shutdown drain, and per worker for the load
//! report.

use std::{
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll},
};

use futures::Stream;

static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

pub fn in_flight() -> usize {
    IN_FLIGHT.load(Ordering::Relaxed)
}

#[derive(Clone, Debug, Default)]
pub struct WorkerInFlight(Arc<AtomicUsize>);

impl WorkerInFlight {
    pub fn get(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

#[must_use = "a request is in flight only while its guard is alive"]
pub struct InFlight {
    counter: &'static AtomicUsize,
    worker: Option<WorkerInFlight>,
}

impl InFlight {
    pub fn enter() -> Self {
        Self::enter_in(&IN_FLIGHT, None)
    }

    pub fn enter_on(worker: &WorkerInFlight) -> Self {
        Self::enter_in(&IN_FLIGHT, Some(worker.clone()))
    }

    fn enter_in(counter: &'static AtomicUsize, worker: Option<WorkerInFlight>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        if let Some(worker) = &worker {
            worker.0.fetch_add(1, Ordering::Relaxed);
        }
        Self { counter, worker }
    }

    pub fn until_done<T>(self, stream: impl Stream<Item = T> + Send + 'static) -> Counted<T> {
        Counted {
            inner: Box::pin(stream),
            _guard: self,
        }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
        if let Some(worker) = &self.worker {
            worker.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

pub struct Counted<T> {
    inner: Pin<Box<dyn Stream<Item = T> + Send>>,
    _guard: InFlight,
}

impl<T> Stream for Counted<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<T>> {
        self.inner.as_mut().poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use futures::{stream, StreamExt};

    use super::*;

    // Each test counts in its own static, so the process-wide count the other
    // tests may touch concurrently does not bleed into the assertions.

    #[test]
    fn a_guard_counts_until_it_is_dropped() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let first = InFlight::enter_in(&COUNT, None);
        let second = InFlight::enter_in(&COUNT, None);
        assert_eq!(COUNT.load(Ordering::Relaxed), 2);
        drop(first);
        assert_eq!(COUNT.load(Ordering::Relaxed), 1);
        drop(second);
        assert_eq!(COUNT.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_worker_counts_its_own_requests_beside_the_process() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let (a, b) = (WorkerInFlight::default(), WorkerInFlight::default());
        let on_a = InFlight::enter_in(&COUNT, Some(a.clone()));
        let on_b = InFlight::enter_in(&COUNT, Some(b.clone()));
        let on_neither = InFlight::enter_in(&COUNT, None);
        assert_eq!((COUNT.load(Ordering::Relaxed), a.get(), b.get()), (3, 1, 1));
        drop(on_a);
        assert_eq!((COUNT.load(Ordering::Relaxed), a.get(), b.get()), (2, 0, 1));
        drop(on_b);
        drop(on_neither);
        assert_eq!((COUNT.load(Ordering::Relaxed), a.get(), b.get()), (0, 0, 0));
    }

    #[tokio::test]
    async fn a_counted_stream_is_in_flight_until_its_end() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let mut counted = InFlight::enter_in(&COUNT, None).until_done(stream::iter([1, 2]));
        assert_eq!(counted.next().await, Some(1));
        assert_eq!(
            COUNT.load(Ordering::Relaxed),
            1,
            "in flight while items remain"
        );
        assert_eq!(counted.next().await, Some(2));
        assert_eq!(counted.next().await, None);
        assert_eq!(
            COUNT.load(Ordering::Relaxed),
            1,
            "the stream object is still alive"
        );
        drop(counted);
        assert_eq!(COUNT.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn a_counted_stream_dropped_by_its_reader_leaves_the_count() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let mut counted = InFlight::enter_in(&COUNT, None).until_done(stream::pending::<u8>());
        assert_eq!(COUNT.load(Ordering::Relaxed), 1);
        let pending = futures::poll!(counted.next());
        assert!(pending.is_pending());
        drop(counted);
        assert_eq!(COUNT.load(Ordering::Relaxed), 0);
    }
}
