//! Bounded admission to a serial turn on the caller's threads.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use tokio::sync::Mutex;

/// Runs calls one at a time, with a bounded number of calls let in to wait for their turn.
#[derive(Debug)]
pub struct SerialTurn {
    waiting: usize,
    let_in: Arc<AtomicUsize>,
    turn: Arc<Mutex<()>>,
}

impl SerialTurn {
    /// One running call and at most `waiting` calls awaiting their turn.
    pub fn new(waiting: usize) -> Self {
        Self {
            waiting,
            let_in: Arc::default(),
            turn: Arc::default(),
        }
    }

    /// The guard keeps the turn and place until dropped; dropping the wait gives back the place
    /// without running the call.
    pub async fn take(&self) -> Option<impl Send + use<>> {
        self.take_with(|| ()).await
    }

    /// `out` runs if this place is the last given back, also when its caller leaves while waiting.
    pub(crate) async fn take_with<Out: FnOnce() + Send + 'static>(
        &self,
        out: Out,
    ) -> Option<impl Send + use<Out>> {
        let place = self.enter(Some(out))?;
        let turn = Arc::clone(&self.turn).lock_owned().await;
        Some((turn, place))
    }

    fn enter<Out: FnOnce()>(&self, out: Option<Out>) -> Option<Place<Out>> {
        self.let_in
            .try_update(Ordering::AcqRel, Ordering::Acquire, |let_in| {
                let_in.checked_add(1).filter(|_| let_in <= self.waiting)
            })
            .ok()?;
        Some(Place {
            let_in: Arc::clone(&self.let_in),
            out,
        })
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn let_in(&self) -> usize {
        self.let_in.load(Ordering::Acquire)
    }
}

/// The place goes back and the count is read in one step, so of calls that leave together one alone
/// is the last and runs `out`.
struct Place<Out: FnOnce()> {
    let_in: Arc<AtomicUsize>,
    out: Option<Out>,
}

impl<Out: FnOnce()> Drop for Place<Out> {
    fn drop(&mut self) {
        let last = self.let_in.fetch_sub(1, Ordering::AcqRel) == 1;
        if let Some(out) = self.out.take().filter(|_| last) {
            out();
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/operator/turn/tests.rs"]
mod tests;
