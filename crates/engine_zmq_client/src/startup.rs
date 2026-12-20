//! An engine's start can run silent on the ZMQ wire for most of an hour, so a wait fails after
//! `silence` without a sign of life, and `ceiling` bounds the whole start.

use std::{
    future::Future,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use tokio::time::{sleep_until, Instant};

use crate::error::{Error, Result};

/// A touch stores milliseconds since `base` plus one, so it is never this.
const NEVER: u64 = 0;

/// `at + after`, or a deadline that never comes when the sum does not fit an `Instant`: a huge
/// bound means "no bound", not a panic in the background task that owns the handshake.
fn deadline(at: Instant, after: Duration) -> Instant {
    at.checked_add(after).unwrap_or_else(far_future)
}

/// Thirty years out: past any start, within what every platform's `Instant` holds.
fn far_future() -> Instant {
    Instant::now() + Duration::from_secs(30 * 365 * 24 * 60 * 60)
}

/// When an engine was last seen alive outside the ZMQ wire, which restarts a startup handshake's
/// silence bound; clones share one record.
#[derive(Clone, Debug)]
pub struct EngineLiveness {
    base: Instant,
    last_seen_millis: Arc<AtomicU64>,
}

impl Default for EngineLiveness {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineLiveness {
    pub fn new() -> Self {
        Self {
            base: Instant::now(),
            last_seen_millis: Arc::new(AtomicU64::new(NEVER)),
        }
    }

    pub fn touch(&self) {
        let millis = u64::try_from(self.base.elapsed().as_millis()).unwrap_or(u64::MAX - 1);
        self.last_seen_millis
            .fetch_max(millis + 1, Ordering::Release);
    }

    /// When the engine was last seen alive; `None` before the first touch.
    pub fn last_seen(&self) -> Option<Instant> {
        match self.last_seen_millis.load(Ordering::Acquire) {
            NEVER => None,
            stored => Some(self.base + Duration::from_millis(stored - 1)),
        }
    }
}

/// How long a startup handshake may take.
#[derive(Clone, Debug)]
pub struct StartupBudget {
    pub silence: Duration,
    /// `None` leaves the whole handshake to the silence bound and the lifecycle owner.
    pub ceiling: Option<Duration>,
    /// `None` counts wire messages only, so `silence` is a plain per-message timeout.
    pub liveness: Option<EngineLiveness>,
}

impl From<Duration> for StartupBudget {
    fn from(silence: Duration) -> Self {
        Self {
            silence,
            ceiling: None,
            liveness: None,
        }
    }
}

pub(crate) struct StartupClock {
    started: Instant,
    budget: StartupBudget,
}

impl StartupClock {
    pub(crate) fn new(budget: impl Into<StartupBudget>) -> Self {
        Self {
            started: Instant::now(),
            budget: budget.into(),
        }
    }

    pub(crate) async fn wait<T>(
        &self,
        stage: &'static str,
        future: impl Future<Output = T>,
    ) -> Result<T> {
        tokio::pin!(future);
        let last_message = Instant::now();
        loop {
            let now = Instant::now();
            if let Some(ceiling) = self.budget.ceiling {
                if now >= deadline(self.started, ceiling) {
                    return Err(Error::StartupCeiling { stage, ceiling });
                }
            }
            let last_sign = self
                .budget
                .liveness
                .as_ref()
                .and_then(EngineLiveness::last_seen)
                .map_or(last_message, |seen| seen.max(last_message));
            let silence_deadline = deadline(last_sign, self.budget.silence);
            if now >= silence_deadline {
                return Err(Error::HandshakeTimeout {
                    stage,
                    timeout: self.budget.silence,
                });
            }
            let next = self.budget.ceiling.map_or(silence_deadline, |ceiling| {
                deadline(self.started, ceiling).min(silence_deadline)
            });
            tokio::select! {
                output = &mut future => return Ok(output),
                () = sleep_until(next) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::future::pending;

    use tokio::time::sleep;

    use super::*;

    // The timed cases run on tokio's paused clock: time moves only when every task waits, so a
    // host that stalls the test's thread cannot run a bound out.
    const SILENCE: Duration = Duration::from_millis(80);

    async fn alive_forever(liveness: EngineLiveness) {
        loop {
            liveness.touch();
            sleep(SILENCE / 4).await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn silence_fails_the_wait_at_the_bound() {
        let clock = StartupClock::new(SILENCE);
        let started = Instant::now();
        let error = clock.wait("READY", pending::<()>()).await.unwrap_err();
        assert!(
            matches!(error, Error::HandshakeTimeout { stage: "READY", timeout } if timeout == SILENCE),
            "{error}"
        );
        assert!(started.elapsed() >= SILENCE);
    }

    #[tokio::test(start_paused = true)]
    async fn signs_of_life_keep_a_silent_wait_alive() {
        let liveness = EngineLiveness::new();
        let clock = StartupClock::new(StartupBudget {
            silence: SILENCE,
            ceiling: None,
            liveness: Some(liveness.clone()),
        });
        let ready = async {
            for _ in 0..16 {
                liveness.touch();
                sleep(SILENCE / 4).await;
            }
            "READY"
        };
        let started = Instant::now();
        assert_eq!(clock.wait("READY", ready).await.unwrap(), "READY");
        assert!(started.elapsed() >= 4 * SILENCE);
    }

    #[tokio::test(start_paused = true)]
    async fn the_ceiling_bounds_a_wait_however_alive_the_engine_is() {
        let liveness = EngineLiveness::new();
        let ceiling = 3 * SILENCE;
        let clock = StartupClock::new(StartupBudget {
            silence: SILENCE,
            ceiling: Some(ceiling),
            liveness: Some(liveness.clone()),
        });
        let started = Instant::now();
        let error = clock
            .wait("READY", alive_forever(liveness))
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::StartupCeiling { stage: "READY", ceiling: c } if c == ceiling),
            "{error}"
        );
        assert!(started.elapsed() >= ceiling);
    }

    #[tokio::test(start_paused = true)]
    async fn bounds_beyond_the_clock_never_come() {
        let clock = StartupClock::new(StartupBudget {
            silence: Duration::MAX,
            ceiling: Some(Duration::MAX),
            liveness: Some(EngineLiveness::new()),
        });
        let ready = async {
            sleep(SILENCE / 4).await;
            "READY"
        };
        assert_eq!(clock.wait("READY", ready).await.unwrap(), "READY");
    }

    #[test]
    fn liveness_records_the_latest_touch() {
        let liveness = EngineLiveness::new();
        assert!(liveness.last_seen().is_none());
        liveness.touch();
        let seen = liveness.last_seen().expect("touched");
        assert!(seen <= Instant::now());
        assert_eq!(liveness.clone().last_seen(), Some(seen));
    }
}
