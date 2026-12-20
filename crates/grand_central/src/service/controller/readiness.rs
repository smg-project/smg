//! The controller's readiness as one state every probe reads; the role is read from the fence at
//! the instant of the question, never told, so a stalled leader reads as a follower once its fence
//! closes.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use tokio::sync::watch;

use super::replication::{
    election::ElectionObservation,
    standby::{Lag, Lapse},
};
use crate::{
    service::{
        elector::Fence,
        replication::{Entry, Log, LogPositionLost},
    },
    store::Position,
};

/// Where the controller is between its start and its exit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum State {
    Starting,
    Leader,
    Syncing,
    Follower,
    Draining,
}

impl State {
    /// Every state, in order of a life.
    pub const ALL: [State; 5] = [
        State::Starting,
        State::Leader,
        State::Syncing,
        State::Follower,
        State::Draining,
    ];

    /// The state's name in probe bodies, log lines and the state gauge's label.
    pub const fn as_str(self) -> &'static str {
        match self {
            State::Starting => "starting",
            State::Leader => "leader",
            State::Syncing => "syncing",
            State::Follower => "follower",
            State::Draining => "draining",
        }
    }

    /// Whether the probes answer ready: as the leader, or as a follower (which a replica that runs
    /// a standby is only while synced).
    pub const fn is_ready(self) -> bool {
        matches!(self, State::Leader | State::Follower)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Phase {
    Starting,
    Serving,
    Draining,
}

/// A read handle on the controller's state: cheap to clone, cheap to read, and awaitable for a
/// transition.
#[derive(Clone, Debug)]
pub struct Readiness {
    phase: watch::Receiver<Phase>,
    steps: watch::Receiver<ElectionObservation>,
    fence: Arc<Fence>,
    lag: Arc<Lag>,
    turns: watch::Receiver<u64>,
    log: Arc<Log>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Sample {
    pub(crate) state: State,
    pub(crate) leads: bool,
    /// `None` while this replica leads and before any frame left it at its leader's head.
    pub(crate) lag: Option<Duration>,
    pub(crate) synced: bool,
    pub(crate) restores: u64,
    pub(crate) takeovers: [u64; 2],
}

impl From<State> for Sample {
    fn from(state: State) -> Self {
        Self {
            state,
            leads: state == State::Leader,
            lag: None,
            synced: false,
            restores: 0,
            takeovers: [0; 2],
        }
    }
}

impl Readiness {
    /// The state now, with the role read from the fence and a follower's sync from its standby's
    /// lag at one instant.
    pub fn state(&self) -> State {
        self.read().0
    }

    /// Where the replica's membership log stands: the place of its last entry ([`Log::head`]), or
    /// the default before any.
    pub fn log_head(&self) -> Position {
        self.log.head()
    }

    /// A call reads at most `at_most`, never more than [`Log::BATCH`] and all under one term, so a
    /// short batch is not the head; read on until a read finds nothing.
    pub fn log_after(
        &self,
        after: Position,
        at_most: usize,
        out: &mut Vec<Entry>,
    ) -> Result<(), LogPositionLost> {
        self.log.read(after, at_most, out)
    }

    pub(crate) fn sample(&self) -> Sample {
        self.sample_at(Instant::now()).0
    }

    pub(crate) fn read(&self) -> (State, Option<Instant>) {
        let (sample, turn) = self.sample_at(Instant::now());
        (sample.state, turn)
    }

    /// A serve that is [`State::Draining`] leads no term, whatever its fence says: a leader that
    /// leaves says so before its fence closes.
    pub(crate) fn led(&self) -> (Option<u64>, Option<Instant>) {
        let now = Instant::now();
        let (term, fence_turn) = self.fence.term_and_turn(now);
        let (sample, turn) = self.sample_under(term, fence_turn, now);
        (term.filter(|_| sample.leads), turn)
    }

    fn sample_at(&self, now: Instant) -> (Sample, Option<Instant>) {
        let (term, fence_turn) = self.fence.term_and_turn(now);
        self.sample_under(term, fence_turn, now)
    }

    fn sample_under(
        &self,
        term: Option<u64>,
        fence_turn: Option<Instant>,
        now: Instant,
    ) -> (Sample, Option<Instant>) {
        let leads = term.is_some();
        let (lag, lapse) = match self.lag.read(now) {
            Some((age, lapse)) if !leads => (Some(age), Some(lapse)),
            _ => (None, None),
        };
        let synced = lapse.is_some_and(Lapse::synced);
        let state = match *self.phase.borrow() {
            Phase::Starting => State::Starting,
            Phase::Draining => State::Draining,
            Phase::Serving if leads => State::Leader,
            Phase::Serving if self.lag.follows() && !synced => State::Syncing,
            Phase::Serving => State::Follower,
        };
        let lapse = lapse.and_then(Lapse::instant);
        let turn = match (lapse, fence_turn) {
            (Some(lapse), Some(fence_turn)) => Some(lapse.min(fence_turn)),
            (lapse, fence_turn) => lapse.or(fence_turn),
        };
        let restores = self.lag.asks();
        let takeovers = self.steps.borrow().takeovers;
        let sample = Sample {
            state,
            leads: leads && state != State::Draining,
            lag,
            synced,
            restores,
            takeovers,
        };
        (sample, turn)
    }

    /// Resolves with `wanted` once the state is `wanted`, at once when it already is; `None` when
    /// the controller is gone before that.
    pub async fn wait_for(&mut self, wanted: State) -> Option<State> {
        loop {
            let (state, turn) = self.read();
            if state == wanted {
                return Some(wanted);
            }
            self.moved_by(turn).await?;
        }
    }

    pub(crate) async fn moved_by(&mut self, turn: Option<Instant>) -> Option<()> {
        tokio::select! {
            Ok(()) = self.turns.changed() => Some(()),
            () = reached(turn) => Some(()),
            moved = self.phase.changed() => moved.ok(),
            stepped = self.steps.changed() => {
                if stepped.is_err() {
                    self.phase.changed().await.ok()?;
                }
                Some(())
            }
        }
    }
}

/// Room on the clock a turn needs to be handed to a timer: a timer rounds its deadline up to its
/// next millisecond, adding less than one by a sum that does not check the clock.
const ROUNDS_UP: Duration = Duration::from_millis(1);

fn timed(turn: Option<Instant>) -> Option<Instant> {
    turn.filter(|turn| turn.checked_add(ROUNDS_UP).is_some())
}

/// Never resolves where the turn is handed to no timer ([`timed`]): a sleep to the clock's last
/// millisecond is a sleep to no turn.
pub(super) async fn reached(turn: Option<Instant>) {
    match timed(turn) {
        Some(turn) => tokio::time::sleep_until(turn.into()).await,
        None => std::future::pending().await,
    }
}

pub(crate) fn channel(
    fence: Arc<Fence>,
    steps: watch::Receiver<ElectionObservation>,
    lag: Arc<Lag>,
    log: Arc<Log>,
) -> (watch::Sender<Phase>, Readiness) {
    let (sender, phase) = watch::channel(Phase::Starting);
    let turns = lag.turns();
    (
        sender,
        Readiness {
            phase,
            steps,
            fence,
            lag,
            turns,
            log,
        },
    )
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/readiness/tests.rs"]
pub(crate) mod tests;
