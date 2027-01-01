use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "follower")]
use tokio::time::Instant;

#[cfg(feature = "follower")]
use super::unplaced::GivenUp;
use super::InProcess;
use crate::engine::{
    framework::{render_hosts, render_session_table_full, render_spec},
    Engine,
};
#[cfg(feature = "follower")]
use crate::service::client::DecisionUnavailable;

#[derive(Debug)]
pub(super) struct SpecApplies {
    applied: AtomicU64,
    rejected: AtomicU64,
}

impl SpecApplies {
    /// The initial spec counts as applied, just as on a controller.
    pub(super) fn at_start() -> Self {
        Self {
            applied: AtomicU64::new(1),
            rejected: AtomicU64::new(0),
        }
    }
}

/// Why a host's own engine placed a request in its controller's stead: a cause of an ask with no
/// answer, or an answer given up.
#[cfg(feature = "follower")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ByHost {
    NotAsked,
    NoSession,
    Late,
    Busy,
    NoCredit,
    InFlight,
    Unsent,
    PastDeadline,
    NoTargetHeld,
}

#[cfg(feature = "follower")]
impl From<GivenUp> for ByHost {
    fn from(given_up: GivenUp) -> Self {
        match given_up {
            GivenUp::PastDeadline => Self::PastDeadline,
            GivenUp::NoTargetHeld => Self::NoTargetHeld,
        }
    }
}

#[cfg(feature = "follower")]
impl ByHost {
    const ALL: [Self; 9] = [
        Self::NotAsked,
        Self::NoSession,
        Self::Late,
        Self::Busy,
        Self::NoCredit,
        Self::InFlight,
        Self::Unsent,
        Self::PastDeadline,
        Self::NoTargetHeld,
    ];

    /// The reason of `cause`; `None` is the asked call's own rule not to ask.
    pub(crate) fn of(cause: Option<&DecisionUnavailable>) -> Self {
        match cause {
            None => Self::NotAsked,
            Some(DecisionUnavailable::Ended) => Self::NoSession,
            Some(DecisionUnavailable::Late) => Self::Late,
            Some(DecisionUnavailable::Busy(_)) => Self::Busy,
            Some(DecisionUnavailable::NoCredit) => Self::NoCredit,
            Some(DecisionUnavailable::InFlight) => Self::InFlight,
            Some(DecisionUnavailable::Unsent(_)) => Self::Unsent,
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::NotAsked => "not-asked",
            Self::NoSession => "no-session",
            Self::Late => "late",
            Self::Busy => "busy",
            Self::NoCredit => "no-credit",
            Self::InFlight => "in-flight",
            Self::Unsent => "unsent",
            Self::PastDeadline => "past-deadline",
            Self::NoTargetHeld => "no-target-held",
        }
    }
}

#[cfg(feature = "follower")]
#[derive(Debug, Default)]
pub(super) struct PlacedByHost {
    not_asked: AtomicU64,
    no_session: AtomicU64,
    late: AtomicU64,
    busy: AtomicU64,
    no_credit: AtomicU64,
    in_flight: AtomicU64,
    unsent: AtomicU64,
    past_deadline: AtomicU64,
    no_target_held: AtomicU64,
}

/// Counts once at send; dropping the placement unsent adds nothing.
#[cfg(feature = "follower")]
#[derive(Clone, Copy, Debug)]
pub struct WithoutController(&'static AtomicU64);

#[cfg(feature = "follower")]
impl WithoutController {
    pub(crate) fn count(self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(feature = "follower")]
const _: () = assert!(size_of::<PlacedByHost>() == ByHost::ALL.len() * size_of::<AtomicU64>());

#[cfg(feature = "follower")]
impl PlacedByHost {
    fn of(&self, why: ByHost) -> &AtomicU64 {
        match why {
            ByHost::NotAsked => &self.not_asked,
            ByHost::NoSession => &self.no_session,
            ByHost::Late => &self.late,
            ByHost::Busy => &self.busy,
            ByHost::NoCredit => &self.no_credit,
            ByHost::InFlight => &self.in_flight,
            ByHost::Unsent => &self.unsent,
            ByHost::PastDeadline => &self.past_deadline,
            ByHost::NoTargetHeld => &self.no_target_held,
        }
    }

    pub(super) fn for_send(&'static self, why: ByHost) -> WithoutController {
        WithoutController(self.of(why))
    }

    fn rows(&self) -> [(&'static str, u64); ByHost::ALL.len()] {
        ByHost::ALL.map(|why| (why.label(), self.of(why).load(Ordering::Relaxed)))
    }
}

#[cfg(feature = "follower")]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Followed {
    session: Session,
    generation: u64,
    list_written: Option<Instant>,
}

#[cfg(feature = "follower")]
#[derive(Clone, Copy, Debug, Default)]
enum Session {
    /// No keeper told the engine anything: it writes neither gauge of a controller.
    #[default]
    Untold,
    Stands,
    Away(Instant),
}

#[cfg(feature = "follower")]
impl InProcess {
    pub(crate) fn link_keeper_started(&self) {
        self.followed.lock().session = Session::Away(Instant::now());
    }

    pub(crate) fn controller_session_started(&self) -> u64 {
        let mut followed = self.followed.lock();
        followed.session = Session::Stands;
        followed.generation += 1;
        followed.generation
    }

    /// An end that names a session older than the one started last changes nothing: a stopped
    /// keeper's session, held by a request, can end behind the start of a later keeper's.
    pub(crate) fn controller_session_ended(&self, generation: u64) {
        let mut followed = self.followed.lock();
        if followed.generation == generation {
            followed.session = Session::Away(Instant::now());
        }
    }

    pub(crate) fn list_written(&self) {
        self.followed.lock().list_written = Some(Instant::now());
    }

    fn render_followed(&self, out: &mut String) {
        let Followed {
            session,
            list_written,
            ..
        } = *self.followed.lock();
        let now = Instant::now();
        let since = |then: Instant| now.saturating_duration_since(then).as_secs_f64();
        let alone = match session {
            Session::Untold => return,
            Session::Stands => 0.0,
            Session::Away(ended) => since(ended),
        };
        Engine::render_followed(alone, list_written.map(since), out);
    }
}

impl InProcess {
    pub(super) fn spec_applied(&self) {
        // Release: a reader of this count also finds the spec's document, number and flags.
        self.spec_applies.applied.fetch_add(1, Ordering::Release);
    }

    pub(crate) fn spec_rejected(&self) {
        self.spec_applies.rejected.fetch_add(1, Ordering::Relaxed);
    }

    /// Format lock-held reads after releasing the lock so decisions never wait for text; a host
    /// numbers pushed specs locally, so its generation is not the controller's. See
    /// `docs/metrics.md`, “Gateway routing metrics”, for families, labels, buckets and counting.
    pub fn render_series(&self, out: &mut String) {
        self.render_admissions(out);
        self.render_hosts(out);
        self.render_sessions(out);
        #[cfg(feature = "follower")]
        self.render_followed(out);
        let generation = self.in_force().spec.generation();
        let applies = &self.spec_applies;
        let applied = applies.applied.load(Ordering::Acquire);
        let rejected = applies.rejected.load(Ordering::Relaxed);
        render_spec(generation, applied, rejected, out);
    }

    pub(crate) fn render_admissions(&self, out: &mut String) {
        let document = self.in_force();
        let engine = document.spec.engine();
        engine.render_tenant_cuts(self.band_cuts.load(Ordering::Relaxed), out);
        if engine.admitted().is_some() {
            let waiting = self.tickets.waiting();
            #[cfg(feature = "follower")]
            let waiting = self.asked_waiting(waiting);
            engine.render_series(&waiting, out);
        }
        let mut sheds = Vec::new();
        self.sheds_told(|reason, name, count| sheds.push((reason, name, count)));
        Engine::render_sheds(&sheds, out);
        #[cfg(feature = "follower")]
        Engine::render_placed_without_controller(&self.placed_by_host.rows(), out);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn render_preempt_tries(&self, out: &mut String) {
        let document = self.in_force();
        let engine = document.spec.engine();
        engine.render_preempt_tries(self.tickets.tries.read(), out);
    }

    pub(crate) fn render_hosts(&self, out: &mut String) {
        let document = self.in_force();
        let admitted = document.spec.engine().admitted();
        let waited = admitted.map_or(0, |admitted| admitted.waited_micros());
        render_hosts(self.hosts_stated(), waited, out);
    }

    pub(crate) fn render_sessions(&self, out: &mut String) {
        render_session_table_full(self.sessions.turned_away(), out);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/series/tests.rs"]
mod tests;
