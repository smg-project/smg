//! Prometheus text for a host's scrape. See [`InProcess::render_series`].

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

/// Engine-lifetime counts for `smg_policy_spec_apply_total`, shared across specs.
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

/// Why a host's own engine placed a request in its controller's stead: a
/// cause of an ask with no answer, or an answer given up.
#[cfg(feature = "follower")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ByHost {
    /// The host asks no controller about such a request: `not-asked`.
    NotAsked,
    /// The link held no session when the request was asked: `no-session`.
    NoSession,
    /// No answer came within the wait: `late`.
    Late,
    /// The controller answered `Busy` and left the request to the host: `busy`.
    Busy,
    /// The link had no credit for the ask: `no-credit`.
    NoCredit,
    /// An ask under the same request id was still out: `in-flight`.
    InFlight,
    /// The ask's send failed: `unsent`.
    Unsent,
    /// The answer came past its dispatch deadline: `past-deadline`.
    PastDeadline,
    /// The host could send to none of the answer's workers: `no-target-held`.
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

/// When the host places a request in its controller's stead, count once
/// at send. Dropping the placement unsent adds nothing.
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

/// What a host's link keeper last told its engine of the host's controller.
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
    /// None since this instant: the keeper's start, then each session's end.
    Away(Instant),
}

#[cfg(feature = "follower")]
impl InProcess {
    /// The host's link keeper starts: no session from here. No request's road calls these three.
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

    /// The keeper's watch wrote the host's worker list: a whole list, or one change to it.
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
        self.spec_applies.applied.fetch_add(1, Ordering::Relaxed);
    }

    /// Count a refusal that leaves the active spec in force, including a controller
    /// push rejected before apply. A push of the active spec counts as neither result.
    pub(crate) fn spec_rejected(&self) {
        self.spec_applies.rejected.fetch_add(1, Ordering::Relaxed);
    }

    /// Append Prometheus text once per scrape, off the request path. Give each family
    /// one writer per page. Remove it from any recorder on that page when adding it
    /// here. The controller's recorder keeps both spec families for its source spec
    /// and the page appends the other families separately.
    ///
    /// See `docs/metrics.md`, “Gateway routing metrics”, for families, labels, buckets
    /// and counting rules. A host numbers pushed specs locally, so do not compare its
    /// generation with the controller's.
    ///
    /// Omit empty families. Write HELP and TYPE once before each family's rows.
    /// Escape backslashes, quotes and line feeds in label values. For reads requiring
    /// a lock, copy rows under it and format after release so decisions never wait for text.
    pub fn render_series(&self, out: &mut String) {
        self.render_admissions(out);
        self.render_hosts(out);
        self.render_sessions(out);
        #[cfg(feature = "follower")]
        self.render_followed(out);
        let generation = self.in_force().spec.generation();
        let applies = &self.spec_applies;
        let applied = applies.applied.load(Ordering::Relaxed);
        let rejected = applies.rejected.load(Ordering::Relaxed);
        render_spec(generation, applied, rejected, out);
    }

    /// With no admission, priority cut, shed or controller fallback rows, leave `out`
    /// unchanged. Follow with [`Self::render_hosts`] if the recorder supplies spec metrics.
    ///
    /// See `docs/metrics.md`, “Admissions”, for ticket replacement and counting across specs.
    /// Token totals carry over like the limit's counters. At a successful end, output alone
    /// adds only to output and missing counts add nothing.
    ///
    /// Count a whole decision's shed when `decide_at` or `decide_encode_at` hands it to
    /// the host. Entries over host lists that issue no lease count no sheds themselves
    /// because their caller answers the request.
    pub(crate) fn render_admissions(&self, out: &mut String) {
        let document = self.in_force();
        let engine = document.spec.engine();
        engine.render_tenant_cuts(self.band_cuts.load(Ordering::Relaxed), out);
        if engine.admitted().is_some() {
            let waiting = self.tickets.waiting();
            // The held gauge combines the host's own tickets with the engine's.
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

    /// The host count used by `share: auto` starts at zero and survives spec changes.
    /// The wait for the first count, in seconds, belongs to the active spec.
    pub(crate) fn render_hosts(&self, out: &mut String) {
        let document = self.in_force();
        let admitted = document.spec.engine().admitted();
        let waited = admitted.map_or(0, |admitted| admitted.waited_micros());
        render_hosts(self.hosts_stated(), waited, out);
    }

    /// Keyed decisions a full session table turned away; starts at zero and survives spec changes.
    pub(crate) fn render_sessions(&self, out: &mut String) {
        render_session_table_full(self.sessions.turned_away(), out);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/series/tests.rs"]
mod tests;
