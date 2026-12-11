//! The series the engine keeps, as a host's scrape asks for them: the door
//! of a gateway's own process to the engine's one text writer
//! ([`Engine::render_series`](crate::engine::Engine::render_series)).

use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "follower")]
use super::request::PlaceRequest;
#[cfg(feature = "follower")]
use super::unplaced::{GivenUp, Unplaced};
use super::InProcess;
use crate::engine::{
    framework::{render_hosts, render_spec},
    Engine,
};
#[cfg(feature = "follower")]
use crate::{service::client::DecisionUnavailable, tracking::Placement};

/// The documents an engine was handed, by what became of each: the two
/// counts of `smg_policy_spec_apply_total`. The engine's own, for its
/// life, so they go on across the documents put in force.
#[derive(Debug)]
pub(super) struct SpecApplies {
    /// The documents put in force: the one the engine started under, and
    /// each that [`InProcess::apply`] took.
    applied: AtomicU64,
    /// The documents refused, with the standing one kept: by
    /// [`InProcess::apply`], and by the pass of a controller's push
    /// ([`InProcess::spec_rejected`]).
    rejected: AtomicU64,
}

impl SpecApplies {
    /// The counts of an engine at its start: the document it starts under
    /// is the first it put in force, as a controller counts the first
    /// document of its source.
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

/// The count a placement its host made in its controller's stead owes:
/// made once, where the placement's request is sent
/// ([`CountAtSend::count`](crate::tracking::CountAtSend::count)). A
/// placement dropped unsent counts nothing.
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

    fn rows(&self) -> [(&'static str, u64); ByHost::ALL.len()] {
        ByHost::ALL.map(|why| (why.label(), self.of(why).load(Ordering::Relaxed)))
    }
}

#[cfg(feature = "follower")]
impl InProcess {
    /// Marks `placed` under [`PlaceRequest::without_controller`].
    #[inline(always)]
    pub(super) fn mark_without_controller<'a>(
        &'static self,
        request: &PlaceRequest<'_>,
        placed: Result<Placement<'a>, Unplaced>,
    ) -> Result<Placement<'a>, Unplaced> {
        match request.without_controller {
            Some(why) => self.marked(why, placed),
            None => placed,
        }
    }

    /// `answer`, where it places the request, marked to count under `why`
    /// once its request is sent ([`WithoutController`]): a selection by
    /// itself counts nothing.
    #[inline(always)]
    pub(super) fn marked<'a>(
        &'static self,
        why: ByHost,
        mut answer: Result<Placement<'a>, Unplaced>,
    ) -> Result<Placement<'a>, Unplaced> {
        if let Ok(placement) = &mut answer {
            let count = self.placed_by_host.of(why);
            placement.owes_count(WithoutController(count));
        }
        answer
    }
}

impl InProcess {
    /// Counts a document the engine put in force ([`Self::apply`]).
    pub(super) fn spec_applied(&self) {
        self.spec_applies.applied.fetch_add(1, Ordering::Relaxed);
    }

    /// Counts a document the engine was handed and refused, with the
    /// standing one kept: an apply the engine refuses ([`Self::apply`]),
    /// and a push whose pass refuses it ahead of any apply
    /// ([`apply_pushes`](crate::service::client::apply_pushes)). A document
    /// that is the standing one again is no refusal, and counts nothing.
    pub(crate) fn spec_rejected(&self) {
        self.spec_applies.rejected.fetch_add(1, Ordering::Relaxed);
    }

    /// Appends the series the engine keeps to `out`, a scrape's page in
    /// the Prometheus text form. A page calls it once. The engine writes
    /// the families listed here, and no recorder of its host shows one of
    /// them: a family is this writer's or a recorder's, never both on one
    /// page. A family joins the list in its own change, which takes it
    /// off every recorder that shows it on a page this call writes. The
    /// spec's two stay on the recorder of the crate's controller, whose
    /// page appends the other families alone.
    ///
    /// The admission's seven, under a document that turns an admission on:
    ///
    /// - `smg_policy_admission_requests_total{admission,band,result}`, a
    ///   counter: what [`Self::admission_counts`] tells, a count of zero
    ///   too. `band` is one of the contract's four numbers, or `other`.
    ///   `result` is `passed` or `would-hold` under `count-only`, and
    ///   `passed`, `held`, `full` or `closed` under an admission that
    ///   holds requests. One whose queues give an entry writes
    ///   `band-full` too: a request shed at its entry's own cap while the
    ///   admission's hold had room. `full` counts the admission's cap, and
    ///   a request that found both caps reached.
    /// -
    ///   `smg_policy_admission_load_limit_use_ratio{admission,model,load_limit}`
    ///   and
    ///   `smg_policy_admission_load_limit_workers{admission,model,load_limit}`,
    ///   two gauges: what [`Self::admission_load_limits`] tells.
    ///   `load_limit` is the load limit's place in its admission's list,
    ///   from zero. A load limit that counts no worker reads a ratio of 1:
    ///   its pool has no room. A load limit of the encoders whose pool
    ///   holds no list with a worker reads 0: it closes nothing. A host
    ///   under a controller writes neither row of a load limit that reads
    ///   a load report: it hears none, so that load limit counts nothing
    ///   there.
    /// - `smg_policy_admission_tickets_total{admission,band,end}`, a
    ///   counter: the tickets that ended, one end a ticket. `end` is
    ///   `turn` where the ask that followed the ticket's turn took it up,
    ///   `waited` where its longest wait passed, `closed` where it was on
    ///   file at [`Self::close_admission`], a turn not yet taken up too,
    ///   `client` where its host gave it up ([`Self::give_up`]), and
    ///   `abandoned` where no ask took its turn up within the turn's
    ///   bound. An admission whose queues state a
    ///   `starvation_threshold_ms` writes a sixth end, `aged`: a taken-up
    ///   turn that came to its ticket starved, in the place of `turn`. A
    ///   band keeps its rows behind a spec whose range leaves it out,
    ///   where a ticket of it ended.
    /// - `smg_policy_admission_held{admission}`, a gauge: the tickets
    ///   that wait now, the count the scheduler's cap bounds, or
    ///   two such counts in a host under a controller (below). A ticket
    ///   whose turn came is not in it, taken up or not.
    /// - `smg_policy_admission_wait_seconds{admission}`, a histogram: one
    ///   wait a ticket, told at its end, from its issue to the instant
    ///   its waiting ended. Its bounds are 0.01, 0.05, 0.1, 0.5, 1, 5,
    ///   10, 30, 60, 300, 900 and 3600 seconds, with `+Inf` behind them,
    ///   and its count is the sum of the tickets' rows.
    /// - `smg_policy_admission_preempted_total{admission,band,by_band}`, a
    ///   counter: the placed requests that an arrival put out ahead of
    ///   their first byte, by their own band and by that arrival's
    ///   (`can_preempt`, in a queue of a scheduler). A pair of the contract's
    ///   four bands is told, a count of zero too, where the arrival's
    ///   entry may put a request of the other band out. Any other pair is
    ///   told where it counted a request. An arrival that looked and put
    ///   nobody out counts nothing, and an admission whose entries state
    ///   no such right writes no row.
    ///
    ///   No ticket is issued under `count-only`, so the three count nothing
    ///   more there. They read zero where the admission's name never held
    ///   a request. A spec that turns an admission from `enforce` to
    ///   `count-only` keeps what the name counted, and each ticket it frees
    ///   counts as a `turn`.
    ///
    ///   A host under a controller holds a request whose first ask got no
    ///   answer on a ticket of its own (`Asked::place`, under the feature
    ///   `follower`), and counts it whole. Among the requests it is `held`
    ///   at the ticket's issue, or `full`, `band-full` or `closed` where it
    ///   is shed there. The ticket has one end with its wait, and the gauge
    ///   counts it while it waits, beside the engine's own: the cap
    ///   bounds each of the two counts, so the gauge can read up to twice
    ///   that. Its end is `turn` where its controller's answer takes its
    ///   place, a pick, a shed and a ticket alike, and where its host's
    ///   engine decides the request for an ask that no later one mends.
    ///   That engine's answer counts nothing more among the requests
    ///   under `enforce`, and a ticket it then issues counts as a ticket
    ///   alone. So it is where the engine decides the request later,
    ///   behind a ticket of its controller's that took the own ticket's
    ///   place, or one that follows that ticket. A controller's ticket
    ///   that takes the place of a ticket the engine issued keeps
    ///   nothing: the engine counts that request again where it later
    ///   decides it. A spec that turns the admission to `count-only` while
    ///   the own ticket waits counts the request by its own mode, as it
    ///   counts one on the engine's own ticket. The own ticket is never
    ///   `abandoned`. Its controller counts the request once a frame:
    ///   again where a new frame leaves.
    ///
    /// A limit's three, under a document whose admission that is on states
    /// a limit:
    ///
    /// -
    ///   `smg_policy_admission_rate_limit_requests_total{admission,rate_limit,result,amount}`,
    ///   a counter: the requests at their first decision by the limit's
    ///   answer, a count of zero too. `rate_limit` is the limit's place in
    ///   its admission's list, from zero. `result` is `passed`, `refused`,
    ///   `would-refuse`, `no-tenant` or `past-bound`. No limit refuses a
    ///   request under `count-only`, so `refused` reads zero. A count goes on
    ///   across an applied document where the limit at that place of the
    ///   admission's list counts by the same key, and states a kind of
    ///   token as it did or none as it did. A limit that gains its first
    ///   kind, or loses its last, counts from zero.
    ///
    ///   `amount` names the first amount that had no room for the
    ///   request, under `refused` and `would-refuse`: `requests`,
    ///   `tokens`, `output_tokens`, `uncached_tokens` or `cached_tokens`,
    ///   a row for each amount the limit states, and for one that it
    ///   counted under a document before. Their sum is the
    ///   result's count. A row of another result bears no such label.
    /// - `smg_policy_admission_rate_limit_counters{admission,rate_limit}`,
    ///   a gauge: the counters the limit holds now. A limit by admission
    ///   holds one, and a limit by tenant one for each tenant whose budget
    ///   is not full again, 65,536 at the most.
    /// -
    ///   `smg_policy_admission_rate_limit_tokens_total{admission,rate_limit,kind}`,
    ///   a counter: the tokens of the requests the limit charged, as their
    ///   good ends told them. `kind` is `uncached`, `cached` or `output`. A
    ///   limit that states a kind of token has the three rows, a count of
    ///   zero too, and a limit that states none has no row. An end that
    ///   states no count adds nothing, and an end that states its output
    ///   alone adds to `output`. A count goes on across an applied document
    ///   as the limit's counters do.
    ///
    /// One more, under a document that states a tenant's highest band
    /// (`tenants`), with an admission or with none:
    ///
    /// - `smg_policy_tenant_priority_cut_total`, a counter with no label:
    ///   the requests whose stated band stood over the highest band of
    ///   their tenant, a count of zero too. A request is counted once, at
    ///   its first decision: a retry, a request that states a ticket, an
    ///   ask made again and a pair's decode decided again count nothing.
    ///   The count is the engine's own, for its life, so it goes on
    ///   across the documents put in force. A host under a controller
    ///   counts the requests it decides or holds itself, and its
    ///   controller counts each first frame it decides. A request that
    ///   the host places behind a pick it gave up counts nothing there:
    ///   its controller judged that request.
    ///
    /// The sheds' one, under any document, from the engine's first shed on:
    ///
    /// - `smg_policy_sheds_total{reason,name}`, a counter: the sheds the
    ///   engine answered. `reason` is `saturated`, `flow-limit`,
    ///   `no-endpoints`, `policy-declined` or `deadline`. `name` is the
    ///   stage or the check that stopped the decision, as the shed states
    ///   it: a built-in stage's kind, a check's own name, or a stage's
    ///   name as the document writes it. No label names a model, a
    ///   binding or a tenant. A row stands from its first shed on, so no
    ///   row reads zero, and the family is not written before the first
    ///   shed. The engine keeps 64 names for its life, in the order their
    ///   first shed came, and counts a shed under a later name as `other`.
    ///   The counts are the engine's own, so they go on across the
    ///   documents put in force.
    ///
    ///   A placing call counts the shed it answers its host, once a call
    ///   and under the name the call answers: a decision's shed that the
    ///   call takes back counts nothing ([`Self::place`],
    ///   [`Self::place_overriding`]). A whole decision that a host asks for
    ///   counts its shed where it is handed over ([`Self::decide_at`],
    ///   [`Self::decide_encode_at`]). A pair's decode decided again counts
    ///   nothing: a call that takes no decode leaves the pair as it stood,
    ///   and refuses no request. A shadow profile's decision is no answer,
    ///   and counts nothing. An entry that decides over a host's lists and
    ///   issues no lease counts nothing: its caller answers the request.
    ///
    ///   The engine that decides a shed counts it. A controller counts
    ///   each shed that leaves it, but for a decode call's, and none that
    ///   `Busy` answers in its stead. A host under a controller counts
    ///   nothing for a shed that its controller's answer states. It counts
    ///   the sheds of its own engine, where that engine decides the
    ///   request, and the refusal of a ticket of its own.
    ///
    /// One more behind the sheds, of a host under a controller:
    ///
    /// - `smg_policy_placed_without_controller_total{reason}`, a counter:
    ///   the requests this engine placed in its controller's stead, by
    ///   [`ByHost`]. `docs/metrics.md` says what counts.
    ///
    /// The hosts' one, under every document, behind the sheds:
    ///
    /// - `smg_policy_hosts`, a gauge with no label: how many hosts decide
    ///   alone under one spec, as the engine's host stated it last
    ///   ([`Self::set_hosts`]), and 0 while it stated none. It is the
    ///   count that an admission's `share: auto` divides by in this
    ///   program. The number is the engine's own, whatever document is
    ///   in force: one whose every admission writes a number reads none
    ///   of it.
    ///
    /// The spec's two, under every document, behind the others:
    ///
    /// - `smg_policy_spec_generation`, a gauge with no label: the
    ///   generation of the document in force. The number is this engine's
    ///   own. A host under a controller runs a pushed document under its
    ///   engine's next number, whatever number its controller pushed it
    ///   under, so the gauge is not the controller's number and the two
    ///   are not compared.
    /// - `smg_policy_spec_apply_total{result}`, a counter: the documents
    ///   the engine was handed, a count of zero too. `result` is `applied`
    ///   where the engine put one in force: the document it started
    ///   under, and each that [`Self::apply`] took. It is `rejected` where
    ///   one was refused and the standing document kept: an apply the
    ///   engine refuses, and a controller's push that its pass refuses
    ///   ([`apply_pushes`](crate::service::client::apply_pushes)). A push
    ///   of the document the engine runs already counts as neither. So a
    ///   host under a controller took a pushed document where `applied`
    ///   rose, and refused one where `rejected` rose. The counts are the
    ///   engine's own, for its life.
    ///
    ///   A controller's page shows these two names by its recorder, of
    ///   the spec its source keeps, and none of this engine's rows.
    ///
    /// Each family is written once, with its `# HELP` and its `# TYPE`
    /// line ahead of its rows, and a family with no row is not written.
    /// A label's value is escaped as the format asks: a backslash, a
    /// quote and a line feed. Under a document that asks for none of the
    /// other families, the hosts' one and the spec's two are all that
    /// `out` gains from an engine that answered no shed.
    ///
    /// The call is a scrape's, and no request's path makes it. A read
    /// that holds a lock copies its rows out under it and writes their
    /// text behind it, so no decision waits on a page's text.
    pub fn render_series(&self, out: &mut String) {
        self.render_admissions(out);
        self.render_hosts(out);
        let generation = self.in_force().spec.generation();
        let applies = &self.spec_applies;
        let applied = applies.applied.load(Ordering::Relaxed);
        let rejected = applies.rejected.load(Ordering::Relaxed);
        render_spec(generation, applied, rejected, out);
    }

    /// Appends every family of [`Self::render_series`] but the hosts' one
    /// and the spec's two to `out`: the admissions', the tenants' cut, the
    /// sheds and the placements without a controller. With the hosts' one
    /// behind it ([`Self::render_hosts`])
    /// it is the page of a host whose recorder writes the spec's two
    /// names itself, as a controller's does of the spec its source keeps:
    /// a family is one writer's on a page. Under a document that asks for
    /// none of these families, an engine that answered no shed leaves
    /// `out` as it was, to the byte.
    pub(crate) fn render_admissions(&self, out: &mut String) {
        let document = self.in_force();
        let engine = document.spec.engine();
        engine.render_tenant_cuts(self.band_cuts.load(Ordering::Relaxed), out);
        if engine.admitted().is_some() {
            let waiting = self.tickets.waiting();
            // A host under a controller files the tickets it minted itself
            // beside the engine's own: the gauge reads both.
            #[cfg(feature = "follower")]
            let waiting = self.asked_waiting(waiting);
            engine.render_series(&waiting, out);
        }
        // The sheds stand behind the admissions', under any document: the
        // counts are the engine's own, and no document's.
        let mut sheds = Vec::new();
        self.sheds_told(|reason, name, count| sheds.push((reason, name, count)));
        Engine::render_sheds(&sheds, out);
        #[cfg(feature = "follower")]
        Engine::render_placed_without_controller(&self.placed_by_host.rows(), out);
    }

    /// Appends the family of the count of hosts to `out`
    /// (`smg_policy_hosts`): the count the engine's host stated last
    /// ([`Self::set_hosts`]), and 0 while it stated none. It stands
    /// behind the sheds on each page the engine writes, under any
    /// document: the number is the engine's own, and no document's.
    pub(crate) fn render_hosts(&self, out: &mut String) {
        render_hosts(self.hosts_stated(), out);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/series/tests.rs"]
mod tests;
