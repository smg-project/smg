//! A pair's cells: two lists of worker objects under a pair document.
//!
//! A cell named `pair_...` is run here ([`runs`]), by the bench's own
//! measuring. Its host hands the engine two lists of `--workers` workers
//! each, the prefills and the decodes, every pair open, and a caller asks
//! the one entry a host asks for a request ([`InProcess::decide_at`]).
//! Where a pair's decision is leased, its guard is told both dispatches and
//! each side's end. A request that states the later decode has it decided again
//! behind the prefill's dispatch (`pair_round_robin_later`). The cell
//! `pair_round_robin_three_sided` places the same pair under a document of
//! three sides, whose encode side places nothing of a pair. A cell named
//! `pair_..._by_size` places its pair behind a binding that asks a prompt's
//! size, which no turn meets: each pair's binding is found by its request,
//! at its first decision and at a decode decided again.
//! The cell `pair_round_robin_past_least_load` gives that binding a prefill
//! profile that reads each worker's load: the two bindings differ in
//! whether their rows stand, and each pair rests by its own binding's word.
//! `pair_round_robin_beside_least_load` places the same two profiles under
//! no match: the binding of that prefill profile names another model.
//! `pair_round_robin_beside_a_decode_ring` places the pair of
//! `pair_round_robin_by_size` beside another model's binding whose decode
//! side reads the hash ring: by the one call each turn lends its ring, and
//! is stated no place on it.
//!
//! `pair_sessions` places a pair of a session that comes back, under the
//! rule a gateway's routing settings write for the sticky override
//! ([`kept`], [`returning`]), and `pair_sessions_three_sided` the same pair
//! under a document of three sides ([`kept_three_sided`]).
//!
//! `pair_sessions_later` states the later decode under a sessions rule,
//! each turn for a session of its own ([`sessions`], [`session_later`]).
//! Its decode is asked for once the session's key has ended: a key ends at
//! its rule's first sweep past its idle time. So the call claims its decode
//! anew and dates that claim by the pair's lease. The result's
//! `call_claims=` counts the calls that claimed.
//!
//! A session met a second time claims nothing, and the list's first
//! requests take the seeds of the first caller's first turns: eight a
//! worker, and 4,096 at the least. So count the cell by two values of
//! `--decisions` above that count. Where each counted call claims,
//! `call_claims=` rises by their difference. The rule sweeps nothing
//! within a run: the table keeps two keys a turn.
//!
//! `--entry place` asks the one call a host makes for a request instead
//! ([`InProcess::place`]): the model, the two lists and a prompt of the
//! plain request's size with its entry in a token tree, with both
//! dispatches and each side's end said of the placement. Under a host
//! that lends a tree a side each side walks its tree by that entry, and
//! the call hashes no block of the prompt. Such a request states no later
//! decode, and its run
//! takes every `--refused`. Under `limit` each request is answered the
//! wait for a prefill's room, and a turn counts that wait: where the run
//! states a rule, the rule is asked of both lists before the call waits,
//! and one decision more says the wait under profiles that hold no pair.
//! `--entry place_ruled` and
//! `--entry place_held` state a route's rule with it (the bench's `ruled`
//! file). `--entry place_named` asks the one call with a pair that names
//! its worker ([`NAMED`]). `--entry place_handed` asks it as a host that
//! keeps each side with its send and lets it go on another thread (the
//! bench's `handed` file). `--entry place_alone` states a rule that takes
//! every prefill behind the first and no decode, over a cell whose every
//! such prefill is over its thresholds under a binding that sheds a list
//! wholly over them: each request is shed, and a turn counts the shed.
//!
//! A request by the one call states the hard demands of its cell's
//! request. The cell `pair_consistent_hashing_bounded` bounds its
//! completion ([`bounded`]): a demand a pair's decodes alone are held to.
//! So does `pair_round_robin_bounded`, under pickers that take turns.
//!
//! Every worker has a load report, and a prefill states its rate as its
//! measured input rate too: the one drain a prefill's record reads. Under
//! a document that declares the signal of the `signal_cost` cells, each
//! decode's report states a value of it (`pair_signal_cost`).
//! `--overloaded 1` puts a pair's decodes alone over their thresholds: the
//! rule for such a list steers a pair's decode side. A pair whose prefills
//! are all over theirs goes to the pair's default: the cell `pair_default`
//! puts them there ([`DEFAULT`]).
//! `--refused` states what refuses every pair ([`Refused`]): the engine
//! then names the refusal of each request, and a turn counts where it was
//! refused the way the run states. A cell that leaves that path counts no
//! turn. `--refused overload` puts every decode over its thresholds under
//! a binding that sheds a list wholly over them: each request is shed as
//! saturated, by the engine's entry and by the one call alike. `--refused
//! outage` takes every decode out of service under such a binding, and
//! `--refused partners` under the cell's own: each request is shed with no
//! endpoint, by either entry too. `--no-room N` leaves the last `N`
//! decodes of the cell with no room at their host's gate ([`Rooms`]): every
//! other place stays open, and each pair goes to a decode that has one.
//! `--live-gates 1` checks workers for prefills and decodes outside the closed range
//! ([`Gates`]). `--refused-set 1` also tracks refusals ([`KeptGates`]).
//! With one caller, `--flips 1` marks the first prefill refused and then open before each decision.
//! `--classes 2` pairs each prefill with the decodes of its own parity:
//! two partner classes a side, where every other run holds one.
//! The result's `conversions=` counts the two lists together.

use std::{
    cell::OnceCell,
    collections::BTreeMap,
    hint::black_box,
    ops::Deref,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Barrier, OnceLock,
    },
    time::{Duration, Instant},
};

use kv_index::TokenTree;
use smg_grand_central::{
    document::{AppliedSpec, Assignment, PolicySpec, ProfileNames, RulePlaced, ShadowSpec},
    engine::{
        prefills_full, CacheIndex, CacheIndexes, Decided, Decision, DecodeVerdict, Demands,
        HashKind, Identity, InProcess, LendsLists, LiftedVeto, PairAdmission, PairLists,
        PartnerClasses, Phase, PlaceRequest, Plain, PublishedList, RefusedPlaces, Request,
        RequestMaker, ShedReason, TokenKey, Unplaced, WorkerId, WorkerLists,
    },
    policies::consistent_hashing::LentRing,
    store::GatewayId,
    tracking::{DecisionGuard, Outcome, Side, TransportClass},
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    load::state::TestFeed,
    test_support::no_health_check,
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};
use tokio::runtime::{Builder, Runtime};

use super::{
    conversations, encode, end_tokens, handed, labelled, lend, mix, place, plain, preset,
    published, reports, ruled, signals, stretch, Cell, Host, Run, Shadowed, Stated, CALLER_WARM,
    MODEL, RING,
};

/// The word of `--entry` that asks the one call with a pair's request
/// that names its worker: the number 0 under the header a hash ring's
/// document reads for it. What the hold costs a request is this entry's
/// count over the same cell's under a build that does not read the header
/// for a pair.
pub(super) const NAMED: &str = "place_named";

/// The header such a request carries: the first worker a side.
const NUMBER: [(&str, &str); 1] = [("x-smg-target-worker", "0")];

/// The cell whose pairs the pair's default makes. Every prefill is over its
/// thresholds beside open decodes, so the prefill side's run sheds. A turn
/// counts where the pair's trace names the lifted overload veto.
pub(super) const DEFAULT: &str = "pair_default";

/// The cell whose pairs lend a ring by the one call, as a host that keeps
/// rings lends its own under a document that reads one. No other pair's
/// cell lends one: its turn is compiled without the lending
/// ([`Decodes::called`]).
const BESIDE_A_RING: &str = "pair_round_robin_beside_a_decode_ring";

/// Whether this run's pairs name their worker: what the result line's word
/// says.
static NAMES: AtomicBool = AtomicBool::new(false);

/// The result line's word for a run whose pairs name their worker.
pub(super) fn word() -> Option<&'static str> {
    NAMES
        .load(Ordering::Relaxed)
        .then_some(" entry=place_named")
}

/// The pair document of the preset `name` on both sides.
pub(super) fn of(name: &str) -> PolicySpec {
    PolicySpec::pair_presets(name, name).expect("a preset's name")
}

/// A pair's request of the plain request's size, stated for the prefill
/// phase.
pub(super) fn request(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.facts.phase = Phase::Prefill;
    request
}

/// [`request`] hashed by its text, as a host states a prompt it holds as
/// text: no side of such a pair walks a token tree, so its decision
/// asks for none.
pub(super) fn of_text(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.facts.hash_kind = HashKind::Text;
    request
}

/// [`request`] that bounds its completion, as a host states a request's
/// budget: a pair's decodes alone are held to it. No worker of a run
/// states a window, so each meets the bound.
pub(super) fn bounded(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.constraints.demands.output_window = 256;
    request
}

/// [`request`] held to a runtime, as a request pinned to a wire states
/// it: of each of a pair's lists, only a worker that states the first
/// runtime's number takes it. The cell's host states two runtimes, so the
/// demand leaves half of each list out.
pub(super) fn on_runtime(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.constraints.demands.runtime = 1;
    request
}

/// The same pair's request, stating that its decode is decided again behind
/// the prefill's dispatch.
pub(super) fn later(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.constraints.decode_later = true;
    request
}

/// The decode calls of this run that claimed their decode so far.
static CALL_CLAIMS: AtomicU64 = AtomicU64::new(0);

/// The result line's word of `pair_sessions_later`: how many of its decode
/// calls claimed their decode.
pub(super) fn call_claims() -> String {
    format!(" call_claims={}", CALL_CLAIMS.load(Ordering::Relaxed))
}

/// The round-robin pair document under the stock sessions rule
/// ([`sessions_over`]).
pub(super) fn sessions() -> PolicySpec {
    sessions_over("round_robin")
}

/// The pair document of the preset `name` on both sides under the stock
/// sessions rule, a new session placed by each side's own stages. The
/// rule's sweep waits as long as its idle time, so no key leaves the
/// table within a run.
fn sessions_over(name: &str) -> PolicySpec {
    let mut stock = preset("manual");
    let mut document = of(name);
    let rule = stock.sessions.get_mut("manual").expect("the stock rule");
    rule.assignment = Assignment::Delegate;
    rule.sweep_s = rule.ttl_s;
    document.view = stock.view;
    document.sessions = stock.sessions;
    document.bindings[0].sessions = stock.bindings[0].sessions.take();
    document
}

/// The later-decode request of a session of its own: a turn's seed is its
/// session's key.
pub(super) fn session_later(seed: u64) -> Request<'static> {
    let mut request = later(seed);
    request.facts.session_key = Identity::hashed(seed.max(1));
    request
}

/// [`sessions`] under the word a gateway's routing settings write for the
/// sticky override's rule: a pair the rule places is kept from the profiles
/// of its two sides.
pub(super) fn kept() -> PolicySpec {
    kept_over("round_robin")
}

/// [`kept`]'s rule over the pair document of the preset `name` on both
/// sides.
pub(super) fn kept_over(name: &str) -> PolicySpec {
    let mut document = sessions_over(name);
    let rule = document.sessions.get_mut("manual");
    rule.expect("the rule").rule_placed = RulePlaced::Untold;
    document
}

/// [`kept`]'s rule on the binding of the document of three sides
/// ([`encode::ringed`]): the rule places the pair's two sides, and the
/// encode side places nothing of a pair.
pub(super) fn kept_three_sided() -> PolicySpec {
    let mut pair = kept();
    let mut document = encode::ringed();
    for header in pair.view.headers {
        if !document.view.headers.contains(&header) {
            document.view.headers.push(header);
        }
    }
    document.sessions = pair.sessions;
    document.bindings[0].sessions = pair.bindings[0].sessions.take();
    document
}

/// The sessions of the cells `pair_sessions` and
/// `pair_sessions_three_sided`, which come back in turn.
const RETURNING: u64 = 64;

/// A pair's request of one of [`RETURNING`] sessions: past the first turn
/// of each, a request finds its session's two pins.
pub(super) fn returning(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.facts.session_key = Identity::hashed(seed % RETURNING + 1);
    request
}

/// A ready worker of `worker_type` at `url`, with no health checker behind it.
pub(super) fn typed(url: String, worker_type: WorkerType) -> Arc<dyn Worker> {
    let spec = WorkerSpec {
        worker_type,
        ..WorkerSpec::new(url)
    };
    let worker = <BasicWorkerBuilder>::from_spec(spec)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// Puts every worker of `side` over its thresholds and gives each requests
/// in flight: its place plus one, the middle worker none. The rule for
/// such a list then has loads to steer by.
fn over(side: &[Arc<dyn Worker>]) {
    for (at, worker) in side.iter().enumerate() {
        worker.set_overloaded(true);
        if at != side.len() / 2 {
            for _ in 0..=at {
                worker.increment_load();
            }
        }
    }
}

/// A pair's host with no limit of its own: every prefill has capacity and
/// every decode a room. It says both sides open at once, as a host that
/// keeps no gate does, so a whole pass asks it of no place.
#[derive(Debug)]
pub(super) struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }

    fn open_sides(&self) -> (bool, bool) {
        (true, true)
    }
}

/// A pair's host every prefill of which holds its limit: none has capacity.
/// It keeps no gate on its decodes, and says that side open.
#[derive(Debug)]
struct Full;

impl PairAdmission for Full {
    fn has_capacity(&self, _: usize) -> bool {
        false
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }

    fn open_sides(&self) -> (bool, bool) {
        (false, true)
    }
}

/// A pair's host whose first decodes alone have a room: every prefill has
/// capacity, and no decode from the stated place on has a room. It keeps
/// no gate on its prefills, and says that side open: a whole pass asks it
/// of each decode alone.
#[derive(Debug)]
struct Rooms(usize);

impl PairAdmission for Rooms {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, decode: usize) -> bool {
        decode < self.0
    }

    fn open_sides(&self) -> (bool, bool) {
        (true, false)
    }
}

/// A pair's host that reads each place's worker at every answer, as a
/// gateway that keeps its gate on its workers does: a prefill has capacity
/// by its load, and a decode ahead of the stated place has a room by its
/// running window, its admitted requests and the rooms waited for at its
/// gate. No decode from the stated place on has a room. A pair's draws ask
/// the engine's host of the places they name alone, and a whole pass asks
/// each place of the two lists once.
#[derive(Debug)]
struct Gates {
    prefills: Arc<[Arc<dyn Worker>]>,
    decodes: Arc<[Arc<dyn Worker>]>,
    rooms: usize,
}

impl PairAdmission for Gates {
    fn has_capacity(&self, prefill: usize) -> bool {
        self.prefills
            .get(prefill)
            .is_some_and(|worker| worker.load() < usize::MAX)
    }

    fn has_room(&self, decode: usize) -> bool {
        decode < self.rooms
            && self.decodes.get(decode).is_some_and(|worker| {
                worker.max_running_requests().is_none_or(|window| {
                    worker.pd_admitted() + worker.pd_waiting_rooms() < usize::from(window)
                })
            })
    }
}

#[path = "refused_places.rs"]
mod refused_places;
use refused_places::RefusedSet;

/// [`Gates`] with a draw hint for each list.
#[derive(Debug)]
struct KeptGates {
    gates: Gates,
    refused: [RefusedSet; 2],
}

impl KeptGates {
    fn new(gates: Gates) -> Self {
        let full = RefusedSet::new(gates.decodes.len());
        for place in gates.rooms..gates.decodes.len() {
            full.refuse(place);
        }
        let refused = [RefusedSet::new(gates.prefills.len()), full];
        Self { gates, refused }
    }
}

impl PairAdmission for KeptGates {
    fn has_capacity(&self, prefill: usize) -> bool {
        self.gates.has_capacity(prefill)
    }

    fn has_room(&self, decode: usize) -> bool {
        self.gates.has_room(decode)
    }

    fn refused_places(&self) -> (Option<&dyn RefusedPlaces>, Option<&dyn RefusedPlaces>) {
        let [prefills, decodes] = &self.refused;
        (Some(prefills), Some(decodes))
    }
}

/// Which decodes of a pair's cell have no room (`--no-room`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NoRoom {
    Last(usize),
    Half,
    AllButOne,
}

impl NoRoom {
    /// What `--no-room` names.
    pub(super) fn named(name: &str) -> Self {
        match name {
            "half" => Self::Half,
            "all-but-one" => Self::AllButOne,
            count => Self::Last(count.parse().expect("a number, half or all-but-one")),
        }
    }

    /// How many of `decodes` have no room.
    fn of(self, decodes: usize) -> usize {
        match self {
            Self::Last(count) => count,
            Self::Half => decodes / 2,
            Self::AllButOne => decodes - 1,
        }
    }
}

/// What a run states refuses every pair of its cell (`--refused`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Refused {
    /// Nothing: every pair is open.
    No,
    /// The host's admission limit: every prefill holds it, beside open
    /// partners.
    Limit,
    /// The decode side: no decode is ready, and no prefill has a partner
    /// to go to.
    Partners,
    /// The overload veto, under a binding that sheds a list wholly over its
    /// thresholds: every decode is over them, and each request is shed as
    /// saturated.
    Overload,
    /// The decode side under such a binding: no decode is ready, and each
    /// request is shed with no endpoint.
    Outage,
}

impl Refused {
    /// What `--refused` names.
    pub(super) fn named(name: &str) -> Self {
        match name {
            "limit" => Self::Limit,
            "partners" => Self::Partners,
            "overload" => Self::Overload,
            "outage" => Self::Outage,
            other => panic!("nothing refuses a pair by {other}"),
        }
    }
}

/// A pair's decodes as its host keeps them beside its prefills (the host's
/// own list), with every worker's pair class, the host's admission and
/// what the run states refuses every pair.
struct Decodes {
    list: PublishedList,
    classes: PartnerClasses,
    admission: &'static (dyn PairAdmission + Sync),
    refused: Refused,
    /// The hard demands the cell's request states: a request by the one
    /// call states them too.
    demands: Demands,
    /// Under a sessions rule, how far behind a pair's decision its later
    /// decode is asked for, sent and ended. It is a second more than the
    /// rule's idle time and its sweep interval together. The pair's key has
    /// ended by then, at the rule's first sweep past its idle time.
    idle_out: Option<Duration>,
    /// Whether the run's rule takes the prefills behind the first alone
    /// ([`ruled::ALONE`]): each request is then shed behind the rule.
    alone: bool,
    /// The cell a request by the one call lends beside its rule, where
    /// the run's entry lends one ([`ruled::kept`]).
    kept: ruled::Kept,
    /// The ring a request by the one call lends, in the one cell that
    /// lends one ([`BESIDE_A_RING`]): the run's ring, made of the
    /// prefills. No turn of that cell walks it.
    ring: Option<&'static dyn LentRing>,
}

/// One turn's pair request as its host states it: the request of
/// [`Stated`], over the host's two lists.
struct StatedPair<'a> {
    stated: Stated<'a>,
    decodes: &'a Decodes,
}

impl RequestMaker for StatedPair<'_> {
    fn model(&self) -> &str {
        MODEL
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.stated.make(spec)
    }

    fn plain(&self) -> Option<Plain> {
        self.stated.plain()
    }

    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        self.stated.token_key(page)
    }
}

impl LendsLists for StatedPair<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.decodes.lists(self.stated.host)
    }
}

/// The engine as a pair's guard holds it. The type makes that guard an
/// instance of [`DecisionGuard`] apart from a single request's, whose calls
/// then have the one caller they have with no pair in the binary: a single
/// request's cell counts the same with a pair's cells beside it.
struct PairsEngine<'a>(&'a InProcess);

impl Deref for PairsEngine<'_> {
    type Target = InProcess;

    fn deref(&self) -> &InProcess {
        self.0
    }
}

impl Decodes {
    /// The pair's two lists as `host` hands them for one request: its own
    /// list as the prefills, and these decodes.
    fn lists<'a>(&'a self, host: &'a Host) -> WorkerLists<'a> {
        WorkerLists::Pair(PairLists::of(
            host.list.lent(),
            self.list.lent(),
            &self.classes,
            self.admission,
        ))
    }

    /// One pair request of `host` by the one call: the model, the two
    /// lists, the cell's hard demands and a prompt of the plain request's
    /// size, with both sides' dispatch and end said of the placement. With
    /// `rule` the request states the run's rule of its route
    /// ([`ruled::admits`]), and with `named` the worker it names
    /// ([`NAMED`]). The call answers workers and no place of a list, so the
    /// place this says is the first.
    ///
    /// Under `HANDED` the placement that owes them is moved instead, into
    /// its two sides, and let go on another thread ([`handed::over`]).
    /// Under `LENT` the request lends the cell's ring ([`Self::ring`]).
    /// Every other run's turn is compiled without either.
    fn called<const HANDED: bool, const LENT: bool>(
        &self,
        host: &Host,
        rule: bool,
        named: bool,
    ) -> Option<u32> {
        let mut request = PlaceRequest::of(MODEL, self.lists(host));
        request.prompt.tokens = Some(&place::PROMPT);
        request.prompt.entry = Some(&place::Whole);
        if LENT {
            request.ring = self.ring;
        }
        request.admits = ruled::admits(rule);
        request.admits_kept = self.kept;
        request.demands = self.demands;
        if named {
            request.headers = &NUMBER;
        }
        let mut answer = host.engine.place(&request);
        // A rule that takes prefills over their thresholds alone: the turn
        // is a shed, as saturated behind the one decision more that is held
        // to them, and with no endpoint where no such decision is made.
        if self.alone {
            return matches!(answer, Err(Unplaced::Shed { .. })).then_some(0);
        }
        // A run whose every prefill holds its limit counts the turns
        // answered the wait for a prefill's room.
        if self.refused == Refused::Limit {
            return matches!(answer, Err(Unplaced::PrefillsFull)).then_some(0);
        }
        // A run whose every decode is over its thresholds counts the turns
        // shed as saturated, and one whose every decode is out of service
        // the turns shed with no endpoint.
        let counted = match self.refused {
            Refused::Overload => Some(ShedReason::Saturated),
            Refused::Partners | Refused::Outage => Some(ShedReason::NoEndpoints),
            Refused::Limit | Refused::No => None,
        };
        if let Some(counted) = counted {
            let reason = match &answer {
                Err(Unplaced::Shed { reason, .. }) => Some(*reason),
                _ => None,
            };
            return (reason == Some(counted)).then_some(0);
        }
        if HANDED {
            let placement = answer.ok()?;
            if placement.owes_events() {
                return handed::over(placement);
            }
            return Some(0);
        }
        let placement = answer.as_mut().ok()?;
        if placement.owes_events() {
            encode::said(placement);
        }
        Some(0)
    }

    /// One pair request of `host` by the engine's one entry: the prefill's
    /// place in its list, with both dispatches and each side's end told
    /// where the decision is leased. Under `DEFAULTED` a turn counts where
    /// the pair's default made the pair ([`DEFAULT`]). The test is that
    /// cell's alone: every other cell's turn is compiled without it.
    fn place<const DEFAULTED: bool>(&self, host: &Host, seed: u64) -> Option<u32> {
        let stated = StatedPair {
            stated: Stated {
                host,
                seed,
                prompt: None,
            },
            decodes: self,
        };
        let dated = OnceCell::new();
        let clock = || *dated.get_or_init(Instant::now);
        let Decided::Whole(decided, later) = host.engine.decide_at(&stated, clock).ok()? else {
            return None;
        };
        // A run that refuses every pair counts the turns refused the way it
        // states: by full prefills under the limit, by a shed as saturated
        // under the overload veto, by a shed with no endpoint under an
        // outage, by any other answer where the decode side refuses.
        if self.refused != Refused::No {
            let decision = &decided.decision;
            let full = prefills_full(decision);
            let reason = match decision {
                Decision::Shed(shed) => Some(shed.reason),
                _ => None,
            };
            let stated = match self.refused {
                Refused::Limit => full,
                Refused::Overload => reason == Some(ShedReason::Saturated) && !full,
                Refused::Outage => reason == Some(ShedReason::NoEndpoints) && !full,
                Refused::Partners | Refused::No => !full,
            };
            return (decision.pick().is_none() && stated).then_some(0);
        }
        let pick = decided.decision.pick()?;
        // The default's pair says the overload veto it lifted.
        if DEFAULTED && pick.trace.lifted != LiftedVeto::Overload {
            return None;
        }
        let target = *pick.targets.first()?;
        let decode = target.pair?.decode_id;
        if decided.lease.is_some() {
            let now = *dated.get()?;
            let engine = PairsEngine(host.engine);
            let mut held = DecisionGuard::holding(engine, GatewayId::LOCAL, decided, later, now);
            // The decode goes out with its prefill, and each side's end is
            // told under its own lease.
            held.dispatched(now);
            // A request that stated the later decode asks it again here. A
            // call the engine sheds answers the first pick and leaves the
            // decode chosen: no decode was decided again, and the turn
            // places nothing. Under a sessions rule the call comes once the
            // pair's key has ended, and the decode is sent and ended at the
            // call's instant.
            let (decode, now) = if later {
                let call = self.idle_out.map_or(now, |idle| now + idle);
                let again = held.decide_decode_under(&stated, call).ok()?;
                let again = again.pick()?.targets.first()?.pair?;
                if held.decode_chosen() {
                    return None;
                }
                if again.decode_verdict == DecodeVerdict::CLAIMED {
                    CALL_CLAIMS.fetch_add(1, Ordering::Relaxed);
                }
                (again.decode_id, call)
            } else {
                (decode, now)
            };
            held.dispatched_decode(now);
            let end = |side, served| {
                let mut end = Outcome::reported(200, TransportClass::Ok).with_served(side, served);
                end.tokens_in = end_tokens();
                end
            };
            held.completed(&end(Side::Prefill, target.id), now);
            held.completed(&end(Side::Decode, decode), now);
        }
        Some(target.position)
    }

    /// One turn of a conversation as a pair's request of `host`, by the
    /// engine's one entry: the prefill's place and the decode's id, with
    /// both dispatches and each side's end told where the decision is
    /// leased.
    fn converse(
        &self,
        host: &Host,
        seed: u64,
        prompt: &conversations::Turn<'_>,
    ) -> Option<(u32, WorkerId)> {
        let stated = StatedPair {
            stated: Stated {
                host,
                seed,
                prompt: Some(prompt),
            },
            decodes: self,
        };
        let dated = OnceCell::new();
        let clock = || *dated.get_or_init(Instant::now);
        let Decided::Whole(decided, later) = host.engine.decide_at(&stated, clock).ok()? else {
            return None;
        };
        let target = *decided.decision.pick()?.targets.first()?;
        let decode = target.pair?.decode_id;
        if decided.lease.is_some() {
            let now = *dated.get()?;
            let engine = PairsEngine(host.engine);
            let mut held = DecisionGuard::holding(engine, GatewayId::LOCAL, decided, later, now);
            held.dispatched(now);
            held.dispatched_decode(now);
            let end = |side, served| {
                let mut end = Outcome::reported(200, TransportClass::Ok).with_served(side, served);
                end.tokens_in = end_tokens();
                end
            };
            held.completed(&end(Side::Prefill, target.id), now);
            held.completed(&end(Side::Decode, decode), now);
        }
        Some((target.position, decode))
    }
}

/// What the host of the cell `pair_cache_aware_trees` lends the engine: a
/// token tree for each side of the pair, of the prompts it sent to that
/// side's workers, the prefills' first, a page the document's block. It
/// keeps no index of cache events.
struct LendsSides([Arc<TokenTree>; 2]);

impl CacheIndexes for LendsSides {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn token_tree(&self, _: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        match phase {
            Phase::Prefill => Some(Arc::clone(&self.0[0])),
            Phase::Decode => Some(Arc::clone(&self.0[1])),
            Phase::Single | Phase::Encode => None,
        }
    }
}

/// What that cell makes behind its engine: the host's two trees, lent once,
/// at its start.
pub(super) fn lends(engine: &InProcess) {
    let page = engine.spec().block_size().max(1) as usize;
    let tree = || Arc::new(TokenTree::with_config(page, Default::default()));
    let trees = LendsSides([tree(), tree()]);
    engine.affinity().set_indexes(Arc::new(trees));
}

/// The decodes of a run whose callers hold conversations, kept for those
/// callers: a cell's caller is handed the host's own list alone.
static CONVERSE: OnceLock<&'static Decodes> = OnceLock::new();

/// The run's timed turns that carried a conversation on, and those of them
/// whose prefill, and whose decode, was the turn before's. Each caller adds
/// its own at its end.
static CARRIED: AtomicU64 = AtomicU64::new(0);
static BACK: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// What a cell of a pair's conversations asks of a run ahead of its
/// callers: they ask the engine's entry, and their prompts fit
/// ([`conversations::fits`]).
pub(super) fn fits(run: &Run) {
    assert!(
        run.entry == "decide_at",
        "a pair's conversations ask the engine's entry"
    );
    conversations::fits(run);
}

/// One caller's turns of such a cell: each carries one of the caller's
/// conversations on as a pair's request, by the engine's own entry, under
/// the seed the runner gives that caller's turn. Timed as every caller's
/// turns are ([`stretch`]).
pub(super) fn conversing(
    host: &Host,
    start: &Barrier,
    decisions: u64,
    caller: u64,
) -> (u64, u64, u64) {
    let decodes = CONVERSE.get().expect("the run's decodes");
    let said = conversations::Said::by(host.engine, caller, CALLER_WARM + decisions);
    let (mut carried, mut back, mut last) = (0u64, [0u64; 2], None);
    let turn = |turn: u64| {
        let (prompt, carries) = said.turn(turn);
        let seed = mix(caller << 40 | turn);
        let pair = decodes.converse(host, black_box(seed), black_box(&prompt));
        if carries && turn >= CALLER_WARM {
            let sides: [fn((u32, WorkerId)) -> u64; 2] =
                [|pair| u64::from(pair.0), |pair| pair.1 .0];
            carried += 1;
            for (back, side) in back.iter_mut().zip(sides) {
                *back += u64::from(pair.map(side) == last.map(side));
            }
        }
        last = pair;
        pair.map(|pair| pair.0)
    };
    let timed = stretch(start, decisions, || {}, turn);
    CARRIED.fetch_add(carried, Ordering::Relaxed);
    for (side, back) in BACK.iter().zip(back) {
        side.fetch_add(back, Ordering::Relaxed);
    }
    timed
}

/// The words such a cell adds at the end of its result line: how many
/// timed turns carried a conversation on, and each side's share of them
/// that went back to the worker of the turn before.
pub(super) fn returned() -> String {
    let carried = CARRIED.load(Ordering::Relaxed);
    let rate = |side: &AtomicU64| side.load(Ordering::Relaxed) as f64 / carried.max(1) as f64;
    let (prefill, decode) = (rate(&BACK[0]), rate(&BACK[1]));
    format!(" turns={carried} prefill_return_rate={prefill:.4} decode_return_rate={decode:.4}")
}

/// Names a copy of each side's profile of `document`'s one binding as that
/// side's shadow: a pair's cell's, and an encode request's, whose pair is
/// shadowed so at its first decision. The encode side takes none.
pub(super) fn shadow_each_side(document: &mut PolicySpec) {
    let sides = document.bindings[0]
        .profile
        .iter()
        .flat_map(ProfileNames::sides);
    let mut shadows = BTreeMap::new();
    for (side, live) in sides.filter(|(side, _)| *side != "encode") {
        let twin = format!("{side}-twin");
        let profile = document.profiles[live].clone();
        document.profiles.insert(twin.clone(), profile);
        shadows.insert(side.to_owned(), twin);
    }
    document.bindings[0].shadow = Some(ShadowSpec::Sides(shadows));
}

/// The engine can skip the set callback. The first place exercises any block counters.
fn measure_pair(
    run: &Run,
    host: &Host,
    upkeep: Runtime,
    publish: impl Fn() + Sync,
    converted: impl Fn() -> u64,
    flip: Option<&RefusedSet>,
    decide: impl Fn(u64) -> Option<u32> + Sync,
) {
    if let Some(prefills) = flip {
        super::measure(run, host, upkeep, publish, converted, |seed| {
            assert!(prefills.refuse(0));
            assert!(prefills.open(0));
            decide(seed)
        });
    } else {
        super::measure(run, host, upkeep, publish, converted, decide);
    }
}

/// Runs the cell of `run` where it is a pair's, one named `pair_...`, and
/// says whether it did. What the cell asks of a run is asked first, as of a
/// single request's cell. The cell's request reads nothing the cell makes
/// behind its engine, and none is made ahead of that.
pub(super) fn runs(run: &Run) -> bool {
    let Cell {
        behind,
        document,
        fits,
        name,
        request,
        validated,
        ..
    } = run.cell;
    if !name.starts_with("pair_") {
        assert!(
            run.refused == Refused::No
                && run.no_room == NoRoom::Last(0)
                && run.classes == 1
                && !run.live_gates
                && !run.refused_set
                && !run.flips,
            "refusals, admission gates, --refused-set, --flips and partner classes need a pair"
        );
        return false;
    }
    fits(run);
    let other = run.shadow == Shadowed::Other;
    assert!(!other, "a pair's cell names no shadow at another model");
    assert!(run.other_models == 0, "a pair's cell states no other model");
    let elsewhere = run.labels_at.is_some();
    assert!(!elsewhere, "a pair's cell lists a label at its own binding");
    // Under `--labels N` the first worker of each `N` of a side carries
    // the label the pair's binding lists.
    let side = |side: &str, worker_type| -> Arc<[Arc<dyn Worker>]> {
        let url = |at: usize| format!("http://{side}-{at:04}:8000");
        let made = |at: usize| match run.labels {
            every if every != 0 && at.is_multiple_of(every) => {
                labelled::typed(url(at), worker_type)
            }
            _ => typed(url(at), worker_type),
        };
        (0..run.workers).map(made).collect()
    };
    let prefills = side("prefill", WorkerType::Prefill);
    let decodes = side("decode", WorkerType::Decode);
    // The one cell whose pairs lend a ring: the run's ring is made of its
    // prefills, here alone for a pair's cell.
    let ring = (name == BESIDE_A_RING).then(|| -> &'static dyn LentRing {
        lend(&prefills);
        RING.get().expect("the run's ring")
    });
    // The rule of `place_alone` takes every prefill behind the first: the
    // cell puts those over their thresholds beside the open first one.
    let alone = run.entry == ruled::ALONE;
    if alone {
        let own = run.refused == Refused::No && !run.overloaded && run.workers > 1;
        assert!(
            own,
            "place_alone states its own lists, of two workers or more"
        );
        for worker in prefills.iter().skip(1) {
            worker.set_overloaded(true);
        }
    }
    if run.overloaded {
        // A pair's prefill side is put to no rule: the cell puts its decodes
        // over their thresholds and leaves its prefills open.
        over(&decodes);
    }
    if name == DEFAULT {
        // The prefill side's run sheds over such prefills, and the pair's
        // default makes the pair of the least load.
        over(&prefills);
    }
    if matches!(run.refused, Refused::Partners | Refused::Outage) {
        for worker in decodes.iter() {
            worker.set_status(WorkerStatus::NotReady);
        }
    }
    let mut document = document();
    if run.labels != 0 {
        labelled::held(&mut document, 0);
    }
    if run.shadow == Shadowed::Twin {
        shadow_each_side(&mut document);
    }
    if run.canary != 0 {
        // A copy of each side's profile, as the binding's canary by side,
        // for `--canary N` in a hundred of the cell's pairs.
        let mut twins = Vec::new();
        let sides = document.bindings[0]
            .profile
            .iter()
            .flat_map(ProfileNames::sides);
        for (side, live) in sides {
            let twin = format!("twin-{side}");
            let profile = document.profiles[live].clone();
            document.profiles.insert(twin.clone(), profile);
            twins.push(format!(r#""{side}":"{twin}""#));
        }
        let (sides, percent) = (twins.join(","), run.canary);
        let canary = format!(r#"{{"profile":{{{sides}}},"percent":{percent}}}"#);
        document.bindings[0].canary = serde_json::from_str(&canary).expect("a canary");
    }
    if run.refused == Refused::Overload {
        for worker in decodes.iter() {
            worker.set_overloaded(true);
        }
    }
    if alone || matches!(run.refused, Refused::Overload | Refused::Outage) {
        // Each binding sheds a list wholly over its thresholds.
        for binding in &mut document.bindings {
            let mut overload = binding.overload.take().unwrap_or_default();
            overload.shed_when_all_vetoed = true;
            binding.overload = Some(overload);
        }
    }
    assert!(
        !super::admitted::states_tenants(run),
        "--limit tenant takes a single request's cell: a pair's request states no tenant here"
    );
    assert!(
        !super::admitted::refuses(run),
        "--limit-mode refused takes a single request's cell: a pair's turn counts no limit's shed"
    );
    super::admitted::named(run, &mut document);
    let spec = super::admitted::applied(run, validated, &document);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    super::admitted::counted(run, engine);
    behind(engine);
    // Every prefill pairs with every decode: one partner class a side.
    // Under `--classes 2` a prefill pairs with the decodes of its own
    // parity, and each side holds two.
    assert!(
        (1..=2).contains(&run.classes),
        "a side holds one class or two"
    );
    let partners: [Vec<u32>; 2] = [0, 1].map(|parity| {
        (0..decodes.len() as u32)
            .filter(|decode| run.classes == 1 || decode % 2 == parity)
            .collect()
    });
    let every = (0..prefills.len()).map(|prefill| partners[prefill % 2].as_slice());
    // The sessions rule of the pair's binding, where its document states one.
    let rule = document.bindings.first();
    let rule = rule.and_then(|binding| document.sessions.get(binding.sessions.as_ref()?));
    assert!(
        !run.refused_set || (run.live_gates && run.refused != Refused::Limit),
        "--refused-set needs --live-gates 1 and cannot run with --refused limit"
    );
    let mut flip = None;
    let decode_side = Decodes {
        classes: PartnerClasses::number(decodes.len(), every),
        list: published(&decodes),
        admission: if run.refused == Refused::Limit {
            &Full
        } else if run.live_gates || run.no_room != NoRoom::Last(0) {
            let no_room = run.no_room.of(decodes.len());
            assert!(no_room < decodes.len(), "a pair needs a decode with a room");
            let rooms = decodes.len() - no_room;
            let gates = Gates {
                prefills: Arc::clone(&prefills),
                decodes: Arc::clone(&decodes),
                rooms,
            };
            if run.refused_set {
                let kept: &'static KeptGates = Box::leak(Box::new(KeptGates::new(gates)));
                flip = run.flips.then_some(&kept.refused[0]);
                kept
            } else if run.live_gates {
                Box::leak(Box::new(gates))
            } else {
                Box::leak(Box::new(Rooms(rooms)))
            }
        } else {
            &Open
        },
        refused: run.refused,
        demands: request(0).constraints.demands,
        idle_out: rule.map(|rule| {
            let ends = u64::from(rule.ttl_s) + u64::from(rule.sweep_s);
            Duration::from_secs(ends + 1)
        }),
        alone,
        kept: ruled::kept(run),
        ring,
    };
    if run.refused_set {
        let (prefill, decode) = decode_side.admission.refused_places();
        let no_room = run.no_room.of(decodes.len());
        for (side, view, size, refused) in [
            ("prefill", prefill, prefills.len(), 0),
            ("decode", decode, decodes.len(), no_room),
        ] {
            let view = view.unwrap_or_else(|| panic!("--refused-set needs a {side} refusal view"));
            assert_eq!(
                (view.list_size(), view.refused_count()),
                (size, refused),
                "the {side} refusal view must match the benchmark's gates"
            );
        }
        assert_eq!(
            decode_side.admission.open_sides(),
            (false, false),
            "the whole pass must check the live gates"
        );
    }
    assert!(
        !run.flips || (flip.is_some() && run.callers == 1 && run.cell.caller.is_none()),
        "--flips needs a refused set and one caller making individual decisions"
    );
    let mut receiver = None;
    let feed = TestFeed::attached_to(|loads| receiver = loads);
    let mut loads = reports(&prefills);
    for report in loads.values_mut() {
        let rank = &mut report.loads[0];
        if rank.gen_throughput > 0.0 {
            rank.prefill_throughput = Some(rank.gen_throughput);
        }
    }
    loads.extend(reports(&decodes));
    let loads = signals::stated(&document, &decodes, loads);
    feed.publish(&loads);
    // What a host does once, as for one list: it hands its load monitor's
    // channel and spawns the engine's task.
    engine.set_loads(receiver.expect("the feed's channel"));
    let upkeep = Builder::new_current_thread().enable_time().build();
    let upkeep = upkeep.expect("a runtime");
    upkeep.spawn(engine.run());
    let host = Host {
        engine,
        list: published(&prefills),
        request,
        plain: request(0).plain(),
    };
    // A cell whose callers hold conversations: they reach the decodes by
    // the run's own place for them, and ask the engine's entry.
    if run.cell.caller.is_some() {
        let decodes: &'static Decodes = Box::leak(Box::new(decode_side));
        assert!(CONVERSE.set(decodes).is_ok(), "one run a process");
        let converted = || host.conversions() + engine.conversions(decodes.list.lent());
        let decide = |seed| decodes.place::<false>(&host, seed);
        measure_pair(
            run,
            &host,
            upkeep,
            || feed.publish(&loads),
            converted,
            flip,
            decide,
        );
        return true;
    }
    // A pair's reports are converted a list: its two lists' counts together.
    let converted = || host.conversions() + engine.conversions(decode_side.list.lent());
    // The one call a host makes for a request, where the run asks it.
    if place::asked_with_lists(run, true) {
        // The one call answers workers and no trace: nothing there says
        // which pairs the default made.
        assert!(
            name != DEFAULT,
            "the default's cell asks the engine's entry"
        );
        let rule = ruled::stated(run);
        let named = run.entry == NAMED;
        NAMES.store(named, Ordering::Relaxed);
        let publish = || feed.publish(&loads);
        if decode_side.ring.is_some() {
            // The ring's cell asks the one call and keeps its sides: a run
            // that hands them to another thread would be measured without
            // the handing.
            assert!(
                !handed::stated(run),
                "the cell beside a decode ring takes no handed entry"
            );
            measure_pair(run, &host, upkeep, publish, converted, flip, |_| {
                decode_side.called::<false, true>(&host, rule, named)
            });
            return true;
        }
        if handed::stated(run) {
            measure_pair(run, &host, upkeep, publish, converted, flip, |_| {
                decode_side.called::<true, false>(&host, rule, named)
            });
            return true;
        }
        measure_pair(run, &host, upkeep, publish, converted, flip, |_| {
            decode_side.called::<false, false>(&host, rule, named)
        });
        return true;
    }
    let publish = || feed.publish(&loads);
    if name == DEFAULT {
        let decide = |seed| decode_side.place::<true>(&host, seed);
        measure_pair(run, &host, upkeep, publish, converted, flip, decide);
        return true;
    }
    let decide = |seed| decode_side.place::<false>(&host, seed);
    measure_pair(run, &host, upkeep, publish, converted, flip, decide);
    true
}
