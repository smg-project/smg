//! [`runs`] benchmarks `pair_` cells with `--workers` prefills and as many decodes.
//! `conversions=` covers both lists. By default all pairs are open.
//!
//! - For a leased `decide_at` pick, tell the guard about both dispatches and report each
//!   completion under its side's lease. [`later`] requests a new decode after prefill dispatch.
//! - `--entry place` takes the cell's hard demands and the plain prompt size, with no later
//!   decode. When the host lends a tree per side, each uses the prompt entry without hashing
//!   blocks. See [`Decodes::called`] for handoff and ring lending, [`Refused`] for both entries.
//! - Three-sided specs leave encode idle for pairs, including returning sessions.
//! - In `pair_..._by_size`, no prompt meets the first binding's size threshold.
//!   Both the initial decision and any later decode must find the binding from the request.
//! - In `pair_round_robin_past_least_load`, the skipped binding's prefill profile needs
//!   each worker's load. The chosen binding lets the pair use rows without reading
//!   worker objects. In `pair_round_robin_beside_least_load`, the load reader belongs to
//!   another model, so no prompt match is needed.
//!
//! Every worker has a report. Prefills use positive generation rates as measured input rates,
//! the only drain their records read. If the spec declares the `signal_cost` signal, each
//! decode reports it. `--overloaded 1` targets only decodes for steering. See [`DEFAULT`]
//! for overloaded prefills.
//!
//! `--refused-set 1` adds refusal tracking to [`Gates`]. With that set and one caller making
//! individual decisions, `--flips 1` refuses and reopens the first prefill before each decision.

use std::{
    cell::{OnceCell, RefCell},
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
        prefills_full, CacheIndex, CacheIndexes, Candidate, Constraints, Decided, Decision,
        DecodeVerdict, Demands, HashKind, Identity, InProcess, LendsLists, LiftedVeto,
        PairAdmission, PairLists, PairPools, PartnerClasses, Phase, PlaceRequest, Plain, PoolFacts,
        PublishedList, RefusedPlaces, Request, RequestFacts, RequestMaker, Role, Scratch,
        ShedReason, TokenKey, Unplaced, WorkerId, WorkerLists,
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

use super::{
    conversations, encode, end_tokens, handed, labelled, lend, mix, place, plain, preset,
    published, reports, ruled, signals, stretch, Cell, Host, Run, Shadowed, Stated, CALLER_WARM,
    MODEL, RING, RUNTIMES,
};

/// Name the first worker on each side via the hash ring's header. Compare the same cell
/// against a build that skips this header for pairs to measure the cost of honoring it.
pub(super) const NAMED: &str = "place_named";

const NUMBER: [(&str, &str); 1] = [("x-smg-target-worker", "0")];

/// With all prefills overloaded and decodes open, prefill selection sheds. Count the least-load
/// default only when the trace shows that it lifted the overload veto.
pub(super) const DEFAULT: &str = "pair_default";

/// Only this pair cell lends a ring via `place`. The ring uses prefills, but only another
/// model's decode profile reads a ring, so this cell's requests never walk it.
const BESIDE_A_RING: &str = "pair_round_robin_beside_a_decode_ring";

const DECODE_LATER: &str = "pair_decode_later";
const DECODE_LATER_DECODES: usize = 8;

static NAMES: AtomicBool = AtomicBool::new(false);
static DECODE_LATER_ASKED: AtomicBool = AtomicBool::new(false);

pub(super) fn word() -> Option<&'static str> {
    if DECODE_LATER_ASKED.load(Ordering::Relaxed) {
        return Some(" entry=decide_decode");
    }
    NAMES
        .load(Ordering::Relaxed)
        .then_some(" entry=place_named")
}

pub(super) fn of(name: &str) -> PolicySpec {
    PolicySpec::pair_presets(name, name).expect("a preset's name")
}

pub(super) fn request(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.facts.phase = Phase::Prefill;
    request
}

/// Neither side walks a token tree for a text hash, so the decision needs no tree.
pub(super) fn of_text(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.facts.hash_kind = HashKind::Text;
    request
}

/// Only decodes must meet the completion bound. None declares a window here, so all meet it.
pub(super) fn bounded(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.constraints.demands.output_window = 256;
    request
}

/// With two alternating runtimes, pinning to the first excludes every other worker on both sides.
pub(super) fn on_runtime(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.constraints.demands.runtime = 1;
    request
}

pub(super) fn later(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.constraints.decode_later = true;
    request
}

static CALL_CLAIMS: AtomicU64 = AtomicU64::new(0);

/// In `pair_sessions_later`, repeated sessions claim nothing. List warm-up uses the first
/// caller's initial seeds (eight per worker, at least 4,096). Compare two `--decisions`
/// values above that count. If each extra call claims its decode, `call_claims` grows
/// by the difference.
pub(super) fn call_claims() -> String {
    format!(" call_claims={}", CALL_CLAIMS.load(Ordering::Relaxed))
}

pub(super) fn sessions() -> PolicySpec {
    sessions_over("round_robin")
}

/// Each side's stages place new sessions. Matching the sweep interval to the idle time
/// keeps keys in the table during the run, two per turn in `pair_sessions_later`.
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

/// Derive the session key from the turn's seed. After expiry, the later decode claims
/// anew using the pair's lease date. See [`call_claims`] for repeated seeds.
pub(super) fn session_later(seed: u64) -> Request<'static> {
    let mut request = later(seed);
    request.facts.session_key = Identity::hashed(seed.max(1));
    request
}

pub(super) fn kept() -> PolicySpec {
    kept_over("round_robin")
}

/// Match the gateway's sticky override. When the rule places a pair, neither profile is told.
pub(super) fn kept_over(name: &str) -> PolicySpec {
    let mut document = sessions_over(name);
    let rule = document.sessions.get_mut("manual");
    rule.expect("the rule").rule_placed = RulePlaced::Untold;
    document
}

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

const RETURNING: u64 = 64;

/// After the first turn for each session, returning requests find both pins.
pub(super) fn returning(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.facts.session_key = Identity::hashed(seed % RETURNING + 1);
    request
}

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

/// Vary in-flight load so the rule can steer even when every worker is overloaded.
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

/// Declaring both sides open lets a full pass skip all per-worker gate checks.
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

/// `--no-capacity` and `--no-room` close the last N places on their respective sides.
/// Open sides are skipped in a full pass.
#[derive(Debug)]
struct Rooms {
    capacities: usize,
    rooms: usize,
    open_prefills: bool,
    open_decodes: bool,
}

impl PairAdmission for Rooms {
    fn has_capacity(&self, prefill: usize) -> bool {
        prefill < self.capacities
    }

    fn has_room(&self, decode: usize) -> bool {
        decode < self.rooms
    }

    fn open_sides(&self) -> (bool, bool) {
        (self.open_prefills, self.open_decodes)
    }
}

/// In-flight limit for `--live-gates` prefills. Refused prefills start at this load.
const CAPACITY_LIMIT: usize = 1;

/// With `--live-gates`, check prefill load and decode room on the workers as the gateway
/// does. Prefills closed by `--no-capacity` start at `CAPACITY_LIMIT` in flight; decodes
/// closed by `--no-room` fail the room check before reading the worker. Draws query only
/// the places drawn. A full pass queries each place on both sides once.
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
            .is_some_and(|worker| worker.load() < CAPACITY_LIMIT)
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

#[path = "../refused_places.rs"]
mod refused_places;
use refused_places::RefusedSet;

/// [`Gates`] with a draw hint for each list.
#[derive(Debug)]
struct KeptGates {
    gates: Gates,
    refused: [RefusedSet; 2],
}

impl KeptGates {
    fn new(gates: Gates, capacities: usize) -> Self {
        let prefills = RefusedSet::new(gates.prefills.len());
        for place in capacities..gates.prefills.len() {
            prefills.refuse(place);
        }
        let decodes = RefusedSet::new(gates.decodes.len());
        for place in gates.rooms..gates.decodes.len() {
            decodes.refuse(place);
        }
        Self {
            gates,
            refused: [prefills, decodes],
        }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Share {
    Last(usize),
    OneInEight,
    Half,
    AllButOne,
    All,
}

impl Share {
    pub(super) fn named(name: &str) -> Self {
        match name {
            "none" => Self::Last(0),
            "one-in-eight" => Self::OneInEight,
            "half" => Self::Half,
            "all-but-one" => Self::AllButOne,
            "all" => Self::All,
            count => Self::Last(
                count
                    .parse()
                    .expect("a number, none, one-in-eight, half, all-but-one or all"),
            ),
        }
    }

    fn of(self, places: usize) -> usize {
        match self {
            Self::Last(count) => count,
            Self::OneInEight => places.div_ceil(8),
            Self::Half => places / 2,
            Self::AllButOne => places.saturating_sub(1),
            Self::All => places,
        }
    }
}

/// With `--refused`, count only turns that match the requested refusal.
/// `Overload` and `Outage` enable shedding when a whole list exceeds its thresholds.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Refused {
    No,
    /// All prefills are full and partners are open. With a route rule, `place` checks both lists
    /// before returning the wait and decides again if the profiles do not hold the pair.
    Limit,
    /// No decode is ready under the cell's own binding. `place` requires `NoEndpoints`.
    /// For `decide_at`, count a whole decision with no pick unless the prefills are full.
    Partners,
    /// All decodes exceed their thresholds. Both entries require `Saturated`.
    Overload,
    /// No decode is ready. Both entries require `NoEndpoints`.
    Outage,
}

impl Refused {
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

/// The host's own list holds prefills. Keep the decode list alongside it.
struct Decodes {
    list: PublishedList,
    classes: PartnerClasses,
    admission: &'static (dyn PairAdmission + Sync),
    refused: Refused,
    demands: Demands,
    /// Under a sessions rule, the key expires at the first sweep past its idle time.
    /// Date the later call, dispatch and end at the pair's decision plus idle time, sweep and 1 s.
    idle_out: Option<Duration>,
    alone: bool,
    /// Optional cell lent alongside the route rule, as selected by [`ruled::kept`].
    kept: ruled::Kept,
    ring: Option<&'static dyn LentRing>,
}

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

/// Give pairs a separate [`DecisionGuard`] instantiation so the single-request guard
/// keeps its sole caller and its benchmark counts when pair cells are linked in.
struct PairsEngine<'a>(&'a InProcess);

impl Deref for PairsEngine<'_> {
    type Target = InProcess;

    fn deref(&self) -> &InProcess {
        self.0
    }
}

impl Decodes {
    fn lists<'a>(&'a self, host: &'a Host) -> WorkerLists<'a> {
        WorkerLists::Pair(PairLists::of(
            host.list.lent(),
            self.list.lent(),
            &self.classes,
            self.admission,
        ))
    }

    /// `place` returns workers without list positions, so report zero for a counted turn.
    /// When events are owed, report both sides' dispatch and completion. With `HANDED`,
    /// [`handed::over`] reports both sends and hands off the sides for release on another thread.
    /// Compile handoff and ring lending ([`BESIDE_A_RING`]) only into their respective runs.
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
        // `place_alone` counts any shed. A second decision restricted to overloaded prefills
        // gives `Saturated`. Without that decision the result is `NoEndpoints`.
        if self.alone {
            return matches!(answer, Err(Unplaced::Shed { .. })).then_some(0);
        }
        if self.refused == Refused::Limit {
            return matches!(answer, Err(Unplaced::PrefillsFull)).then_some(0);
        }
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

    /// Return the prefill position on placement. Compile the trace check only for [`DEFAULT`].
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
        if DEFAULTED && pick.trace.lifted != LiftedVeto::Overload {
            return None;
        }
        let target = *pick.targets.first()?;
        let decode = target.pair?.decode_id;
        if decided.lease.is_some() {
            let now = *dated.get()?;
            let engine = PairsEngine(host.engine);
            let mut held = DecisionGuard::holding(engine, GatewayId::LOCAL, decided, later, now);
            held.dispatched(now);
            // A shed on the later call returns the original pick with the decode still chosen.
            // That turn must not count as a new placement.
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

    /// Conversation continuity uses the prefill's list position and the decode's worker ID.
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

/// `pair_cache_aware_trees` tracks sent prompts separately for prefills and decodes.
/// Pages use the spec's block size (at least one token). There is no cache event index.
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

/// Lend both trees once at engine startup.
pub(super) fn lends(engine: &InProcess) {
    let page = engine.spec().block_size().max(1) as usize;
    let tree = || Arc::new(TokenTree::with_config(page, Default::default()));
    let trees = LendsSides([tree(), tree()]);
    engine.affinity().set_indexes(Arc::new(trees));
}

/// Conversation callers receive only the host's prefill list.
static CONVERSE: OnceLock<&'static Decodes> = OnceLock::new();

static CARRIED: AtomicU64 = AtomicU64::new(0);
static BACK: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

pub(super) fn fits(run: &Run) {
    assert!(
        run.entry == "decide_at",
        "a pair's conversations ask the engine's entry"
    );
    conversations::fits(run);
}

/// Use the runner's turn seeds and timing. Add each caller's conversation counts after timing.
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

/// For each side, report the share of timed continuations that reused the previous worker.
pub(super) fn returned() -> String {
    let carried = CARRIED.load(Ordering::Relaxed);
    let rate = |side: &AtomicU64| side.load(Ordering::Relaxed) as f64 / carried.max(1) as f64;
    let (prefill, decode) = (rate(&BACK[0]), rate(&BACK[1]));
    format!(" turns={carried} prefill_return_rate={prefill:.4} decode_return_rate={decode:.4}")
}

/// Shadow prefill and decode on the first binding at the pair's first decision, even
/// for an encode request. The encode side itself has no shadow.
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
    publish: impl Fn() + Sync,
    converted: Option<impl Fn() -> u64>,
    flip: Option<&RefusedSet>,
    decide: impl Fn(u64) -> Option<u32> + Sync,
) {
    if let Some(prefills) = flip {
        super::measure(run, host, publish, converted, |seed| {
            assert!(prefills.refuse(0));
            assert!(prefills.open(0));
            decide(seed)
        });
    } else {
        super::measure(run, host, publish, converted, decide);
    }
}

/// Check the cell's requirements first. Pair requests do not depend on state installed by
/// `behind`, but the first request is made only after that setup.
pub(super) fn runs(run: &Run) -> bool {
    let Cell {
        behind,
        catalog,
        document,
        fits,
        name,
        request,
        ..
    } = run.cell;
    if !name.starts_with("pair_") {
        assert!(
            run.refused == Refused::No
                && run.no_capacity == Share::Last(0)
                && run.no_room == Share::Last(0)
                && run.classes == 1
                && !run.live_gates
                && !run.refused_set
                && !run.flips,
            "refusals, --no-capacity, --no-room, --live-gates, --refused-set, --flips and partner classes need a pair"
        );
        return false;
    }
    fits(run);
    let other = run.shadow == Shadowed::Other;
    assert!(!other, "a pair's cell names no shadow at another model");
    assert!(run.other_models == 0, "a pair's cell states no other model");
    let elsewhere = run.labels_at.is_some();
    assert!(!elsewhere, "a pair's cell lists a label at its own binding");
    if name == DECODE_LATER {
        run_decode_later(run);
        return true;
    }
    // For positive `--labels N`, label every Nth worker on each side starting at zero.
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
    let ring = (name == BESIDE_A_RING).then(|| -> &'static dyn LentRing {
        lend(&prefills);
        RING.get().expect("the run's ring")
    });
    // `place_alone` admits every prefill except the first and no decodes.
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
        over(&decodes);
    }
    if name == DEFAULT {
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
        // `--canary N` sets the share for the copied profiles to N percent of pairs.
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
        for binding in &mut document.bindings {
            let mut overload = binding.overload.take().unwrap_or_default();
            overload.shed_when_all_vetoed = true;
            binding.overload = Some(overload);
        }
    }
    super::admitted::named(run, &mut document);
    let validate = super::admitted::validator(run, catalog());
    let spec = validate(&document);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    super::admitted::counted(run, engine);
    behind(engine);
    // One class allows every pairing. Two restrict partners to matching parity.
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
    let rule = document.bindings.first();
    let rule = rule.and_then(|binding| document.sessions.get(binding.sessions.as_ref()?));
    assert!(
        !run.refused_set || (run.live_gates && run.refused != Refused::Limit),
        "--refused-set needs --live-gates 1 and cannot run with --refused limit"
    );
    let no_capacity = run.no_capacity.of(prefills.len());
    assert!(
        no_capacity <= prefills.len(),
        "--no-capacity exceeds the prefill count"
    );
    assert!(
        no_capacity == 0 || (run.refused != Refused::Limit && name != DEFAULT && !alone),
        "--no-capacity cannot run with --refused limit, pair_default or place_alone"
    );
    let capacities = prefills.len() - no_capacity;
    assert!(
        capacities > 0 || (run.refused == Refused::No && !run.flips && run.cell.caller.is_none()),
        "--no-capacity closing every prefill measures its own refusal and cannot combine with --refused, --flips or conversations"
    );
    let demands = request(0).constraints.demands;
    let runtimes = RUNTIMES.load(Ordering::Relaxed);
    let admits_open_prefill = (0..capacities).any(|at| {
        let by_rule = match run.entry.as_str() {
            ruled::HELD => at + 1 == prefills.len(),
            ruled::BUT_FIRST | ruled::BUT_FIRST_KEPT => at != 0,
            _ => true,
        };
        let by_runtime = demands.runtime == 0
            || (runtimes != 0 && 1 + (at as u32) % runtimes == demands.runtime);
        by_rule && (run.labels == 0 || at.is_multiple_of(run.labels)) && by_runtime
    });
    assert!(
        no_capacity == 0 || capacities == 0 || admits_open_prefill,
        "--no-capacity leaves no prefill admitted by {}",
        run.entry
    );
    for worker in &prefills[capacities..] {
        worker.increment_load();
    }
    let no_room = run.no_room.of(decodes.len());
    assert!(
        no_room <= decodes.len(),
        "--no-room exceeds the decode count"
    );
    assert!(
        run.refused != Refused::Limit || (no_room == 0 && !run.live_gates),
        "--no-room and --live-gates cannot run with --refused limit"
    );
    let rooms = decodes.len() - no_room;
    assert!(
        name != DEFAULT || !run.live_gates,
        "pair_default sets its own prefill loads and cannot run with --live-gates"
    );
    let mut flip = None;
    let decode_side = Decodes {
        classes: PartnerClasses::number(decodes.len(), every),
        list: published(&decodes),
        admission: if run.refused == Refused::Limit {
            &Full
        } else if run.live_gates || no_capacity > 0 || no_room > 0 {
            let gates = Gates {
                prefills: Arc::clone(&prefills),
                decodes: Arc::clone(&decodes),
                rooms,
            };
            if run.refused_set {
                let kept: &'static KeptGates =
                    Box::leak(Box::new(KeptGates::new(gates, capacities)));
                flip = run.flips.then_some(&kept.refused[0]);
                kept
            } else if run.live_gates {
                Box::leak(Box::new(gates))
            } else {
                Box::leak(Box::new(Rooms {
                    capacities,
                    rooms,
                    open_prefills: no_capacity == 0,
                    open_decodes: no_room == 0,
                }))
            }
        } else {
            &Open
        },
        refused: if capacities == 0 {
            Refused::Limit
        } else {
            run.refused
        },
        demands,
        idle_out: rule.map(|rule| {
            let ends = u64::from(rule.ttl_s) + u64::from(rule.sweep_s);
            Duration::from_secs(ends + 1)
        }),
        alone,
        kept: ruled::kept(run),
        ring,
    };
    assert!(
        !run.flips || (flip.is_some() && run.callers == 1 && run.cell.caller.is_none()),
        "--flips needs a refused set and one caller making individual decisions"
    );
    let mut receiver = None;
    let feed = TestFeed::attached_to(|loads| receiver = loads);
    let mut loads = reports(&document, &prefills);
    for report in loads.values_mut() {
        let rank = &mut report.loads[0];
        if rank.gen_throughput > 0.0 {
            rank.prefill_throughput = Some(rank.gen_throughput);
        }
    }
    loads.extend(reports(&document, &decodes));
    let loads = signals::stated(&document, &decodes, loads);
    feed.publish(&loads);
    engine.set_loads(receiver.expect("the feed's channel"));
    let host = Host {
        engine,
        list: published(&prefills),
        request,
        plain: request(0).plain(),
    };
    if run.cell.caller.is_some() {
        let decodes: &'static Decodes = Box::leak(Box::new(decode_side));
        assert!(CONVERSE.set(decodes).is_ok(), "one run a process");
        let converted = Some(|| host.conversions_with(&[&decodes.list]));
        let decide = |seed| decodes.place::<false>(&host, seed);
        measure_pair(run, &host, || feed.publish(&loads), converted, flip, decide);
        return true;
    }
    let converted = Some(|| host.conversions_with(&[&decode_side.list]));
    if place::asked_with_lists(run, true) {
        // `place` returns no trace to identify a default pair.
        assert!(
            name != DEFAULT,
            "the default's cell asks the engine's entry"
        );
        let rule = ruled::stated(run);
        let named = run.entry == NAMED;
        NAMES.store(named, Ordering::Relaxed);
        let publish = || feed.publish(&loads);
        if decode_side.ring.is_some() {
            // This specialization would skip the handoff and mismeasure `place_handed`.
            assert!(
                !handed::stated(run),
                "the cell beside a decode ring takes no handed entry"
            );
            measure_pair(run, &host, publish, converted, flip, |_| {
                decode_side.called::<false, true>(&host, rule, named)
            });
            return true;
        }
        if handed::stated(run) {
            measure_pair(run, &host, publish, converted, flip, |_| {
                decode_side.called::<true, false>(&host, rule, named)
            });
            return true;
        }
        measure_pair(run, &host, publish, converted, flip, |_| {
            decode_side.called::<false, false>(&host, rule, named)
        });
        return true;
    }
    let publish = || feed.publish(&loads);
    if name == DEFAULT {
        let decide = |seed| decode_side.place::<true>(&host, seed);
        measure_pair(run, &host, publish, converted, flip, decide);
        return true;
    }
    let decide = |seed| decode_side.place::<false>(&host, seed);
    measure_pair(run, &host, publish, converted, flip, decide);
    true
}

fn decode_later_rows(count: usize, role: Role, first: u64) -> Vec<Candidate> {
    (0..count)
        .map(|at| {
            let mut row = Candidate::default();
            row.position = at as u32;
            row.id = WorkerId(first + at as u64);
            row.key = (first + at as u64) as u32;
            row.role = role;
            row.health.healthy = true;
            row.pair_class = 1;
            row.has_capacity = true;
            row.has_room = true;
            row
        })
        .collect()
}

fn run_decode_later(run: &Run) {
    for (allowed, switch) in [
        (run.entry == "decide_at", "--entry"),
        (run.admission.is_none(), "--admission"),
        (run.limit.is_none(), "--limit"),
        (
            run.limit_mode == super::admitted::Mode::Counted,
            "--limit-mode",
        ),
        (run.limit_tokens, "--limit-tokens"),
        (!run.limit_kinds, "--limit-kinds"),
        (!run.limit_elsewhere, "--limit-elsewhere"),
        (run.line == super::admitted::Term::Requests, "--line"),
        (run.hosts == 0, "--hosts"),
        (run.tenants == 0, "--tenants"),
        (run.publish_ms == 0, "--publish-ms"),
        (run.engines == 1, "--engines"),
        (run.priority_header.is_none(), "--priority-header"),
        (run.refused == Refused::No, "--refused"),
        (run.no_capacity == Share::Last(0), "--no-capacity"),
        (run.no_room == Share::Last(0), "--no-room"),
        (run.classes == 1, "--classes"),
        (!run.live_gates, "--live-gates"),
        (!run.refused_set, "--refused-set"),
        (!run.flips, "--flips"),
        (run.labels == 0, "--labels"),
        (run.canary == 0, "--canary"),
        (run.shadow == Shadowed::No, "--shadow"),
        (!run.overloaded, "--overloaded"),
    ] {
        assert!(
            allowed,
            "pair_decode_later runs plain decide_decode over `--workers` prefills and 8 decodes \
             without {switch}"
        );
    }
    DECODE_LATER_ASKED.store(true, Ordering::Relaxed);
    let document = (run.cell.document)();
    let spec = super::admitted::validator(run, (run.cell.catalog)())(&document);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let prefills = decode_later_rows(run.workers, Role::Prefill, 10_000);
    let decodes = decode_later_rows(DECODE_LATER_DECODES, Role::Decode, 20_000);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    let host = Host {
        engine,
        list: published(&empty),
        request: run.cell.request,
        plain: (run.cell.request)(0).plain(),
    };
    let pools = PairPools::of(&prefills, &decodes);
    let mut pool = PoolFacts::default();
    pool.pool_size = decodes.len() as u32;
    pool.generation = engine.spec().generation();
    let cx = Constraints::default();
    let held = prefills[prefills.len() / 2];
    let first = Some((decodes[0].id, decodes[0].dp_rank));
    let spec = engine.spec();
    let inner = spec.engine();
    thread_local! {
        static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
    }
    super::measure(
        run,
        &host,
        || {},
        None::<fn() -> u64>,
        |seed| {
            let mut facts = RequestFacts::default();
            facts.model = MODEL;
            facts.seed = seed;
            facts.now_micros = 1_000_000;
            SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                let decision = inner.decide_decode(
                    &facts,
                    &pool,
                    black_box(pools),
                    (held.id, held.position),
                    first,
                    &cx,
                    &mut scratch,
                );
                decision
                    .pick()
                    .and_then(|pick| pick.targets.first())
                    .map(|target| target.position)
            })
        },
    );
}
