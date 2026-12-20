//! Signal positions belong to each side's own worker list. Neither side uses caller-indexed cells,
//! even without a snapshot.

use super::*;
use crate::engine::{
    framework::pair_classes::PartnerClasses,
    in_process::pair::{PairAdmission, PairLists},
    view::Phase,
};

/// Each read records the phase, position in that phase's list and `held` in tokens.
type SideRead = Arc<Mutex<Vec<(Phase, u32, Option<f64>)>>>;

#[derive(Debug)]
struct ReadsSide {
    held: SignalColumn,
    read: SideRead,
}

impl Lifecycle for ReadsSide {}

impl Scorer for ReadsSide {
    fn name(&self) -> &'static str {
        "reads-side"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let rows = kept.iter().map(|&row| &candidates[row as usize]);
        let read = rows.map(|row| (facts.phase, row.position, self.held.read(facts, row)));
        self.read.lock().extend(read);
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: true,
            ..Needs::default()
        }
    }
}

/// Observe cell availability without requesting signals.
#[derive(Debug)]
struct SeesSide(Arc<Mutex<Vec<(Phase, bool)>>>);

impl Lifecycle for SeesSide {}

impl Scorer for SeesSide {
    fn name(&self) -> &'static str {
        "sees-side"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let seen = (facts.phase, facts.signal_cells.is_some());
        self.0.lock().push(seen);
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

struct Sides {
    engine: InProcess,
    read: SideRead,
    seen: Arc<Mutex<Vec<(Phase, bool)>>>,
}

fn sides(document: &str) -> Sides {
    let document: PolicySpec = serde_json::from_str(document).expect("a well-formed document");
    let (read, seen) = (SideRead::default(), Arc::new(Mutex::new(Vec::new())));
    let (kept, saw) = (Arc::clone(&read), Arc::clone(&seen));
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer_with("reads-side", move |build| {
        Ok(Box::new(ReadsSide {
            held: build.signal_column("held")?,
            read: Arc::clone(&kept),
        }))
    });
    added.expect("a free name");
    let added = stages.scorer("sees-side", move || Box::new(SeesSide(Arc::clone(&saw))));
    added.expect("a free name");
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    Sides {
        engine: InProcess::new(spec.expect("the stages hold the two scorers")),
        read,
        seen,
    }
}

/// Pass the signal declarations without outer braces and each profile as a JSON object.
fn pair(signals: &str, prefill: &str, decode: &str) -> String {
    format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "signals":{{{signals}}},
            "profiles":{{"prefill":{prefill},"decode":{decode}}},
            "bindings":[{{"match":{{"model":"*"}},"plan":"pd-pair",
                          "profile":{{"prefill":"prefill","decode":"decode"}}}}]}}"#
    )
}

const HELD: &str = r#""held":{"unit":"tokens"}"#;
const COUNTS: &str = r#""kv_tokens_capacity":{"unit":"tokens"},"kv_tokens_used":{"unit":"tokens"}"#;
const READS: &str = r#"{"score":["reads-side"],"pick":"best"}"#;
const SEES: &str = r#"{"score":["sees-side"],"pick":"best"}"#;

/// `None` gives a single-rank worker. `Some` selects one of two data-parallel ranks.
fn typed(url: &str, worker_type: WorkerType, rank: Option<usize>) -> Arc<dyn Worker> {
    let builder = <BasicWorkerBuilder>::new(url)
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check());
    let worker = match rank {
        Some(rank) => builder.dp_config(rank, 2).build(),
        None => builder.build(),
    };
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

/// Prefills come first. Every prefill can pair with every decode.
struct Lists {
    members: [PublishedList; 2],
    classes: PartnerClasses,
}

struct AsksPair<'a> {
    request: Request<'a>,
    lists: PairLists<'a>,
    loads: Option<Arc<LoadSnapshot>>,
}

impl RequestMaker for AsksPair<'_> {
    fn model(&self) -> &str {
        self.request.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.request
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.loads.as_ref()
    }
}

impl LendsLists for AsksPair<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Pair(self.lists)
    }
}

impl Lists {
    fn of(prefills: usize, decodes: usize) -> Self {
        let side = |name: &str, worker_type, count: usize| -> Arc<[Arc<dyn Worker>]> {
            let url = |at: usize| format!("http://{name}-{at}:8000");
            (0..count)
                .map(|at| typed(&url(at), worker_type, None))
                .collect()
        };
        let prefills = side("prefill", WorkerType::Prefill, prefills);
        Self::over(prefills, side("decode", WorkerType::Decode, decodes))
    }

    fn over(prefills: Arc<[Arc<dyn Worker>]>, decodes: Arc<[Arc<dyn Worker>]>) -> Self {
        let all: Vec<u32> = (0..decodes.len() as u32).collect();
        let every = (0..prefills.len()).map(|_| all.as_slice());
        Self {
            classes: PartnerClasses::number(decodes.len(), every),
            members: [prefills, decodes].map(PublishedList::new),
        }
    }

    /// `of` takes the side (0 for prefill, 1 for decode) and the position within that side.
    fn reports(&self, of: impl Fn(usize, usize) -> WorkerLoadResponse) -> Arc<LoadSnapshot> {
        let sides = self.members.iter().enumerate();
        let reports = sides.flat_map(|(side, list)| {
            let places = list.workers().iter().enumerate();
            let of = &of;
            places.map(move |(at, worker)| (worker.url().to_owned(), of(side, at)))
        });
        LoadSnapshot::from_loads_for_test(reports.collect())
    }

    fn stepped(&self, bases: [f64; 2]) -> Arc<LoadSnapshot> {
        self.reports(|side, at| report(held(bases[side] + at as f64)))
    }

    /// Only decode `fits` has enough token capacity for the test request.
    fn room_at(&self, fits: usize) -> Arc<LoadSnapshot> {
        self.reports(|side, at| {
            let used = if side == 1 && at == fits { 100 } else { 2_000 };
            holds(used, 1_000)
        })
    }

    fn asks(&self, seed: u64, loads: Option<&Arc<LoadSnapshot>>) -> AsksPair<'_> {
        let [prefill, decode] = &self.members;
        let lists = PairLists {
            prefill: prefill.lent(),
            decode: decode.lent(),
            classes: &self.classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let facts = RequestFacts {
            model: MODEL,
            phase: Phase::Prefill,
            seed,
            ..RequestFacts::default()
        };
        let request = Request {
            id: b"request",
            facts,
            constraints: Constraints::default(),
        };
        AsksPair {
            request,
            lists,
            loads: loads.cloned(),
        }
    }
}

fn pair_decided(engine: &InProcess, asks: &AsksPair<'_>, now: Instant) -> Decision {
    let decided = engine.decide_under(GatewayId::LOCAL, asks, now);
    let whole = decided.expect("an answer").whole();
    whole.expect("a whole decision").0.decision
}

fn pair_of(decision: &Decision) -> (usize, usize) {
    let pick = decision.pick().expect("a pick");
    let first = pick.targets.first().expect("a target");
    let pair = first.pair.expect("a pair");
    (first.position as usize, pair.decode_position as usize)
}

/// Drain reads in list order, prefills first, collapsing adjacent duplicates after sorting.
fn read_of(sides: &Sides) -> Vec<(Phase, u32, Option<f64>)> {
    let mut read = mem::take(&mut *sides.read.lock());
    read.sort_by_key(|&(side, place, _)| (side == Phase::Decode, place));
    read.dedup();
    read
}

fn stepped_side(side: Phase, workers: u32, base: f64) -> Vec<(Phase, u32, Option<f64>)> {
    let value = |at| Some(base + f64::from(at));
    (0..workers).map(|at| (side, at, value(at))).collect()
}

/// Unequal lengths and distinct values at matching positions expose a swapped list.
#[test]
fn each_side_of_a_pair_reads_its_own_lists_values() {
    let sides = sides(&pair(HELD, READS, READS));
    let lists = Lists::of(3, 4);
    let loads = lists.stepped([10.0, 100.0]);
    for seed in 0..8 {
        let asks = lists.asks(seed, Some(&loads));
        let decision = pair_decided(&sides.engine, &asks, Instant::now());
        assert!(decision.pick().is_some(), "seed {seed}");
        let mut both = stepped_side(Phase::Prefill, 3, 10.0);
        both.extend(stepped_side(Phase::Decode, 4, 100.0));
        assert_eq!(read_of(&sides), both, "seed {seed}");
    }
    let converted = |list: &PublishedList| sides.engine.conversions(list.lent());
    let converted = lists.members.each_ref().map(converted);
    assert_eq!(converted, [1, 1], "one conversion a list for the snapshot");
}

/// With or without a lease, and for a decode decided again without one, use the current call's
/// snapshot.
#[test]
fn a_rule_bounded_by_a_named_value_keeps_the_decodes_the_request_fits() {
    let plain = r#"{"score":["least-requests"],"pick":"best"}"#;
    let ruled =
        format!(r#"{{"filter":["healthy",{ROOM}],"score":["least-requests"],"pick":"best"}}"#);
    let sides = sides(&pair(COUNTS, plain, &ruled));
    let (engine, lists) = (&sides.engine, Lists::of(2, 4));
    let now = Instant::now();
    for seed in 0..16 {
        let fits = (seed % 4) as usize;
        let mut asks = lists.asks(seed, Some(&lists.room_at(fits)));
        asks.request.facts.prompt_tokens = 200;
        let leased = pair_decided(engine, &asks, now);
        assert_eq!(pair_of(&leased).1, fits, "seed {seed}");
        let bare = engine.decide_without_lease(&asks, now);
        let (bare, _) = bare.expect("a decision");
        assert_eq!(pair_of(&bare).1, fits, "seed {seed}, no lease");

        let pick = bare.pick().expect("a pick");
        let held = *pick.targets.first().expect("a target");
        let moved = (fits + 1) % 4;
        asks.loads = Some(lists.room_at(moved));
        let again = engine.decide_decode_without_lease(&asks, &held, now);
        let again = pair_of(&again.expect("a decision"));
        assert_eq!(again, (held.position as usize, moved), "seed {seed}");
    }
}

#[test]
fn a_cost_term_of_a_named_signal_names_the_prefill_that_states_the_least() {
    let costed = r#"{"score":[{"least-cost":{"terms":{"signal.held":1},
                                               "unreported":"missing-as-zero"}}],
                     "pick":"best"}"#;
    let sides = sides(&pair(HELD, costed, SEES));
    let lists = Lists::of(4, 2);
    for least in 0..4 {
        let value = |side, at| {
            if side == 0 && at == least {
                10.0
            } else {
                500.0
            }
        };
        let loads = lists.reports(|side, at| report(held(value(side, at))));
        for seed in 0..8 {
            let asks = lists.asks(seed, Some(&loads));
            let decision = pair_decided(&sides.engine, &asks, Instant::now());
            assert_eq!(pair_of(&decision).0, least, "seed {seed}");
        }
    }
}

/// For ranks with separate decode rows on one engine, the monitor splits pushed values by rank.
#[tokio::test]
async fn each_rank_that_is_a_row_of_the_decode_list_reads_its_own_value() {
    let sides = sides(&pair(HELD, SEES, READS));
    let prefills = [typed("http://prefill-0:8000", WorkerType::Prefill, None)];
    let ranked = |rank| typed("http://ranked:8000", WorkerType::Decode, Some(rank));
    let decodes: Arc<[Arc<dyn Worker>]> = [0, 1].map(ranked).into();
    let lists = Lists::over(prefills.into(), Arc::clone(&decodes));
    let (monitor, channel) = monitor_over(&decodes);
    let start = Instant::now();
    monitor.apply_pushed_load(&decodes[0], 0, &pushes(5.0), start);
    monitor.apply_pushed_load(&decodes[1], 1, &pushes(7.0), start);
    let loads = published(&monitor, &channel);
    let decision = pair_decided(&sides.engine, &lists.asks(7, Some(&loads)), start);
    assert!(decision.pick().is_some());
    assert_eq!(
        read_of(&sides),
        [(Phase::Decode, 0, Some(5.0)), (Phase::Decode, 1, Some(7.0))]
    );
}

/// The polled engine returns both ranks in one response. Rank 1's value is already 200 ms old.
const TWO_RANKS: &str = r#"{"loads":[
    {"dp_rank":0,"values":[{"name":"held","unit":"tokens","value":5.0}]},
    {"dp_rank":1,"values":[{"name":"held","unit":"tokens","value":7.0,"age_ms":200}]}]}"#;

/// One poll supplies a separate single-rank report for each row.
/// Both paths add elapsed time since the monitor read the response to the value's reported age.
#[tokio::test]
async fn each_rank_row_of_a_polled_engine_reads_its_own_values() {
    let aged = r#""held":{"unit":"tokens","max_age_ms":500}"#;
    let single = built(&reads(r#","max_age_ms":500"#, "best"));
    let sides = sides(&pair(aged, SEES, READS));
    let (engine, _served) = polled_engine(TWO_RANKS).await;
    let ranked = |rank| typed(&engine, WorkerType::Decode, Some(rank));
    let decodes: Arc<[Arc<dyn Worker>]> = [0, 1].map(ranked).into();
    let (monitor, channel) = monitor_over(&decodes);
    let group = WorkerGroupKey {
        model_id: MODEL.into(),
        worker_type: WorkerType::Decode,
        connection_mode: ConnectionMode::Http,
    };
    poll_group_once_for_test(&monitor, &group, Duration::from_secs(10), Instant::now()).await;
    let loads = Arc::clone(&channel.borrow());
    let (report, sampled) = loads.report(decodes[1].url()).expect("a report");
    assert_eq!((report.loads.len(), report.dp_rank_count), (1, 1));

    let members = PublishedList::new(Arc::clone(&decodes));
    let prefills = [typed("http://prefill-0:8000", WorkerType::Prefill, None)];
    let lists = Lists::over(prefills.into(), Arc::clone(&decodes));
    for (millis, second) in [(300, Some(7.0)), (301, None)] {
        let now = sampled + Duration::from_millis(millis);
        let read = read_at(&single, &asks(7, &members, Some(&loads)), now);
        assert_eq!(read, [(0, Some(5.0)), (1, second)], "{millis} ms");
        let decision = pair_decided(&sides.engine, &lists.asks(7, Some(&loads)), now);
        assert!(decision.pick().is_some());
        assert_eq!(
            read_of(&sides),
            [(Phase::Decode, 0, Some(5.0)), (Phase::Decode, 1, second)],
            "{millis} ms"
        );
    }
}

/// A decode decided again skips prefill stages. Fresh lists reveal any prefill `ahead` lookup.
#[test]
fn the_decode_decided_again_reads_the_snapshot_of_its_own_call() {
    let sides = sides(&pair(HELD, READS, READS));
    let lists = Lists::of(2, 3);
    let now = Instant::now();
    let mut sent = lists.asks(7, Some(&lists.stepped([10.0, 100.0])));
    sent.request.constraints.decode_later = true;
    let guard = DecisionGuard::decide_under(&sides.engine, GatewayId::LOCAL, &sent, now);
    let mut guard = guard.expect("a decision");
    let mut first = stepped_side(Phase::Prefill, 2, 10.0);
    first.extend(stepped_side(Phase::Decode, 3, 100.0));
    assert_eq!(read_of(&sides), first);
    guard.dispatched(now);

    let [prefills, decodes] = lists
        .members
        .each_ref()
        .map(|list| Arc::clone(list.workers()));
    let anew = Lists::over(prefills, decodes);
    let mut call = anew.asks(7, Some(&anew.stepped([50.0, 500.0])));
    call.request.constraints.decode_later = true;
    let again = guard.decide_decode_under(&call, now).expect("a decision");
    assert!(again.pick().is_some());
    assert_eq!(read_of(&sides), stepped_side(Phase::Decode, 3, 500.0));
    let asked = |list: &PublishedList| sides.engine.members_of(list.lent()).ahead.get().is_some();
    let asked = anew.members.each_ref().map(asked);
    assert_eq!(
        asked,
        [false, true],
        "the lists asked their word at the call"
    );
}

#[test]
fn a_side_that_reads_no_signal_is_lent_no_cells() {
    for (prefill, decode, reads, base) in [
        (READS, SEES, Phase::Prefill, 10.0),
        (SEES, READS, Phase::Decode, 100.0),
    ] {
        let sides = sides(&pair(HELD, prefill, decode));
        let lists = Lists::of(2, 2);
        let loads = lists.stepped([10.0, 100.0]);
        let asks = lists.asks(7, Some(&loads));
        let decision = pair_decided(&sides.engine, &asks, Instant::now());
        assert!(decision.pick().is_some(), "{reads:?}");
        assert_eq!(read_of(&sides), stepped_side(reads, 2, base));
        let seen = mem::take(&mut *sides.seen.lock());
        let other = |&(side, cells): &(Phase, bool)| side != reads && !cells;
        assert!(!seen.is_empty() && seen.iter().all(other), "{seen:?}");
    }
}

#[test]
fn under_no_snapshot_both_sides_read_no_value_and_the_pair_is_decided() {
    let sides = sides(&pair(HELD, READS, READS));
    let lists = Lists::of(2, 2);
    let callers = SignalCell {
        value: 7.0,
        sampled_at_micros: 0,
    };
    let cells = SignalCells::new(vec![callers; 2], 1);
    let mut asks = lists.asks(7, None);
    asks.request.facts.signal_cells = Some(&cells);
    let decision = pair_decided(&sides.engine, &asks, Instant::now());
    assert!(decision.pick().is_some());
    let none = |side| [(side, 0, None), (side, 1, None)];
    let both = [none(Phase::Prefill), none(Phase::Decode)].concat();
    assert_eq!(read_of(&sides), both);

    asks.loads = Some(lists.stepped([10.0, 100.0]));
    let _ = pair_decided(&sides.engine, &asks, Instant::now());
    let mut both = stepped_side(Phase::Prefill, 2, 10.0);
    both.extend(stepped_side(Phase::Decode, 2, 100.0));
    assert_eq!(read_of(&sides), both);
}

/// The cached word applies to the first model and phase only. Other phases consult the spec.
#[test]
fn a_lists_word_is_of_the_phase_it_was_first_asked_for() {
    let sides = sides(&pair(HELD, SEES, READS));
    let engine = &sides.engine;
    let list = pool(2);
    for order in [
        [Phase::Prefill, Phase::Decode],
        [Phase::Decode, Phase::Prefill],
    ] {
        let published = PublishedList::new(Arc::clone(&list));
        let members = engine.members_of(published.lent());
        for phase in order.into_iter().chain(order) {
            let reads = members.reads_signal(engine.standing_spec(), MODEL, phase);
            assert_eq!(reads, phase == Phase::Decode, "{phase:?} of {order:?}");
        }
    }
}

fn admitted_pair(signals: &str, prefill: &str, decode: &str) -> String {
    let named = r#""admissions":{"batch":{"rate_limits":[
            {"by":"admission","requests_per_minute":600}]}},
            "bindings":[{"admission":"batch","#;
    pair(signals, prefill, decode).replacen(r#""bindings":[{"#, named, 1)
}

/// The first request for a list's signal cells initializes its `ahead` entry.
fn kept_ahead(engine: &InProcess, lists: &Lists, side: usize) -> bool {
    let members = engine.members_of(lists.members[side].lent());
    members.ahead.get().is_some()
}

/// With admission on, neither list caches a word here unless a stage reads a named signal.
/// When only decode reads one, both lists cache their words.
#[test]
fn a_pair_under_an_admission_asks_its_lists_for_cells_under_a_signal_alone() {
    let unread = sides(&admitted_pair("", SEES, SEES));
    let lists = Lists::of(2, 2);
    let loads = lists.stepped([10.0, 100.0]);
    let asks = lists.asks(7, Some(&loads));
    let decision = pair_decided(&unread.engine, &asks, Instant::now());
    assert!(decision.pick().is_some(), "no pick: {decision:?}");
    for side in [0, 1] {
        let kept = kept_ahead(&unread.engine, &lists, side);
        assert!(!kept, "the list at {side} was asked a word");
    }
    let seen = mem::take(&mut *unread.seen.lock());
    let no_cells = |&(_, cells): &(Phase, bool)| !cells;
    assert!(!seen.is_empty() && seen.iter().all(no_cells), "{seen:?}");

    let read = sides(&admitted_pair(HELD, SEES, READS));
    let lists = Lists::of(2, 2);
    let loads = lists.stepped([10.0, 100.0]);
    let asks = lists.asks(7, Some(&loads));
    let decision = pair_decided(&read.engine, &asks, Instant::now());
    assert!(decision.pick().is_some(), "no pick: {decision:?}");
    for side in [0, 1] {
        let kept = kept_ahead(&read.engine, &lists, side);
        assert!(kept, "the list at {side} was asked no word");
    }
    assert_eq!(read_of(&read), stepped_side(Phase::Decode, 2, 100.0));
}
