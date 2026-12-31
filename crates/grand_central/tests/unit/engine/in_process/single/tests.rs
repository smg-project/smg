use std::{
    borrow::Cow,
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Duration,
};

use kv_index::{hash_token_head, PlacementMap, TenantId, TokenTree, Tree as StringTree};
use parking_lot::Mutex;
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    load::state::one_rank_load,
    model_card::ModelCard,
    test_support::{no_health_check, ready_worker},
    worker::WorkerStatus,
};

use super::{super::InProcess, *};
use crate::{
    document::spec::{
        AppliedSpec, Assignment, Capacity, FilterStage, HasRoomParams, IndexKind, IndexSpec,
        KvPressureParams, PolicySpec, ProfileNames, RulePlaced, ScoreSpec, ScoreStage, ShadowSpec,
        WarmupSliceParams,
    },
    engine::{
        decision::{LiftedVeto, Overlap, PlacedBy, Target, Targets, MAX_TARGETS},
        decision_engine::{Decided, Decides, DecisionEngine, DecisionRefused, TextKey, TokenKey},
        demands::{DemandFacts, Demands},
        framework::{Picker, Place, PoolWord, TieBand, DRAW_FROM},
        in_process::{lists::PublishedList, LendsLists, WorkerLists},
        prompt_hashes::HashSeeds,
        records::worker_id,
        view::{
            AffinityFacts, Candidate, Constraints, FixedFacts, Identity, RequestFacts,
            SessionCountedUnder, WireModes, WorkerId,
        },
        PromptEntry,
    },
    policies::random::Random,
    stages::registry::StageRegistry,
    store::GatewayId,
    tracking::{
        lease::{EventSet, Membership, Outcome, ReleaseReason, TransportClass},
        DecisionGuard,
    },
};

mod affinity;
mod demand;
mod lifecycle;
mod no_key;
mod no_key_ruled;
mod no_ring_key;
pub(crate) mod placement_map;
mod refused_holders;
mod retry;
mod selection;

pub(crate) const MODEL: &str = "model-a";

fn preset(name: &str) -> InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    InProcess::new(AppliedSpec::validate(&document).expect("the document validates"))
}

pub(crate) fn ruled_ahead(mut document: PolicySpec) -> PolicySpec {
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let mut rule = manual.rule(0).cloned().expect("its rule");
    rule.assignment = Assignment::Delegate;
    let mut ruled = document.bindings[0].clone();
    ruled.matcher.model = "ruled-*".to_owned();
    document.bindings.insert(0, ruled);
    document.set_rule(0, Some(rule));
    document
}

pub(crate) fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    (0..workers)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
        .collect()
}

struct Lends(Arc<TokenTree>);

impl overlap::CacheIndexes for Lends {
    fn index(&self, _: &str) -> Option<Arc<dyn overlap::CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn token_tree(&self, _: &str, _: Phase) -> Option<Arc<TokenTree>> {
        Some(Arc::clone(&self.0))
    }
}

struct LendsText(Arc<StringTree>);

impl overlap::CacheIndexes for LendsText {
    fn index(&self, _: &str) -> Option<Arc<dyn overlap::CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn string_tree(&self, _: &str, _: Phase) -> Option<Arc<StringTree>> {
        Some(Arc::clone(&self.0))
    }
}

pub(crate) fn lending_text(spec: AppliedSpec) -> (InProcess, Arc<StringTree>) {
    let engine = InProcess::new(spec);
    let tree = Arc::new(StringTree::new());
    engine
        .affinity()
        .set_indexes(Arc::new(LendsText(Arc::clone(&tree))));
    (engine, tree)
}

pub(crate) struct Words<'a>(pub(crate) &'a str);

impl PromptEntry for Words<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        None
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        let text = Cow::Borrowed(self.0);
        Some(TextKey { text, marker: 0 })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Also {
    Nothing,
    Shadow,
    Signal,
}

pub(crate) fn lent(name: &str, also: Also) -> (InProcess, Arc<TokenTree>) {
    lent_with(name, also, |_| {})
}

pub(crate) fn lent_with(
    name: &str,
    also: Also,
    tune: impl FnOnce(&mut PolicySpec),
) -> (InProcess, Arc<TokenTree>) {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    let live = document.bindings[0]
        .profile
        .as_ref()
        .and_then(ProfileNames::one);
    let live = live.expect("a binding of one profile");
    match also {
        Also::Nothing => {}
        Also::Shadow => {
            let twin = document.profiles[live].clone();
            document.profiles.insert("twin".into(), twin);
            document.bindings[0].compare = Some(ShadowSpec::Profile("twin".into()));
        }
        Also::Signal => {
            let tokens = serde_json::from_str(r#"{"unit":"tokens"}"#).expect("a signal");
            document.signals.insert("held".into(), tokens);
            let cost =
                r#"{"least-cost":{"terms":{"signal.held":1},"unreported":"missing-as-zero"}}"#;
            let profile = document.profiles.get_mut(live);
            let profile = profile.expect("the binding's profile");
            profile
                .score
                .push(serde_json::from_str(cost).expect("a scorer"));
        }
    }
    tune(&mut document);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    lending(spec)
}

pub(crate) fn lending(spec: AppliedSpec) -> (InProcess, Arc<TokenTree>) {
    let engine = InProcess::new(spec);
    let tree = Arc::new(TokenTree::with_config(16, Default::default()));
    engine
        .affinity()
        .set_indexes(Arc::new(Lends(Arc::clone(&tree))));
    (engine, tree)
}

pub(crate) fn request<'a>() -> Request<'a> {
    Request {
        id: b"request",
        facts: RequestFacts {
            model: MODEL,
            seed: 7,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    }
}

pub(crate) struct Asks<'a> {
    pub(crate) request: Request<'a>,
    pub(crate) members: WorkerLists<'a>,
    pub(crate) loads: Option<Arc<LoadSnapshot>>,
    pub(crate) made: Cell<u32>,
    pub(crate) key: Option<&'a [u32]>,
    pub(crate) keyed: Cell<u32>,
    pub(crate) text: Option<&'a str>,
    pub(crate) worded: Cell<u32>,
}

impl<'a> Asks<'a> {
    pub(crate) fn of(request: Request<'a>, members: Option<&'a PublishedList>) -> Self {
        let lists = match members {
            Some(list) => WorkerLists::Single(list.lent()),
            None => WorkerLists::None,
        };
        Self::over(request, lists)
    }

    fn over(request: Request<'a>, members: WorkerLists<'a>) -> Self {
        Self {
            request,
            members,
            loads: None,
            made: Cell::new(0),
            key: None,
            keyed: Cell::new(0),
            text: None,
            worded: Cell::new(0),
        }
    }
}

impl RequestMaker for Asks<'_> {
    fn model(&self) -> &str {
        self.request.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.made.set(self.made.get() + 1);
        self.request
    }

    fn plain(&self) -> Option<Plain> {
        self.request.plain()
    }

    fn prompt_chars(&self) -> u32 {
        self.request.prompt_chars()
    }

    fn prompt_bytes(&self) -> u32 {
        self.request.prompt_bytes()
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.loads.as_ref()
    }

    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        self.keyed.set(self.keyed.get() + 1);
        let tokens = Cow::Borrowed(self.key?);
        Some(TokenKey::of(tokens, 0))
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        self.worded.set(self.worded.get() + 1);
        let text = Cow::Borrowed(self.text?);
        Some(TextKey { text, marker: 0 })
    }
}

impl LendsLists for Asks<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.members
    }
}

pub(crate) fn answered(engine: &InProcess, asks: &Asks<'_>) -> Decided {
    let decided = engine.decide_under(GatewayId::LOCAL, asks, Instant::now());
    decided.expect("an answer")
}

pub(crate) fn decided(engine: &InProcess, asks: &Asks<'_>) -> DecideOutcome {
    answered(engine, asks).whole().expect("a whole decision").0
}

fn placed(engine: &InProcess, asks: &Asks<'_>) -> AlonePick {
    match answered(engine, asks) {
        Decided::Alone(pick) => pick,
        Decided::Whole(decided, _) => panic!("a place, not {decided:?}"),
    }
}

#[test]
fn a_place_reads_no_clock_and_a_dated_decision_reads_it_once() {
    let list = pool(4);
    let tried = [worker_id(list[0].as_ref())];
    let read = |engine: &InProcess, retried: bool| {
        let members = PublishedList::new(Arc::clone(&list));
        let mut stated = request();
        if retried {
            stated.facts.tried = &tried;
        }
        let asks = Asks::of(stated, Some(&members));
        let reads = Cell::new(0_u32);
        let decided = engine.decide_at(&asks, || {
            reads.set(reads.get() + 1);
            Instant::now()
        });
        let place = matches!(decided.expect("an answer"), Decided::Alone(_));
        (place, reads.get())
    };
    assert_eq!(read(&preset("round_robin"), false), (true, 0));
    assert_eq!(read(&preset("round_robin"), true), (false, 1));
    assert_eq!(read(&preset("least_load"), false), (false, 1));
    let (noting, _) = hearing_as(false, true, EventSet::LEASE);
    assert_eq!(read(&noting, false), (false, 1));
}

#[test]
fn a_place_that_scores_makes_its_request() {
    let engine = preset("least_load");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    for made in 1..=3 {
        assert!(decided(&engine, &asks).decision.pick().is_some());
        assert_eq!(asks.made.get(), made);
    }
}

#[test]
fn a_place_that_scores_by_load_reads_the_reports_its_host_hands() {
    let engine = preset("least_load");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let reports = (0..4)
        .map(|at| {
            let queued = if at == 2 { 0 } else { 90_000 };
            let url = format!("http://worker-{at}:8000");
            (url, one_rank_load(queued, 0.1, 1_000.0))
        })
        .collect();
    let picked_at = |loads: Option<Arc<LoadSnapshot>>, seed: u64| {
        let mut request = request();
        request.facts.seed = seed;
        let asks = Asks {
            loads,
            ..Asks::of(request, Some(&members))
        };
        let decided = decided(&engine, &asks);
        let pick = decided.decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let snapshot = LoadSnapshot::from_loads_for_test(reports);
    for seed in 0..32 {
        assert_eq!(
            picked_at(Some(Arc::clone(&snapshot)), seed),
            2,
            "seed {seed}"
        );
    }
    let mut unread = [0_u32; 4];
    for seed in 0..64 {
        unread[picked_at(None, seed) as usize] += 1;
    }
    assert!(unread.iter().all(|&picks| picks > 0), "{unread:?}");
}

#[test]
fn a_request_stated_ahead_says_whether_it_is_plain() {
    let mut stated = request();
    stated.facts.prompt_tokens = 9;
    stated.facts.prompt_chars = 31;
    stated.facts.prompt_bytes = 62;
    stated.constraints.wire_modes = WireModes::GRPC;
    assert_eq!(
        stated.plain(),
        Some(Plain {
            phase: Phase::Single,
            wires: WireModes::GRPC,
            prompt_tokens: 9,
        })
    );
    assert_eq!((stated.prompt_chars(), stated.prompt_bytes()), (31, 62));
    let tried = [WorkerId(1)];
    let rows = [0_u32];
    let mut retried = request();
    retried.facts.tried = &tried;
    let mut numbered = request();
    numbered.facts.attempt = 1;
    let mut missed = request();
    missed.constraints.excluded = &tried;
    let mut hinted = request();
    hinted.constraints.subset_hint = Some(2);
    let mut lifted = request();
    lifted.constraints.overload_lifted = true;
    let mut later = request();
    later.constraints.decode_later = true;
    let mut masked = request();
    masked.constraints.stalled = &rows;
    let mut held = request();
    held.constraints.places = Some(&rows);
    for request in [
        retried, numbered, missed, hinted, lifted, later, masked, held,
    ] {
        assert_eq!(request.plain(), None);
    }
}

#[test]
fn a_refused_turn_falls_to_the_kept_workers_rotation_at_every_size() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let mut rule = manual.rule(0).cloned().expect("its rule");
    rule.assignment = Assignment::Delegate;
    document.set_rule(0, Some(rule));
    for workers in [4, DRAW_FROM, 64] {
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let engine = InProcess::new(spec);
        let list = pool(workers);
        list[1].set_status(WorkerStatus::NotReady);
        let members = PublishedList::new(Arc::clone(&list));
        let word = &engine.members_of(members.lent()).rotation.0;
        let before = word.load(Ordering::Relaxed);
        // One request a turn of the list goes to the kept workers' rotation, which comes round once
        // in as many list turns as workers are kept.
        let requests = workers * (workers - 1);
        let keys: Vec<String> = (0..requests).map(|key| format!("key-{key}")).collect();
        let mut times = vec![0_usize; workers];
        for (turn, key) in keys.iter().enumerate() {
            let mut ask = request();
            if turn % 2 == 1 {
                ask.facts.session_key = Identity::plain(key);
            }
            let asks = Asks::of(ask, Some(&members));
            let decided = decided(&engine, &asks);
            let pick = decided.decision.pick().expect("a pick");
            times[pick.targets.first().expect("the target").position as usize] += 1;
        }
        let mut shares = vec![workers; workers];
        shares[1] = 0;
        assert_eq!(times, shares, "{workers} workers");
        let turned = word.load(Ordering::Relaxed) - before;
        assert_eq!(
            turned, requests as u64,
            "{workers} workers: a turn a request"
        );
    }
}

pub(crate) fn engines(shape: &[usize]) -> (Arc<[Arc<dyn Worker>]>, Vec<usize>) {
    let address = |engine: usize| format!("http://engine-{engine}:8000");
    let rank = |engine: usize, rank: usize, size: usize| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(address(engine))
            .model(ModelCard::new(MODEL))
            .dp_config(rank, size)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    let (mut list, mut engine_of) = (Vec::new(), Vec::new());
    for (engine, &size) in shape.iter().enumerate() {
        for at in 0..size {
            list.push(match size {
                1 => ready_worker(&address(engine), MODEL),
                _ => rank(engine, at, size),
            });
            engine_of.push(engine);
        }
    }
    (list.into(), engine_of)
}

#[test]
fn a_prompts_holder_outside_the_places_is_not_handed() {
    for workers in [8_u32, 32] {
        let engine = InProcess::new(keyed_cache_aware(1));
        let list = pool(workers as usize);
        let members = PublishedList::new(Arc::clone(&list));
        let tokens: Vec<u32> = (0..1_024).collect();
        let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
        let sent = |places: Option<&[u32]>, seed: u64, prompted: bool| {
            let mut asked = request();
            asked.facts.seed = seed;
            asked.constraints.places = places;
            if prompted {
                hashes.write_to(&mut asked.facts);
            }
            let decided = decided(&engine, &Asks::of(asked, Some(&members)));
            let pick = decided.decision.pick().expect("a pick");
            let places = pick.targets.iter().map(|target| target.position);
            places.collect::<Vec<u32>>()
        };
        let holder = sent(None, 0, true)[0];
        let others: Vec<u32> = (0..workers)
            .filter(|&place| place != holder)
            .take(2)
            .collect();
        for seed in 1..32 {
            for prompted in [true, false] {
                let named = sent(Some(&others), seed, prompted);
                assert!(
                    named.iter().all(|place| others.contains(place)),
                    "{workers} workers, seed {seed}: {named:?}"
                );
            }
        }
    }
}

#[test]
fn a_held_request_is_handed_its_prompts_holder_among_its_places() {
    let engine = InProcess::new(keyed_cache_aware(1));
    let list = pool(64);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..1_024).collect();
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    let sent = |places: &[u32], seed: u64| {
        let mut asked = request();
        asked.facts.seed = seed;
        asked.constraints.places = Some(places);
        hashes.write_to(&mut asked.facts);
        let decided = decided(&engine, &Asks::of(asked, Some(&members)));
        let pick = decided.decision.pick().expect("a pick");
        pick.targets.iter().next().expect("a target").position
    };
    for place in 0..40 {
        assert_eq!(sent(&[place], 0), place);
    }
    for seed in 1..=32 {
        let handed = sent(&[7, 40, 41, 42, 43, 44, 45, 46], seed);
        assert_eq!(handed, 7, "seed {seed}");
    }
}

#[test]
fn a_held_request_over_its_thresholds_everywhere_is_steered_among_its_places() {
    let engine = preset("round_robin");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    list[1].set_overloaded(true);
    let mut held = request();
    held.constraints.places = Some(&[1]);
    let decided = decided(&engine, &Asks::of(held, Some(&members)));
    let pick = decided.decision.pick().expect("a pick");
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    assert!(pick.targets.iter().all(|target| target.position == 1));
}

#[test]
fn the_default_policy_sends_a_prompt_back_to_the_worker_it_was_sent_to() {
    let engine = InProcess::new(keyed_cache_aware(1));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let prompt = |first: u32| (first..first + 1_024).collect::<Vec<u32>>();
    let sent = |tokens: &[u32], seed: u64| {
        let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = seed;
        hashes.write_to(&mut asked.facts);
        let asks = Asks::of(asked, Some(&members));
        let decided = decided(&engine, &asks);
        let pick = decided.decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let asked = prompt(0);
    let first = sent(&asked, 0);
    for seed in 1..32 {
        assert_eq!(sent(&asked, seed), first, "seed {seed}");
    }
    let others: Vec<u32> = (1..=16)
        .map(|at| sent(&prompt(at * 100_000), u64::from(at)))
        .collect();
    assert!(others.iter().any(|&position| position != others[0]));
    let moved = (0..32).any(|seed| {
        for worker in list.iter() {
            engine.forget(worker.url());
        }
        sent(&asked, seed) != first
    });
    assert!(moved, "a forgotten worker holds no prompt");
    assert_eq!(engine.affinity().left_out(), 0);
}

#[test]
fn a_pinned_key_under_round_robin_goes_back_to_its_worker() {
    let engine = {
        let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
        let manual = PolicySpec::preset("manual").expect("a built-in preset");
        document.view.headers.clone_from(&manual.view.headers);
        let rule = manual.rule(0).cloned();
        document.set_rule(0, Some(rule.expect("its rule")));
        InProcess::new(AppliedSpec::validate(&document).expect("the document validates"))
    };
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = || {
        let mut asked = request();
        asked.facts.session_key = Identity::plain("key-a");
        let asks = Asks::of(asked, Some(&members));
        let now = Instant::now();
        let mut guard =
            DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
        let target = guard.take(0).expect("the first target");
        guard.dispatched(now);
        guard.completed(
            &Outcome {
                side: Side::Single,
                served: target.id,
                status: 200,
                class: TransportClass::Ok,
                ttft_micros: 0,
                tokens_in: 0,
                tokens_out: 0,
                duration_micros: 0,
                tokens_cached: 0,
            },
            now,
        );
        (target.position, asks.made.get() > 0)
    };
    let (pin, made) = sent();
    assert!(made, "the key's first request takes the whole decision");
    for turn in 0..6 {
        assert_eq!(sent(), (pin, true), "turn {turn}");
    }
}

pub(crate) fn default_under_sessions(kept: RulePlaced) -> AppliedSpec {
    AppliedSpec::validate(&under_sessions(kept)).expect("the document validates")
}

pub(crate) fn under_sessions(kept: RulePlaced) -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    let default = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.profiles = default.profiles;
    document.bindings[0].profile = Some("cache_aware".into());
    let rule = document.rule_mut(0).expect("the stock rule");
    rule.assignment = Assignment::Delegate;
    rule.rule_placed = kept;
    document.generation = 1;
    document
}

pub(crate) fn handed_whole_of(mut document: PolicySpec) -> PolicySpec {
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the preset's profile");
    profile.score.insert(0, "warmup-slice".into());
    profile.score.push(
        ScoreStage::WarmupSlice(WarmupSliceParams {
            weight: 1.0,
            secs: Some(7),
            ..WarmupSliceParams::default()
        })
        .into(),
    );
    document
}

pub(crate) fn whole_cache_aware(number: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = number;
    let whole = handed_whole_of(document);
    let spec = AppliedSpec::validate(&whole).expect("the document validates");
    assert_eq!(spec.engine().affinity_rows_cap(MODEL, Phase::Single), 0);
    spec
}

pub(crate) fn keyed_by_block(mut document: PolicySpec) -> PolicySpec {
    use crate::{document::spec::IndexKind, policies::cache_aware::Gates};

    // The block size an applied document reads, by its own rule and with
    // no registry of stages: a case's document may name stages of its own.
    let block = Gates::of(None, None, document.view.block_size).block_size;
    let deepest = document.view.max_block_hashes;
    document.view.boundaries = (1..=deepest).map(|blocks| blocks * block).collect();
    document.index.entry("*".into()).or_default();
    for index in document.index.values_mut() {
        index.kind = IndexKind::Hash;
    }
    document
}

pub(crate) fn keyed_cache_aware(number: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = number;
    AppliedSpec::validate(&keyed_by_block(document)).expect("the document validates")
}

pub(crate) fn keyed_under_sessions(kept: RulePlaced) -> AppliedSpec {
    let keyed = keyed_by_block(under_sessions(kept));
    AppliedSpec::validate(&keyed).expect("the document validates")
}

pub(crate) fn recorded(engine: &InProcess, list: &[Arc<dyn Worker>], tokens: &[u32]) -> Vec<u32> {
    recorded_at(engine, list, tokens, Phase::Single)
}

pub(crate) fn recorded_at(
    engine: &InProcess,
    list: &[Arc<dyn Worker>],
    tokens: &[u32],
    phase: Phase,
) -> Vec<u32> {
    let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
    let mut asked = request();
    asked.facts.phase = phase;
    asked.facts.now_micros = engine.clock.micros(Instant::now());
    hashes.write_to(&mut asked.facts);
    let nobody = over_none(engine.loaded(), &asked);
    let ids: Vec<WorkerId> = list
        .iter()
        .map(|worker| worker_id(worker.as_ref()))
        .collect();
    let mut held = vec![0; list.len()];
    overlap::decide(
        engine.affinity(),
        &overlap::PoolAffinity::default(),
        engine.standing_spec(),
        list,
        &ids,
        &mut asked.facts,
        None,
        |_| None,
        || None,
        |_| true,
        |facts| {
            match facts.named {
                Some(rows) => {
                    for holder in rows.holders {
                        held[holder.row as usize] = holder.predicted_blocks;
                    }
                }
                None => {
                    for (row, worker) in facts.affinity.iter().enumerate() {
                        held[row] = worker.predicted_blocks;
                    }
                }
            }
            nobody
        },
    );
    held
}

fn held_at(place: u32) -> Vec<u32> {
    let mut held = vec![0; 8];
    held[place as usize] = 64;
    held
}

#[test]
fn the_default_policy_follows_a_sessions_pin_by_one_record() {
    let followed = |kept: RulePlaced| {
        let engine = InProcess::new(keyed_under_sessions(kept));
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let prompt = |first: u32| (first..first + 1_024).collect::<Vec<u32>>();
        let sent = |tokens: &[u32], key: u64, seed: u64| {
            let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
            let mut asked = request();
            asked.facts.seed = seed;
            asked.facts.session_key = Identity::hashed(key);
            hashes.write_to(&mut asked.facts);
            let asks = Asks::of(asked, Some(&members));
            let now = Instant::now();
            let mut guard = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now)
                .expect("a decision");
            let pick = *guard.decision().pick().expect("a pick");
            let target = guard.take(0).expect("the first target");
            guard.dispatched(now);
            guard.completed(
                &Outcome {
                    side: Side::Single,
                    served: target.id,
                    status: 200,
                    class: TransportClass::Ok,
                    ttft_micros: 0,
                    tokens_in: 0,
                    tokens_out: 0,
                    duration_micros: 0,
                    tokens_cached: 0,
                },
                now,
            );
            (target.position, pick)
        };
        let fresh = |key: u32| prompt(key * 100_000 + 50_000);
        let (mut pins, mut picks) = (Vec::new(), Vec::new());
        for key in 1..=6_u32 {
            let seed = u64::from(key);
            let (pin, pick) = sent(&prompt(key * 100_000), seed, seed);
            let claimed = matches!(pick.session_verdict, SessionVerdict::Claimed(_));
            assert!(claimed, "{kept:?}: key {key}");
            let whole = !pick.trace.drew_first();
            assert!(
                whole,
                "{kept:?}: key {key}: a new key is the whole decision's"
            );
            let (went, pick) = sent(&fresh(key), seed, 1);
            let answered = (went, pick.session_verdict, pick.placed_by());
            let pinned = (pin, SessionVerdict::Pinned, PlacedBy::Rule);
            assert_eq!(answered, pinned, "{kept:?}: key {key}");
            let whole = !pick.trace.drew_first();
            assert!(!whole, "{kept:?}: key {key}: the whole decision ran");
            let held = recorded(&engine, &list, &fresh(key));
            match kept {
                RulePlaced::Untold => assert_eq!(held, [0; 8], "key {key}: kept"),
                RulePlaced::Told => assert_eq!(held, held_at(pin), "key {key}: told"),
            }
            pins.push(pin);
            picks.push(pick);
        }
        assert!(
            pins.iter().any(|pin| *pin != pins[0]),
            "{kept:?}: the keys are pinned to more workers than one: {pins:?}"
        );
        if kept == RulePlaced::Told {
            for key in 1..=6_u32 {
                let (went, _) = sent(&fresh(key), 0, u64::from(key) + 40);
                assert_eq!(went, pins[key as usize - 1], "key {key}: no key");
            }
        }
        list[pins[0] as usize].set_status(WorkerStatus::NotReady);
        let (moved, pick) = sent(&prompt(100_000), 1, 3);
        let whole = !pick.trace.drew_first();
        assert!(whole, "{kept:?}: the whole decision places the key anew");
        assert_ne!(moved, pins[0], "{kept:?}");
        picks
    };
    let (kept, own) = (followed(RulePlaced::Untold), followed(RulePlaced::Told));
    assert_eq!(kept[0].overlap(), Overlap::NONE, "kept from the profile");
    let mut twin = kept[0];
    twin.targets.by_rule(RulePlaced::Told);
    twin.targets
        .state(Overlap::held(AffinityFacts::default(), 64));
    assert_eq!(twin, own[0]);
    assert_ne!(kept[0], own[0], "the rule's word is on the pick");
}

#[test]
fn a_retrys_followed_pin_is_recorded_by_the_rules_word() {
    for kept in [RulePlaced::Untold, RulePlaced::Told] {
        let engine = InProcess::new(keyed_under_sessions(kept));
        let (list, engine_of) = engines(&[2, 2, 1, 1]);
        let members = PublishedList::new(Arc::clone(&list));
        let prompt = |first: u32| (first..first + 1_024).collect::<Vec<u32>>();
        let sent = |tokens: &[u32], key: u64, tried: &[WorkerId]| {
            let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
            let mut asked = request();
            asked.facts.seed = key;
            asked.facts.session_key = Identity::hashed(key);
            if !tried.is_empty() {
                asked.facts.attempt = 1;
            }
            asked.facts.tried = tried;
            hashes.write_to(&mut asked.facts);
            let asks = Asks::of(asked, Some(&members));
            let now = Instant::now();
            let mut guard = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now)
                .expect("a decision");
            let pick = *guard.decision().pick().expect("a pick");
            let target = guard.take(0).expect("the first target");
            guard.dispatched(now);
            guard.completed(
                &Outcome {
                    side: Side::Single,
                    served: target.id,
                    status: 200,
                    class: TransportClass::Ok,
                    ttft_micros: 0,
                    tokens_in: 0,
                    tokens_out: 0,
                    duration_micros: 0,
                    tokens_cached: 0,
                },
                now,
            );
            (target.position as usize, pick)
        };
        for key in 1..=6_u32 {
            let (own, session) = (key * 100_000, u64::from(key));
            let (pin, _) = sent(&prompt(own), session, &[]);
            let other = engine_of.iter().position(|&of| of != engine_of[pin]);
            let tried = [worker_id(list[other.expect("another engine")].as_ref())];
            let fresh = prompt(own + 50_000);
            let (went, pick) = sent(&fresh, session, &tried);
            let answered = (went, pick.session_verdict, pick.placed_by());
            let pinned = (pin, SessionVerdict::Pinned, PlacedBy::Rule);
            assert_eq!(answered, pinned, "{kept:?}: key {key}");
            let whole = !pick.trace.drew_first();
            assert!(!whole, "{kept:?}: key {key}: the whole decision ran");
            let mut held = vec![0; list.len()];
            if kept == RulePlaced::Told {
                held[pin] = 64;
            }
            let read = recorded(&engine, &list, &fresh);
            assert_eq!(read, held, "{kept:?}: key {key}: the retry's prompt");
        }
    }
}

struct Whole<'a>(Asks<'a>);

impl RequestMaker for Whole<'_> {
    fn model(&self) -> &str {
        self.0.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.0.make(spec)
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.0.loads()
    }
}

impl LendsLists for Whole<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.0.workers()
    }
}

#[test]
fn a_request_its_sessions_rule_places_alone_is_recorded_by_the_rules_word() {
    let forms = [
        (
            "a pin by one record",
            false,
            false,
            Assignment::Delegate,
            false,
        ),
        (
            "a pin held to places",
            false,
            true,
            Assignment::Delegate,
            false,
        ),
        ("a shadow", true, false, Assignment::Delegate, false),
        (
            "the rule's assignment",
            false,
            false,
            Assignment::Random,
            false,
        ),
        (
            "a shadow, the column",
            true,
            false,
            Assignment::Delegate,
            true,
        ),
        (
            "the rule's, the column",
            true,
            false,
            Assignment::Random,
            true,
        ),
    ];
    let words = [RulePlaced::Untold, RulePlaced::Told];
    for (kept, form) in words.into_iter().flat_map(|w| forms.map(|f| (w, f))) {
        let (form, shadowed, held, assignment, whole) = form;
        let case = format!("{kept:?}, {form}");
        let engine = {
            let mut document = PolicySpec::preset("manual").expect("a built-in preset");
            let default = PolicySpec::preset("cache_aware").expect("a built-in preset");
            document.profiles = default.profiles;
            document.bindings[0].profile = Some("cache_aware".into());
            let rule = document.rule_mut(0).expect("the stock rule");
            rule.assignment = assignment;
            rule.rule_placed = kept;
            if shadowed {
                let twin = document.profiles["cache_aware"].clone();
                document.profiles.insert("twin".into(), twin);
                document.bindings[0].compare = Some(ShadowSpec::Profile("twin".into()));
            }
            if whole {
                let profile = document
                    .profiles
                    .get_mut("cache_aware")
                    .expect("the preset's profile");
                profile.score.insert(0, "warmup-slice".into());
                profile.score.push(
                    ScoreStage::WarmupSlice(WarmupSliceParams {
                        weight: 1.0,
                        secs: Some(7),
                        ..WarmupSliceParams::default()
                    })
                    .into(),
                );
            }
            document.generation = 1;
            let keyed = keyed_by_block(document);
            let applied = AppliedSpec::validate(&keyed).expect("the document validates");
            let cap = applied.engine().affinity_rows_cap(MODEL, Phase::Single);
            assert_eq!(cap == 0, whole, "{case}: the form of the record's write");
            let record = applied.engine().pool_record_for(MODEL, Phase::Single);
            assert!(record.is_some(), "{case}: the list keeps a record");
            InProcess::new(applied)
        };
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let every: Vec<u32> = (0..8).collect();
        let prompt = |first: u32| (first..first + 1_024).collect::<Vec<u32>>();
        let sent = |tokens: &[u32], key: u64, seed: u64, held: bool| {
            let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
            let mut asked = request();
            asked.facts.seed = seed;
            asked.facts.session_key = Identity::hashed(key);
            if held {
                asked.constraints.places = Some(&every);
            }
            hashes.write_to(&mut asked.facts);
            let asks = Asks::of(asked, Some(&members));
            let now = Instant::now();
            let mut guard = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now)
                .expect("a decision");
            let pick = *guard.decision().pick().expect("a pick");
            let target = guard.take(0).expect("the first target");
            guard.dispatched(now);
            guard.completed(
                &Outcome {
                    side: Side::Single,
                    served: target.id,
                    status: 200,
                    class: TransportClass::Ok,
                    ttft_micros: 0,
                    tokens_in: 0,
                    tokens_out: 0,
                    duration_micros: 0,
                    tokens_cached: 0,
                },
                now,
            );
            (target.position, pick.placed_by(), !pick.trace.drew_first())
        };
        for key in 1..=6_u32 {
            let seed = u64::from(key);
            let (first, by, _) = sent(&prompt(key * 100_000), seed, seed, false);
            let fresh = prompt(key * 100_000 + 50_000);
            let asked = if assignment == Assignment::Delegate {
                assert_eq!(by, PlacedBy::Stages, "{case}: the stages place a new key");
                let (went, by, whole) = sent(&fresh, seed, 1, held);
                assert_eq!((went, by), (first, PlacedBy::Rule), "{case}: key {key}");
                assert_eq!(whole, shadowed || held, "{case}: key {key}");
                fresh
            } else {
                assert_eq!(by, PlacedBy::Rule, "{case}: key {key}");
                prompt(key * 100_000)
            };
            let kept_of = recorded(&engine, &list, &asked);
            match kept {
                RulePlaced::Untold => assert_eq!(kept_of, [0; 8], "{case}: key {key}"),
                RulePlaced::Told => assert_eq!(kept_of, held_at(first), "{case}: key {key}"),
            }
            let (went, by, _) = sent(&asked, 0, seed + 40, false);
            assert_eq!(by, PlacedBy::Stages, "{case}: no key");
            if kept == RulePlaced::Told {
                assert_eq!(went, first, "{case}: key {key}: no key");
            }
        }
    }
}

#[test]
fn a_long_conversation_goes_back_to_its_worker_by_the_token_tree() {
    for also in [Also::Nothing, Also::Shadow, Also::Signal] {
        let (engine, tree) = lent_with("cache_aware", also, |doc| {
            doc.view.max_block_hashes = 256;
        });
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let sent = |tokens: &[u32], seed: u64| {
            let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
            let mut asked = request();
            asked.facts.seed = seed;
            hashes.write_to(&mut asked.facts);
            let asks = Asks {
                key: Some(tokens),
                ..Asks::of(asked, Some(&members))
            };
            let decided = decided(&engine, &asks);
            assert_eq!(asks.keyed.get(), 1, "the entry is asked for once: {also:?}");
            let pick = decided.decision.pick().expect("a pick");
            pick.targets.first().expect("a target").position
        };
        let mut said: Vec<u32> = (0..16_000).collect();
        let first = sent(&said, 0);
        for turn in 1..32 {
            said.extend(turn * 1_000_000..turn * 1_000_000 + 16);
            assert_eq!(sent(&said, u64::from(turn)), first, "turn {turn}: {also:?}");
        }
        let moved = (0..32).any(|seed| {
            for worker in list.iter() {
                tree.remove_tenant_all(&TenantId::from(worker.url()));
            }
            sent(&said, seed) != first
        });
        assert!(moved, "a worker out of the tree holds no prompt: {also:?}");
    }
}

#[test]
fn a_conversation_goes_back_by_the_record_under_a_hash_index_alone() {
    use crate::document::spec::{IndexKind, IndexSpec};
    for kind in [IndexKind::Tree, IndexKind::Hash] {
        let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
        document.generation = 1;
        document.view.boundaries = vec![800, 1_000];
        let index = IndexSpec {
            kind,
            ..IndexSpec::default()
        };
        document.index.insert("*".into(), index);
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let engine = InProcess::new(spec);
        let members = PublishedList::new(pool(8));
        let sent = |tokens: &[u32], seed: u64| {
            let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
            let mut asked = request();
            asked.facts.seed = seed;
            hashes.write_to(&mut asked.facts);
            let decision = decided(&engine, &Asks::of(asked, Some(&members))).decision;
            let pick = decision.pick().expect("a pick");
            pick.targets.first().expect("a target").position
        };
        let mut said: Vec<u32> = (0..1_024).collect();
        let first = sent(&said, 0);
        let mut back = 0;
        for turn in 1..32 {
            said.extend(turn * 1_000_000..turn * 1_000_000 + 16);
            back += u32::from(sent(&said, u64::from(turn)) == first);
        }
        match kind {
            IndexKind::Hash => assert_eq!(back, 31, "the turns that went back under {kind:?}"),
            IndexKind::Tree => assert!(back < 31, "a turn goes elsewhere under {kind:?}: {back}"),
        }
    }
}

#[test]
fn a_long_conversation_goes_back_to_its_worker_under_the_hash_settings() {
    use crate::document::{
        routing_settings::{PolicySettings, RoutingSettings},
        spec::IndexKind,
    };
    for threshold in [None, Some(0.9)] {
        let mut policy = PolicySettings::of_label("cache_aware").expect("a policy of that name");
        let PolicySettings::CacheAware {
            cache_index,
            cache_boundaries,
            cache_threshold,
            ..
        } = &mut policy
        else {
            panic!("the cache-aware settings");
        };
        *cache_index = IndexKind::Hash;
        *cache_boundaries = vec![800, 1_000];
        if let Some(threshold) = threshold {
            *cache_threshold = threshold;
        }
        let settings = RoutingSettings {
            policy,
            ..RoutingSettings::default()
        };
        let mut document = settings.policy_document().expect("the settings translate");
        document.generation = 1;
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let engine = InProcess::new(spec);
        let members = PublishedList::new(pool(8));
        let sent = |tokens: &[u32], seed: u64| {
            let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
            let mut asked = request();
            asked.facts.seed = seed;
            hashes.write_to(&mut asked.facts);
            let decision = decided(&engine, &Asks::of(asked, Some(&members))).decision;
            let pick = decision.pick().expect("a pick");
            pick.targets.first().expect("a target").position
        };
        let mut said: Vec<u32> = (0..4_096).collect();
        let first = sent(&said, 0);
        let mut back = 0;
        for turn in 1..32 {
            said.extend(turn * 1_000_000..turn * 1_000_000 + 16);
            back += u32::from(sent(&said, u64::from(turn)) == first);
        }
        assert_eq!(back, 31, "the turns that went back at {threshold:?}");
    }
}

#[test]
fn a_long_conversation_of_text_goes_back_to_its_worker_by_the_string_tree() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    document.view.max_block_hashes = 256;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let (engine, tree) = lending_text(spec);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |text: &str, seed: u64| {
        let hashes = engine.prompt_hashes(MODEL, None, Some(text), HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = seed;
        hashes.write_to(&mut asked.facts);
        let asks = Asks {
            text: Some(text),
            ..Asks::of(asked, Some(&members))
        };
        let decided = decided(&engine, &asks);
        let entries = (asks.worded.get(), asks.keyed.get());
        assert_eq!(entries, (1, 0), "the text entry is asked for once");
        let pick = decided.decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let mut said = "a system prompt of some length. ".repeat(2_000);
    let first = sent(&said, 0);
    for turn in 1..32_u64 {
        said.push_str(&format!("turn {turn:059}"));
        assert_eq!(sent(&said, turn), first, "turn {turn}");
    }
    let moved = (0..32).any(|seed| {
        for worker in list.iter() {
            tree.remove_tenant_all(&TenantId::from(worker.url()));
        }
        sent(&said, seed) != first
    });
    assert!(moved, "a worker out of the tree holds no prompt");
}

#[test]
fn a_conversation_stays_with_its_worker_beside_a_new_one_where_no_cache_event_came() {
    use crate::document::routing_settings::{PolicySettings, RoutingSettings};
    // A window of one second, so that seven workers are older than it within the case's own time.
    let settings = RoutingSettings {
        policy: PolicySettings::of_label("cache_aware").expect("a policy of that name"),
        worker_warmup_secs: 1,
        ..RoutingSettings::default()
    };
    let mut document = settings.policy_document().expect("the settings translate");
    document.generation = 1;
    let keyed = keyed_by_block(document);
    let spec = AppliedSpec::validate(&keyed).expect("the document validates");
    let engine = InProcess::new(spec);
    let sent = |members: &PublishedList, tokens: &[u32], seed: u64| {
        let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = seed;
        hashes.write_to(&mut asked.facts);
        let decision = decided(&engine, &Asks::of(asked, Some(members))).decision;
        let pick = decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let mut list: Vec<Arc<dyn Worker>> = (0..7)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
        .collect();
    std::thread::sleep(Duration::from_millis(1_100));
    let older = PublishedList::new(Arc::from(list.clone()));
    let mut said: Vec<u32> = (0..4_096).collect();
    let first = sent(&older, &said, 0);
    list.push(ready_worker("http://worker-7:8000", MODEL));
    let members = PublishedList::new(Arc::from(list));
    let mut back = 0;
    for turn in 1..32 {
        said.extend(turn * 1_000_000..turn * 1_000_000 + 16);
        back += u32::from(sent(&members, &said, u64::from(turn)) == first);
    }
    assert_eq!(
        back, 31,
        "the turns that went back beside a worker admitted now"
    );
}

/// The word, the worker the lease booked (the target at a dispatch) and the lease's target index;
/// a membership word states 0, a leave of other models one bit a model it names:
/// 1 for the cases' model, 2 for `model-b`, 4 for `model-c`, 128 for any other.
pub(in crate::engine::in_process) type Heard = Arc<Mutex<Vec<(&'static str, WorkerId, u8)>>>;

#[derive(Debug)]
struct Hears {
    heard: Heard,
    panics: bool,
    alone: bool,
    takes: EventSet,
}

impl Lifecycle for Hears {
    fn hears(&self) -> EventSet {
        self.takes
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        let heard = ("issued", lease.booked, lease.target_index);
        self.heard.lock().push(heard);
    }

    fn on_dispatched(&self, lease: &Lease, target: &Target, _: Side, _: u32) {
        let heard = ("dispatched", target.id, lease.target_index);
        self.heard.lock().push(heard);
    }

    fn on_completed(&self, lease: &Lease, _: &Outcome) {
        let heard = ("completed", lease.booked, lease.target_index);
        self.heard.lock().push(heard);
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        let heard = ("released", lease.booked, lease.target_index);
        self.heard.lock().push(heard);
    }

    fn on_membership(&self, change: &Membership<'_>) {
        assert!(!self.panics, "this picker panics");
        let heard = match *change {
            Membership::Added(id) => ("joined", id, 0),
            Membership::Removed(id) => ("left", id, 0),
            Membership::Left { id, models } if models == [MODEL] => ("left a model", id, 0),
            Membership::Left { id, models } => {
                let bit = |model: &String| match model.as_str() {
                    MODEL => 1,
                    "model-b" => 2,
                    "model-c" => 4,
                    _ => 128,
                };
                let named = models.iter().map(bit).fold(0, |named, bit| named | bit);
                ("left models", id, named)
            }
            Membership::Snapshot(ids) => {
                let standing = ids.iter().map(|&id| ("standing", id, 0));
                self.heard.lock().extend(standing);
                return;
            }
            _ => return,
        };
        self.heard.lock().push(heard);
    }
}

impl Picker for Hears {
    fn name(&self) -> &'static str {
        "hears"
    }

    // A picker that places by itself refuses by no report.
    fn refuses_by_reports(&self) -> bool {
        !self.alone
    }

    fn picks_alone(&self) -> bool {
        self.alone
    }

    fn pick_alone(
        &self,
        pool: &PoolWord<'_>,
        keep: &mut dyn FnMut(usize) -> bool,
    ) -> Option<usize> {
        let turn = pool.word.fetch_add(1, Ordering::Relaxed) as usize % pool.rows.max(1);
        keep(turn).then_some(turn)
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        assert!(!self.panics, "this picker panics");
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

pub(in crate::engine::in_process) fn hearing(panics: bool) -> (InProcess, Heard) {
    hearing_as(panics, false, EventSet::LEASE)
}

pub(in crate::engine::in_process) fn hearing_spec() -> (AppliedSpec, Heard) {
    hearing_spec_as(false, false, EventSet::LEASE)
}

pub(in crate::engine::in_process) fn hearing_spec_at(number: u64) -> (AppliedSpec, Heard) {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let spec = spec_picked_by_at(number, "hears", move || {
        Box::new(Hears {
            heard: Arc::clone(&kept),
            panics: false,
            alone: false,
            takes: EventSet::LEASE,
        })
    });
    (spec, heard)
}

pub(in crate::engine::in_process) fn hearing_stages() -> (StageRegistry, Arc<Mutex<Vec<Heard>>>) {
    let built = Arc::new(Mutex::new(Vec::new()));
    let lists = Arc::clone(&built);
    let make = move || -> Box<dyn Picker> {
        let heard = Heard::default();
        lists.lock().push(Arc::clone(&heard));
        Box::new(Hears {
            heard,
            panics: false,
            alone: false,
            takes: EventSet::LEASE,
        })
    };
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("hears", make);
    added.expect("a free name");
    // The registration built one picker, to ask its name.
    built.lock().clear();
    (stages, built)
}

fn hearing_as(panics: bool, alone: bool, takes: EventSet) -> (InProcess, Heard) {
    let (spec, heard) = hearing_spec_as(panics, alone, takes);
    (InProcess::new(spec), heard)
}

fn hearing_spec_as(panics: bool, alone: bool, takes: EventSet) -> (AppliedSpec, Heard) {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let spec = spec_picked_by("hears", move || {
        Box::new(Hears {
            heard: Arc::clone(&kept),
            panics,
            alone,
            takes,
        })
    });
    (spec, heard)
}

fn picked_by(
    name: &'static str,
    make: impl Fn() -> Box<dyn Picker> + Send + Sync + 'static,
) -> InProcess {
    InProcess::new(spec_picked_by(name, make))
}

fn spec_picked_by(
    name: &'static str,
    make: impl Fn() -> Box<dyn Picker> + Send + Sync + 'static,
) -> AppliedSpec {
    spec_picked_by_at(1, name, make)
}

fn spec_picked_by_at(
    number: u64,
    name: &'static str,
    make: impl Fn() -> Box<dyn Picker> + Send + Sync + 'static,
) -> AppliedSpec {
    let mut stages = StageRegistry::builtin();
    let added = stages.picker(name, make);
    added.expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = number;
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = name.into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    spec.expect("the stages hold the picker")
}

fn served(engine: &InProcess, asks: &Asks<'_>, now: Instant) -> Target {
    let mut guard =
        DecisionGuard::decide_under(engine, GatewayId::LOCAL, asks, now).expect("a decision");
    let target = guard.take(0).expect("the first target");
    guard.dispatched(now);
    let outcome = Outcome {
        side: Side::Single,
        served: target.id,
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    };
    guard.completed(&outcome, now);
    target
}

#[test]
fn a_demand_for_a_model_no_member_serves_is_shed_under_no_stage() {
    let engine = preset("random");
    let members = PublishedList::with_facts(pool(1), |_| FixedFacts {
        vision: true,
        ..FixedFacts::default()
    });
    let mut asked = request();
    asked.constraints.demands.vision = true;
    let listed = decided(&engine, &Asks::of(asked, Some(&members)));
    assert!(
        listed.decision.pick().is_some(),
        "the listed model takes images"
    );

    asked.facts.model = "a-model-nobody-serves";
    let absent = decided(&engine, &Asks::of(asked, None)).decision;
    let Decision::Shed(shed) = absent else {
        panic!("expected a shed for the absent model, got {absent:?}");
    };
    assert_eq!(
        (shed.reason, shed.emptied_by),
        (ShedReason::NoEndpoints, "none")
    );
}

#[test]
fn a_vision_demand_skips_the_blind_holder_of_the_first_block() {
    let engine = InProcess::new(keyed_cache_aware(1));
    let list = pool(2);
    let (blind, sighted) = (&list[0], &list[1]);
    let members = PublishedList::with_facts(Arc::clone(&list), |worker| FixedFacts {
        vision: Arc::ptr_eq(worker, sighted),
        ..FixedFacts::default()
    });

    let mut prompt = request();
    prompt.facts.block_hashes = &[17];
    let mut to_blind = prompt;
    to_blind.constraints.places = Some(&[0]);
    let mut vision = prompt;
    vision.constraints.demands.vision = true;

    for (asked, expected, step) in [
        (to_blind, blind, "first placement"),
        (prompt, blind, "unrestricted repeat"),
        (vision, sighted, "vision request"),
    ] {
        let outcome = decided(&engine, &Asks::of(asked, Some(&members)));
        let pick = outcome.decision.pick().expect("a pick");
        let first = pick.targets.first().expect("a target");
        assert_eq!(first.id, worker_id(expected.as_ref()), "{step}");
    }
}

#[test]
fn a_stage_is_asked_what_it_needs_at_the_build_alone() {
    use std::sync::atomic::AtomicBool;

    use crate::{
        document::spec::Needs,
        engine::{framework::DecisionScope, view::PoolFacts},
    };

    #[derive(Debug)]
    struct BuildNeeds(Arc<AtomicBool>);

    impl Lifecycle for BuildNeeds {}

    impl DecisionScope for BuildNeeds {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

        fn close(&self) {}
    }

    impl Picker for BuildNeeds {
        fn name(&self) -> &'static str {
            "build-needs"
        }

        fn needs(&self) -> Needs {
            assert!(!self.0.load(Ordering::Relaxed), "needs ran after the build");
            Needs {
                active_sessions: true,
                ..Needs::default()
            }
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(self)
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            Random.pick(facts, candidates, kept, scores, band, out);
        }
    }

    let armed = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&armed);
    let engine = picked_by("build-needs", move || {
        Box::new(BuildNeeds(Arc::clone(&flag)))
    });
    armed.store(true, Ordering::Relaxed);

    let members = PublishedList::new(pool(3));
    for id in [b"r-1", b"r-2"] {
        let asks = Asks::of(Request { id, ..request() }, Some(&members));
        assert!(decided(&engine, &asks).decision.pick().is_some());
    }
    assert_eq!(engine.faults(), 0);
    assert!(
        engine.spec().needs().active_sessions,
        "the build recorded the picker's declared need"
    );
}

#[test]
fn a_conversation_stays_with_its_worker_beside_a_new_one_under_the_hash_settings() {
    use crate::document::{
        routing_settings::{PolicySettings, RoutingSettings},
        spec::IndexKind,
    };
    let mut policy = PolicySettings::of_label("cache_aware").expect("a policy of that name");
    let PolicySettings::CacheAware {
        cache_index,
        cache_boundaries,
        ..
    } = &mut policy
    else {
        panic!("the cache-aware settings");
    };
    *cache_index = IndexKind::Hash;
    *cache_boundaries = vec![800, 1_000];
    let settings = RoutingSettings {
        policy,
        worker_warmup_secs: 1,
        ..RoutingSettings::default()
    };
    let mut document = settings.policy_document().expect("the settings translate");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(spec);
    let sent = |members: &PublishedList, tokens: &[u32], seed: u64| {
        let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = seed;
        hashes.write_to(&mut asked.facts);
        let decision = decided(&engine, &Asks::of(asked, Some(members))).decision;
        let pick = decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let mut list: Vec<Arc<dyn Worker>> = (0..7)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
        .collect();
    std::thread::sleep(Duration::from_millis(1_100));
    let older = PublishedList::new(Arc::from(list.clone()));
    let mut said: Vec<u32> = (0..4_096).collect();
    let first = sent(&older, &said, 0);
    list.push(ready_worker("http://worker-7:8000", MODEL));
    let members = PublishedList::new(Arc::from(list));
    let mut back = 0;
    for turn in 1..32 {
        said.extend(turn * 1_000_000..turn * 1_000_000 + 16);
        back += u32::from(sent(&members, &said, u64::from(turn)) == first);
    }
    assert_eq!(
        back, 31,
        "the turns that went back beside a worker admitted now"
    );
}
