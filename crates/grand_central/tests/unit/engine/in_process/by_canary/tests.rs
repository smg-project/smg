use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::identity::basic::Worker;

use super::super::{
    single::tests::{answered, decided, pool, request, Asks, MODEL},
    with_shadow::tests::{Heard, Rule, Takes},
};
use crate::{
    document::spec::{
        AffinitySource, AppliedSpec, Assignment, CanarySpec, ConsistentHashParams, Needs,
        PolicySpec, PrefixAffinityParams, ProfileSpec, ScoreStage, SpecError, WarmupSliceParams,
    },
    engine::{
        decision::{Decision, ShadowKind},
        decision_engine::{Decided, Decides, DecisionEngine, Request},
        framework::{AloneAsks, DecisionScope, Filter, InTheWay, Picker, Place},
        in_process::{
            lists::PublishedList,
            overlap::{CacheIndex, CacheIndexes},
            InProcess,
        },
        prompt_hashes::HashSeeds,
        view::{Candidate, Constraints, Header, Identity, Phase, PoolFacts, RequestFacts},
    },
    stages::registry::StageRegistry,
    store::GatewayId,
    tracking::{
        lease::{Outcome, Side, TransportClass},
        DecisionGuard,
    },
    Draw,
};

mod across_specs;
mod own_rows;

/// The place of the binding's own profile among the document's, which orders its profiles by name.
const LIVE: u16 = 0;
const NEXT: u16 = 1;

fn document(percent: u8, rest: &str) -> PolicySpec {
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "view": {{ "headers": ["x-session-id"], "routing_key": {{ "sources": [{{ "header": "x-session-id" }}] }} }},
          "profiles": {{
            "live": {{ "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "round-robin" }},
            "next": {{ "filter": ["healthy", "not-overloaded", "not-tried"], "score": ["least-requests"], "pick": "best" }}
          }},
          "sessions": {{ "sticky": {{}} }},
          "bindings": [
            {{ "match": {{ "model": "*" }}, "profile": "live",
               "canary": {{ "profile": "next", "percent": {percent} }}{rest} }}
          ]
        }}"#
    );
    let mut document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
    document.generation = 1;
    document
}

fn engine(percent: u8, rest: &str) -> InProcess {
    let spec = AppliedSpec::validate(&document(percent, rest));
    InProcess::new(spec.expect("the document validates"))
}

fn list() -> Arc<[Arc<dyn Worker>]> {
    let list = pool(4);
    for worker in &list[..3] {
        (0..5).for_each(|_| worker.increment_load());
    }
    list
}

const IDLE: u32 = 3;

fn stated<'a>(seed: u64, key: Option<&'a str>) -> Request<'a> {
    let mut request = request();
    request.facts.seed = seed;
    request.facts.session_key = key.map_or(Identity::NONE, Identity::plain);
    request
}

fn whole(engine: &InProcess, members: &PublishedList, request: Request<'_>) -> Decision {
    decided(engine, &Asks::of(request, Some(members))).decision
}

fn first(decision: &Decision) -> u32 {
    let pick = decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position
}

fn drawn(opened: u64, percent: u8) -> bool {
    Draw::for_stage(opened, "canary").next_u64() % 100 < u64::from(percent)
}

#[test]
fn a_canary_decides_the_seeds_its_draw_takes() {
    let engine = engine(20, "");
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let (mut taken, mut turned) = (0, [0_u32; 4]);
    for seed in 0..1_000 {
        let decision = whole(&engine, &members, stated(seed, None));
        let canary = drawn(seed, 20);
        let under = if canary { NEXT } else { LIVE };
        assert_eq!(decision.trace().made_under(), Some(under), "seed {seed}");
        assert_eq!(decision.trace().seed, seed);
        if canary {
            assert_eq!(first(&decision), IDLE, "seed {seed}");
            assert!(!decision.trace().drew_first(), "seed {seed}");
            taken += 1;
        } else {
            assert!(decision.trace().drew_first(), "seed {seed}");
            turned[first(&decision) as usize] += 1;
        }
        let again = whole(&engine, &members, stated(seed, None));
        assert_eq!(again.trace().made_under(), Some(under), "seed {seed} again");
        if !canary {
            turned[first(&again) as usize] += 1;
        }
    }
    assert!(
        (150..=250).contains(&taken),
        "{taken} of 1000 at a share of 20"
    );
    assert!(turned.iter().all(|&turns| turns > 0), "{turned:?}");
}

#[test]
fn a_session_key_stays_on_one_side_at_every_seed() {
    let engine = engine(20, "");
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let mut taken = 0;
    for session in 0..400 {
        let key = format!("session-{session}");
        let canary = drawn(Identity::plain(&key).hash, 20);
        let under = if canary { NEXT } else { LIVE };
        for seed in 0..5 {
            let decision = whole(&engine, &members, stated(seed, Some(&key)));
            assert_eq!(
                decision.trace().made_under(),
                Some(under),
                "{key} seed {seed}"
            );
        }
        taken += u32::from(canary);
    }
    assert!(
        (50..=110).contains(&taken),
        "{taken} of 400 keys at a share of 20"
    );
}

#[test]
fn a_raised_share_keeps_what_the_canary_decided() {
    let (small, large) = (engine(10, ""), engine(30, ""));
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let under = |engine: &InProcess, seed: u64, key: Option<&str>| {
        whole(engine, &members, stated(seed, key))
            .trace()
            .made_under()
    };
    let (mut before, mut after) = (0, 0);
    for seed in 0..500 {
        let key = format!("session-{seed}");
        for key in [None, Some(key.as_str())] {
            let (at_ten, at_thirty) = (under(&small, seed, key), under(&large, seed, key));
            assert!(
                at_ten != Some(NEXT) || at_thirty == Some(NEXT),
                "seed {seed} {key:?}"
            );
            before += u32::from(at_ten == Some(NEXT));
            after += u32::from(at_thirty == Some(NEXT));
        }
    }
    assert!(before < after, "{before} at ten, {after} at thirty");
}

#[test]
fn a_canary_binding_takes_the_whole_decision_for_every_request() {
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let all = engine(100, "");
    for seed in 0..50 {
        let decision = whole(&all, &members, stated(seed, None));
        assert_eq!(decision.trace().made_under(), Some(NEXT));
        assert_eq!(first(&decision), IDLE);
    }
    let few = AppliedSpec::validate(&document(1, "")).expect("the document validates");
    let place = few.engine().place_for(MODEL, Phase::Single);
    assert!(
        matches!(
            place,
            Place::NotAlone {
                profile: "live",
                in_the_way: InTheWay::Canary
            }
        ),
        "{place:?}"
    );
    let few = InProcess::new(few);
    for seed in 0..50 {
        let asks = Asks::of(stated(seed, None), Some(&members));
        assert!(
            matches!(answered(&few, &asks), Decided::Whole(..)),
            "seed {seed}"
        );
    }
    let mut plain = document(1, "");
    plain.bindings[0].canary = None;
    let plain = AppliedSpec::validate(&plain).expect("the document validates");
    assert!(matches!(
        plain.engine().place_for(MODEL, Phase::Single),
        Place::Alone(_)
    ));
    let plain = InProcess::new(plain);
    let asks = Asks::of(stated(7, None), Some(&members));
    assert!(matches!(answered(&plain, &asks), Decided::Alone(_)));
}

fn served(engine: &InProcess, members: &PublishedList, request: Request<'_>) -> (Option<u16>, u32) {
    let asks = Asks::of(request, Some(members));
    let now = Instant::now();
    let mut guard =
        DecisionGuard::decide_under(engine, GatewayId::LOCAL, &asks, now).expect("a decision");
    let under = guard.decision().trace().made_under();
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
    (under, target.position)
}

#[test]
fn a_canarys_decision_is_issued_and_its_key_is_pinned() {
    let rule = r#", "sessions": "sticky""#;
    let engine = engine(50, rule);
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let key_on = |canary: bool| {
        let keys = (0..).map(|at| format!("session-{at}"));
        let mut keys = keys.filter(|key| drawn(Identity::plain(key).hash, 50) == canary);
        keys.next().expect("a key on that side")
    };
    let sent = |key: &str, seed: u64| served(&engine, &members, stated(seed, Some(key)));
    let (canary, live) = (key_on(true), key_on(false));
    assert_eq!(sent(&canary, 1), (Some(NEXT), IDLE));
    let (under, pinned) = sent(&live, 1);
    assert_eq!(under, Some(LIVE));
    // The idle worker turns the busiest: a key the canary placed goes back to it while the pin
    // stands, as under the binding's own decision, and a new key of the canary's leaves it.
    (0..50).for_each(|_| list[IDLE as usize].increment_load());
    for seed in 2..8 {
        assert_eq!(sent(&canary, seed), (Some(NEXT), IDLE), "seed {seed}");
        assert_eq!(sent(&live, seed), (Some(LIVE), pinned), "seed {seed}");
    }
    let fresh = (0..)
        .map(|at| format!("later-{at}"))
        .find(|key| drawn(Identity::plain(key).hash, 50))
        .expect("a key of the canary's");
    let (under, place) = sent(&fresh, 9);
    assert_eq!(under, Some(NEXT));
    assert_ne!(place, IDLE, "the canary's profile reads the load");
}

#[test]
fn a_canary_that_reads_no_affinity_decides_without_the_bindings_named_rows() {
    let counts: [Arc<AtomicU64>; 4] = Default::default();
    let heard = Heard::default();
    let mut stages = StageRegistry::builtin();
    for (at, name) in [(0, "takes-live"), (2, "takes-next")] {
        let (asked, named) = (Arc::clone(&counts[at]), Arc::clone(&counts[at + 1]));
        let heard = Arc::clone(&heard);
        let added = stages.picker(name, move || -> Box<dyn Picker> {
            Box::new(Takes {
                name,
                rule: Rule::Place(0),
                asked: Arc::clone(&asked),
                named: Arc::clone(&named),
                heard: Arc::clone(&heard),
            })
        });
        added.expect("a free name");
    }
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let own = document.profiles.get_mut("cache_aware");
    own.expect("the preset's profile").pick = "takes-live".into();
    let random = PolicySpec::preset("random").expect("a built-in preset");
    let mut next = random.profiles.into_values().next().expect("its profile");
    next.pick = "takes-next".into();
    document.profiles.insert("next".into(), next);
    let canary = serde_json::json!({ "profile": "next", "percent": 50 });
    document.bindings[0].canary = serde_json::from_value(canary).ok();
    document.generation = 1;
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the document validates"));

    let members = PublishedList::new(pool(4));
    let tokens: Vec<u32> = (0..1_024).collect();
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    let mut taken = 0;
    for seed in 0..64 {
        let mut asked = stated(seed, None);
        hashes.write_to(&mut asked.facts);
        let decision = whole(&engine, &members, asked);
        let under = decision.trace().made_under();
        assert_eq!(under == Some(NEXT), drawn(seed, 50), "seed {seed}");
        taken += u64::from(under == Some(NEXT));
    }
    assert!((1..64).contains(&taken), "{taken} of 64 at a share of 50");
    let load = |count: &Arc<AtomicU64>| count.load(Ordering::Relaxed);
    let [live, live_named, next, next_named] = counts.each_ref().map(load);
    assert_eq!((live, next), (64 - taken, taken));
    assert_eq!(live_named, live, "the binding's own profile reads its rows");
    assert_eq!(next_named, 0, "the canary's profile is handed no named row");
}

#[test]
fn a_canary_takes_the_one_pick_of_a_request_with_no_key_away() {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let rule = document.rule_mut(0);
    rule.expect("the stock rule").assignment = Assignment::Random;
    let alone = |document: &PolicySpec| {
        let spec = AppliedSpec::validate(document).expect("the document validates");
        spec.engine().alone_for(MODEL, Phase::Single)
    };
    assert!(matches!(alone(&document), Some((_, AloneAsks::SessionKey))));
    let twin = document.profiles.values().next().expect("its profile");
    let twin = twin.clone();
    document.profiles.insert("next".into(), twin);
    let canary = serde_json::json!({ "profile": "next", "percent": 5 });
    document.bindings[0].canary = serde_json::from_value(canary).ok();
    assert!(alone(&document).is_none());
}

#[derive(Default)]
struct NoIndex(AtomicU64);

impl CacheIndexes for NoIndex {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }
}

#[test]
fn a_canarys_lookup_reads_its_lists_table_again_a_second_later() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let twin = document.profiles["cache_aware"].clone();
    document.profiles.insert("next".into(), twin);
    let canary = serde_json::json!({ "profile": "next", "percent": 100 });
    document.bindings[0].canary = serde_json::from_value(canary).ok();
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(spec);
    let host = Arc::new(NoIndex::default());
    let indexes = Arc::clone(&host) as Arc<dyn CacheIndexes>;
    engine.affinity().set_indexes(indexes);

    let members = PublishedList::new(pool(4));
    let tokens: Vec<u32> = (0..1_024).collect();
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    let began = Instant::now();
    let reads_at = |later: Duration| {
        let mut asked = stated(7, None);
        hashes.write_to(&mut asked.facts);
        let asks = Asks::of(asked, Some(&members));
        let answer = engine.decide_under(GatewayId::LOCAL, &asks, began + later);
        let (decided, _) = answer
            .expect("an answer")
            .whole()
            .expect("a whole decision");
        assert_eq!(decided.decision.trace().made_under(), Some(NEXT));
        host.0.load(Ordering::Relaxed)
    };
    // The first canary decision past the second reads the list again. A lookup dated at no instant
    // would keep its first table for good.
    assert_eq!(reads_at(Duration::ZERO), 1);
    assert_eq!(reads_at(Duration::from_millis(900)), 1);
    assert_eq!(reads_at(Duration::from_millis(1_900)), 2);
}

#[test]
fn a_kept_canary_decisions_record_names_the_canary_profile_and_its_stages() {
    let mut document = document(50, "");
    document.explain.sample = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(spec);
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let names = |canary: bool| {
        let mut seeds = (0..).filter(|&seed| drawn(seed, 50) == canary);
        let seed = seeds.next().expect("a seed on that side");
        let decision = whole(&engine, &members, stated(seed, None));
        let record = engine.explained(b"request").expect("the decision is kept");
        assert_eq!(record.decision, decision);
        let names = record.names(engine.spec().engine());
        names.expect("the standing names")
    };
    let next = names(true);
    assert_eq!(next.plan, "single");
    assert_eq!(
        (next.profile.as_str(), next.picker.as_str()),
        ("next", "best")
    );
    assert_eq!(next.filters, ["healthy", "not-overloaded", "not-tried"]);
    assert_eq!(next.scorers, ["least-requests"]);
    let live = names(false);
    assert_eq!(
        (live.profile.as_str(), live.picker.as_str()),
        ("live", "round-robin")
    );
    assert_eq!(live.filters, next.filters);
    assert!(live.scorers.is_empty());
}

#[test]
fn a_shadow_beside_a_canary_is_asked_for_the_requests_the_canary_leaves() {
    let mut document = document(50, r#", "compare": "twin""#);
    let twin = document.profiles["next"].clone();
    document.profiles.insert("twin".into(), twin);
    document.explain.sample = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(spec);
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let counted = || engine.shadow_kinds(0).iter().sum::<u64>();
    let (mut taken, mut left) = (0, 0);
    for seed in 0..200 {
        let before = counted();
        let decision = whole(&engine, &members, stated(seed, None));
        let record = engine.explained(b"request").expect("the decision is kept");
        assert_eq!(record.decision, decision, "seed {seed}");
        if drawn(seed, 50) {
            assert_eq!(decision.trace().made_under(), Some(NEXT), "seed {seed}");
            assert_eq!(counted(), before, "seed {seed}: a kind moved");
            assert_eq!(record.shadow, None, "seed {seed}");
            taken += 1;
        } else {
            assert_eq!(decision.trace().made_under(), Some(LIVE), "seed {seed}");
            assert_eq!(counted(), before + 1, "seed {seed}: no kind moved");
            let agrees = first(&decision) == IDLE;
            let said = if agrees {
                ShadowKind::Agreed
            } else {
                ShadowKind::OtherTarget
            };
            assert_eq!(record.shadow, Some(said), "seed {seed}");
            left += 1;
        }
    }
    assert!(taken > 0 && left > 0, "{taken} taken, {left} left");
    assert_eq!(counted(), left, "the kinds add up to the requests left");
}

#[test]
fn a_bindings_needs_hold_its_own_its_shadows_and_its_canarys() {
    let preset = |name: &str| PolicySpec::preset(name).expect("a built-in preset");
    let needs = |name: &str| {
        let spec = AppliedSpec::validate(&preset(name)).expect("the preset validates");
        spec.engine().needs_for(MODEL, Phase::Single)
    };
    let (own, shadows, canarys) = (needs("round_robin"), needs("least_load"), needs("bucket"));
    let all = own.or(shadows).or(canarys);
    assert!(all != own.or(shadows) && all != own.or(canarys));

    let mut document = preset("round_robin");
    document.view = preset("bucket").view;
    for name in ["least_load", "bucket"] {
        document.profiles.extend(preset(name).profiles);
    }
    let binding = &mut document.bindings[0];
    binding.compare = serde_json::from_value(serde_json::json!("least_load")).ok();
    let share = serde_json::json!({ "profile": "bucket", "percent": 5 });
    binding.canary = serde_json::from_value(share).ok();
    assert!(binding.compare.is_some() && binding.canary.is_some());
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = spec.engine();
    assert_eq!(engine.needs_for(MODEL, Phase::Single), all);
    assert_eq!(engine.needs_for_phase(Phase::Single), all);
    let rows = engine.needs_rows();
    let row = rows.iter().find(|(_, phase, _)| *phase == Phase::Single);
    assert_eq!(row.map(|(_, _, needs)| *needs), Some(all));
}

#[test]
fn a_canary_its_profile_cannot_decide_for_is_refused_by_its_path() {
    let refused_in = |catalog: &StageRegistry, live: &str, canary: &str, depth: Option<u32>| {
        let mut document = PolicySpec::preset(live).expect("a built-in preset");
        let other = PolicySpec::preset(canary).expect("a built-in preset");
        document.view = other.view.clone();
        document.index = other.index.clone();
        let (_, mut profile) = other.profiles.into_iter().next().expect("its profile");
        if let Some(depth) = depth {
            profile.score[0] = ScoreStage::ConsistentHash(ConsistentHashParams {
                prefix_tokens: Some(depth),
                ..ConsistentHashParams::default()
            })
            .into();
        }
        let binding = serde_json::json!({ "profile": "zz-next", "percent": 5 });
        document.profiles.insert("zz-next".into(), profile);
        document.bindings[0].canary = serde_json::from_value(binding).ok();
        document.generation = 1;
        match AppliedSpec::validate_in(&document, catalog, &[]) {
            Err(SpecError::NotInBuild { path, what }) => Some((path, what)),
            Ok(_) => None,
            Err(other) => panic!("refused as {other:?}"),
        }
    };
    let stock = StageRegistry::builtin();
    let refused = |live: &str, canary: &str| refused_in(&stock, live, canary, None);
    let path = || "bindings[0].canary.profile".to_owned();
    assert_eq!(refused("least_load", "cache_aware"), None);
    assert_eq!(refused("round_robin", "cache_aware"), None);
    assert_eq!(refused("random", "cache_aware"), None);
    assert_eq!(refused("cache_aware", "least_load"), None);
    assert_eq!(refused("consistent_hashing", "least_load"), None);
    assert_eq!(refused("round_robin", "power_of_two"), None);

    let lender = StageRegistry::builtin().lending_rings();
    let by_calls = StageRegistry::builtin()
        .lending_rings()
        .asking_by_placing_calls();
    let apart = Some((
        path(),
        "a canary profile that reads a hash ring by a place of its own",
    ));
    for (live, canary, depth) in [
        ("least_load", "consistent_hashing", None),
        ("least_load", "prefix_hash", None),
        ("consistent_hashing", "prefix_hash", None),
        ("prefix_hash", "consistent_hashing", None),
        ("prefix_hash", "prefix_hash", Some(16)),
    ] {
        let shape = format!("{canary} behind {live}, {depth:?}");
        assert_eq!(refused_in(&stock, live, canary, depth), None, "{shape}");
        assert_eq!(refused_in(&by_calls, live, canary, depth), None, "{shape}");
        assert_eq!(refused_in(&lender, live, canary, depth), apart, "{shape}");
    }
    for catalog in [&stock, &by_calls, &lender] {
        assert_eq!(
            refused_in(catalog, "prefix_hash", "prefix_hash", None),
            None
        );
    }
}

#[test]
fn the_spec_in_force_says_what_a_canarys_request_reads() {
    let said = |document: &PolicySpec| {
        let spec = AppliedSpec::validate(document).expect("the document validates");
        let engine = spec.engine();
        let rows = engine.needs_rows();
        let row = rows.iter().find(|row| row.1 == Phase::Single);
        let answers = [
            engine.needs_for(MODEL, Phase::Single),
            engine.needs_for_phase(Phase::Single),
            row.map(|row| row.2).unwrap_or_default(),
        ];
        let needs = |at: u16| engine.profiles()[usize::from(at)].needs();
        (answers, needs(LIVE), needs(NEXT))
    };
    let mut document = document(5, "");
    let reads = PolicySpec::preset("least_load").expect("a built-in preset");
    let reads = reads.profiles.into_values().next().expect("its profile");
    document.profiles.insert("next".into(), reads);
    let (answers, live, next) = said(&document);
    let both = live.or(next);
    assert!(next.loads && !live.loads, "{next:?} beside {live:?}");
    assert_eq!(
        answers, [both; 3],
        "the canary's profile beside the binding's own"
    );

    document.bindings[0].canary = None;
    let (answers, live, _) = said(&document);
    assert_eq!(answers, [live; 3], "the binding's own profile alone");
}

fn document_by(form: &str, rest: &str) -> PolicySpec {
    let mut document = document(1, rest);
    document.view.headers.push("x-canary".to_owned());
    let canary = format!(r#"{{ "profile": "next", {form} }}"#);
    let canary: CanarySpec = serde_json::from_str(&canary).expect("a canary");
    for tenant in &canary.tenants {
        document.tenants.entry(tenant.clone()).or_default();
    }
    document.bindings[0].canary = Some(canary);
    document
}

fn stating_tenants(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin().stating_tenants();
    AppliedSpec::validate_in(document, &catalog, &[]).expect("the document validates")
}

const HEADER_AT: u8 = 1;

const PRESENT: &str = r#""header": { "name": "x-canary" }"#;

#[test]
fn a_canary_by_tenants_decides_the_requests_of_its_tenants() {
    let document = document_by(r#""tenants": ["gold", "pilot"]"#, "");
    let engine = InProcess::new(stating_tenants(&document));
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let under = |tenant: Identity<'_>, seed: u64, key: Option<&str>| {
        let mut request = stated(seed, key);
        request.facts.tenant = tenant;
        whole(&engine, &members, request).trace().made_under()
    };
    let gold = Identity::hashed(Identity::plain("gold").hash);
    for seed in 0..50 {
        let session = format!("session-{seed}");
        for key in [None, Some(session.as_str())] {
            let of = |id| under(Identity::plain(id), seed, key);
            assert_eq!(of("gold"), Some(NEXT), "seed {seed}");
            assert_eq!(of("pilot"), Some(NEXT), "seed {seed}");
            assert_eq!(of("silver"), Some(LIVE), "seed {seed}");
            assert_eq!(under(gold, seed, key), Some(NEXT), "seed {seed}");
            assert_eq!(under(Identity::NONE, seed, key), Some(LIVE), "seed {seed}");
        }
    }
}

#[test]
fn a_canary_by_a_header_decides_the_requests_that_carry_it() {
    let valued = r#""header": { "name": "x-canary", "values": ["on", "1"] }"#;
    let valued = InProcess::new(stating_tenants(&document_by(valued, "")));
    let present = InProcess::new(stating_tenants(&document_by(PRESENT, "")));
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let under = |engine: &InProcess, headers: &[Header<'static>]| {
        let mut request = stated(7, None);
        request.facts.headers = headers;
        whole(engine, &members, request).trace().made_under()
    };
    let at = |name: u8, value: &'static str| Header { name, value };
    let cases = [
        (vec![at(HEADER_AT, "on")], NEXT, NEXT),
        (vec![at(HEADER_AT, "1")], NEXT, NEXT),
        (vec![at(HEADER_AT, "off")], LIVE, NEXT),
        (vec![at(HEADER_AT, "")], LIVE, NEXT),
        (vec![at(0, "on")], LIVE, LIVE),
        // A header sent twice is read at its first value.
        (vec![at(HEADER_AT, "off"), at(HEADER_AT, "on")], LIVE, NEXT),
        (Vec::new(), LIVE, LIVE),
    ];
    for (headers, by_value, by_presence) in &cases {
        assert_eq!(under(&valued, headers), Some(*by_value), "{headers:?}");
        assert_eq!(under(&present, headers), Some(*by_presence), "{headers:?}");
    }
}

#[test]
fn a_pinned_key_keeps_its_worker_on_either_side_of_the_header() {
    let rule = r#", "sessions": "sticky""#;
    let engine = InProcess::new(stating_tenants(&document_by(PRESENT, rule)));
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let carried = [Header {
        name: HEADER_AT,
        value: "on",
    }];
    let sent = |key: &str, seed: u64, carries: bool| {
        let mut request = stated(seed, Some(key));
        request.facts.headers = if carries { &carried } else { &[] };
        served(&engine, &members, request)
    };
    assert_eq!(sent("session", 1, true), (Some(NEXT), IDLE));
    (0..50).for_each(|_| list[IDLE as usize].increment_load());
    for seed in 2..8 {
        assert_eq!(sent("session", seed, false), (Some(LIVE), IDLE), "{seed}");
        assert_eq!(sent("session", seed, true), (Some(NEXT), IDLE), "{seed}");
    }
    let (under, place) = sent("later", 9, true);
    assert_eq!(under, Some(NEXT));
    assert_ne!(place, IDLE, "the canary's profile reads the load");
}

#[test]
fn a_canary_by_a_header_reads_the_requests_headers() {
    let said = |form: &str| {
        let spec = stating_tenants(&document_by(form, ""));
        let engine = spec.engine();
        let rows = engine.needs_rows();
        let row = rows.iter().find(|row| row.1 == Phase::Single);
        [
            engine.needs_for(MODEL, Phase::Single).headers,
            engine.needs_for_phase(Phase::Single).headers,
            row.is_some_and(|row| row.2.headers),
        ]
    };
    assert_eq!(said(PRESENT), [true; 3]);
    assert_eq!(said(r#""tenants": ["gold"]"#), [false; 3]);
}

#[test]
fn a_shadow_beside_a_canary_by_tenants_sees_the_other_tenants() {
    let mut document = document_by(r#""tenants": ["gold"]"#, r#", "compare": "twin""#);
    let twin = document.profiles["next"].clone();
    document.profiles.insert("twin".into(), twin);
    let engine = InProcess::new(stating_tenants(&document));
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let counted = || engine.shadow_kinds(0).iter().sum::<u64>();
    let under = |tenant: &str, seed: u64| {
        let mut request = stated(seed, None);
        request.facts.tenant = Identity::plain(tenant);
        whole(&engine, &members, request).trace().made_under()
    };
    for seed in 0..40 {
        let before = counted();
        assert_eq!(under("gold", seed), Some(NEXT), "seed {seed}");
        assert_eq!(counted(), before, "seed {seed}: a kind moved");
        assert_eq!(under("silver", seed), Some(LIVE), "seed {seed}");
        assert_eq!(counted(), before + 1, "seed {seed}: no kind moved");
    }
}

const LONG: u32 = 1_000;

fn document_by_size(percent: u8) -> PolicySpec {
    let mut document = document(percent, "");
    let mut short = document.bindings[0].clone();
    short.canary = None;
    let long = &mut document.bindings[0];
    long.matcher.prompt_tokens = serde_json::from_str(&format!(r#"{{"min":{LONG}}}"#)).ok();
    assert!(long.matcher.prompt_tokens.is_some());
    document.bindings.push(short);
    document
}

fn sized<'a>(seed: u64, tokens: u32) -> Request<'a> {
    let mut request = stated(seed, None);
    request.facts.prompt_tokens = tokens;
    request
}

#[test]
fn a_canary_beside_a_request_match_decides_its_own_bindings_requests() {
    let spec = AppliedSpec::validate(&document_by_size(50)).expect("the document validates");
    let engine = InProcess::new(spec);
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let mut taken = 0;
    for seed in 0..400 {
        let long = whole(&engine, &members, sized(seed, LONG));
        let canary = drawn(seed, 50);
        let under = if canary { NEXT } else { LIVE };
        assert_eq!(long.trace().made_under(), Some(under), "seed {seed}");
        assert_eq!(long.trace().drew_first(), !canary, "seed {seed}");
        if canary {
            assert_eq!(first(&long), IDLE, "seed {seed}");
            taken += 1;
        }
        let again = whole(&engine, &members, sized(seed, LONG));
        assert_eq!(again.trace().made_under(), Some(under), "seed {seed} again");
        let short = whole(&engine, &members, sized(seed, LONG - 1));
        assert_eq!(short.trace().made_under(), Some(LIVE), "seed {seed}");
        assert!(short.trace().drew_first(), "seed {seed}");
    }
    assert!(
        (150..=250).contains(&taken),
        "{taken} of 400 at a share of 50"
    );
}

#[test]
fn a_canary_on_the_binding_behind_a_request_match_decides_that_bindings_requests() {
    let mut document = document_by_size(50);
    let canary = document.bindings[0].canary.take();
    document.bindings[1].canary = canary;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(spec);
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let mut taken = 0;
    for seed in 0..400 {
        let short = whole(&engine, &members, sized(seed, LONG - 1));
        let canary = drawn(seed, 50);
        let under = if canary { NEXT } else { LIVE };
        assert_eq!(short.trace().made_under(), Some(under), "seed {seed}");
        taken += u32::from(canary);
        let long = whole(&engine, &members, sized(seed, LONG));
        assert_eq!(long.trace().made_under(), Some(LIVE), "seed {seed}");
        assert!(long.trace().drew_first(), "seed {seed}");
    }
    assert!(
        (150..=250).contains(&taken),
        "{taken} of 400 at a share of 50"
    );
}

#[test]
fn a_canary_by_a_header_beside_a_request_match_asks_its_own_bindings_requests() {
    let mut document = document_by_size(1);
    document.view.headers.push("x-canary".to_owned());
    let canary = format!(r#"{{ "profile": "next", {PRESENT} }}"#);
    document.bindings[0].canary = serde_json::from_str(&canary).ok();
    assert!(document.bindings[0].canary.is_some(), "{canary}");
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(spec);
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let carried = [Header {
        name: HEADER_AT,
        value: "1",
    }];
    let under = |tokens: u32, headers: &[Header<'static>], seed: u64| {
        let mut request = sized(seed, tokens);
        request.facts.headers = headers;
        whole(&engine, &members, request).trace().made_under()
    };
    for seed in 0..40 {
        assert_eq!(under(LONG, &carried, seed), Some(NEXT), "seed {seed}");
        assert_eq!(under(LONG, &[], seed), Some(LIVE), "seed {seed}");
        assert_eq!(under(LONG - 1, &carried, seed), Some(LIVE), "seed {seed}");
        assert_eq!(under(LONG - 1, &[], seed), Some(LIVE), "seed {seed}");
    }
}

#[test]
fn the_needs_of_a_matched_models_requests_hold_its_canarys() {
    let said = |document: &PolicySpec| {
        let spec = AppliedSpec::validate(document).expect("the document validates");
        let engine = spec.engine();
        let rows = engine.needs_rows();
        let rows = rows.iter().filter(|row| row.1 == Phase::Single);
        [
            engine.needs_for(MODEL, Phase::Single),
            engine.needs_for_phase(Phase::Single),
            rows.fold(Needs::default(), |all, row| all.or(row.2)),
        ]
    };
    let mut document = document_by_size(5);
    let reads = PolicySpec::preset("least_load").expect("a built-in preset");
    let reads = reads.profiles.into_values().next().expect("its profile");
    document.profiles.insert("next".into(), reads);
    let with = said(&document);
    assert!(with[0].loads, "{:?}", with[0]);
    assert_eq!(with, [with[0]; 3], "the canary's profile beside the own");

    document.bindings[0].canary = None;
    let without = said(&document);
    assert!(!without[0].loads, "{:?}", without[0]);
    assert_eq!(without, [without[0]; 3], "the bindings' own profile alone");
}

type Seen = Arc<Mutex<Vec<(u32, bool)>>>;

#[derive(Debug)]
struct Shown {
    opened: Arc<AtomicU64>,
    seen: Seen,
    column: bool,
}

impl DecisionScope for Shown {
    fn open(&self, _: &RequestFacts<'_>, rows: &[Candidate], _: &PoolFacts<'_>) {
        self.opened.fetch_add(1, Ordering::Relaxed);
        let vetoed = rows.iter().filter(|row| row.health.stalled);
        *self.seen.lock() = vetoed
            .map(|row| (row.position, row.health.breaker_open))
            .collect();
    }

    fn close(&self) {}
}

impl Filter for Shown {
    fn name(&self) -> &'static str {
        if self.column {
            "shown-column"
        } else {
            "shown"
        }
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn needs(&self) -> Needs {
        Needs {
            affinity: self.column,
            ..Needs::default()
        }
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

fn shown_stages() -> (StageRegistry, Arc<AtomicU64>, Seen) {
    let (opened, seen) = (Arc::<AtomicU64>::default(), Seen::default());
    let mut stages = StageRegistry::builtin();
    for (name, column) in [("shown", false), ("shown-column", true)] {
        let (opened, seen) = (Arc::clone(&opened), Arc::clone(&seen));
        let added = stages.filter(name, move || {
            Box::new(Shown {
                opened: Arc::clone(&opened),
                seen: Arc::clone(&seen),
                column,
            })
        });
        added.expect("a free name");
    }
    (stages, opened, seen)
}

fn showing(percent: u8, sized: bool) -> (InProcess, Arc<AtomicU64>, Seen) {
    let (stages, opened, seen) = shown_stages();
    let mut document = if sized {
        document_by_size(percent)
    } else {
        document(percent, "")
    };
    let next = document.profiles.get_mut("next");
    next.expect("the canary's profile")
        .filter
        .push("shown".into());
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the document validates"));
    (engine, opened, seen)
}

#[test]
fn a_canary_that_shows_its_rows_is_taken_where_it_reads_what_the_binding_is_handed() {
    let (stages, ..) = shown_stages();
    let preset = |name: &str| PolicySpec::preset(name).expect("a built-in preset");
    let answer = |live: &str,
                  own: &dyn Fn(&mut ProfileSpec),
                  next: &str,
                  turn: &dyn Fn(&mut ProfileSpec)| {
        let mut document = preset(live);
        let other = preset(next);
        document.view = other.view.clone();
        document.index = other.index.clone();
        document.profiles.values_mut().for_each(own);
        let mut profile = other.profiles.into_values().next().expect("its profile");
        turn(&mut profile);
        document.profiles.insert("zz-next".into(), profile);
        let share = serde_json::json!({ "profile": "zz-next", "percent": 5 });
        document.bindings[0].canary = serde_json::from_value(share).ok();
        assert!(document.bindings[0].canary.is_some());
        document.generation = 1;
        match AppliedSpec::validate_in(&document, &stages, &[]) {
            Err(SpecError::NotInBuild { path, what }) => Some((path, what)),
            Ok(_) => None,
            Err(other) => panic!("refused as {other:?}"),
        }
    };
    let as_it_is = |_: &mut ProfileSpec| {};
    let shows = |profile: &mut ProfileSpec| profile.filter.push("shown".into());
    let reads = |profile: &mut ProfileSpec| profile.filter.push("shown-column".into());
    let own_rows = Some((
        "bindings[0].canary.profile".to_owned(),
        "a canary profile that reads affinity rows another way than its binding's profile (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)",
    ));
    assert_eq!(answer("least_load", &as_it_is, "least_load", &shows), None);
    assert_eq!(answer("least_load", &as_it_is, "least_load", &reads), None);
    assert_eq!(answer("cache_aware", &as_it_is, "least_load", &shows), None);
    assert_eq!(
        answer("cache_aware", &as_it_is, "cache_aware", &shows),
        own_rows
    );
    assert_eq!(
        answer("cache_aware", &as_it_is, "least_load", &reads),
        own_rows
    );
    assert_eq!(
        answer("least_load", &as_it_is, "cache_aware", &shows),
        own_rows
    );
    assert_eq!(answer("cache_aware", &shows, "cache_aware", &shows), None);
    let ruled_apart = |profile: &mut ProfileSpec| {
        shows(profile);
        let slice = WarmupSliceParams {
            weight: 8.0,
            secs: Some(120),
            ..WarmupSliceParams::default()
        };
        profile
            .score
            .insert(0, ScoreStage::WarmupSlice(slice).into());
    };
    assert_eq!(
        answer("cache_aware", &shows, "cache_aware", &ruled_apart),
        None
    );
    let alone = |profile: &mut ProfileSpec| {
        shows(profile);
        let prefix = PrefixAffinityParams {
            weight: 4.0,
            source: Some(AffinitySource::Predictor),
            ..PrefixAffinityParams::default()
        };
        profile.score[0] = ScoreStage::PrefixAffinity(prefix).into();
    };
    assert_eq!(
        answer("cache_aware", &shows, "cache_aware", &alone),
        own_rows
    );
    assert_eq!(
        answer("cache_aware", &alone, "cache_aware", &shows),
        own_rows
    );
    assert_eq!(answer("cache_aware", &alone, "cache_aware", &alone), None);
}

#[test]
fn a_pairs_canary_profile_that_shows_its_rows_is_taken_and_its_place_says_so() {
    let (stages, ..) = shown_stages();
    let stages = stages.following_first_decisions();
    let said = |side: &str, shows: Option<&str>| {
        let document = PolicySpec::pair_presets("least_load", "least_load");
        let mut document = document.expect("the pair presets");
        let next = document.profiles[side].clone();
        document.profiles.insert("zz-next".into(), next);
        if let Some(shows) = shows {
            let profile = document.profiles.get_mut(shows);
            profile.expect("a profile").filter.push("shown".into());
        }
        let share = serde_json::json!({ "profile": { side: "zz-next" }, "percent": 5 });
        document.bindings[0].canary = serde_json::from_value(share).ok();
        assert!(document.bindings[0].canary.is_some());
        document.generation = 1;
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let spec = spec.unwrap_or_else(|refused| panic!("{side}: {refused}"));
        [Phase::Prefill, Phase::Decode].map(|phase| spec.engine().reads_for(MODEL, phase).1)
    };
    assert_eq!(said("prefill", Some("zz-next")), [true, true]);
    assert_eq!(said("decode", Some("zz-next")), [false, true]);
    for side in ["prefill", "decode"] {
        assert_eq!(said(side, None), [false; 2], "{side}");
    }
    assert_eq!(said("prefill", Some("decode")), [false, true]);
}

#[test]
fn an_epd_bindings_canary_profile_is_held_to_its_side_as_a_pairs_is() {
    let (stages, ..) = shown_stages();
    let stages = stages.following_first_decisions();
    let answer = |side: &str, of: &str, shows: bool| {
        let own = "least_load";
        let document = PolicySpec::epd_presets(own, own, own);
        let mut document = document.expect("the epd presets");
        let other = PolicySpec::preset(of).expect("a built-in preset");
        document.view = other.view.clone();
        document.index = other.index.clone();
        let next = other.profiles.into_values().next();
        let mut next = next.expect("the preset's profile");
        if shows {
            next.filter.push("shown".into());
        }
        document.profiles.insert("zz-next".into(), next);
        let share = serde_json::json!({ "profile": { side: "zz-next" }, "percent": 5 });
        document.bindings[0].canary = serde_json::from_value(share).ok();
        assert!(document.bindings[0].canary.is_some());
        document.generation = 1;
        match AppliedSpec::validate_in(&document, &stages, &[]) {
            Err(SpecError::NotInBuild { path, what }) => Err((path, what)),
            Ok(spec) => {
                let said = |phase| spec.engine().reads_for(MODEL, phase).1;
                Ok([Phase::Prefill, Phase::Decode, Phase::Encode].map(said))
            }
            Err(other) => panic!("refused as {other:?}"),
        }
    };
    for (side, shown) in [
        ("prefill", [true, true, true]),
        ("decode", [false, true, false]),
        ("encode", [false, false, true]),
    ] {
        let path = format!("bindings[0].canary.profile.{side}");
        for (of, what) in [
            (
                "cache_aware",
                "a canary profile that reads affinity rows of its own on a pair's side",
            ),
            (
                "consistent_hashing",
                "a canary profile that reads a hash ring by a place of its own",
            ),
        ] {
            let refused = Err((path.clone(), what));
            assert_eq!(answer(side, of, false), refused, "{side}, {of}");
        }
        assert_eq!(answer(side, "least_load", true), Ok(shown), "{side}");
        assert_eq!(answer(side, "least_load", false), Ok([false; 3]), "{side}");
    }
}

#[test]
fn a_canary_that_reads_holders_is_refused_beside_a_request_match_behind_a_profile_that_reads_none()
{
    let (stages, ..) = shown_stages();
    let answer = |mut document: PolicySpec, behind: bool| {
        let next = document.profiles.get_mut("next");
        let next = next.expect("the canary's profile");
        next.filter.push("shown-column".into());
        if behind {
            let canary = document.bindings[0].canary.take();
            document.bindings[1].canary = canary;
        }
        match AppliedSpec::validate_in(&document, &stages, &[]) {
            Err(SpecError::NotInBuild { path, what }) => Some((path, what)),
            Ok(_) => None,
            Err(other) => panic!("refused as {other:?}"),
        }
    };
    let own_rows = |at: usize| {
        Some((
            format!("bindings[{at}].canary.profile"),
            "a canary profile that reads affinity rows of its own in a document that matches by a fact of the request",
        ))
    };
    assert_eq!(answer(document_by_size(5), false), own_rows(0));
    assert_eq!(answer(document_by_size(5), true), own_rows(1));
    assert_eq!(answer(document(5, ""), false), None);
}

#[test]
fn a_canary_that_shows_its_rows_rules_its_warming_rows_by_its_own_numbers() {
    use kv_index::{ChainBlockMap, ChainIndex, ContentHash, StoredBlock};

    struct Events(Arc<ChainIndex>);

    impl CacheIndexes for Events {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
    }

    const THIN: u32 = 3;

    let (stages, ..) = shown_stages();
    // The pool keeps one ruling, the binding's own profile's, and names warming rows only for a
    // decision that is named its rows; none is named here, so the canary's warm-up stage rules the
    // column by its own numbers.
    let mut shown = PolicySpec::preset("cache_aware").expect("a built-in preset");
    shown.generation = 1;
    let own = shown.profiles.get_mut("cache_aware");
    let own = own.expect("the preset's profile");
    own.filter.push("shown".into());
    let mut next = own.clone();
    let slice = WarmupSliceParams {
        weight: 8.0,
        blocks: Some(4),
        share: Some(1.0),
        ..WarmupSliceParams::default()
    };
    next.score.insert(0, ScoreStage::WarmupSlice(slice).into());
    let mut with_canary = shown.clone();
    with_canary.profiles.insert("next".into(), next.clone());
    let canary = serde_json::json!({ "profile": "next", "percent": 100 });
    with_canary.bindings[0].canary = serde_json::from_value(canary.clone()).ok();
    let mut behind_none = PolicySpec::preset("least_load").expect("a built-in preset");
    behind_none.generation = 1;
    behind_none.view = shown.view.clone();
    behind_none.index = shown.index.clone();
    let mut by_events = next.clone();
    let prefix = PrefixAffinityParams {
        weight: 4.0,
        source: Some(AffinitySource::Index),
        ..PrefixAffinityParams::default()
    };
    by_events.score[1] = ScoreStage::PrefixAffinity(prefix).into();
    behind_none.profiles.insert("next".into(), by_events);
    behind_none.bindings[0].canary = serde_json::from_value(canary).ok();
    let mut twice = next.clone();
    twice.filter.pop();
    let later = WarmupSliceParams {
        weight: 1.0,
        secs: Some(7),
        ..WarmupSliceParams::default()
    };
    twice.score.push(ScoreStage::WarmupSlice(later).into());
    let mut two_rulings = shown.clone();
    two_rulings.profiles.insert("next".into(), twice);
    two_rulings.bindings[0].canary = with_canary.bindings[0].canary.clone();
    let mut as_own = shown.clone();
    as_own.profiles = [("next".to_owned(), next)].into();
    as_own.bindings[0].profile = Some("next".into());

    let store = |engine: &InProcess, index: &ChainIndex, address: &str| {
        let number = index.intern_worker(address).expect("a number");
        let cached: Vec<u32> = (0..128).collect();
        let hashes = engine.prompt_hashes(MODEL, Some(&cached), None, HashSeeds::PLAIN);
        let mut stated = RequestFacts::default();
        hashes.write_to(&mut stated);
        let blocks: Vec<StoredBlock> = stated
            .block_hashes
            .iter()
            .map(|&hash| StoredBlock {
                seq_hash: hash.into(),
                content_hash: ContentHash(hash),
            })
            .collect();
        let stored = index.apply_stored(number, &blocks, None, &mut ChainBlockMap::new());
        stored.expect("the blocks are stored");
    };
    let sent = |document: &PolicySpec| -> Vec<(Option<u16>, u32)> {
        let spec = AppliedSpec::validate_in(document, &stages, &[]);
        let spec = spec.expect("the document validates");
        assert_eq!(spec.engine().affinity_rows_cap(MODEL, Phase::Single), 0);
        let engine = InProcess::new(spec);
        let index = Arc::new(ChainIndex::new());
        let list = pool(4);
        for worker in &list[..THIN as usize] {
            store(&engine, &index, worker.url());
        }
        engine.affinity().set_indexes(Arc::new(Events(index)));
        let members = PublishedList::new(list);
        let miss = |at: u32| {
            let mut tokens: Vec<u32> = (0..64).collect();
            tokens.extend(4_096 * (at + 1)..4_096 * (at + 1) + 96);
            let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
            let mut asked = stated(u64::from(at), None);
            hashes.write_to(&mut asked.facts);
            served(&engine, &members, asked)
        };
        (0..16).map(miss).collect()
    };

    assert_eq!(sent(&as_own), [(Some(LIVE), THIN); 16]);
    assert_eq!(sent(&with_canary), [(Some(NEXT), THIN); 16]);
    assert_eq!(sent(&two_rulings), [(Some(NEXT), THIN); 16]);
    assert_eq!(sent(&behind_none), [(Some(NEXT), THIN); 16]);
    let live = sent(&shown);
    let idle = |&(under, place): &(Option<u16>, u32)| under == Some(LIVE) && place != THIN;
    assert!(live.iter().all(idle), "{live:?}");
}

#[test]
fn a_stage_of_the_canarys_profile_alone_is_asked_for_the_canarys_requests() {
    let (engine, opened, _) = showing(20, false);
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let mut taken = 0;
    for seed in 0..200 {
        let decision = whole(&engine, &members, stated(seed, None));
        let canary = drawn(seed, 20);
        let under = if canary { NEXT } else { LIVE };
        assert_eq!(decision.trace().made_under(), Some(under), "seed {seed}");
        if canary {
            assert_eq!(first(&decision), IDLE, "seed {seed}");
        }
        taken += u64::from(canary);
        assert_eq!(opened.load(Ordering::Relaxed), taken, "seed {seed}");
    }
    assert!(taken > 0 && taken < 200, "{taken} of 200");
}

#[test]
fn a_canary_that_shows_its_rows_decides_under_a_veto_stated_beside_them() {
    let vetoed = Constraints {
        stalled: &[1, 3],
        held: &[3],
        ..Constraints::default()
    };
    for sized_by in [false, true] {
        let (engine, opened, seen) = showing(100, sized_by);
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let decided = |seed: u64, tokens: u32| {
            let mut request = sized(seed, tokens);
            request.constraints = vetoed;
            whole(&engine, &members, request)
        };
        let free = |decision: &Decision| {
            let pick = decision.pick().expect("a pick, not a decline");
            pick.targets
                .iter()
                .all(|target| [0, 2].contains(&target.position))
        };
        for seed in 0..32 {
            let taken = decided(seed, LONG);
            assert_eq!(taken.trace().made_under(), Some(NEXT), "seed {seed}");
            assert!(free(&taken), "seed {seed}: {taken:?}");
            assert_eq!(*seen.lock(), [(1, false), (3, true)], "seed {seed}");
        }
        assert_eq!(opened.load(Ordering::Relaxed), 32);
        if sized_by {
            let left = decided(7, LONG - 1);
            assert_eq!(left.trace().made_under(), Some(LIVE));
            assert!(free(&left), "{left:?}");
            assert_eq!(opened.load(Ordering::Relaxed), 32);
        }
    }
}
