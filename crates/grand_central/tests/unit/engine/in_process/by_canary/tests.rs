//! The cases of a binding's canary in a gateway's own process: each made
//! through the engine's own entry, over a list of worker objects. A
//! canary profile decides a share of its binding's requests, and its
//! decision serves its request.
//!
//! The classic router asks the one policy of a request's model
//! (`select_pass`, model_gateway/src/routers/common/placement.rs) and
//! keeps no second policy for a share of its requests. So every answer
//! here is the engine's own.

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
        AffinitySource, AppliedSpec, Assignment, ConsistentHashParams, Needs, PolicySpec,
        PrefixAffinityParams, ProfileSpec, ScoreStage, SpecError, WarmupSliceParams,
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

mod own_rows;

/// The place of the binding's own profile among the document's, which
/// orders its profiles by name.
const LIVE: u16 = 0;
/// The place of the canary's profile.
const NEXT: u16 = 1;

/// A document of one binding of every model. Its own profile, `live`,
/// takes turns over the healthy workers. Its canary's, `next`, sends to the
/// worker with the fewest requests in flight, for `percent` in a hundred.
/// `rest` is written into the binding beside them.
fn document(percent: u8, rest: &str) -> PolicySpec {
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "view": {{ "headers": ["x-session-id"] }},
          "profiles": {{
            "live": {{ "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "round-robin" }},
            "next": {{ "filter": ["healthy", "not-overloaded", "not-tried"], "score": ["least-requests"], "pick": "best" }}
          }},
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

/// The engine of [`document`].
fn engine(percent: u8, rest: &str) -> InProcess {
    let spec = AppliedSpec::validate(&document(percent, rest));
    InProcess::new(spec.expect("the document validates"))
}

/// Four workers, the first three with five requests in flight each: the
/// canary's profile sends to the fourth at every seed, and the binding's
/// own turns through all four.
fn list() -> Arc<[Arc<dyn Worker>]> {
    let list = pool(4);
    for worker in &list[..3] {
        (0..5).for_each(|_| worker.increment_load());
    }
    list
}

/// The idle worker's place in [`list`].
const IDLE: u32 = 3;

/// A first attempt that states its seed and, where `key` names one, its
/// session key.
fn stated<'a>(seed: u64, key: Option<&'a str>) -> Request<'a> {
    let mut request = request();
    request.facts.seed = seed;
    request.facts.session_key = key.map_or(Identity::NONE, Identity::plain);
    request
}

/// The whole decision of `request` over `members`.
fn whole(engine: &InProcess, members: &PublishedList, request: Request<'_>) -> Decision {
    decided(engine, &Asks::of(request, Some(members))).decision
}

/// The first target of a decision's pick, by its place in the list.
fn first(decision: &Decision) -> u32 {
    let pick = decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position
}

/// The rule of the draw, written out: the first value of the canary's
/// stream of `opened`, in a hundred, stands under the share.
fn drawn(opened: u64, percent: u8) -> bool {
    Draw::for_stage(opened, "canary").next_u64() % 100 < u64::from(percent)
}

/// A request that carries no key is the canary's by its seed: the canary's
/// profile decides the seeds the draw takes, and the binding's own decides
/// every other. About a fifth of a thousand seeds fall to a share of
/// twenty, and a seed decided again falls on the side it fell on.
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
            // The canary's stages decided: the idle worker, by a whole
            // pass that counted its survivors.
            assert_eq!(first(&decision), IDLE, "seed {seed}");
            assert!(!decision.trace().drew_first(), "seed {seed}");
            taken += 1;
        } else {
            // The binding's own stages decided: the list's turn.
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

/// A canary names its profile as its binding does: under the `single` plan
/// by `profile`, or by `profiles` with the key `single`. The two spellings
/// decide alike, each over a list of its own: every seed on the same side,
/// by the same pick.
#[test]
fn a_canary_named_under_profiles_decides_as_one_named_by_profile() {
    let mut spelled = document(20, "");
    let canary = serde_json::json!({ "profiles": { "single": "next" }, "percent": 20 });
    spelled.bindings[0].canary = serde_json::from_value(canary).ok();
    assert!(spelled.bindings[0].canary.is_some(), "the canary reads");
    let spelled = AppliedSpec::validate(&spelled).expect("the document validates");
    let engines = [engine(20, ""), InProcess::new(spelled)];
    let lists = [list(), list()].map(PublishedList::new);
    for seed in 0..200 {
        let decide = |at: usize| whole(&engines[at], &lists[at], stated(seed, None));
        assert_eq!(decide(0), decide(1), "seed {seed}");
    }
}

/// A request that carries a session key is the canary's by its key, at
/// every seed: a session stays on one side. The share is of the keys.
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

/// A raised share only moves keys and seeds to the canary: what a share of
/// ten takes, a share of thirty takes too.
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

/// A share of a hundred is every request, and no request of a binding
/// that names a canary is answered a place picked alone: a pick reads no
/// fact of a request, and the draw reads one.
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
    // Under no canary the same profile's place is one pick of its picker.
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

/// One request sent to its first target and served there: the profile it
/// was decided under and the place it went to.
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

/// A canary's decision is a live one: its lease is issued, for the worker
/// its profile picked, and the binding's sessions rule stands for it. A
/// key the canary placed goes back to its worker while the pin stands,
/// also once that worker is the busiest: the canary's whole decision
/// follows the pin as the binding's own does.
#[test]
fn a_canarys_decision_is_issued_and_its_key_is_pinned() {
    let rule = r#", "sessions": { "sticky_header": "x-session-id" }"#;
    let engine = engine(50, rule);
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    // One key on each side of the draw.
    let key_on = |canary: bool| {
        let keys = (0..).map(|at| format!("session-{at}"));
        let mut keys = keys.filter(|key| drawn(Identity::plain(key).hash, 50) == canary);
        keys.next().expect("a key on that side")
    };
    // One request under `key`, sent and served.
    let sent = |key: &str, seed: u64| served(&engine, &members, stated(seed, Some(key)));
    let (canary, live) = (key_on(true), key_on(false));
    assert_eq!(sent(&canary, 1), (Some(NEXT), IDLE));
    let (under, pinned) = sent(&live, 1);
    assert_eq!(under, Some(LIVE));
    // The idle worker turns the busiest: a new key of the canary's leaves
    // it, and the pinned key stays.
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

/// A canary profile that reads no affinity column, behind a profile that
/// is handed affinity rows, decides without them: the rows would turn a
/// sampling picker's pick to a draw. The binding's own profile is handed
/// the rows at each decision it makes.
#[test]
fn a_canary_that_reads_no_affinity_decides_without_the_bindings_named_rows() {
    // What the two pickers count: the decisions that asked the binding's
    // own and those that handed it named rows, then the canary's two.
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

/// Under a sessions rule whose assignment `random` decides a request with
/// no key by one pick, a canary takes that road away too: one pick reads
/// no fact of a request, and a canary is drawn by one.
#[test]
fn a_canary_takes_the_one_pick_of_a_request_with_no_key_away() {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let rule = document.bindings[0].sessions.as_mut();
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

/// A host that hands no index of cache events and lends no tree. It counts
/// how often a list's table asked it for an index: once a read.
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

/// A canary's decision is dated as the binding's own is, ahead of the
/// lookup that names a request the workers that hold its prompt. The
/// lookup reads its list's table by that instant: a table stands for its
/// second, and the first canary decision past it reads the list again. A
/// lookup dated at no instant would keep its first table for good.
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
    // The list's reads once the canary decided a request `later`.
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
    assert_eq!(reads_at(Duration::ZERO), 1);
    assert_eq!(reads_at(Duration::from_millis(900)), 1);
    assert_eq!(reads_at(Duration::from_millis(1_900)), 2);
}

/// A kept decision names the profile that made it and that profile's
/// stages: the canary's for a request the canary decided, the binding's
/// own for every other.
#[test]
fn a_kept_canary_decisions_record_names_the_canary_profile_and_its_stages() {
    let mut document = document(50, "");
    document.explain.sample = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(spec);
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    // The names of a kept decision on one side of the draw.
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

/// A binding that names a shadow beside its canary: the shadow is asked
/// beside each request the binding's own profile decides, and counted by
/// one of its kinds. A request the canary decides asks no shadow: it moves
/// no kind, and its kept record names none. The shadow here is a copy of
/// the canary's profile under a name of its own: a shadow names a profile
/// no live decision uses.
#[test]
fn a_shadow_beside_a_canary_is_asked_for_the_requests_the_canary_leaves() {
    let mut document = document(50, r#", "shadow": "twin""#);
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
            // The shadow sends to the idle worker, and the binding's own
            // profile takes the list's turn.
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

/// A host is told the needs of all three profiles of a binding that names
/// a shadow beside its canary: by the request's place, by its phase and in
/// the rows of needs. The binding's own profile reads nothing here, its
/// shadow reads the load reports and its canary the prompt's size.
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
    binding.shadow = serde_json::from_value(serde_json::json!("least_load")).ok();
    let share = serde_json::json!({ "profile": "bucket", "percent": 5 });
    binding.canary = serde_json::from_value(share).ok();
    assert!(binding.shadow.is_some() && binding.canary.is_some());
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = spec.engine();
    assert_eq!(engine.needs_for(MODEL, Phase::Single), all);
    assert_eq!(engine.needs_for_phase(Phase::Single), all);
    let rows = engine.needs_rows();
    let row = rows.iter().find(|(_, phase, _)| *phase == Phase::Single);
    assert_eq!(row.map(|(_, _, needs)| *needs), Some(all));
}

/// What this build does not decide is refused by the canary's own path: a
/// canary profile that reads a hash ring by a place of its own under a
/// lender with a maker of its own. A canary profile that is named affinity
/// rows behind a binding's own profile that reads none is taken, and so is
/// one that reads less than its binding's profile.
///
/// A canary profile reads a hash ring by a place of its own behind an own
/// profile that reads none, behind one that reads the ring by another form,
/// and behind one of the prefix form that cuts a request by another depth.
/// A host that lends no ring takes each: every ring stage places by its
/// own ring there. So does a lender that asks by the placing calls, whose
/// requests state the canary profile's places for the requests the canary
/// takes. A lender that does not say that sum states a request one list
/// of places, and refuses each in the words it always did.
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
    // A canary profile that reads affinity rows behind a binding's own
    // profile that reads none is taken: the place's holders are its own.
    assert_eq!(refused("least_load", "cache_aware"), None);
    assert_eq!(refused("round_robin", "cache_aware"), None);
    assert_eq!(refused("random", "cache_aware"), None);
    // A canary that reads less than its binding's profile decides: no
    // affinity column, no ring.
    assert_eq!(refused("cache_aware", "least_load"), None);
    assert_eq!(refused("consistent_hashing", "least_load"), None);
    assert_eq!(refused("round_robin", "power_of_two"), None);

    // A ring place of its own, in its three shapes: beside no ring, by
    // another form, and by another depth of the prefix form.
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
    // A canary of the binding's own depth reads the ring by the binding's
    // place, under every host.
    for catalog in [&stock, &by_calls, &lender] {
        assert_eq!(
            refused_in(catalog, "prefix_hash", "prefix_hash", None),
            None
        );
    }
}

/// The spec in force says what a canary binding's request reads. A request
/// of such a binding may be decided by the canary's profile, so the engine
/// answers for the binding with that profile's needs beside its own: for a
/// model and a phase, for a phase, and in the binding's rows. Here the
/// binding's own profile takes turns and reads no load, and the canary's is
/// the `least_load` preset's, which reads every worker's. The same spec
/// with the canary taken off its binding says its own profile's needs
/// alone.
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

/// [`document`] with its canary written by `form` in the place of a share:
/// its `tenants` or its `header`, as a document writes the field. The view
/// lists the header `x-canary` behind the session's, at [`HEADER_AT`].
fn document_by(form: &str, rest: &str) -> PolicySpec {
    let mut document = document(1, rest);
    document.view.headers.push("x-canary".to_owned());
    let canary = format!(r#"{{ "profile": "next", {form} }}"#);
    document.bindings[0].canary = serde_json::from_str(&canary).ok();
    assert!(document.bindings[0].canary.is_some(), "{canary}");
    document
}

/// `document` validated in a host that states each request's tenant.
fn stating_tenants(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin().stating_tenants();
    AppliedSpec::validate_in(document, &catalog, &[]).expect("the document validates")
}

/// The place of the header `x-canary` in the view of [`document_by`].
const HEADER_AT: u8 = 1;

/// A canary by a header that names no value: the header's presence.
const PRESENT: &str = r#""header": { "name": "x-canary" }"#;

/// A canary by tenants decides the requests of the tenants it lists, and
/// nothing is drawn: at every seed, with a session key and with none. A
/// request of another tenant is the binding's own profile's, and so is one
/// that states no tenant. A host may state a tenant by its fingerprint
/// alone.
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

/// A canary by a header decides the requests that carry it with one of the
/// values it names, read as a binding's `match.header` reads it: the first
/// header at the view's place. A canary that names no value takes every
/// request that carries the header, also with an empty value.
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
    // The headers a request carries, then the profile it is decided under
    // by the values and by the presence.
    let cases = [
        (vec![at(HEADER_AT, "on")], NEXT, NEXT),
        (vec![at(HEADER_AT, "1")], NEXT, NEXT),
        (vec![at(HEADER_AT, "off")], LIVE, NEXT),
        (vec![at(HEADER_AT, "")], LIVE, NEXT),
        // The session's header stands at another place of the view.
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

/// A session whose requests differ in the canary's header falls on both
/// sides, and under a sessions rule its pin keeps the worker. A key the
/// canary placed goes back to its worker, also once that worker is the
/// busiest, whichever profile decides the request: with the header and
/// without it. A fresh key that carries the header reads the load.
#[test]
fn a_pinned_key_keeps_its_worker_on_either_side_of_the_header() {
    let rule = r#", "sessions": { "sticky_header": "x-session-id" }"#;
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

/// A canary by a header reads the request's headers: the engine tells a
/// host so for the binding's place, for its phase and in its rows. A
/// canary by tenants reads none: a request states its tenant whatever the
/// spec reads.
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

/// Beside a shadow, a canary by tenants leaves the shadow the requests of
/// every other tenant: a request of a tenant listed asks none, at every
/// seed.
#[test]
fn a_shadow_beside_a_canary_by_tenants_sees_the_other_tenants() {
    let mut document = document_by(r#""tenants": ["gold"]"#, r#", "shadow": "twin""#);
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

/// The least prompt the first binding of [`document_by_size`] takes, in
/// tokens.
const LONG: u32 = 1_000;

/// [`document`] with its one binding made two that take the model's
/// requests by the prompt's size. A prompt of [`LONG`] tokens or more is
/// the first binding's, whose canary takes `percent` in a hundred. Every
/// other request is the second's, which names the same profile and no
/// canary.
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

/// [`stated`] with no key, for a prompt of `tokens` tokens.
fn sized<'a>(seed: u64, tokens: u32) -> Request<'a> {
    let mut request = stated(seed, None);
    request.facts.prompt_tokens = tokens;
    request
}

/// Under a document whose bindings take a model's requests by a fact of
/// the request, a canary decides for its own binding alone. The engine
/// finds a request's binding where it decides and asks that binding's
/// canary there. A long prompt is the canary's by its seed, at the share,
/// and a seed decided again falls on the side it fell on. A short prompt
/// is the other binding's, and the canary's at no seed. The trace names
/// the profile that decided, and a request the canary leaves is drawn as
/// its binding's own profile draws it.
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

/// The canary may stand on the binding that asks nothing, behind one that
/// asks. A short prompt is that binding's, and the canary's by its seed at
/// the share. A long prompt is the asking binding's, which names no
/// canary: it is the canary's at no seed.
#[test]
fn a_canary_on_the_binding_behind_a_request_match_decides_that_bindings_requests() {
    let mut document = document_by_size(50);
    // The canary moves from the binding that asks to the one behind it.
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

/// A canary by a header stands beside a request match too, and nothing is
/// drawn: a long prompt that carries the header is the canary's at every
/// seed, a long prompt without it is its binding's own, and a short prompt
/// is the other binding's with the header and without it.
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

/// What a host reads of a model's requests holds the canary's needs under
/// a document that matches by a fact of the request too. No one binding
/// answers for the model there, so the engine answers by the bindings its
/// requests can take, each with its canary. The three answers agree: for a
/// model and a phase, for a phase, and over the bindings' rows. The
/// canary's profile reads every worker's load here, and the bindings' own
/// reads none.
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

/// What a scope was shown when it last opened: each place whose own
/// stalled bit was set, with its breaker bit.
type Seen = Arc<Mutex<Vec<(u32, bool)>>>;

/// A filter of a host's own build that opens a scope over the rows, as a
/// plugin's stage does. It keeps every row, counts the decisions that open
/// its scope and notes the vetoes the rows themselves carried at the last.
/// Under `column` it reads the affinity column.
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

/// The stages a document may name here: the crate's own, and two that are
/// shown their rows, `shown` and `shown-column`. The second reads the
/// affinity column. Beside them, how many decisions opened a scope of the
/// two and what the last was shown.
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

/// [`document`] with the stage `shown` in its canary's profile, and
/// [`document_by_size`] with it where `sized` says so: the engine of each,
/// with what the stage noted.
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

/// A canary profile may hold a stage that shows its rows to a plugin. Such
/// a profile is named no row and is handed the affinity column whole. So
/// the validator takes it where that is what a decision of the binding's
/// own profile is handed, and refuses every other by the canary's path.
/// It is refused behind a profile that is named rows, where it reads the
/// column: a copy of the binding's own stages with one such stage among
/// them. It is taken where it rules its warming rows by another ruling
/// than the binding's own profile: over the column each rules by its own
/// numbers. It is refused where it reads the record of sent prefixes by
/// another source than the binding's own profile: the pool fills the
/// column's count of sent prefixes by that profile's source.
#[test]
fn a_canary_that_shows_its_rows_is_taken_where_it_reads_what_the_binding_is_handed() {
    let (stages, ..) = shown_stages();
    let preset = |name: &str| PolicySpec::preset(name).expect("a built-in preset");
    // What the validator answers for `live`'s document, its own profile as
    // `own` leaves it, with a canary of `next`'s profile as `turn` leaves
    // it.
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
    // Each refusal here is of a canary profile that would read the column
    // another way than the binding's own profile: none of them is named
    // rows behind a profile that reads none, the one shape taken.
    let own_rows = Some((
        "bindings[0].canary.profile".to_owned(),
        "a canary profile that reads affinity rows another way than its binding's profile (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)",
    ));
    // Neither profile is named a row. The canary's reads no column, or the
    // column whole with no warming row to rule.
    assert_eq!(answer("least_load", &as_it_is, "least_load", &shows), None);
    assert_eq!(answer("least_load", &as_it_is, "least_load", &reads), None);
    // The canary's reads no column: it decides less the rows named for
    // the binding's own profile.
    assert_eq!(answer("cache_aware", &as_it_is, "least_load", &shows), None);
    // The binding's own stages and one that shows its rows, behind the
    // binding's own profile: that profile is named rows, and the canary's
    // would read the column whole.
    assert_eq!(
        answer("cache_aware", &as_it_is, "cache_aware", &shows),
        own_rows
    );
    assert_eq!(
        answer("cache_aware", &as_it_is, "least_load", &reads),
        own_rows
    );
    // The canary's reads the record of sent prefixes in the column it is
    // handed whole. The pool keeps that record for the binding's own
    // profile, which reads none here.
    assert_eq!(
        answer("least_load", &as_it_is, "cache_aware", &shows),
        own_rows
    );
    // Both profiles show their rows: one column, which each rules by its
    // own numbers. So a canary that rules by another ruling is taken too.
    assert_eq!(answer("cache_aware", &shows, "cache_aware", &shows), None);
    let ruled_apart = |profile: &mut ProfileSpec| {
        shows(profile);
        let slice = WarmupSliceParams {
            weight: 8.0,
            secs: Some(120),
            ..WarmupSliceParams::default()
        };
        profile.score[0] = ScoreStage::WarmupSlice(slice).into();
    };
    assert_eq!(
        answer("cache_aware", &shows, "cache_aware", &ruled_apart),
        None
    );
    // Both show their rows and read the record of sent prefixes in the
    // column. The pool fills that count by the binding's own profile's
    // source: beside the cache events there, and alone here. A canary of
    // the other source would read another column, either way round.
    let alone = |profile: &mut ProfileSpec| {
        shows(profile);
        let prefix = PrefixAffinityParams {
            weight: 4.0,
            source: Some(AffinitySource::Predictor),
            ..PrefixAffinityParams::default()
        };
        profile.score[1] = ScoreStage::PrefixAffinity(prefix).into();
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

/// A pair's canary profile may show its rows to a plugin, on either side.
/// The validator takes one that does, as it takes the same profile less
/// the stage. The binding's place then says that a decision of that side
/// shows its rows: a pair the canary takes is decided by that profile, and
/// its host writes the side's rows for the decision. The canary's prefill
/// profile says so at the decode's phase too, as a canary's first profile
/// does at every phase. Its decode profile says so at the decode's phase
/// alone: it is shown no prefill. A canary whose profiles show nothing
/// leaves the word unsaid.
///
/// A canary that names the prefill side alone leaves the decode side to
/// the binding's own profile. Where that profile shows its rows, the
/// prefill's phase still says nothing: such a spec is answered as it was
/// before a canary's profile could show its rows.
#[test]
fn a_pairs_canary_profile_that_shows_its_rows_is_taken_and_its_place_says_so() {
    let (stages, ..) = shown_stages();
    let stages = stages.following_first_decisions();
    // The word at the prefill's phase and at the decode's, under the
    // `least_load` pair whose canary names a copy of the profile of
    // `side`. The profile `shows` names holds the stage that shows its rows.
    let said = |side: &str, shows: Option<&str>| {
        let document = PolicySpec::pair_presets("least_load", "least_load");
        let mut document = document.expect("the pair presets");
        let next = document.profiles[side].clone();
        document.profiles.insert("zz-next".into(), next);
        if let Some(shows) = shows {
            let profile = document.profiles.get_mut(shows);
            profile.expect("a profile").filter.push("shown".into());
        }
        let share = serde_json::json!({ "profiles": { side: "zz-next" }, "percent": 5 });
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
    // The binding's own decode profile shows its rows.
    assert_eq!(said("prefill", Some("decode")), [false, true]);
}

/// An `epd` binding's canary names a profile a side, its encode side's
/// among them, and each is held to its side as a pair's canary profile is:
/// the encode side's against the binding's own encode profile. One that
/// reads another column than its side's pool carries and one that reads a
/// hash ring by a place of its own are each refused by that side's path.
/// One that shows its rows to a plugin is taken, and the binding's places
/// say so as a pair's do: the prefill side's at every phase, the decode
/// side's at the decode's alone, and the encode side's at the encode's
/// alone. A profile that does none of the three is taken on any side, and
/// leaves the word unsaid.
#[test]
fn an_epd_bindings_canary_profile_is_held_to_its_side_as_a_pairs_is() {
    let (stages, ..) = shown_stages();
    let stages = stages.following_first_decisions();
    // What the validator answers where the canary names the profile of the
    // preset `of` for `side`, with the stage that shows its rows or less
    // it: the refusal, or the word at the prefill's phase, the decode's
    // and the encode's.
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
        let share = serde_json::json!({ "profiles": { side: "zz-next" }, "percent": 5 });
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
        let path = format!("bindings[0].canary.profiles.{side}");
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

/// Under a document that matches by a fact of the request, a request is
/// named its holders by its binding's own profile. A canary profile that
/// reads who holds a prompt would decide over no column there, behind an
/// own profile that reads none. So the validator refuses it by the
/// canary's path, on the binding that asks and on the one behind it. The
/// same canary is taken under a document that asks nothing: the needs of
/// the binding's place hold its canary's, and its column is filled
/// ([`a_canary_that_shows_its_rows_rules_its_warming_rows_by_its_own_numbers`]).
#[test]
fn a_canary_that_reads_holders_is_refused_beside_a_request_match_behind_a_profile_that_reads_none()
{
    let (stages, ..) = shown_stages();
    // What the validator answers for `document`, its canary's profile with
    // the stage that reads the column, the canary moved to the second
    // binding where `behind` says so.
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

/// A canary profile that shows its rows and rules its warming rows by
/// another ruling than the binding's own profile decides as it would as a
/// binding's own. Both profiles show their rows, so neither is named a
/// row: the canary's decision is handed the list's column whole, and its
/// warm-up stage rules that column by its own numbers. The pool keeps one
/// ruling, the binding's own profile's: it names the warming rows of a
/// decision that is named its rows, and none is named here.
///
/// The index holds eight blocks for three workers and none for the fourth,
/// which has two requests in flight. The canary's warm-up stage calls four
/// blocks a cache worth catching up to: the fourth worker is thin by it and
/// takes every miss. The binding's own profile rules by the stock numbers,
/// by which nobody is thin, and sends none of the same misses there.
///
/// A canary that shows no row itself decides the same behind that profile,
/// where its two warm-up stages rule by different numbers. It is named no
/// row there either, and each stage rules the column by its own.
///
/// The canary decides the same behind a profile that reads no affinity
/// column: under a document that asks nothing of a request, its column is
/// filled there too.
#[test]
fn a_canary_that_shows_its_rows_rules_its_warming_rows_by_its_own_numbers() {
    use kv_index::{request_prefix_hashes, ChainBlockMap, ChainIndex, ContentHash, StoredBlock};

    /// A host that hands one index of cache events, for every model.
    struct Events(Arc<ChainIndex>);

    impl CacheIndexes for Events {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
    }

    /// The place of the worker the index holds nothing for.
    const THIN: u32 = 3;

    let (stages, ..) = shown_stages();
    // The binding's own profile shows its rows and rules by the stock
    // numbers. The canary's shows its rows too, and rules by four blocks.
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
    next.score[0] = ScoreStage::WarmupSlice(slice).into();
    let mut with_canary = shown.clone();
    with_canary.profiles.insert("next".into(), next.clone());
    let canary = serde_json::json!({ "profile": "next", "percent": 100 });
    with_canary.bindings[0].canary = serde_json::from_value(canary.clone()).ok();
    // The same canary behind a profile that reads no affinity column. Its
    // prefix stage reads the cache events alone there: the pool of such a
    // profile keeps no record of sent prefixes.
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
    // A canary that shows no row, of two warm-up stages: the one that rules
    // by four blocks, then one that rules by seven seconds.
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

    // Eight blocks of another prompt for the worker at `address`, as its
    // stream of cache events would store them.
    let store = |index: &ChainIndex, address: &str| {
        let number = index.intern_worker(address).expect("a number");
        let contents: Vec<ContentHash> = (1..=8).map(ContentHash).collect();
        let blocks: Vec<StoredBlock> = contents
            .iter()
            .zip(request_prefix_hashes(&contents))
            .map(|(&content_hash, seq_hash)| StoredBlock {
                seq_hash,
                content_hash,
            })
            .collect();
        let stored = index.apply_stored(number, &blocks, None, &mut ChainBlockMap::new());
        stored.expect("the blocks are stored");
    };
    // Sixteen misses under `document`, each a prompt of its own, sent and
    // served: the profile each was decided under and the place it went to.
    let sent = |document: &PolicySpec| -> Vec<(Option<u16>, u32)> {
        let spec = AppliedSpec::validate_in(document, &stages, &[]);
        let spec = spec.expect("the document validates");
        assert_eq!(spec.engine().affinity_rows_cap(MODEL, Phase::Single), 0);
        let engine = InProcess::new(spec);
        let index = Arc::new(ChainIndex::new());
        let list = pool(4);
        for worker in &list[..THIN as usize] {
            store(&index, worker.url());
        }
        (0..2).for_each(|_| list[THIN as usize].increment_load());
        engine.affinity().set_indexes(Arc::new(Events(index)));
        let members = PublishedList::new(list);
        let miss = |at: u32| {
            let tokens: Vec<u32> = (4_096 * at..4_096 * at + 1_024).collect();
            let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
            let mut asked = stated(u64::from(at), None);
            hashes.write_to(&mut asked.facts);
            served(&engine, &members, asked)
        };
        (0..16).map(miss).collect()
    };

    // As the binding's own, the profile sends every miss to the thin worker.
    assert_eq!(sent(&as_own), [(Some(LIVE), THIN); 16]);
    // As the canary behind the binding's own profile, the same.
    assert_eq!(sent(&with_canary), [(Some(NEXT), THIN); 16]);
    // So does the canary of two rulings that shows no row itself.
    assert_eq!(sent(&two_rulings), [(Some(NEXT), THIN); 16]);
    // Behind a profile that reads no affinity column the canary is handed
    // the column filled all the same: the needs of the binding's place
    // hold its canary's.
    assert_eq!(sent(&behind_none), [(Some(NEXT), THIN); 16]);
    // The binding's own ruling slices none of them.
    let live = sent(&shown);
    let idle = |&(under, place): &(Option<u16>, u32)| under == Some(LIVE) && place != THIN;
    assert!(live.iter().all(idle), "{live:?}");
}

/// A stage that the canary's profile alone names is asked for the requests
/// the canary decides and for no other: its scope opens once for each of
/// them, and a request the binding's own profile decides opens none.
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

/// A request the canary takes under a standing veto its host states beside
/// the rows is decided: the veto is written into the rows the canary's
/// stage is shown, the stalled bit and the breaker bit under a hold, and
/// no vetoed worker is handed. The engine declines a profile that shows
/// its rows over a mask beside them, under `written-rows`. So it is under
/// a document that matches by a fact of the request, where the engine
/// asks the canary of the binding it finds: the rows of every request of
/// the model are written, a request of the binding that names no canary
/// among them.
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
