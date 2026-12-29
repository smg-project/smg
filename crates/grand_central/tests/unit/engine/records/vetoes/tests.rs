use std::{sync::Arc, time::Instant};

use parking_lot::Mutex;
use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::{
    super::{decide, decide_by_canary, with_shadow, DecisionClock, Live, PoolRecords},
    written,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec, ShadowSpec, PRESETS},
    engine::{
        decision::{Decision, ShadowKind, ShedReason},
        decision_engine::{Decides, Request, RequestMaker},
        explain::shadow::Shadow,
        framework::{DecisionScope, Filter},
        in_process::{lists::PublishedList, InProcess, LendsLists, WorkerLists},
        view::{Candidate, Constraints, Phase, PoolFacts, RequestFacts},
    },
    stages::{registry::StageRegistry, Lifecycle},
    store::GatewayId,
};

const MODEL: &str = "model-a";

type Seen = Arc<Mutex<Vec<(u32, bool)>>>;

#[derive(Debug)]
struct Shown(Seen);

impl Lifecycle for Shown {}

impl DecisionScope for Shown {
    fn open(&self, _: &RequestFacts<'_>, rows: &[Candidate], _: &PoolFacts<'_>) {
        let vetoed = rows.iter().filter(|row| row.health.stalled);
        *self.0.lock() = vetoed
            .map(|row| (row.position, row.health.breaker_open))
            .collect();
    }

    fn close(&self) {}
}

impl Filter for Shown {
    fn name(&self) -> &'static str {
        "shown"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

fn catalog() -> (StageRegistry, Seen) {
    let seen = Seen::default();
    let noted = Arc::clone(&seen);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("shown", move || Box::new(Shown(Arc::clone(&noted))))
        .expect("a free name");
    (catalog, seen)
}

fn with_a_shown_stage(mut document: PolicySpec) -> (AppliedSpec, AppliedSpec, Seen) {
    document.generation = 1;
    let plain = AppliedSpec::validate(&document).expect("the document validates");
    let (catalog, seen) = catalog();
    for profile in document.profiles.values_mut() {
        profile.filter.push("shown".into());
    }
    let shown = AppliedSpec::validate_in(&document, &catalog, &[]);
    (plain, shown.expect("the catalog holds the stage"), seen)
}

fn preset(policy: &str) -> PolicySpec {
    PolicySpec::preset(policy).expect("a built-in preset")
}

fn fleet(workers: usize) -> Vec<Arc<dyn Worker>> {
    (0..workers)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
        .collect()
}

fn single(seed: u64) -> RequestFacts<'static> {
    RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        seed,
        ..RequestFacts::default()
    }
}

fn decided(
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    seed: u64,
    cx: &Constraints<'_>,
) -> Decision {
    let clock = DecisionClock::new();
    let pool = PoolRecords::new(workers, spec, &clock);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    decide(spec.engine(), &pool, workers, &live, &mut single(seed), cx)
}

struct Hands<'a>(Request<'a>, &'a PublishedList);

impl RequestMaker for Hands<'_> {
    fn model(&self) -> &str {
        self.0.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.0
    }
}

impl LendsLists for Hands<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.1.lent())
    }
}

fn places(decision: &Decision) -> Vec<u32> {
    decision.pick().map_or_else(Vec::new, |pick| {
        pick.targets.iter().map(|target| target.position).collect()
    })
}

#[test]
fn the_vetoes_are_written_for_a_profile_that_shows_its_rows_and_for_no_other() {
    let (plain, shown, _) = with_a_shown_stage(preset("random"));
    let vetoed = Constraints {
        stalled: &[1, 3, 9],
        held: &[3, 9],
        ..Constraints::default()
    };
    let mut rows = [Candidate::default(); 4];
    let bits =
        |rows: &[Candidate; 4]| rows.map(|row| (row.health.stalled, row.health.breaker_open));
    let beside = written(plain.engine(), MODEL, Phase::Single, &mut rows, &vetoed);
    assert_eq!((beside.stalled, beside.held), (vetoed.stalled, vetoed.held));
    assert_eq!(bits(&rows), [(false, false); 4]);
    let inside = written(shown.engine(), MODEL, Phase::Single, &mut rows, &vetoed);
    assert!(inside.stalled.is_empty() && inside.held.is_empty());
    let (free, doubted, held) = ((false, false), (true, false), (true, true));
    assert_eq!(bits(&rows), [free, doubted, free, held]);
}

#[test]
fn a_veto_beside_rows_a_plugin_is_shown_is_written_into_them() {
    let (_, shown, seen) = with_a_shown_stage(preset("random"));
    let workers = fleet(4);
    let vetoed = Constraints {
        stalled: &[1, 3],
        held: &[3],
        ..Constraints::default()
    };
    for seed in 0..32 {
        let named = places(&decided(&shown, &workers, seed, &vetoed));
        assert!(!named.is_empty(), "seed {seed}: a pick, not a decline");
        assert!(
            named.iter().all(|place| [0, 2].contains(place)),
            "seed {seed}: {named:?}"
        );
        assert_eq!(*seen.lock(), [(1, false), (3, true)], "seed {seed}");
    }
    let free = places(&decided(&shown, &workers, 0, &Constraints::default()));
    assert!(!free.is_empty(), "a pick");
    assert!(seen.lock().is_empty());
}

#[test]
fn rows_written_under_a_veto_are_decided_as_the_mask_beside_them_is() {
    let masks: [(&[u32], &[u32]); 4] = [
        (&[1], &[]),
        (&[0, 2], &[2]),
        (&[0, 1, 2, 3], &[]),
        (&[0, 1, 2, 3], &[0, 3]),
    ];
    for policy in PRESETS {
        for (stalled, held) in masks {
            let (plain, shown, _) = with_a_shown_stage(preset(policy));
            let workers = fleet(4);
            let cx = Constraints {
                stalled,
                held,
                ..Constraints::default()
            };
            for seed in 0..16 {
                let beside = places(&decided(&plain, &workers, seed, &cx));
                let written = places(&decided(&shown, &workers, seed, &cx));
                let under = format!("{policy}, {stalled:?} held {held:?}, seed {seed}");
                assert!(!written.is_empty(), "{under}: a pick");
                assert_eq!(written, beside, "{under}");
                assert!(written.iter().all(|place| !held.contains(place)), "{under}");
            }
        }
    }
}

#[test]
fn a_decision_with_a_shadow_behind_it_is_decided_under_a_veto_too() {
    let (catalog, seen) = catalog();
    let mut document = preset("random");
    document.generation = 1;
    let stock = document.profiles.values().next().expect("a profile");
    let stock = stock.clone();
    for profile in document.profiles.values_mut() {
        profile.filter.push("shown".into());
    }
    document.profiles.insert("twin".into(), stock);
    document.bindings[0].compare = Some(ShadowSpec::Profile("twin".into()));
    let shown = AppliedSpec::validate_in(&document, &catalog, &[]);
    let shown = shown.expect("the catalog holds the stage");
    let workers = fleet(4);
    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&workers, &shown, &clock);
    let engine = shown.engine();
    let vetoed = Constraints {
        stalled: &[0, 2],
        held: &[2],
        ..Constraints::default()
    };
    for seed in 0..16 {
        let shadow = engine.shadow_for(MODEL, Phase::Single);
        let (at, rows) = shadow.expect("the binding names a shadow");
        let lends: with_shadow::Lends<'_> = &|_| None;
        let shadow = (at, rows, lends);
        let live = Live::at(engine, &clock, Instant::now(), None, None);
        let mut facts = single(seed);
        let (decision, said) =
            with_shadow::decide(engine, &pool, &workers, &live, &mut facts, &vetoed, shadow);
        let named = places(&decision);
        assert!(
            !named.is_empty() && named.iter().all(|place| [1, 3].contains(place)),
            "seed {seed}: {named:?}"
        );
        assert_eq!(*seen.lock(), [(0, false), (2, true)], "seed {seed}");
        let Shadow::Said(said) = said else {
            panic!("seed {seed}: the shadow decides, not {said:?}");
        };
        assert_eq!(said.kind, ShadowKind::Agreed, "seed {seed}");
    }
}

#[test]
fn a_request_under_a_veto_is_decided_over_a_list_at_both_kinds_of_entry() {
    let (_, shown, seen) = with_a_shown_stage(preset("random"));
    let engine = InProcess::new(shown);
    let list: Arc<[Arc<dyn Worker>]> = fleet(4).into();
    let members = PublishedList::new(Arc::clone(&list));
    let declined = (ShedReason::PolicyDeclined, "written-rows");
    for seed in 0..16 {
        let stated = Request {
            id: b"request",
            facts: single(seed),
            constraints: Constraints {
                stalled: &[1, 2],
                held: &[1],
                ..Constraints::default()
            },
        };
        let asks = Hands(stated, &members);
        let now = Instant::now();
        let bare = engine.decide_without_lease(&asks, now);
        let bare = bare.expect("a decision").0;
        let leased = engine.decide_under(GatewayId::LOCAL, &asks, now);
        let leased = leased.expect("a decision").whole().expect("no place").0;
        for decision in [&bare, &leased.decision] {
            if let Decision::Shed(shed) = decision {
                assert_ne!((shed.reason, shed.emptied_by), declined, "seed {seed}");
            }
            let named = places(decision);
            assert!(
                !named.is_empty() && named.iter().all(|place| [0, 3].contains(place)),
                "seed {seed}: {named:?}"
            );
            assert_eq!(*seen.lock(), [(1, true), (2, false)], "seed {seed}");
        }
    }
}

fn with_a_shown_canary(mut document: PolicySpec, percent: u8) -> (AppliedSpec, Seen) {
    document.generation = 1;
    let (catalog, seen) = catalog();
    let next = preset("random").profiles.into_values().next();
    let mut next = next.expect("the preset's profile");
    next.filter.push("shown".into());
    document.profiles.insert("zz-next".into(), next);
    let share = serde_json::json!({ "profile": "zz-next", "percent": percent });
    document.bindings[0].canary = serde_json::from_value(share).ok();
    assert!(document.bindings[0].canary.is_some());
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    (spec.expect("the catalog holds the stage"), seen)
}

#[test]
fn a_veto_beside_rows_a_canarys_plugin_is_shown_is_written_into_them() {
    let (spec, seen) = with_a_shown_canary(preset("round_robin"), 100);
    let workers = fleet(4);
    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let engine = spec.engine();
    let vetoed = Constraints {
        stalled: &[1, 3],
        held: &[3],
        ..Constraints::default()
    };
    for seed in 0..32 {
        let live = Live::at(engine, &clock, Instant::now(), None, None);
        let mut facts = single(seed);
        let decision = decide_by_canary(engine, &pool, &workers, &live, &mut facts, &vetoed);
        let named = places(&decision);
        assert!(!named.is_empty(), "seed {seed}: a pick, not a decline");
        assert!(
            named.iter().all(|place| [0, 2].contains(place)),
            "seed {seed}: {named:?}"
        );
        assert_eq!(*seen.lock(), [(1, false), (3, true)], "seed {seed}");
    }
}

#[test]
fn a_bindings_own_profile_decides_the_same_once_its_canary_shows_its_rows() {
    let masks: [(&[u32], &[u32]); 4] = [
        (&[1], &[]),
        (&[0, 2], &[2]),
        (&[0, 1, 2, 3], &[]),
        (&[0, 1, 2, 3], &[0, 3]),
    ];
    for policy in PRESETS {
        for (stalled, held) in masks {
            let mut plain = preset(policy);
            plain.generation = 1;
            let plain = AppliedSpec::validate(&plain).expect("the document validates");
            let (shown, _) = with_a_shown_canary(preset(policy), 50);
            let cx = Constraints {
                stalled,
                held,
                ..Constraints::default()
            };
            let mut rows = [Candidate::default(); 4];
            let inside = written(shown.engine(), MODEL, Phase::Single, &mut rows, &cx);
            assert!(inside.stalled.is_empty(), "{policy}: the veto is written");
            let workers = fleet(4);
            for seed in 0..16 {
                let beside = places(&decided(&plain, &workers, seed, &cx));
                let written = places(&decided(&shown, &workers, seed, &cx));
                let under = format!("{policy}, {stalled:?} held {held:?}, seed {seed}");
                assert!(!written.is_empty(), "{under}: a pick");
                assert_eq!(written, beside, "{under}");
                assert!(written.iter().all(|place| !held.contains(place)), "{under}");
            }
        }
    }
}

fn with_a_shown_shadow(mut document: PolicySpec) -> (AppliedSpec, Seen) {
    document.generation = 1;
    let (catalog, seen) = catalog();
    let next = preset("random").profiles.into_values().next();
    let mut next = next.expect("the preset's profile");
    next.filter.push("shown".into());
    document.profiles.insert("zz-next".into(), next);
    document.bindings[0].compare = Some(ShadowSpec::Profile("zz-next".into()));
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    (spec.expect("the catalog holds the stage"), seen)
}

#[test]
fn a_veto_beside_rows_a_shadows_plugin_is_shown_is_written_into_them() {
    let (spec, seen) = with_a_shown_shadow(preset("round_robin"));
    let workers = fleet(4);
    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let engine = spec.engine();
    let vetoed = Constraints {
        stalled: &[1, 3],
        held: &[3],
        ..Constraints::default()
    };
    for seed in 0..32 {
        let shadow = engine.shadow_for(MODEL, Phase::Single);
        let (at, rows) = shadow.expect("the binding names a shadow");
        let lends: with_shadow::Lends<'_> = &|_| None;
        let shadow = (at, rows, lends);
        let live = Live::at(engine, &clock, Instant::now(), None, None);
        let mut facts = single(seed);
        facts.budget_micros = u32::MAX;
        let (decision, said) =
            with_shadow::decide(engine, &pool, &workers, &live, &mut facts, &vetoed, shadow);
        let named = places(&decision);
        assert!(
            !named.is_empty() && named.iter().all(|place| [0, 2].contains(place)),
            "seed {seed}: {named:?}"
        );
        assert_eq!(*seen.lock(), [(1, false), (3, true)], "seed {seed}");
        let Shadow::Said(said) = said else {
            panic!("seed {seed}: the shadow decides, not {said:?}");
        };
        assert_ne!(said.kind, ShadowKind::Skipped, "seed {seed}");
    }
}

#[test]
fn a_bindings_own_profile_decides_the_same_once_its_shadow_shows_its_rows() {
    let masks: [(&[u32], &[u32]); 4] = [
        (&[1], &[]),
        (&[0, 2], &[2]),
        (&[0, 1, 2, 3], &[]),
        (&[0, 1, 2, 3], &[0, 3]),
    ];
    for policy in PRESETS {
        for (stalled, held) in masks {
            let mut plain = preset(policy);
            plain.generation = 1;
            let plain = AppliedSpec::validate(&plain).expect("the document validates");
            let (shown, _) = with_a_shown_shadow(preset(policy));
            let cx = Constraints {
                stalled,
                held,
                ..Constraints::default()
            };
            let mut rows = [Candidate::default(); 4];
            let inside = written(shown.engine(), MODEL, Phase::Single, &mut rows, &cx);
            assert!(inside.stalled.is_empty(), "{policy}: the veto is written");
            let workers = fleet(4);
            for seed in 0..16 {
                let beside = places(&decided(&plain, &workers, seed, &cx));
                let written = places(&decided(&shown, &workers, seed, &cx));
                let under = format!("{policy}, {stalled:?} held {held:?}, seed {seed}");
                assert!(!written.is_empty(), "{under}: a pick");
                assert_eq!(written, beside, "{under}");
                assert!(written.iter().all(|place| !held.contains(place)), "{under}");
            }
        }
    }
}

#[test]
fn hard_retry_written_vetoes_isolate_stalled_and_share_held_for_canary_and_shadow() {
    use crate::engine::view::HardExclusions;

    let check_sequence = |label: &str, mut run: Box<dyn FnMut(&Constraints<'_>) -> u32>| {
        let hard = HardExclusions {
            places: &[0],
            engines: &[],
            stalled_digest: None,
            written_stalled: false,
        };
        let stalled_a: Vec<u32> = (1..16).filter(|p| !matches!(p, 1 | 5)).collect();
        let stalled_b: Vec<u32> = (1..16).filter(|p| !matches!(p, 7 | 11)).collect();
        let mut stalled_c = vec![0];
        stalled_c.extend_from_slice(&stalled_a);
        let cx_a = Constraints {
            stalled: &stalled_a,
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let cx_b = Constraints {
            stalled: &stalled_b,
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let cx_c = Constraints {
            stalled: &stalled_c,
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let cx_held = Constraints {
            stalled: &stalled_a,
            held: &[2],
            hard_excluded: Some(&hard),
            ..Constraints::default()
        };
        let (mut picks_a, mut picks_b) = (Vec::new(), Vec::new());
        for _ in 0..4 {
            picks_a.push(run(&cx_a));
            picks_b.push(run(&cx_b));
        }
        assert!(
            picks_a.iter().all(|&p| p == 1 || p == 5) && picks_a.windows(2).all(|w| w[0] != w[1]),
            "{label} a: {picks_a:?}"
        );
        assert!(
            picks_b.iter().all(|&p| p == 7 || p == 11) && picks_b.windows(2).all(|w| w[0] != w[1]),
            "{label} b: {picks_b:?}"
        );
        let mut picks_shared = Vec::new();
        for cx in [&cx_a, &cx_c, &cx_held, &cx_a, &cx_held, &cx_c] {
            picks_shared.push(run(cx));
        }
        assert!(
            picks_shared.iter().all(|&p| p == 1 || p == 5)
                && picks_shared.windows(2).all(|w| w[0] != w[1]),
            "{label} shared: {picks_shared:?}"
        );
    };

    let workers = fleet(16);
    let clock = DecisionClock::new();

    let probe_cx = Constraints {
        stalled: &[1],
        ..Constraints::default()
    };
    let mut probe_rows = [Candidate::default(); 16];

    // Shown primary alongside a plain `round_robin` canary exercises `by_canary_as`.
    let (mut canary_doc, canary_cat) = (preset("random"), catalog());
    canary_doc.generation = 1;
    for profile in canary_doc.profiles.values_mut() {
        profile.filter.push("shown".into());
    }
    let rr_canary = preset("round_robin")
        .profiles
        .into_values()
        .next()
        .expect("round_robin profile");
    canary_doc.profiles.insert("zz-rr".into(), rr_canary);
    canary_doc.bindings[0].canary =
        serde_json::from_value(serde_json::json!({ "profile": "zz-rr", "percent": 100 })).ok();
    let canary_spec =
        AppliedSpec::validate_in(&canary_doc, &canary_cat.0, &[]).expect("valid canary spec");
    assert!(written(
        canary_spec.engine(),
        MODEL,
        Phase::Single,
        &mut probe_rows,
        &probe_cx
    )
    .stalled
    .is_empty());
    let canary_pool = PoolRecords::new(&workers, &canary_spec, &clock);
    let canary_engine = canary_spec.engine();
    check_sequence(
        "canary",
        Box::new(|cx| {
            let live = Live::at(canary_engine, &clock, Instant::now(), None, None);
            let mut facts = single(0);
            let decision =
                decide_by_canary(canary_engine, &canary_pool, &workers, &live, &mut facts, cx);
            *places(&decision).first().expect("pick")
        }),
    );

    // Plain `round_robin` primary with a shown shadow exercises `single::pass` and `with_shadow`.
    let (shadow_spec, _) = with_a_shown_shadow(preset("round_robin"));
    assert!(written(
        shadow_spec.engine(),
        MODEL,
        Phase::Single,
        &mut probe_rows,
        &probe_cx
    )
    .stalled
    .is_empty());
    let shadow_pool = PoolRecords::new(&workers, &shadow_spec, &clock);
    let shadow_engine = shadow_spec.engine();
    check_sequence(
        "single-with-shown-shadow",
        Box::new(|cx| {
            let decision = decided(&shadow_spec, &workers, 0, cx);
            *places(&decision).first().expect("pick")
        }),
    );
    check_sequence(
        "shadow",
        Box::new(|cx| {
            let (at, rows) = shadow_engine
                .shadow_for(MODEL, Phase::Single)
                .expect("shadow binding");
            let lends: with_shadow::Lends<'_> = &|_| None;
            let live = Live::at(shadow_engine, &clock, Instant::now(), None, None);
            let mut facts = single(0);
            facts.budget_micros = u32::MAX;
            let (decision, _) = with_shadow::decide(
                shadow_engine,
                &shadow_pool,
                &workers,
                &live,
                &mut facts,
                cx,
                (at, rows, lends),
            );
            *places(&decision).first().expect("pick")
        }),
    );

    // A `not-tried`-only primary alongside a shown shadow ignores `stalled` and must share one
    // rotation across alternating `stalled` masks even though `vetoes::written` clears them.
    let mut not_tried_doc = preset("round_robin");
    for profile in not_tried_doc.profiles.values_mut() {
        profile.filter.retain(|spec| spec.name() == "not-tried");
        if profile.filter.is_empty() {
            profile.filter.push("not-tried".into());
        }
    }
    let (nt_spec, _) = with_a_shown_shadow(not_tried_doc);
    let nt_pool = PoolRecords::new(&workers, &nt_spec, &clock);
    let nt_engine = nt_spec.engine();
    let hard = HardExclusions {
        places: &[0],
        engines: &[],
        stalled_digest: None,
        written_stalled: false,
    };
    let stalled_a: Vec<u32> = (1..16).filter(|p| !matches!(p, 1 | 5)).collect();
    let stalled_b: Vec<u32> = (1..16).filter(|p| !matches!(p, 7 | 11)).collect();
    let cx_a = Constraints {
        stalled: &stalled_a,
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let cx_b = Constraints {
        stalled: &stalled_b,
        hard_excluded: Some(&hard),
        ..Constraints::default()
    };
    let mut nt_picks = Vec::new();
    for step in 0..8 {
        let cx = if step % 2 == 0 { &cx_a } else { &cx_b };
        let (at, rows) = nt_engine
            .shadow_for(MODEL, Phase::Single)
            .expect("shadow binding");
        let lends: with_shadow::Lends<'_> = &|_| None;
        let live = Live::at(nt_engine, &clock, Instant::now(), None, None);
        let mut facts = single(0);
        facts.budget_micros = u32::MAX;
        let (decision, _) = with_shadow::decide(
            nt_engine,
            &nt_pool,
            &workers,
            &live,
            &mut facts,
            cx,
            (at, rows, lends),
        );
        nt_picks.push(*places(&decision).first().expect("pick") as usize);
    }
    for w in nt_picks.windows(2) {
        let expected = 1 + ((w[0] - 1 + 1) % 15);
        assert_eq!(
            w[1], expected,
            "not-tried primary must share cursor: {nt_picks:?}"
        );
    }
}
