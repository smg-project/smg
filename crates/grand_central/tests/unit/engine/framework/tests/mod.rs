use std::{
    sync::{mpsc, Arc, Mutex, Once},
    time::Duration,
};

use super::{stage_plan::StagePlan, *};
use crate::{
    document::spec::{self, PolicySpec, Recovery, RulePlaced},
    engine::{
        decision::{self, Pair},
        sticky_sessions::{DecodeVerdict, SessionExpiry, SessionSides},
        view::{self, AffinityFacts, Health, Identity, MediaCounts, Role, Session, WorkerId},
    },
    policies::{
        manual::Manual,
        passthrough::Passthrough,
        power_of_two::{PowerOfTwo, PowerOfTwoCountFirst, PowerOfTwoMetric},
        random::Random,
        round_robin::RoundRobin,
    },
    stages::{
        filters::{HasRoom, Healthy, NotOverloaded, NotTried},
        pickers::{self, Best, CountFirst},
        scorers::{self, LeastRequests},
    },
    tracking::lease::{Lease, Membership, Outcome, ReleaseReason, Side, Signal},
};

#[cfg(feature = "in-process")]
mod binding_rest;
#[path = "pair/class_tables.rs"]
mod class_tables;
mod columns_and_named_rows;
#[path = "pair/decode_again.rs"]
mod decode_again;
mod draws;
mod epd_plan;
mod folded_filters;
mod pair_sessions;
#[path = "pair/pairs.rs"]
mod pairs;
mod profile_run;
mod ranks;
mod session_bounds;
mod sessions;
mod shadow_decisions;
mod shadow_reads;
mod sheds;
#[path = "pair/side_traces.rs"]
mod side_traces;
mod stage_cost;
mod stage_plan;

impl Binding {
    fn matches(&self, model: &str, phase: Phase) -> bool {
        self.pattern().glob().covers(&self.model, model) && self.covers(phase)
    }
}

fn candidate(position: u32, in_flight: u32) -> Candidate {
    Candidate {
        position,
        id: WorkerId(100 + u64::from(position)),
        key: 100 + position,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        in_flight,
        ..Candidate::default()
    }
}

fn least_requests_profile() -> Profile {
    Profile {
        name: "least".into(),
        filters: vec![Box::new(Healthy), Box::new(NotTried)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(LeastRequests),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    }
}

fn engine() -> Engine {
    Engine::new(
        vec![least_requests_profile()],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    )
}

fn strict_profile() -> Profile {
    Profile {
        name: "strict".into(),
        filters: vec![Box::new(Healthy), Box::new(NotOverloaded)],
        scorers: vec![],
        picker: Box::new(Best),
    }
}

fn strict_engine() -> Engine {
    Engine::new(
        vec![strict_profile()],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    )
}

fn pair_binding() -> Binding {
    Binding {
        model: "*".into(),
        plan: Plan::PdPair,
        profile: 0,
        decode_profile: Some(0),
        shadow: None,
        decode_shadow: None,
        sessions: None,
    }
}

fn decide_pair(engine: &Engine, prefills: &[Candidate], decodes: &[Candidate]) -> Decision {
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        PairPools {
            prefills,
            decodes,
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    )
}

fn single_binding() -> Binding {
    Binding {
        plan: Plan::Single,
        decode_profile: None,
        ..pair_binding()
    }
}

fn held(overlaps: &[u32]) -> Vec<AffinityFacts> {
    overlaps
        .iter()
        .map(|&overlap_blocks| AffinityFacts {
            overlap_blocks,
            ..AffinityFacts::default()
        })
        .collect()
}

fn paired(n: u32) -> Vec<Candidate> {
    (0..n)
        .map(|position| Candidate {
            pair_class: 1,
            ..candidate(position, 0)
        })
        .collect()
}

fn lead(decision: &Decision) -> Option<u32> {
    decision
        .pick()
        .and_then(|pick| pick.targets.first().map(|target| target.position))
}

#[derive(Debug)]
struct Handed(Arc<Mutex<Vec<u32>>>);

impl Lifecycle for Handed {}

impl Scorer for Handed {
    fn name(&self) -> &'static str {
        "handed"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        assert_eq!(out.len(), kept.len(), "one score a row handed");
        *self.0.lock().expect("the probe's rows") = kept.to_vec();
        for (o, &row) in out.iter_mut().zip(kept) {
            *o = candidates[row as usize].position as f32 / 8.0;
        }
        TieBand::NORMALIZED
    }
}

fn probed(
    picker: Box<dyn Picker>,
    sessions: Option<SessionRule>,
) -> (Engine, Arc<Mutex<Vec<u32>>>) {
    let handed = Arc::new(Mutex::new(Vec::new()));
    let engine = Engine::new(
        vec![Profile {
            name: "probed".into(),
            filters: vec![Box::new(Healthy)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(Handed(Arc::clone(&handed))),
                weight: 1.0,
            }],
            picker,
        }],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions,
        }],
        1,
        Needs::default(),
    );
    (engine, handed)
}

#[derive(Debug)]
struct RefusesClass(u32);

impl Lifecycle for RefusesClass {}

impl Picker for RefusesClass {
    fn name(&self) -> &'static str {
        "refuses-class"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        let Some(first) = kept.first().map(|&row| &candidates[row as usize]) else {
            return;
        };
        if first.pair_class != self.0 {
            out.push(target_of(first));
        }
    }
}

fn table_of(lists: &[&[u32]]) -> (Vec<u32>, Vec<u32>) {
    let ends = lists
        .iter()
        .scan(0u32, |end, list| {
            *end += list.len() as u32;
            Some(*end)
        })
        .collect();
    (ends, lists.concat())
}

fn classed_rows(classes: &[u32]) -> Vec<Candidate> {
    classes
        .iter()
        .zip(0u32..)
        .map(|(&pair_class, position)| Candidate {
            pair_class,
            ..candidate(position, 0)
        })
        .collect()
}

fn decodes_of(decision: &Decision) -> Vec<u32> {
    let mut decodes: Vec<u32> = decision
        .pick()
        .into_iter()
        .flat_map(|pick| pick.targets.iter())
        .filter_map(|target| target.pair.map(|pair| pair.decode_position))
        .collect();
    decodes.sort_unstable();
    decodes
}

fn shed_of(decision: &Decision) -> Option<(ShedReason, &'static str)> {
    match decision {
        Decision::Shed(shed) => Some((shed.reason, shed.emptied_by)),
        _ => None,
    }
}

fn strict_pair_engine() -> Engine {
    Engine::new(
        vec![strict_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    )
}

fn round_robin_profile() -> Profile {
    Profile {
        name: "rotated".into(),
        filters: vec![Box::new(Healthy), Box::new(NotOverloaded)],
        scorers: vec![],
        picker: Box::new(RoundRobin::new()),
    }
}

fn pair_engine(profile: Profile) -> Engine {
    Engine::new(vec![profile], vec![pair_binding()], 1, Needs::default())
}

#[derive(Debug)]
struct FirstKept;

impl Lifecycle for FirstKept {}

impl Picker for FirstKept {
    fn name(&self) -> &'static str {
        "first-kept"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        if let Some(&row) = kept.first() {
            out.push(target_of(&candidates[row as usize]));
        }
    }
}

const SESSIONS: SessionRule = SessionRule {
    assignment: Assignment::Delegate,
    inflight_cap: 2,
    ttl_micros: None,
    sweep_micros: 0,
    recovery: Recovery::Latest,
    rule_placed: RulePlaced::Told,
    sides: SessionSides::Any,
};

fn session_engine(rule: SessionRule) -> Engine {
    session_engine_of(least_requests_profile(), rule)
}

fn session_engine_of(profile: Profile, rule: SessionRule) -> Engine {
    Engine::new(
        vec![profile],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: Some(rule),
        }],
        1,
        Needs::default(),
    )
}

fn session(key: u64) -> Session {
    RequestFacts {
        model: "m",
        session_key: Identity::hashed(key),
        ..RequestFacts::default()
    }
    .session()
}

fn decide_keyed(engine: &Engine, pool: &[Candidate], key: u64, now: u64) -> Decision {
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(key),
        now_micros: now,
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    engine.decide(
        &facts,
        &PoolFacts::default(),
        pool,
        &Constraints::default(),
        &mut scratch,
    )
}

fn place_keyed(engine: &Engine, pool: &[Candidate], key: u64, now: u64) -> Target {
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(key),
        now_micros: now,
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        pool,
        &Constraints::default(),
        &mut scratch,
    );
    let pick = decision.pick().expect("a pick");
    let target = *pick.targets.first().expect("a target");
    let lease = Lease {
        session: facts.session(),
        session_verdict: pick.session_verdict,
        issued_micros: now,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    target
}

fn manual_profile() -> Profile {
    Profile {
        name: "manual".into(),
        filters: vec![Box::new(Healthy), Box::new(NotTried)],
        scorers: vec![],
        picker: Box::new(Manual),
    }
}

fn encode_candidate(position: u32, ec_compatible: bool, vision: bool) -> Candidate {
    Candidate {
        role: Role::Encode,
        ec_compatible,
        vision,
        ..candidate(position, 0)
    }
}

fn encode_facts(images: u16) -> RequestFacts<'static> {
    RequestFacts {
        model: "m",
        phase: Phase::Encode,
        media: MediaCounts {
            images,
            ..MediaCounts::default()
        },
        ..RequestFacts::default()
    }
}

fn pool_of(rows: u32, refused: impl Fn(u32) -> bool) -> Vec<Candidate> {
    (0..rows)
        .map(|i| Candidate {
            health: Health {
                healthy: !refused(i),
                ..Health::default()
            },
            ..candidate(i, i % 5)
        })
        .collect()
}

fn preset(name: &str) -> Engine {
    let document = match name {
        "power_of_two/requests" => PolicySpec::power_of_two(PowerOfTwoMetric::Requests),
        name => PolicySpec::preset(name),
    };
    document
        .expect("a preset")
        .validate()
        .expect("the preset validates")
}

fn request(seed: u64) -> RequestFacts<'static> {
    RequestFacts {
        model: "m",
        seed: Draw::new(seed).next_u64(),
        ..RequestFacts::default()
    }
}

fn whole_pass(engine: &Engine, facts: &RequestFacts<'_>, pool: &[Candidate]) -> Decision {
    let (entry, index, _) = engine
        .resolve(facts.model, Phase::Single)
        .expect("a binding");
    run_whole(
        engine,
        index,
        facts,
        &PoolFacts::default(),
        Set {
            candidates: pool,
            class: None,
            partnered: None,
            fold: None,
            encode: false,
            vetoed: entry.vetoed,
            fence: SetFence::Unloaded(None),
        },
        &Constraints::default(),
        &mut Buffers::default(),
    )
}

fn drawn(engine: &Engine, facts: &RequestFacts<'_>, pool: &[Candidate]) -> Decision {
    engine.decide(
        facts,
        &PoolFacts::default(),
        pool,
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

fn positions(decision: &Decision) -> Vec<u32> {
    decision.pick().map_or_else(Vec::new, |pick| {
        pick.targets.iter().map(|t| t.position).collect()
    })
}

#[derive(Debug)]
struct Hosted(Box<dyn Filter>);
impl Filter for Hosted {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn soft(&self) -> bool {
        self.0.soft()
    }

    fn row_wise(&self) -> bool {
        self.0.row_wise()
    }

    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
        self.0.keep(facts, c, cx)
    }
}

#[test]
fn a_storm_of_payloads_whose_drop_panics_leaves_none_alive() {
    use std::{
        panic::resume_unwind,
        sync::atomic::{AtomicUsize, Ordering},
    };

    static ALIVE: AtomicUsize = AtomicUsize::new(0);

    struct Chained {
        left: usize,
    }

    impl Chained {
        fn boxed(left: usize) -> Box<Self> {
            ALIVE.fetch_add(1, Ordering::Relaxed);
            Box::new(Self { left })
        }
    }

    impl Drop for Chained {
        fn drop(&mut self) {
            ALIVE.fetch_sub(1, Ordering::Relaxed);
            if self.left > 0 {
                resume_unwind(Self::boxed(self.left - 1));
            }
        }
    }

    for _ in 0..100_000 {
        release(Chained::boxed(1));
    }
    assert_eq!(
        ALIVE.load(Ordering::Relaxed),
        0,
        "payloads alive after a storm of drops that panic"
    );
    // The two chains use literal numbers, never the constant: a depth off by one fails one of them.
    release(Chained::boxed(3));
    assert_eq!(
        ALIVE.load(Ordering::Relaxed),
        0,
        "a chain of the depth's four payloads is freed whole"
    );
    release(Chained::boxed(4));
    assert_eq!(
        ALIVE.load(Ordering::Relaxed),
        1,
        "a chain one past the depth ends there, with one payload forgotten"
    );
}
