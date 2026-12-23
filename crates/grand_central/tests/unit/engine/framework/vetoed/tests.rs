use std::{
    cell::Cell,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock, Weak,
    },
};

use crate::{
    document::spec::{
        AppliedSpec, Assignment, Needs, OverloadSpec, PickSpec, PolicySpec, PrefixAffinityParams,
        Recovery, RulePlaced,
    },
    engine::{
        decision::{Decision, LiftedVeto, ShedReason, Survivors, Targets},
        framework::{
            Binding, DecisionScope, Engine, Filter, FirstPartners, Marks, PairPools, PairSide,
            PairTable, Picker, Plan, Profile, Scorer, Scratch, TieBand, WeightedScorer, DRAW_FROM,
            PARTNERED, WRITTEN_ROWS,
        },
        masks::take_cursor_steps,
        sticky_sessions::{SessionRule, SessionVerdict},
        view::{
            AffinityFacts, AffinityHolder, AffinityRows, Candidate, Constraints, Engines, Health,
            Identity, Phase, PoolFacts, RequestFacts, WorkerId,
        },
    },
    policies::{
        cache_aware::{Gates, PrefixAffinity},
        consistent_hashing::ConsistentHash,
        manual::Manual,
    },
    stages::{
        filters::{HasCapacity, HasRoom, Healthy, NotOverloaded, NotTried},
        lifecycle::Lifecycle,
        pickers::Best,
        registry::StageRegistry,
        scorers::LeastRequests,
    },
    tracking::lease::{Lease, Side},
};

mod from_flags;
mod keyed_sessions;
mod liveness;
mod overload;
mod pair;
mod pair_lift;
mod pair_shadows;
mod sampled;
mod weighed_fallback;

thread_local! {
    pub(super) static PAIR_ROW_READS: Cell<usize> = const { Cell::new(0) };
    pub(super) static PARTNER_ROWS: Cell<usize> = const { Cell::new(0) };
}

fn capacity_spec(binding: &str) -> PolicySpec {
    serde_yaml::from_str(&format!(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  bare: {{ filter: [healthy, has-capacity], pick: round-robin }}
  other: {{ filter: [healthy, not-overloaded], pick: round-robin }}
  refuse:
    filter: [healthy, {{has-capacity: {{refuse_when_all_overloaded: true}}}}]
    pick: round-robin
  steer:
    filter: [healthy, {{has-capacity: {{refuse_when_all_overloaded: false}}}}]
    pick: round-robin
bindings:
  - {{ match: {{model: "*"}}, {binding} }}"#
    ))
    .expect("a binding with capacity filters")
}

fn over(position: u32, in_flight: u32) -> Candidate {
    Candidate {
        position,
        id: WorkerId(100 + u64::from(position)),
        key: 100 + position,
        health: Health {
            healthy: true,
            overloaded: true,
            ..Health::default()
        },
        in_flight,
        ..Candidate::default()
    }
}

fn engine_of(preset: &str, shed: bool) -> Engine {
    let mut spec = PolicySpec::preset(preset).expect("the preset's form");
    if shed {
        spec.bindings
            .first_mut()
            .expect("the preset's binding")
            .overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    spec.validate().expect("the preset builds")
}

fn by_load(shed: bool) -> Engine {
    let mut spec = PolicySpec::preset("round_robin").expect("the preset's form");
    for profile in spec.profiles.values_mut() {
        profile.score = vec!["least-requests".into()];
        profile.pick = PickSpec::Name("best".into());
    }
    if shed {
        spec.bindings
            .first_mut()
            .expect("the preset's binding")
            .overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    spec.validate().expect("the document builds")
}

fn engine_filtering(filters: &[&str], shed: bool) -> Engine {
    let mut spec = PolicySpec::preset("round_robin").expect("the preset's form");
    for profile in spec.profiles.values_mut() {
        profile.filter = filters.iter().map(|&name| name.into()).collect();
        profile.score = vec!["least-requests".into()];
        profile.pick = PickSpec::Name("best".into());
    }
    if shed {
        spec.bindings
            .first_mut()
            .expect("the preset's binding")
            .overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    spec.validate().expect("the document builds")
}

fn facts(seed: u64) -> RequestFacts<'static> {
    RequestFacts {
        model: "m",
        seed,
        session_counted: true,
        ..RequestFacts::default()
    }
}

fn decide(engine: &Engine, facts: &RequestFacts<'_>, pool: &[Candidate]) -> Decision {
    engine.decide(
        facts,
        &PoolFacts::default(),
        pool,
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

#[derive(Debug)]
struct Refuses(Arc<AtomicUsize>);
impl Filter for Refuses {
    fn name(&self) -> &'static str {
        "refuses"
    }
    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        self.0.fetch_add(1, Ordering::Relaxed);
        false
    }
}

fn order(decision: &Decision) -> Vec<u32> {
    let pick = decision.pick().expect("a pick");
    pick.targets.iter().map(|t| t.position).collect()
}

fn shed_of(decision: &Decision) -> (ShedReason, &'static str) {
    match decision {
        Decision::Shed(shed) => (shed.reason, shed.emptied_by),
        other => panic!("not a shed: {other:?}"),
    }
}

fn sided(decision: &Decision) -> ((ShedReason, &'static str), Option<PairSide>) {
    match decision {
        Decision::Shed(shed) => ((shed.reason, shed.emptied_by), shed.side),
        other => panic!("not a shed: {other:?}"),
    }
}

fn pairs_side_shed(
    veto: Box<dyn Filter>,
    prefills: [Candidate; 2],
    masks: (&[u32], &[u32]),
) -> ((ShedReason, &'static str), usize) {
    let asked = Arc::new(AtomicUsize::new(0));
    let prefill_side = Profile {
        name: "counted".into(),
        filters: vec![veto, Box::new(Refuses(Arc::clone(&asked)))],
        scorers: vec![],
        picker: Box::new(Best),
    };
    let decode_side = Profile {
        name: "plain".into(),
        filters: vec![Box::new(NotOverloaded)],
        scorers: vec![],
        picker: Box::new(Best),
    };
    let engine = Engine::new(
        vec![prefill_side, decode_side],
        vec![Binding {
            model: "*".into(),
            plan: Plan::PdPair,
            profile: 0,
            decode_profile: Some(1),
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    let paired = |mut worker: Candidate| {
        worker.pair_class = 1;
        worker
    };
    let prefills = prefills.map(paired);
    let mut free = paired(over(0, 0));
    free.health.overloaded = false;
    let decodes = [free];
    let decision = engine.decide_pair(
        &facts(1),
        &PoolFacts::default(),
        PairPools {
            prefills: &prefills,
            decodes: &decodes,
            ..PairPools::default()
        },
        &Constraints {
            stalled: masks.0,
            held: masks.1,
            ..Constraints::default()
        },
        &Constraints::default(),
        &mut Scratch::new(),
    );
    (shed_of(&decision), asked.load(Ordering::Relaxed))
}

fn pair_engine(shed: bool) -> Engine {
    pair_engine_of(shed, [vetoes(), vetoes()])
}

fn vetoes() -> Vec<Box<dyn Filter>> {
    vec![Box::new(Healthy), Box::new(NotOverloaded)]
}

fn pair_engine_of(shed: bool, [prefill, decode]: [Vec<Box<dyn Filter>>; 2]) -> Engine {
    pair_engine_holding(shed, [prefill, decode], [None, None])
}

#[derive(Clone, Copy, Debug)]
struct Holds {
    holder: u32,
    reads: bool,
    weighs: bool,
}

impl Lifecycle for Holds {}

impl Scorer for Holds {
    fn name(&self) -> &'static str {
        "holds"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (score, &row) in out.iter_mut().zip(kept) {
            let holds = candidates[row as usize].position == self.holder;
            *score = if holds { 1.0 } else { 0.0 };
        }
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs {
            affinity: self.reads,
            ..Needs::default()
        }
    }

    fn balances_load_against_affinity(&self) -> bool {
        self.weighs
    }
}

fn pair_engine_holding(
    shed: bool,
    [prefill, decode]: [Vec<Box<dyn Filter>>; 2],
    holds: [Option<Holds>; 2],
) -> Engine {
    pair_engine_shadowed(shed, [prefill, decode, vetoes()], holds)
}

fn pair_engine_shadowed(
    shed: bool,
    [prefill, decode, twin]: [Vec<Box<dyn Filter>>; 3],
    [live, shadow]: [Option<Holds>; 2],
) -> Engine {
    let side = |name: &str, filters, holds: Option<Holds>| Profile {
        name: name.into(),
        filters,
        scorers: vec![WeightedScorer {
            scorer: holds.map_or_else(
                || Box::new(LeastRequests) as Box<dyn Scorer>,
                |holds| Box::new(holds),
            ),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let mut engine = Engine::new(
        vec![
            side("prefill", prefill, live),
            side("decode", decode, None),
            side("twin", vetoes(), None),
            side("prefill-twin", twin, shadow),
        ],
        vec![Binding {
            model: "*".into(),
            plan: Plan::PdPair,
            profile: 0,
            decode_profile: Some(1),
            shadow: Some(3),
            decode_shadow: Some(2),
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    if shed {
        engine.shed_when_all_vetoed(0);
    }
    engine
}

fn classed(mut worker: Candidate, class: u32) -> Candidate {
    worker.pair_class = class;
    worker
}

fn decide_pair(engine: &Engine, prefills: &[Candidate], decodes: &[Candidate]) -> Decision {
    let pools = PairPools {
        prefills,
        decodes,
        ..PairPools::default()
    };
    engine.decide_pair(
        &facts(1),
        &PoolFacts::default(),
        pools,
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

fn pair_of(decision: &Decision) -> (u32, u32) {
    let pick = decision.pick().expect("a pick");
    let first = pick.targets.first().expect("a target");
    let decode = first.pair.expect("a pair's target").decode_position;
    (first.position, decode)
}

fn first_pools<'a>(prefills: &'a [Candidate], decodes: &'a [Candidate]) -> PairPools<'a> {
    PairPools {
        prefills,
        decodes,
        table: PairTable::new(&[2, 4], &[1, 2, 1, 2]),
        first: FirstPartners::new(&[1, 1], &[1]),
        ..PairPools::default()
    }
}

fn counted(veto: Box<dyn Filter>, veto_first: bool) -> (Engine, Arc<AtomicUsize>) {
    counted_among(|refuses| {
        if veto_first {
            vec![veto, refuses]
        } else {
            vec![refuses, veto]
        }
    })
}

fn counted_among(
    listed: impl FnOnce(Box<dyn Filter>) -> Vec<Box<dyn Filter>>,
) -> (Engine, Arc<AtomicUsize>) {
    let asked = Arc::new(AtomicUsize::new(0));
    let filters = listed(Box::new(Refuses(Arc::clone(&asked))));
    let engine = Engine::new(
        vec![Profile {
            name: "counted".into(),
            filters,
            scorers: vec![],
            picker: Box::new(Best),
        }],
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
    );
    (engine, asked)
}

fn free(position: u32, in_flight: u32) -> Candidate {
    let mut worker = over(position, in_flight);
    worker.health.overloaded = false;
    worker
}

fn keyed(key: &'static str) -> RequestFacts<'static> {
    RequestFacts {
        session_key: Identity::plain(key),
        ..facts(1)
    }
}

fn ring_order(engine: &Engine, facts: &RequestFacts<'_>, pool: &[Candidate]) -> Vec<u32> {
    let mut probe = pool.to_vec();
    for worker in &mut probe {
        worker.health.overloaded = false;
    }
    let mut walk = Vec::with_capacity(pool.len());
    while walk.len() < pool.len() {
        let member = order(&decide(engine, facts, &probe))[0];
        walk.push(member);
        probe[member as usize].health.healthy = false;
    }
    walk
}

fn ring_under_a_rule(assignment: Assignment) -> Engine {
    ring_under(assignment, None, None)
}

fn ring_under_a_cap(cap: u16) -> Engine {
    ring_under(Assignment::Delegate, Some(cap), None)
}

fn ring_under_a_ttl(ttl_s: u32) -> Engine {
    ring_under(Assignment::Delegate, None, Some(ttl_s))
}

fn ring_under(assignment: Assignment, cap: Option<u16>, ttl_s: Option<u32>) -> Engine {
    let mut spec = PolicySpec::preset("consistent_hashing").expect("the preset's form");
    let manual = PolicySpec::preset("manual").expect("the preset's form");
    let mut rule = manual.rule(0).cloned().expect("the manual preset's rule");
    rule.assignment = assignment;
    if let Some(cap) = cap {
        rule.inflight_cap = cap;
    }
    if let Some(ttl_s) = ttl_s {
        rule.ttl_s = ttl_s;
    }
    spec.view.headers = manual.view.headers.clone();
    // The rule names the key's header, so the view leaves out the ring's block.
    spec.view.routing_key = None;
    spec.set_rule(0, Some(rule));
    spec.validate().expect("the document builds")
}

fn dispatched(engine: &Engine, pool: &[Candidate], now: u64) -> u32 {
    let request = RequestFacts {
        session_key: Identity::plain("k1"),
        now_micros: now,
        ..facts(now)
    };
    let decision = decide(engine, &request, pool);
    let pick = *decision.pick().expect("a pick");
    let target = *pick.targets.first().expect("a target");
    let lease = Lease {
        issued_micros: now,
        session: request.session(),
        session_verdict: pick.session_verdict,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    target.position
}

#[derive(Debug, Default)]
struct Scope {
    opened: AtomicUsize,
    closed: AtomicUsize,
}

impl DecisionScope for Scope {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        self.opened.fetch_add(1, Ordering::Relaxed);
    }
    fn close(&self) {
        self.closed.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Debug, Default)]
struct Gap {
    engine: OnceLock<Weak<Engine>>,
    staged: Mutex<Vec<Candidate>>,
}

#[derive(Debug)]
struct InTheGap(Arc<Gap>);

impl Filter for InTheGap {
    fn name(&self) -> &'static str {
        "in_the_gap"
    }
    fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, cx: &Constraints<'_>) -> bool {
        if cx.overload_lifted {
            let staged = std::mem::take(&mut *self.0.staged.lock().expect("the staged pool"));
            if let Some(engine) = self.0.engine.get().and_then(Weak::upgrade) {
                if !staged.is_empty() {
                    let mut scratch = Scratch::new();
                    let _ = engine.decide(
                        facts,
                        &PoolFacts::default(),
                        &staged,
                        &Constraints::default(),
                        &mut scratch,
                    );
                }
            }
        }
        true
    }
}

fn ring_behind(last: Box<dyn Filter>, rule: Option<SessionRule>) -> Engine {
    let mut engine = Engine::new(
        vec![Profile {
            name: "ring".into(),
            filters: vec![Box::new(Healthy), Box::new(NotOverloaded), last],
            scorers: vec![WeightedScorer {
                scorer: Box::new(ConsistentHash::new(None)),
                weight: 1.0,
            }],
            picker: Box::new(Best),
        }],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: rule,
        }],
        1,
        Needs::default(),
    );
    engine.places_by_key(0);
    engine
}

fn ring_with_a_gap(rule: Option<SessionRule>) -> (Arc<Engine>, Arc<Gap>) {
    let gap = Arc::new(Gap::default());
    let engine = Arc::new(ring_behind(Box::new(InTheGap(Arc::clone(&gap))), rule));
    gap.engine
        .set(Arc::downgrade(&engine))
        .expect("the engine is set once");
    (engine, gap)
}

#[test]
fn a_claim_made_in_the_gap_is_followed_onto_a_worker_the_lift_keeps() {
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let (ringed, _) = ring_with_a_gap(None);
    let (engine, gap) = ring_with_a_gap(Some(rule));
    let mut pool = [free(0, 4), free(1, 4), free(2, 4), free(3, 4)];
    let ring = ring_order(&ringed, &keyed("k1"), &pool);
    let mut theirs = pool.to_vec();
    theirs[ring[0] as usize].health.healthy = false;
    *gap.staged.lock().expect("the staged pool") = theirs;
    pool[ring[1] as usize].health.overloaded = true;
    let decision = decide(&engine, &keyed("k1"), &pool);
    assert!(
        gap.staged.lock().expect("the staged pool").is_empty(),
        "the other decision ran"
    );
    assert_eq!(order(&decision)[..2], [ring[1], ring[0]]);
    assert_eq!(
        decision.pick().expect("a pick").session_verdict,
        SessionVerdict::Pinned,
        "the claim of record is the other decision's"
    );
}

#[test]
fn a_followed_claim_names_no_alternate_at_the_rules_cap() {
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 2,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let (ringed, _) = ring_with_a_gap(None);
    let mut pool = [free(0, 4), free(1, 4), free(2, 4), free(3, 4)];
    let ring = ring_order(&ringed, &keyed("k1"), &pool);
    let (engine, gap) = ring_with_a_gap(Some(rule));
    let mut theirs = pool.to_vec();
    theirs[ring[0] as usize].health.healthy = false;
    *gap.staged.lock().expect("the staged pool") = theirs;
    pool[ring[0] as usize].session_in_flight = 2;
    let decision = decide(&engine, &keyed("k1"), &pool);
    assert!(
        gap.staged.lock().expect("the staged pool").is_empty(),
        "the other decision ran"
    );
    let pick = decision.pick().expect("a pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(
        order(&decision),
        [ring[1], ring[2], ring[3]],
        "the free alternates alone"
    );
}

#[test]
fn a_claim_made_in_the_gap_beside_a_standing_pin_is_followed() {
    for recovery in [Recovery::Original, Recovery::Latest] {
        let rule = SessionRule {
            assignment: Assignment::Delegate,
            inflight_cap: 0,
            ttl_micros: None,
            sweep_micros: 0,
            recovery,
            rule_placed: RulePlaced::Told,
            sides: Default::default(),
        };
        let (ringed, _) = ring_with_a_gap(None);
        let (engine, gap) = ring_with_a_gap(Some(rule));
        let mut pool = [free(0, 4), free(1, 4), free(2, 4), free(3, 4)];
        let ring = ring_order(&ringed, &keyed("k1"), &pool);
        let request = keyed("k1");
        let pinned = ring[2] as usize;
        let table = engine.sessions();
        table.lookup(request.session(), request.now_micros, &rule);
        table.dispatched(
            request.session(),
            SessionVerdict::Pinned,
            pool[pinned].id,
            0,
        );
        pool[pinned].health.overloaded = true;
        let mut theirs = pool.to_vec();
        theirs[ring[0] as usize].health.healthy = false;
        *gap.staged.lock().expect("the staged pool") = theirs;
        let decision = decide(&engine, &request, &pool);
        assert!(
            gap.staged.lock().expect("the staged pool").is_empty(),
            "the other decision ran"
        );
        assert_eq!(order(&decision)[..2], [ring[1], ring[0]], "{recovery:?}");
        assert_eq!(
            decision.pick().expect("a pick").session_verdict,
            SessionVerdict::Pinned,
            "{recovery:?}: the claim of record is the other decision's"
        );
        let pins = engine.sessions().pins(request.session()).expect("the pins");
        assert!(pins.contains(&pool[pinned].id), "{recovery:?}: {pins:?}");
        assert!(
            pins.contains(&pool[ring[1] as usize].id),
            "{recovery:?}: {pins:?}"
        );
    }
}

#[derive(Debug)]
struct ScoresInTheGap(Arc<Gap>, ConsistentHash);

impl Lifecycle for ScoresInTheGap {}

impl Scorer for ScoresInTheGap {
    fn name(&self) -> &'static str {
        "scores_in_the_gap"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let staged = std::mem::take(&mut *self.0.staged.lock().expect("the staged pool"));
        if let Some(engine) = self.0.engine.get().and_then(Weak::upgrade) {
            if !staged.is_empty() {
                let mut scratch = Scratch::new();
                let _ = engine.decide(
                    facts,
                    &PoolFacts::default(),
                    &staged,
                    &Constraints::default(),
                    &mut scratch,
                );
            }
        }
        self.1.score(facts, candidates, kept, out)
    }
}

fn plain_ring_with_a_gap(rule: SessionRule) -> (Arc<Engine>, Arc<Gap>) {
    let gap = Arc::new(Gap::default());
    let engine = Arc::new(Engine::new(
        vec![Profile {
            name: "ring".into(),
            filters: vec![Box::new(Healthy), Box::new(NotOverloaded)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(ScoresInTheGap(Arc::clone(&gap), ConsistentHash::new(None))),
                weight: 1.0,
            }],
            picker: Box::new(Best),
        }],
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
    ));
    gap.engine
        .set(Arc::downgrade(&engine))
        .expect("the engine is set once");
    (engine, gap)
}

fn followed(
    (engine, gap): (Arc<Engine>, Arc<Gap>),
    ring: &[u32],
    shape: impl Fn(&mut [Candidate]),
) -> (u32, SessionVerdict, LiftedVeto) {
    let mut pool = [free(0, 4), free(1, 4), free(2, 4), free(3, 4)];
    let mut theirs = pool.to_vec();
    theirs[ring[0] as usize].health.healthy = false;
    *gap.staged.lock().expect("the staged pool") = theirs;
    shape(&mut pool);
    let decision = decide(&engine, &keyed("k1"), &pool);
    assert!(
        gap.staged.lock().expect("the staged pool").is_empty(),
        "the other decision ran"
    );
    let verdict = decision.pick().expect("a pick").session_verdict;
    (order(&decision)[0], verdict, decision.trace().lifted)
}

#[test]
fn a_followed_claim_at_the_rules_cap_hands_the_key_on() {
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 2,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let (ringed, _) = ring_with_a_gap(None);
    let pool = [free(0, 4), free(1, 4), free(2, 4), free(3, 4)];
    let ring = ring_order(&ringed, &keyed("k1"), &pool);
    let (claimed, last) = (ring[1] as usize, ring[3] as usize);
    let at = |held: u16| {
        move |pool: &mut [Candidate]| {
            pool[claimed].health.overloaded = true;
            pool[claimed].session_in_flight = held;
        }
    };
    let (pinned, handed) = (SessionVerdict::Pinned, SessionVerdict::Respill);
    let none = SessionVerdict::None;
    let under = followed(ring_with_a_gap(Some(rule)), &ring, at(1));
    assert_eq!(under, (ring[1], pinned, LiftedVeto::None), "under the cap");
    let on = followed(ring_with_a_gap(Some(rule)), &ring, at(2));
    assert_eq!(on, (ring[0], handed, LiftedVeto::None), "at the cap");
    let lifted = followed(ring_with_a_gap(Some(rule)), &ring, |pool| {
        for candidate in pool.iter_mut() {
            candidate.session_in_flight = 2;
        }
        pool[claimed].health.overloaded = true;
        pool[last].health.overloaded = true;
        pool[last].session_in_flight = 0;
    });
    assert_eq!(
        lifted,
        (ring[0], none, LiftedVeto::None),
        "no veto is lifted"
    );
    let stays = followed(ring_with_a_gap(Some(rule)), &ring, |pool| {
        for candidate in pool.iter_mut() {
            candidate.session_in_flight = 2;
        }
        pool[claimed].health.overloaded = true;
    });
    assert_eq!(
        stays,
        (ring[0], none, LiftedVeto::None),
        "no worker under it"
    );
    let same = followed(ring_with_a_gap(Some(rule)), &ring, |pool| {
        pool[ring[0] as usize].health.healthy = false;
        pool[claimed].session_in_flight = 2;
    });
    assert_eq!(
        same,
        (ring[1], pinned, LiftedVeto::None),
        "placed on the claim"
    );
}

#[test]
fn a_followed_claim_at_the_cap_hands_the_key_on_under_the_standing_veto() {
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 2,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let (ringed, _) = ring_with_a_gap(None);
    let pool = [free(0, 4), free(1, 4), free(2, 4), free(3, 4)];
    let ring = ring_order(&ringed, &keyed("k1"), &pool);
    let (claimed, last) = (ring[1] as usize, ring[3] as usize);
    let (pinned, handed) = (SessionVerdict::Pinned, SessionVerdict::Respill);
    let none = SessionVerdict::None;
    let under = followed(plain_ring_with_a_gap(rule), &ring, |pool| {
        pool[claimed].session_in_flight = 1;
    });
    assert_eq!(under, (ring[1], pinned, LiftedVeto::None), "under the cap");
    let on = followed(plain_ring_with_a_gap(rule), &ring, |pool| {
        pool[claimed].session_in_flight = 2;
    });
    assert_eq!(on, (ring[0], handed, LiftedVeto::None), "at the cap");
    let stays = followed(plain_ring_with_a_gap(rule), &ring, |pool| {
        for candidate in pool.iter_mut() {
            candidate.session_in_flight = 2;
        }
    });
    assert_eq!(
        stays,
        (ring[0], none, LiftedVeto::None),
        "no survivor under it"
    );
    let refused = followed(plain_ring_with_a_gap(rule), &ring, |pool| {
        for candidate in pool.iter_mut() {
            candidate.session_in_flight = 2;
        }
        pool[last].health.overloaded = true;
        pool[last].session_in_flight = 0;
    });
    assert_eq!(
        refused,
        (ring[0], none, LiftedVeto::None),
        "no veto is lifted"
    );
    let same = followed(plain_ring_with_a_gap(rule), &ring, |pool| {
        pool[ring[0] as usize].health.healthy = false;
        pool[claimed].session_in_flight = 2;
    });
    assert_eq!(
        same,
        (ring[1], pinned, LiftedVeto::None),
        "placed on the claim"
    );
}

#[test]
fn a_key_handed_on_from_a_followed_claim_fronts_its_worker_where_it_is_decided() {
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 2,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let (ringed, _) = ring_with_a_gap(None);
    let pool = [free(0, 4), free(1, 4), free(2, 4), free(3, 4)];
    let ring = ring_order(&ringed, &keyed("k1"), &pool);
    let (taken, claimed) = (ring[0] as usize, ring[1] as usize);
    let forms = [
        ("kept", ring_with_a_gap(Some(rule))),
        ("plain", plain_ring_with_a_gap(rule)),
    ];
    for (form, (engine, gap)) in forms {
        let mut pool = [free(0, 4), free(1, 4), free(2, 4), free(3, 4)];
        let mut theirs = pool.to_vec();
        theirs[taken].health.healthy = false;
        *gap.staged.lock().expect("the staged pool") = theirs;
        pool[claimed].session_in_flight = 2;
        let request = keyed("k1");
        let decision = decide(&engine, &request, &pool);
        assert!(
            gap.staged.lock().expect("the staged pool").is_empty(),
            "{form}: the other decision ran"
        );
        let pick = decision.pick().expect("a pick");
        assert_eq!(pick.session_verdict, SessionVerdict::Respill, "{form}");
        assert_eq!(order(&decision)[0], ring[0], "{form}");
        assert_eq!(
            engine.sessions().pins(request.session()),
            Some([pool[taken].id, pool[claimed].id]),
            "{form}: ahead of its dispatch"
        );
    }
}

#[derive(Debug, Default)]
struct Turn {
    asked: AtomicUsize,
    turned: AtomicBool,
}

#[derive(Debug)]
struct Turns(Arc<Turn>);

impl Filter for Turns {
    fn name(&self) -> &'static str {
        "turns"
    }
    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, cx: &Constraints<'_>) -> bool {
        self.0.asked.fetch_add(1, Ordering::Relaxed);
        if cx.overload_lifted {
            self.0.turned.store(true, Ordering::Relaxed);
        }
        cx.overload_lifted || !self.0.turned.load(Ordering::Relaxed)
    }
}

#[test]
fn a_hand_ons_pass_a_filter_emptied_is_put_to_no_rule() {
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 2,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let turn = Arc::new(Turn::default());
    let engine = ring_behind(Box::new(Turns(Arc::clone(&turn))), Some(rule));
    let (ringed, _) = ring_with_a_gap(None);
    let mut pool = [free(0, 4), free(1, 4), free(2, 4), free(3, 4)];
    let ring = ring_order(&ringed, &keyed("k1"), &pool);
    let owner = ring[0] as usize;
    assert_eq!(dispatched(&engine, &pool, 1_000), ring[0], "the pin");
    pool[owner].session_in_flight = 2;
    pool[owner].health.overloaded = true;
    turn.turned.store(false, Ordering::Relaxed);
    turn.asked.store(0, Ordering::Relaxed);
    let request = RequestFacts {
        now_micros: 2_000,
        ..keyed("k1")
    };
    let decision = decide(&engine, &request, &pool);
    assert_eq!(order(&decision)[0], ring[0]);
    let pick = decision.pick().expect("a pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
    // Two passes under the veto as it stands reach the filter with the
    // three workers under their thresholds, two lifted passes with all.
    assert_eq!(turn.asked.load(Ordering::Relaxed), 2 * 3 + 2 * 4);
}

fn doubted(position: u32, in_flight: u32) -> Candidate {
    let mut worker = free(position, in_flight);
    worker.health.stalled = true;
    worker
}

fn doubted_over(position: u32, in_flight: u32) -> Candidate {
    let mut worker = over(position, in_flight);
    worker.health.stalled = true;
    worker
}

#[test]
fn mask_doubts_single_liftable_veto_among_many_holds_avoids_linear_places_scan() {
    let n = 4096;
    let mut candidates: Vec<Candidate> = (0..n as u32).map(|i| free(i, 0)).collect();
    for c in &mut candidates[511..4095] {
        c.health.healthy = false;
    }
    let places: Vec<u32> = (0..n as u32).collect();
    let held: Vec<u32> = (0..511).collect();
    let stalled: Vec<u32> = (0..511).chain(std::iter::once(4095)).collect();
    let cx = Constraints {
        places: Some(&places),
        stalled: &stalled,
        held: &held,
        ..Constraints::default()
    };

    let _ = take_cursor_steps();
    assert!(super::mask_doubts(&candidates, &cx));
    let steps = take_cursor_steps();
    assert!(
        steps <= 1_100,
        "mask_doubts must seek places logarithmically for one liftable veto among many holds (took {steps} steps)"
    );

    let engine = engine_of("least_load", false);
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &RequestFacts::default(),
        &pool_facts,
        &candidates,
        &cx,
        &mut scratch,
    );
    let pick = decision.pick().expect("liftable veto at 4095 steers");
    assert_eq!(
        pick.targets.first().expect("a target").id,
        candidates[4095].id
    );
}
