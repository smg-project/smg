//! Build records, pools and targets through the public constructors. The example's scorer
//! reads the same fields in these records and in the registry's published list. It favors
//! the fewest in-flight requests across all ranks of an engine, including filtered ranks.

use smg_grand_central::{
    document::{AppliedSpec, PolicySettings, PolicySpec},
    engine::{
        Candidate, Constraints, Decision, Engine, PairPools, Phase, PoolFacts, RequestFacts, Role,
        Scratch, Target, WorkerId,
    },
};

use crate::{
    engine_load::{decided_by_engine_load, stages},
    program::{settings, Asked, Stated},
    served, started, workers, MODEL,
};

/// Add the scorer to every profile and use the best-score picker.
fn decided(mut document: PolicySpec) -> Engine {
    decided_by_engine_load(&mut document);
    let stages = stages().expect("a free name");
    let engine = document.validate_in(&stages, &[]);
    engine.expect("the catalog holds the scorer")
}

fn request(seed: u64) -> RequestFacts<'static> {
    let mut facts = RequestFacts::default();
    facts.model = MODEL;
    facts.phase = Phase::Prefill;
    facts.seed = seed;
    facts
}

fn rank(position: u32, role: Role, dp_rank: u16, in_flight: u32) -> Candidate {
    let mut row = alone(position, role, in_flight);
    row.engine = 0;
    row.dp_rank = dp_rank;
    row.dp_size = 2;
    row.in_flight = in_flight;
    row
}

/// `Candidate::ready` uses the row position as the engine index. This assumes each
/// preceding row represents a separate engine.
fn alone(position: u32, role: Role, in_flight: u32) -> Candidate {
    let mut row = Candidate::ready(position, WorkerId(100 + u64::from(position)), role);
    row.in_flight = in_flight;
    row.pair_class = 1;
    row
}

/// After two ranks of engine 0, the next row is at position 2 but its engine index is 1.
fn behind(position: u32, role: Role, in_flight: u32) -> Candidate {
    let mut row = alone(position, role, in_flight);
    row.engine = 1;
    row
}

fn first(decision: &Decision) -> Target {
    let pick = decision.pick().expect("a pick");
    *pick.targets.first().expect("a target")
}

#[test]
fn a_request_goes_past_an_idle_rank_of_the_busier_engine() {
    let engine = decided(PolicySpec::preset("round_robin").expect("a preset"));
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let records = [
        rank(0, Role::Single, 0, 3),
        rank(1, Role::Single, 1, 0),
        behind(2, Role::Single, 2),
    ];
    for seed in 1..=16 {
        let decision = engine.decide(&request(seed), &pool, &records, &cx, &mut scratch);
        assert_eq!(first(&decision), Target::of(&records[2]), "seed {seed}");
    }

    let records = [records[0], records[1], behind(2, Role::Single, 4)];
    for seed in 1..=16 {
        let decision = engine.decide(&request(seed), &pool, &records, &cx, &mut scratch);
        let took = first(&decision);
        assert!(
            took == Target::of(&records[0]) || took == Target::of(&records[1]),
            "a rank of the lighter engine, seed {seed}: {took:?}"
        );
    }
}

#[test]
fn a_rank_a_filter_drops_still_counts_on_its_engine() {
    let engine = decided(PolicySpec::preset("round_robin").expect("a preset"));
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let busy = rank(0, Role::Single, 0, 20);
    let mut overloaded = busy.health;
    overloaded.overloaded = true;
    let mut row = busy;
    row.health = overloaded;
    let records = [row, rank(1, Role::Single, 1, 0), behind(2, Role::Single, 2)];
    for seed in 1..=16 {
        let decision = engine.decide(&request(seed), &pool, &records, &cx, &mut scratch);
        assert_eq!(first(&decision), Target::of(&records[2]), "seed {seed}");
    }
}

#[test]
fn a_pair_is_decided_over_two_pools_made_by_hand() {
    let pair = PolicySpec::pair_presets("round_robin", "round_robin");
    let engine = decided(pair.expect("two presets"));
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let prefills = [alone(0, Role::Prefill, 1), alone(1, Role::Prefill, 0)];
    let decodes = [
        rank(0, Role::Decode, 0, 3),
        rank(1, Role::Decode, 1, 0),
        behind(2, Role::Decode, 2),
    ];
    for seed in 1..=16 {
        let pools = PairPools::of(&prefills, &decodes);
        let decision = engine.decide_pair(&request(seed), &pool, pools, &cx, &cx, &mut scratch);
        assert_eq!(
            first(&decision),
            Target::paired(&prefills[1], &decodes[2]),
            "seed {seed}"
        );
    }
}

/// Each worker on this published list is its own engine.
#[test]
fn the_programs_scorer_places_a_request_past_the_workers_under_way() {
    const PLAIN: Asked<'static> = Asked {
        model: MODEL,
        headers: None,
        items: &[],
        tokens: None,
    };
    let document = settings(PolicySettings::RoundRobin).policy_document();
    let mut document = document.expect("the settings have a document");
    decided_by_engine_load(&mut document);
    let stages = stages().expect("a free name");
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let spec = spec.expect("the catalog holds the scorer");
    let (program, _loads, _task) = started(spec, &workers(3), served);

    let placed = || program.place(&PLAIN, Stated::default());
    let first = placed().expect("a placement");
    let second = placed().expect("a placement");
    let under_way = [first.placement.worker.url(), second.placement.worker.url()];
    assert_ne!(under_way[0], under_way[1], "the second went past the first");
    for turn in 0..8 {
        let answer = program.serve(&PLAIN);
        assert_eq!((answer.status, answer.sent.len()), (200, 1));
        assert!(
            !under_way.contains(&answer.sent[0].as_str()),
            "turn {turn} went to a worker under way: {:?}",
            answer.sent
        );
    }
}
