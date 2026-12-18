//! What the gateway answers a pair that Grand Central did not place, over a fleet with a side
//! nobody is available on. The gateway's own selection still places a pair over such a fleet
//! where its default finds one: that default crosses a liveness doubt, and the overload
//! thresholds unless the gateway sheds. A case here runs that selection over its fleets, and
//! holds the answer for the refused pair to what the selection did. One case does not: it holds
//! whom a refused pair asks the route's rule of, and one of its fleets has a worker available
//! on each side.
//!
//! The last case is a labelled pair's. The gateway places it among the workers that carry its
//! binding's labels, and answers it as a pair nobody can take where a side holds none: it is
//! not placed past its binding.
//!
//! A pair that the engine shed while a worker of each side came free is asked of it once more:
//! those cases are in [`asked_once_more`].

use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use parking_lot::Mutex;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{Candidate, Constraints, Filter, RequestFacts},
    stages::StageRegistry,
};
use smg_worker::{health::circuit_breaker::CircuitBreakerConfig, runtime::StallReason};

use super::{
    tests::{engine_on, one_pair, pairs_of, pd_registry, MODEL},
    *,
};
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    routers::grpc::backend_client::BasicWorkerBuilder,
};

mod asked_once_more;

/// How a case leaves a worker of its fleet.
#[derive(Clone, Copy, Debug)]
enum Stands {
    /// Available.
    Open,
    /// Over its overload thresholds.
    Over,
    /// Under a liveness doubt.
    Doubted,
    /// Ready, with its circuit open.
    Tripped,
    /// Not ready.
    Down,
}

/// Leaves the worker at `url`, a fresh one, as `stands` says.
fn leave(registry: &WorkerRegistry, url: &str, stands: Stands) {
    let worker = registry.get_by_url(url).expect("registered");
    match stands {
        Stands::Open => {}
        Stands::Over => {
            registry.set_worker_overloaded(&worker, true);
        }
        Stands::Doubted => {
            worker.set_stall(Some(StallReason::Wedged));
        }
        Stands::Tripped => {
            // More failures in a row than the default circuit takes to open.
            for _ in 0..16 {
                worker.record_circuit_breaker_outcome(false);
            }
            assert!(worker.is_healthy() && !worker.circuit_breaker_can_execute());
        }
        Stands::Down => worker.set_status(WorkerStatus::NotReady),
    }
}

/// One prefill and one decode on one KV transport, each left as told, under
/// a gateway that sheds an overloaded pool where `shedding`.
fn pair_left(prefill: Stands, decode: Stands, shedding: bool) -> WorkerRegistry {
    let registry = one_pair();
    registry.set_overload_shed(shedding);
    leave(&registry, "grpc://p:1", prefill);
    leave(&registry, "grpc://d:1", decode);
    registry
}

/// A verdict by its kind, of the two these fleets draw. A shed under the
/// engine's word is unavailable here, as a route answers its client.
fn kind(verdict: &PlacementFailure) -> &'static str {
    match verdict {
        PlacementFailure::Unavailable | PlacementFailure::ShedUnder(_) => "unavailable",
        PlacementFailure::AllOverloaded(_) => "all overloaded",
        other => panic!("{other:?}"),
    }
}

/// What the gateway's own selection answers the fleet under round robin,
/// on `wire` where the case pins one: `None` where it places a pair, and
/// else the role and the verdict's kind.
fn own_selection(
    registry: &WorkerRegistry,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
) -> Option<(WorkerRole, &'static str)> {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pairs = pairs_of(registry, &policies);
    let stated = Stated::nothing;
    let placed = select_pair(
        registry, &policies, MODEL, &pairs, wire, None, inputs, stated, None,
    );
    placed
        .err()
        .map(|failure| (failure.role, kind(&failure.verdict)))
}

/// What the gateway answers a pair that the engine shed for `side`, over
/// the fleet as it stands: asked of the function that answers a pair not
/// placed, with the engine's refusal as given.
fn answered(
    registry: &WorkerRegistry,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
    side: Option<PairSide>,
) -> (WorkerRole, &'static str) {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pairs = pairs_of(registry, &policies);
    let refusal = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "a-stage",
        retry_after_secs: 1,
        side,
    };
    let failure = pair_unplaced(
        registry, &policies, MODEL, &pairs, wire, &inputs, &refusal, None, None, None,
    );
    (failure.role, kind(&failure.verdict))
}

/// The three sides an engine's refusal can name: each side, and none.
const NAMED: [Option<PairSide>; 3] = [Some(PairSide::Prefill), Some(PairSide::Decode), None];

/// The role of the side a refusal names, the decode's where it names none.
fn role_of(side: Option<PairSide>) -> WorkerRole {
    match side {
        Some(PairSide::Prefill) => WorkerRole::Prefill,
        _ => WorkerRole::Decode,
    }
}

/// Every answer of [`answered`] over the fleet that differs from `expected`,
/// one line each.
fn wrong_answers(
    registry: &WorkerRegistry,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
    fleet: &str,
    expected: impl Fn(Option<PairSide>) -> (WorkerRole, &'static str),
) -> Vec<String> {
    let read = |side: Option<PairSide>| answered(registry, wire, inputs, side);
    let differs = |side: &Option<PairSide>| read(*side) != expected(*side);
    let line = |side: Option<PairSide>| {
        let (was, expected) = (read(side), expected(side));
        format!("{fleet}, refused for {side:?}: answered {was:?}, expected {expected:?}")
    };
    NAMED.into_iter().filter(differs).map(line).collect()
}

/// Where the gateway's own selection still pairs over a vetoed side, the answer is for the side
/// the refusal names (the decode's if none); where it places no pair, the answer is its own.
#[test]
fn a_side_vetoed_whole_reads_open_where_the_gateways_own_selection_still_pairs() {
    use Stands::{Doubted, Down, Open, Over, Tripped};
    let prefills = Some((WorkerRole::Prefill, "unavailable"));
    let decodes = Some((WorkerRole::Decode, "unavailable"));
    let prefills_shed = Some((WorkerRole::Prefill, "all overloaded"));
    let decodes_shed = Some((WorkerRole::Decode, "all overloaded"));
    // The prefill, the decode, whether the gateway sheds, and its own
    // selection's answer.
    let rows = [
        // Over their thresholds with no shedding: the selection still pairs.
        (Open, Over, false, None),
        (Over, Open, false, None),
        (Over, Over, false, None),
        // A liveness doubt is crossed with shedding and without.
        (Open, Doubted, false, None),
        (Doubted, Open, false, None),
        (Doubted, Doubted, false, None),
        (Over, Doubted, false, None),
        (Doubted, Over, false, None),
        (Open, Doubted, true, None),
        (Doubted, Open, true, None),
        (Doubted, Doubted, true, None),
        // A gateway that sheds sends to no worker over its thresholds.
        (Open, Over, true, decodes_shed),
        (Over, Open, true, prefills_shed),
        (Over, Doubted, true, prefills_shed),
        (Doubted, Over, true, prefills),
        // A veto is crossed only onto a worker that is ready.
        (Over, Down, false, prefills),
        (Doubted, Down, true, prefills),
        (Down, Over, false, prefills),
        (Open, Down, false, decodes),
        // And only onto one whose circuit is not open.
        (Over, Tripped, false, prefills),
        (Doubted, Tripped, true, prefills),
        (Tripped, Over, false, prefills),
        (Open, Tripped, false, decodes),
    ];
    let wire = WireConstraint {
        runtime: RuntimeType::Vllm,
        connection: ConnectionMode::Grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    };
    let everyone = |_: &dyn Worker| true;
    let ruled = PlacementInputs {
        candidate_filter: Some(&everyone),
        ..Default::default()
    };
    // A fleet is asked three ways: as it is, by a request pinned to the wire its workers are on,
    // and under a rule of the route that takes every worker.
    let asked = [
        ("as it is", None, PlacementInputs::default()),
        ("pinned to its wire", Some(wire), PlacementInputs::default()),
        ("under a rule", None, ruled),
    ];
    let mut wrong = Vec::new();
    for (prefill, decode, shedding, own) in rows {
        for (how, wire, inputs) in asked {
            let registry = pair_left(prefill, decode, shedding);
            let fleet =
                format!("{prefill:?} prefill, {decode:?} decode, shedding {shedding}, {how}");
            assert_eq!(own_selection(&registry, wire, inputs), own, "{fleet}");
            let expected = |side| own.unwrap_or_else(|| (role_of(side), "unavailable"));
            wrong.extend(wrong_answers(&registry, wire, inputs, &fleet, expected));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A pair over the vetoes is any prefill with any partner of its own, not the first of each
/// list alone; the answer is for the side the refusal names (the decode's if none).
#[test]
fn a_pair_over_the_vetoes_is_any_prefill_with_any_partner_of_its_own() {
    use Stands::{Doubted, Down, Open};
    use WorkerType::{Decode, Prefill};
    let two_prefills = [
        ("grpc://p:1", Prefill),
        ("grpc://p:2", Prefill),
        ("grpc://d:1", Decode),
    ];
    let two_decodes = [
        ("grpc://p:1", Prefill),
        ("grpc://d:1", Decode),
        ("grpc://d:2", Decode),
    ];
    // The workers of a fleet, and how each is left. Two prefills share one decode: one prefill is
    // down and the other doubted; then one doubted prefill has two decodes, one of them down.
    // Each fleet comes in both orders, so the pair that stands holds the first worker of the
    // wider side's list in one and the second in the other.
    let fleets = [
        (two_prefills, [Down, Doubted, Open]),
        (two_prefills, [Doubted, Down, Open]),
        (two_decodes, [Doubted, Down, Open]),
        (two_decodes, [Doubted, Open, Down]),
    ];
    let mut wrong = Vec::new();
    for (workers, left) in fleets {
        let one_transport = workers.map(|(url, role)| (url, role, Some("NixlConnector")));
        let registry = pd_registry(&one_transport);
        for ((url, _), stands) in workers.into_iter().zip(left) {
            leave(&registry, url, stands);
        }
        let inputs = PlacementInputs::default();
        let named = format!("{workers:?} left {left:?}");
        assert_eq!(own_selection(&registry, None, inputs), None, "{named}");
        let expected = |side| (role_of(side), "unavailable");
        wrong.extend(wrong_answers(&registry, None, inputs, &named, expected));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Whom a refused pair asks the route's rule of, among two prefills sharing one decode: the
/// pairs are walked behind the sides' own reads, and the walk asks a standing worker alone.
#[test]
fn the_pairs_are_walked_behind_the_sides_own_reads_and_ask_a_standing_worker_alone() {
    use Stands::{Doubted, Down, Open, Over};
    let (first, second) = ("grpc://p:1", "grpc://p:2");
    // The answer and the prefills the rule is asked of, under a gateway
    // that sheds where `shedding`, with the two prefills and the decode
    // left as told.
    let asked_of = |shedding: bool, left: [Stands; 2], decode: Stands| {
        let registry = pd_registry(&[
            (first, WorkerType::Prefill, Some("NixlConnector")),
            (second, WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        registry.set_overload_shed(shedding);
        leave(&registry, first, left[0]);
        leave(&registry, second, left[1]);
        leave(&registry, "grpc://d:1", decode);
        let asked = Mutex::new(Vec::new());
        let notes = |worker: &dyn Worker| {
            asked.lock().push(worker.url().to_string());
            true
        };
        let inputs = PlacementInputs {
            candidate_filter: Some(&notes),
            ..Default::default()
        };
        let read = answered(&registry, None, inputs, Some(PairSide::Decode));
        let mut prefills = asked.into_inner();
        prefills.retain(|url| url != "grpc://d:1");
        (read, prefills)
    };
    // Whether the gateway sheds, how the two prefills are left beside an open decode, and the
    // prefills the rule is asked of. The rule takes every worker and notes whom it is asked of;
    // the refusal names the decode side, so a verdict for that side asks no prefill. Where the
    // request may use an available worker of each side, the sides' own reads ask as they did and
    // the pairs are not walked. Where no prefill is available, the walk asks a worker whose state
    // stands, and no other: a prefill that is down is asked once, by its side's read, and so is
    // one over its thresholds under a gateway that sheds; the doubted one behind it, twice.
    let fleets = [
        (false, [Doubted, Open], vec![first, second]),
        (false, [Down, Doubted], vec![first, second, second]),
        (true, [Over, Doubted], vec![first, second, second]),
    ];
    for (shedding, left, expected) in fleets {
        let (read, prefills) = asked_of(shedding, left, Open);
        assert_eq!(read, (WorkerRole::Decode, "unavailable"), "{left:?}");
        assert_eq!(prefills, expected, "{left:?}");
    }
    // The decode down: no pair stands, and the walk reads that of the decode pool, once. It asks
    // the rule of no prefill; the answer is for the prefills' role, so the two doubted prefills
    // are asked twice each: by their side's read and by the verdict for their role.
    let (read, prefills) = asked_of(false, [Doubted, Doubted], Down);
    assert_eq!(read, (WorkerRole::Prefill, "unavailable"));
    assert_eq!(prefills, [first, second, first, second]);
}

/// The default pairs a vetoed worker with a partner of its own that the request may use, and
/// with no other; where it finds none the answer stays the fleet's own, whatever side is named.
#[test]
fn a_vetoed_side_that_the_default_pairs_with_nobody_keeps_the_fleets_own_answer() {
    let prefills = (WorkerRole::Prefill, "unavailable");
    let mut wrong = Vec::new();

    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
    ]);
    leave(&registry, "grpc://p:1", Stands::Over);
    leave(&registry, "grpc://d:1", Stands::Down);
    let inputs = PlacementInputs::default();
    assert_eq!(own_selection(&registry, None, inputs), Some(prefills));
    let fleet = "a partner that is down";
    wrong.extend(wrong_answers(&registry, None, inputs, fleet, |_| prefills));

    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("MooncakeConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
    ]);
    leave(&registry, "grpc://p:1", Stands::Doubted);
    leave(&registry, "grpc://p:2", Stands::Down);
    leave(&registry, "grpc://d:1", Stands::Down);
    assert_eq!(own_selection(&registry, None, inputs), Some(prefills));
    let fleet = "a standing prefill and a standing decode of two lists";
    wrong.extend(wrong_answers(&registry, None, inputs, fleet, |_| prefills));

    let not_the_decode = |worker: &dyn Worker| worker.url() != "grpc://d:1";
    let not_the_prefill = |worker: &dyn Worker| worker.url() != "grpc://p:1";
    let ruled: [(Stands, Stands, CandidateFilter<'_>); 2] = [
        (Stands::Over, Stands::Open, &not_the_decode),
        (Stands::Open, Stands::Over, &not_the_prefill),
    ];
    for (prefill, decode, rule) in ruled {
        let registry = pair_left(prefill, decode, false);
        let inputs = PlacementInputs {
            candidate_filter: Some(rule),
            ..Default::default()
        };
        let fleet = format!("{prefill:?} prefill, {decode:?} decode, a rule");
        let own = own_selection(&registry, None, inputs);
        assert_eq!(own, Some(prefills), "{fleet}");
        wrong.extend(wrong_answers(&registry, None, inputs, &fleet, |_| prefills));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A prefill of these cases' fleets at `url`, whose circuit breaker is
/// configured as given.
fn prefill_with(url: &str, circuit: CircuitBreakerConfig) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .kv_connector("NixlConnector")
        .circuit_breaker_config(circuit)
        .build();
    Arc::new(worker)
}

/// An object a request keeps of a replaced worker can read available by its address while its own
/// circuit is open; the default and the walk ask that object's own circuit.
#[test]
fn a_replaced_worker_is_asked_for_its_own_circuit_as_the_default_asks() {
    let (replaced, second) = ("grpc://p:1", "grpc://p:2");
    // The replacement keeps a circuit of its own where the two are configured apart. The kept
    // object stands in no pair of the walk, so the answer is the decode's role, unavailable,
    // whatever side the refusal names, as the gateway's own selection answers.
    // The first object's circuit stays open for an hour: longer than the case runs.
    let slow = CircuitBreakerConfig {
        timeout_duration: Duration::from_secs(3600),
        ..Default::default()
    };
    let registry = pd_registry(&[
        (second, WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    registry
        .register(prefill_with(replaced, slow))
        .expect("worker registers");
    registry.set_overload_shed(true);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    // The index the request keeps, with the prefill's first object.
    let kept = pairs_of(&registry, &policies);
    leave(&registry, replaced, Stands::Tripped);
    let id = registry.get_id_by_url(replaced).expect("registered");
    let apart = CircuitBreakerConfig::default();
    assert!(registry.replace(&id, prefill_with(replaced, apart)));
    leave(&registry, second, Stands::Over);
    leave(&registry, "grpc://d:1", Stands::Doubted);
    let first = kept.prefill.iter().find(|w| w.url() == replaced);
    let first = first.expect("the index keeps the prefill");
    assert!(first.is_available() && !first.circuit_breaker_can_execute());

    let decodes = (WorkerRole::Decode, "unavailable");
    let inputs = PlacementInputs::default();
    let stated = Stated::nothing;
    let placed = select_pair(
        &registry, &policies, MODEL, &kept, None, None, inputs, stated, None,
    );
    let own = placed
        .err()
        .map(|failure| (failure.role, kind(&failure.verdict)));
    assert_eq!(own, Some(decodes));
    for side in NAMED {
        let refusal = Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "a-stage",
            retry_after_secs: 1,
            side,
        };
        let failure = pair_unplaced(
            &registry, &policies, MODEL, &kept, None, &inputs, &refusal, None, None, None,
        );
        let read = (failure.role, kind(&failure.verdict));
        assert_eq!(read, decodes, "{side:?}");
    }
}

/// A filter of a host's own that keeps nobody.
#[derive(Debug)]
struct Nobody;

impl Filter for Nobody {
    fn name(&self) -> &'static str {
        "nobody"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        false
    }
}

/// Through the engine, a prefill profile that keeps nobody sheds the pair for the prefill side
/// beside a vetoed decode (no shedding): the answer is the prefill's role, not a decode read empty.
#[test]
fn a_prefill_side_its_stage_empties_is_the_role_beside_a_decode_side_vetoed_whole() {
    let mut stages = StageRegistry::builtin();
    stages
        .filter("nobody", || Box::new(Nobody))
        .expect("a free name");
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    let prefill = document.profiles.get_mut("prefill");
    prefill
        .expect("the prefill's profile")
        .filter
        .push("nobody".into());
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    engine_on(&policies, spec.expect("the stages hold the filter"));
    for decode in [Stands::Over, Stands::Doubted] {
        let registry = pair_left(Stands::Open, decode, false);
        let inputs = PlacementInputs::default();
        assert_eq!(own_selection(&registry, None, inputs), None, "{decode:?}");
        let pairs = pairs_of(&registry, &policies);
        let stated = Stated::nothing;
        let placed = select_pair(
            &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
        );
        let failure = placed.err().expect("no prefill passes its filter");
        let read = (failure.role, kind(&failure.verdict));
        assert_eq!(read, (WorkerRole::Prefill, "unavailable"), "{decode:?}");
    }
}

/// A labelled `pd-pair` binding is placed among the workers carrying its labels; where no decode
/// does, the engine sheds for the decode side and the gateway answers a pair nobody can take.
#[test]
fn a_labelled_pair_is_placed_among_the_workers_that_carry_its_labels() {
    // A fleet on one KV transport: the workers of `gold` carry the label. The spec is taken over
    // the gateway's own stage table, which says the gateway holds labels, and the engine holds
    // each side to the workers of its list that carry the label: every pair stands on the labelled
    // prefill and decode, though the other worker of each side is as free.
    let fleet = |gold: &[(&str, WorkerType)], plain: &[(&str, WorkerType)]| {
        let registry = WorkerRegistry::new();
        for (labelled, workers) in [(true, gold), (false, plain)] {
            for (url, worker_type) in workers {
                let worker = BasicWorkerBuilder::new(*url)
                    .model(ModelCard::new(MODEL))
                    .worker_type(*worker_type)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .kv_connector("NixlConnector")
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    });
                let worker = if labelled {
                    worker.label("tier", "gold")
                } else {
                    worker
                };
                let registered = registry.register(Arc::new(worker.build()));
                registered.expect("worker registers");
            }
        }
        registry
    };
    let held_to_gold = || {
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = document.expect("the pair presets");
        document.view.labels.push("tier=gold".to_owned());
        let binding = document.bindings.first_mut();
        let binding = binding.expect("the presets' binding");
        binding.labels.push("tier=gold".to_owned());
        let stages = RouterConfig::default().stage_table(None);
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        engine_on(&policies, spec.expect("the gateway's table holds labels"));
        policies
    };
    let placed = |registry: &WorkerRegistry, policies: &PolicyRegistry| {
        let pairs = pairs_of(registry, policies);
        let (inputs, stated) = (PlacementInputs::default(), Stated::nothing);
        select_pair(
            registry, policies, MODEL, &pairs, None, None, inputs, stated, None,
        )
    };
    let prefills = [
        ("grpc://p-gold:1", WorkerType::Prefill),
        ("grpc://p:1", WorkerType::Prefill),
    ];
    let decodes = [
        ("grpc://d-gold:1", WorkerType::Decode),
        ("grpc://d:1", WorkerType::Decode),
    ];

    let registry = fleet(&[prefills[0], decodes[0]], &[prefills[1], decodes[1]]);
    let policies = held_to_gold();
    for turn in 0..8 {
        let pair = placed(&registry, &policies).expect("a labelled pair");
        let took = (pair.prefill.url(), pair.decode.url());
        assert_eq!(took, (prefills[0].0, decodes[0].0), "turn {turn}");
    }

    let none = fleet(&[prefills[0]], &[prefills[1], decodes[1]]);
    let policies = held_to_gold();
    let failure = placed(&none, &policies)
        .err()
        .expect("no decode carries the label");
    // The refusal's line carries the engine's word for the labels.
    let by_labels = matches!(
        failure.verdict,
        PlacementFailure::ShedUnder("binding-labels")
    );
    assert!(by_labels, "{:?}", failure.verdict);
    assert_eq!(failure.role, WorkerRole::Decode);
    // A plain decode stands available beside the labelled prefill, so the
    // gateway's read asks the engine once more for this shed too: no word
    // of it tells the labels from a lifted veto. The engine counts the one
    // shed that answers the call.
    let pairs = pairs_of(&none, &policies);
    let for_want = asked_once_more::shed(ShedReason::NoEndpoints, "binding-labels");
    let inputs = PlacementInputs::default();
    assert!(pair_came_free(&pairs, None, &inputs, &for_want));
    assert_eq!(asked_once_more::sheds(&policies), 1);
}
