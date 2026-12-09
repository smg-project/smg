//! The cases of the draw of a router family under a binding that lists
//! labels. Where Grand Central places the request, a family that the
//! labelled binding places is weighed by the workers that carry the
//! labels: a regular family by its pool, a pair family by its two sides. A
//! family that holds none takes no request. Every other draw keeps its
//! pools' sizes. The plan is asked ahead of the labels, with a label in the
//! document or none: a family none of whose requests a binding places takes
//! no request of the model. A request that a queue put back is drawn the
//! family of its first run.

use std::collections::BTreeSet;

use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::identity::basic::WorkerType;

use super::*;
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    routers::{
        common::placement::{hold::in_two_runs, tests::engine_on},
        factory::router_ids,
        grpc::backend_client::BasicWorkerBuilder,
    },
};

/// The model the cases' workers serve, and the alias they serve it under.
const MODEL: &str = "m";
const ALIAS: &str = "m-latest";

/// A spec whose one binding names [`MODEL`] and holds its workers to
/// `tier=gold`.
const HELD_TO_GOLD: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "view":{"labels":["tier=gold"]},
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "bindings":[{"match":{"model":"m"},"labels":["tier=gold"],"profile":"p"}]}"#;

/// The same spec with no label.
const HELD_TO_NONE: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "bindings":[{"match":{"model":"m"},"profile":"p"}]}"#;

/// A spec whose one binding names `model` under `plan`, `pd-pair` or
/// `epd`, and holds its workers to `tier=gold` where `gold` says so.
fn planned(model: &str, plan: &str, gold: bool) -> String {
    let turns = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
    let (items, encode) = match plan {
        "epd" => (format!(r#""items":{turns},"#), r#""encode":"items","#),
        _ => (String::new(), ""),
    };
    let (view, labels) = if gold {
        (
            r#""view":{"labels":["tier=gold"]},"#,
            r#","labels":["tier=gold"]"#,
        )
    } else {
        ("", "")
    };
    format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,{view}
            "profiles":{{{items}"first":{turns},"later":{turns}}},
            "bindings":[{{"match":{{"model":"{model}"}}{labels},"plan":"{plan}",
                "profile":{{{encode}"prefill":"first","decode":"later"}}}}]}}"#
    )
}

/// [`planned`] for [`MODEL`], held to `tier=gold`.
fn planned_to_gold(plan: &str) -> String {
    planned(MODEL, plan, true)
}

/// A router that answers the name of the family it is mounted for.
#[derive(Debug)]
struct Named(&'static str);

#[async_trait]
impl RouterTrait for Named {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn router_type(&self) -> &'static str {
        self.0
    }
}

/// A gateway of several routers over regular workers of [`MODEL`], one for
/// each of `workers`: its wire, and whether it carries `tier=gold`. The
/// two regular families are mounted behind a default router of another
/// name, and the gateway's policies hold an engine over `spec` where one
/// is given.
fn gateway(workers: &[(ConnectionMode, bool)], spec: Option<&str>) -> Gateway {
    let registry = Arc::new(WorkerRegistry::new());
    for (at, &(mode, gold)) in workers.iter().enumerate() {
        let worker = BasicWorkerBuilder::new(format!("http://worker-{at}:8000"))
            .connection_mode(mode)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new(MODEL).with_alias(ALIAS))
            .status(WorkerStatus::Ready);
        let worker = if gold {
            worker.label("tier", "gold")
        } else {
            worker
        };
        registry.register(Arc::new(worker.build())).unwrap();
    }
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    if let Some(spec) = spec {
        let document: PolicySpec = serde_json::from_str(spec).expect("a policy document");
        let stages = RouterConfig::default().stage_table(None);
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        engine_on(&policies, spec.expect("the gateway's table holds labels"));
    }
    let mut gateway = Gateway::new(registry).with_policies(policies);
    gateway.enable_igw = true;
    gateway.register_router(RouterId::new("fallback"), Arc::new(Named("fallback")));
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(Named("http")));
    gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(Named("grpc")));
    gateway
}

/// Three HTTP workers and one gRPC worker. `gold` says which carry the
/// label: the HTTP ones first.
fn three_and_one(gold: [bool; 4], spec: Option<&str>) -> Gateway {
    let wires = [
        ConnectionMode::Http,
        ConnectionMode::Http,
        ConnectionMode::Http,
        ConnectionMode::Grpc,
    ];
    let workers: Vec<_> = wires.into_iter().zip(gold).collect();
    gateway(&workers, spec)
}

/// The families 2,048 draws for `model` name, and how many named `counted`.
fn drawn_as(
    gateway: &Gateway,
    model: Option<&str>,
    counted: &str,
) -> (BTreeSet<&'static str>, usize) {
    let draw = || gateway.select_router_for_request(model);
    let names = (0..2048).map(|_| draw().expect("a router").router_type());
    let names: Vec<_> = names.collect();
    let share = names.iter().filter(|name| **name == counted).count();
    (BTreeSet::from_iter(names), share)
}

/// [`drawn_as`], counting the draws that named `http`.
fn drawn(gateway: &Gateway, model: Option<&str>) -> (BTreeSet<&'static str>, usize) {
    drawn_as(gateway, model, "http")
}

const BOTH: [&str; 2] = ["grpc", "http"];

/// Under a binding that lists a label the draw weighs each regular family
/// by the workers of its pool that carry it. A family that holds none takes
/// no request, where by its pool's size it took three of four. Where each
/// family holds one, each takes half: one worker's share for each worker a
/// request may be placed on. The draw states the model's own name behind
/// an alias, as the drawn router's placement does.
///
/// With no engine, and under a spec that lists no label, the draw runs by
/// the pools' sizes: both families are drawn, the larger more.
#[test]
fn a_labelled_binding_draws_a_regular_family_by_the_workers_that_carry_its_labels() {
    let grpc_alone = [false, false, false, true];
    let held = three_and_one(grpc_alone, Some(HELD_TO_GOLD));
    for model in [MODEL, ALIAS] {
        let (families, _) = drawn(&held, Some(model));
        assert_eq!(families, BTreeSet::from(["grpc"]), "{model}");
    }

    let one_each = three_and_one([true, false, false, true], Some(HELD_TO_GOLD));
    let (families, http) = drawn(&one_each, Some(MODEL));
    assert_eq!(families, BTreeSet::from(BOTH));
    // Half of 2,048 within nine standard deviations. By its pool's size
    // the HTTP family takes three of four: 1,536.
    assert!((820..=1228).contains(&http), "{http} of 2,048");

    for spec in [None, Some(HELD_TO_NONE)] {
        let by_size = three_and_one(grpc_alone, spec);
        let (families, http) = drawn(&by_size, Some(MODEL));
        assert_eq!(families, BTreeSet::from(BOTH), "{spec:?}");
        assert!(http > 1228, "{http} of 2,048 under {spec:?}");
    }
}

/// Where the labels leave no family a weight, the draw runs by the pools'
/// sizes: a family is drawn, and its router sheds the request under the
/// labels' name, as before. The weights are not all nought, so the default
/// router is not asked in a family's place. A pair family beside them
/// would take no request: no binding places a pair of the model.
///
/// A request that names no model is drawn by the pools' sizes too: the
/// draw holds no model to find a binding by.
#[test]
fn a_draw_the_labels_leave_no_family_runs_by_the_pools_sizes() {
    let none = three_and_one([false; 4], Some(HELD_TO_GOLD));
    let (families, http) = drawn(&none, Some(MODEL));
    assert_eq!(families, BTreeSet::from(BOTH));
    assert!(http > 1228, "{http} of 2,048");

    let grpc_alone = three_and_one([false, false, false, true], Some(HELD_TO_GOLD));
    let (families, http) = drawn(&grpc_alone, None);
    assert_eq!(
        families,
        BTreeSet::from(BOTH),
        "a request that names no model"
    );
    assert!(http > 1228, "{http} of 2,048");
}

/// Registers on `gateway` one worker of [`MODEL`] for each of `gold`, of
/// the role `side` on `wire`: it carries `tier=gold` where `gold` says so.
fn with_workers(gateway: &Gateway, wire: ConnectionMode, side: WorkerType, gold: &[bool]) {
    let role = format!("{wire:?}-{side:?}").to_lowercase();
    for (at, &gold) in gold.iter().enumerate() {
        let worker = BasicWorkerBuilder::new(format!("http://{role}-{at}:8000"))
            .connection_mode(wire)
            .worker_type(side)
            .model(ModelCard::new(MODEL).with_alias(ALIAS))
            .status(WorkerStatus::Ready);
        let worker = if gold {
            worker.label("tier", "gold")
        } else {
            worker
        };
        let worker = Arc::new(worker.build());
        gateway.worker_registry.register(worker).unwrap();
    }
}

/// Mounts the pair family of `wire` on `gateway` over prefill and decode
/// workers of [`MODEL`], one for each of `gold`: the prefills', then the
/// decodes'. The HTTP family answers `pair`, the gRPC one `grpc-pair`.
fn with_a_pair_family(gateway: Gateway, wire: ConnectionMode, gold: [&[bool]; 2]) -> Gateway {
    with_workers(&gateway, wire, WorkerType::Prefill, gold[0]);
    with_workers(&gateway, wire, WorkerType::Decode, gold[1]);
    let (id, name) = match wire {
        ConnectionMode::Http => (router_ids::HTTP_PD, "pair"),
        _ => (router_ids::GRPC_PD, "grpc-pair"),
    };
    gateway.register_router(id, Arc::new(Named(name)));
    gateway
}

/// Mounts the EPD family on `gateway` over one gRPC encoder of [`MODEL`]
/// for each of `gold`, beside the gRPC pair's workers: it answers `epd`.
fn with_encoders(gateway: Gateway, gold: &[bool]) -> Gateway {
    with_workers(&gateway, ConnectionMode::Grpc, WorkerType::Encode, gold);
    gateway.register_router(router_ids::GRPC_EPD, Arc::new(Named("epd")));
    gateway
}

/// A pair family takes no request of a model bound to a single plan
/// alone, whatever labels its workers carry: its route would refuse each
/// one, since no binding places a pair. The regular family takes every
/// request, whether it holds a labelled worker or none. Where it holds
/// none its router sheds them under the labels' name: the one refusal,
/// which names the cure.
#[test]
fn a_pair_family_takes_no_request_of_a_model_bound_to_a_single_plan_alone() {
    for gold in [false, true] {
        let regular = gateway(&[(ConnectionMode::Http, gold)], Some(HELD_TO_GOLD));
        let mixed = with_a_pair_family(regular, ConnectionMode::Http, [&[true], &[true]]);
        let (names, _) = drawn(&mixed, Some(MODEL));
        assert_eq!(names, BTreeSet::from(["http"]), "{gold}");
    }
}

/// With no label in the document the draw follows the model's plan too: a
/// kind of family none of whose requests a binding places takes no request.
/// Where no binding names the model, and with no engine, the pools' sizes
/// stand.
///
/// The draw is handed the model alone. Where a prompt's size chooses among
/// the model's bindings, a kind takes no request where none of them places
/// its request, and both kinds are drawn where one of them places each.
#[test]
fn a_family_no_binding_places_takes_no_request_of_the_model() {
    let fleet = |spec: Option<&str>| {
        let regular = gateway(&[(ConnectionMode::Http, false)], spec);
        with_a_pair_family(regular, ConnectionMode::Http, [&[false], &[false]])
    };
    let pair = planned(MODEL, "pd-pair", false);
    let other = planned("other", "pd-pair", false);
    // A pair's binding that asks a prompt's size, and behind it a pair's
    // binding that asks nothing: alone, then with one of single requests
    // behind the two.
    let sides = r#""plan":"pd-pair","profile":{"prefill":"first","decode":"later"}"#;
    let sized = |behind: &str| {
        let turns = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
        format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"first":{turns},"later":{turns}}},
                "bindings":[{{"match":{{"model":"m","prompt_tokens":{{"min":8}}}},{sides}}},
                    {behind}]}}"#
        )
    };
    let pairs = sized(&format!(r#"{{"match":{{"model":"m"}},{sides}}}"#));
    let single = r#"{"match":{"model":"m"},"profile":"first"}"#;
    let both = sized(&format!(r#"{{"match":{{"model":"m"}},{sides}}},{single}"#));
    for (spec, families) in [
        (None, &["http", "pair"][..]),
        // A single plan alone, then a pair's alone.
        (Some(HELD_TO_NONE), &["http"][..]),
        (Some(pair.as_str()), &["pair"][..]),
        // No binding names the model.
        (Some(other.as_str()), &["http", "pair"][..]),
        // A prompt's size chooses among the model's bindings: pairs
        // alone, then pairs and single requests.
        (Some(pairs.as_str()), &["pair"][..]),
        (Some(both.as_str()), &["http", "pair"][..]),
    ] {
        let names = drawn(&fleet(spec), Some(MODEL)).0;
        let families = BTreeSet::from_iter(families.iter().copied());
        assert_eq!(names, families, "{spec:?}");
    }
}

/// Under a labelled binding of the pair plan a pair family is weighed by
/// the labelled workers of its two sides together, and takes no request
/// where a side holds none. A regular family takes no request there,
/// whatever its labels: no binding places a single request. Two pair
/// families that each hold labelled workers share the requests by those
/// workers, not by their pools' sizes.
#[test]
fn a_labelled_pair_binding_draws_a_pair_family_by_the_labelled_workers_of_its_sides() {
    let spec = planned_to_gold("pd-pair");
    let regular = || gateway(&[(ConnectionMode::Http, true)], Some(&spec));
    let (http, grpc) = (ConnectionMode::Http, ConnectionMode::Grpc);
    // Each side of the pair family holds a labelled worker: it takes
    // every request, and the regular family none.
    let whole = with_a_pair_family(regular(), http, [&[true], &[true]]);
    assert_eq!(drawn(&whole, Some(MODEL)).0, BTreeSet::from(["pair"]));
    // A side holds none: the pair family is still the one drawn, and its
    // router sheds each request under the labels' name.
    for gold in [[true, false], [false, true]] {
        let short = with_a_pair_family(regular(), http, [&[gold[0]], &[gold[1]]]);
        let names = drawn(&short, Some(MODEL)).0;
        assert_eq!(names, BTreeSet::from(["pair"]), "{gold:?}");
    }
    // Two pair families and no regular one. The HTTP one's decode carries
    // no label: the gRPC one takes every request.
    let none = || gateway(&[], Some(&spec));
    let short = with_a_pair_family(none(), http, [&[true], &[false]]);
    let both = with_a_pair_family(short, grpc, [&[true], &[true]]);
    assert_eq!(drawn(&both, Some(MODEL)).0, BTreeSet::from(["grpc-pair"]));
    // Each holds two labelled workers, and the HTTP one four decodes more
    // that carry none: by its pools' sizes it would take three of four.
    let decodes = [true, false, false, false, false];
    let wide = with_a_pair_family(none(), http, [&[true], &decodes]);
    let even = with_a_pair_family(wide, grpc, [&[true], &[true]]);
    let (names, pair) = drawn_as(&even, Some(MODEL), "pair");
    assert_eq!(names, BTreeSet::from(["grpc-pair", "pair"]));
    // Half of 2,048 within nine standard deviations.
    assert!((820..=1228).contains(&pair), "{pair} of 2,048");
}

/// The EPD family is weighed at the phases the binding's plan places.
/// Under a labelled `epd` binding its labelled encoders add to its pair's
/// weight. They take none away: its route holds a request with no item to
/// its pair alone, so a family whose encoders carry no label still takes
/// requests. Under a labelled `pd-pair` binding it is weighed by its
/// prefills and its decodes, whatever its encoders carry. The gRPC pair
/// family stands aside for it in every row, as with no engine: a fleet
/// with encoders is served as EPD.
#[test]
fn the_epd_family_is_weighed_at_the_phases_its_models_plan_places() {
    // The EPD family over a labelled gRPC pair and its encoders, beside
    // the HTTP pair family, whose decode carries the label where `beside`
    // says.
    let fleet = |spec: Option<&str>, encoders: &[bool], beside: bool| {
        let (http, grpc) = (ConnectionMode::Http, ConnectionMode::Grpc);
        let pair = with_a_pair_family(gateway(&[], spec), grpc, [&[true], &[true]]);
        let other = with_a_pair_family(pair, http, [&[true], &[beside]]);
        with_encoders(other, encoders)
    };
    let (epd, pair) = (planned_to_gold("epd"), planned_to_gold("pd-pair"));
    let both = &["epd", "pair"][..];
    for (spec, encoder, beside, families) in [
        // By the pools' sizes: no engine, and a spec that lists no label.
        (None, true, true, both),
        (Some(HELD_TO_NONE), true, true, both),
        // The other family holds its labelled workers: both are drawn,
        // whatever the encoder carries.
        (Some(epd.as_str()), true, true, both),
        (Some(epd.as_str()), false, true, both),
        (Some(pair.as_str()), false, true, both),
        // A side of the other family holds none: the EPD family alone.
        (Some(epd.as_str()), true, false, &["epd"][..]),
        (Some(epd.as_str()), false, false, &["epd"][..]),
        (Some(pair.as_str()), false, false, &["epd"][..]),
    ] {
        let names = drawn(&fleet(spec, &[encoder], beside), Some(MODEL)).0;
        let families = BTreeSet::from_iter(families.iter().copied());
        assert_eq!(names, families, "{spec:?} {encoder} {beside}");
    }

    // Three labelled encoders beside an HTTP pair of two labelled workers.
    // Under `epd` they count: the family takes five of seven draws, 1,463
    // of 2,048, as by the pools' sizes. Under `pd-pair` its pair alone
    // counts: half, within nine standard deviations.
    let gold = [true; 3];
    let (_, counted) = drawn_as(&fleet(Some(epd.as_str()), &gold, true), Some(MODEL), "epd");
    assert!(counted > 1228, "{counted} of 2,048");
    let (_, alone) = drawn_as(&fleet(Some(pair.as_str()), &gold, true), Some(MODEL), "epd");
    assert!((820..=1228).contains(&alone), "{alone} of 2,048");

    // Three encoders that carry no label add nothing under `epd`: the
    // family's pair alone counts, and it takes half. By the pools' sizes
    // it would take five of seven.
    let bare = [false; 3];
    let (_, unlabelled) = drawn_as(&fleet(Some(epd.as_str()), &bare, true), Some(MODEL), "epd");
    assert!((820..=1228).contains(&unlabelled), "{unlabelled} of 2,048");

    // A regular family beside it, which the `epd` binding does not place,
    // takes no request. The family whose encoder carries no label takes
    // each one, and its route serves it where a request has no item.
    let regular = gateway(&[(ConnectionMode::Http, false)], Some(epd.as_str()));
    let grpc = ConnectionMode::Grpc;
    let served = with_a_pair_family(regular, grpc, [&[true], &[true]]);
    let names = drawn(&with_encoders(served, &[false]), Some(MODEL)).0;
    assert_eq!(names, BTreeSet::from(["epd"]));
}

/// The model's pairs take the first binding. Single requests take the next.
/// The family whose binding lists a label is weighed by its labelled workers.
/// The other family keeps its pools' sizes.
#[test]
fn a_family_another_binding_places_with_no_label_keeps_its_pools_sizes() {
    // The spec's two bindings of `MODEL`: `tier=gold` is listed by the
    // single one where `single` says so, else by the pair's.
    let spec = |single: bool| {
        let turns = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
        let gold = r#","labels":["tier=gold"]"#;
        let (one, pair) = if single { (gold, "") } else { ("", gold) };
        format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,"view":{{"labels":["tier=gold"]}},
                "profiles":{{"p":{turns},"first":{turns},"later":{turns}}},
                "bindings":[{{"match":{{"model":"m"}}{pair},"plan":"pd-pair",
                        "profile":{{"prefill":"first","decode":"later"}}}},
                    {{"match":{{"model":"m"}}{one},"profile":"p"}}]}}"#
        )
    };
    let http = ConnectionMode::Http;
    // One regular worker and a pair of one prefill and one decode: `gold`
    // says which of the three carry the label.
    let fleet = |single: bool, gold: [bool; 3]| {
        let regular = gateway(&[(http, gold[0])], Some(&spec(single)));
        with_a_pair_family(regular, http, [&[gold[1]], &[gold[2]]])
    };
    for (single, gold, families) in [
        // The single binding lists the label: the pair family by its sizes.
        (true, [true, false, false], &["http", "pair"][..]),
        (true, [false, false, false], &["pair"][..]),
        // The pair's binding lists it: the regular family by its size.
        (false, [false, true, true], &["http", "pair"][..]),
        (false, [false, true, false], &["http"][..]),
    ] {
        let names = drawn(&fleet(single, gold), Some(MODEL)).0;
        let families = BTreeSet::from_iter(families.iter().copied());
        assert_eq!(names, families, "{single} {gold:?}");
    }
}

/// A spec that places [`MODEL`]'s pairs and, behind them, its single
/// requests, and lists no label.
const SINGLE_AND_PAIR: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"},
        "first":{"filter":["healthy"],"pick":"round-robin"},
        "later":{"filter":["healthy"],"pick":"round-robin"}},
    "bindings":[{"match":{"model":"m"},"plan":"pd-pair",
            "profile":{"prefill":"first","decode":"later"}},
        {"match":{"model":"m"},"profile":"p"}]}"#;

/// A request that a queue of the policy spec put back is drawn the family
/// of its first run at every draw of its second run: another family's
/// pools do not fit the place it holds at the front of its queue. A first
/// run is drawn by the weights, so requests differ in their families.
/// Where its family lost its workers, the second run is drawn by the
/// weights of the others.
#[test]
fn a_request_that_was_put_back_is_drawn_the_family_of_its_first_run() {
    let (http, grpc) = (ConnectionMode::Http, ConnectionMode::Grpc);
    let regular = gateway(&[(http, false), (grpc, false)], Some(SINGLE_AND_PAIR));
    let fleet = with_a_pair_family(regular, http, [&[false], &[false]]);
    let draw = || {
        let router = fleet.select_router_for_request(Some(MODEL));
        router.expect("a router").router_type()
    };
    let again = || drawn_as(&fleet, Some(MODEL), "pair").0;
    // The pair family, the heaviest, takes all 64 first runs once in 2^64
    // plays.
    let mut firsts = BTreeSet::new();
    for _ in 0..64 {
        let (first, second) = in_two_runs(draw, again);
        assert_eq!(second, BTreeSet::from([first]));
        firsts.insert(first);
    }
    assert!(firsts.len() > 1, "{firsts:?}");

    let until_http = || while draw() != "http" {};
    let ((), second) = in_two_runs(until_http, || {
        let lost = fleet.worker_registry.remove_by_url("http://worker-0:8000");
        assert!(lost.is_some(), "the HTTP family's one worker");
        again()
    });
    assert_eq!(second, BTreeSet::from(["grpc", "pair"]));
}
