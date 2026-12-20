use std::collections::BTreeSet;

use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::identity::basic::WorkerType;

use super::*;
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    routers::{
        common::placement::tests::engine_on, factory::router_ids,
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const MODEL: &str = "m";
const ALIAS: &str = "m-latest";

const HELD_TO_GOLD: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "view":{"labels":["tier=gold"]},
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "bindings":[{"match":{"model":"m"},"labels":["tier=gold"],"profile":"p"}]}"#;

const HELD_TO_NONE: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "bindings":[{"match":{"model":"m"},"profile":"p"}]}"#;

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

fn planned_to_gold(plan: &str) -> String {
    planned(MODEL, plan, true)
}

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

fn drawn(gateway: &Gateway, model: Option<&str>) -> (BTreeSet<&'static str>, usize) {
    drawn_as(gateway, model, "http")
}

const BOTH: [&str; 2] = ["grpc", "http"];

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
    // Half of 2,048 within nine standard deviations: one worker's share for each worker a request
    // may be placed on. By its pool's size the HTTP family would take three of four: 1,536.
    assert!((820..=1228).contains(&http), "{http} of 2,048");

    for spec in [None, Some(HELD_TO_NONE)] {
        let by_size = three_and_one(grpc_alone, spec);
        let (families, http) = drawn(&by_size, Some(MODEL));
        assert_eq!(families, BTreeSet::from(BOTH), "{spec:?}");
        assert!(http > 1228, "{http} of 2,048 under {spec:?}");
    }
}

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

fn with_encoders(gateway: Gateway, gold: &[bool]) -> Gateway {
    with_workers(&gateway, ConnectionMode::Grpc, WorkerType::Encode, gold);
    gateway.register_router(router_ids::GRPC_EPD, Arc::new(Named("epd")));
    gateway
}

#[test]
fn a_pair_family_takes_no_request_of_a_model_bound_to_a_single_plan_alone() {
    for gold in [false, true] {
        let regular = gateway(&[(ConnectionMode::Http, gold)], Some(HELD_TO_GOLD));
        let mixed = with_a_pair_family(regular, ConnectionMode::Http, [&[true], &[true]]);
        let (names, _) = drawn(&mixed, Some(MODEL));
        assert_eq!(names, BTreeSet::from(["http"]), "{gold}");
    }
}

#[test]
fn a_family_no_binding_places_takes_no_request_of_the_model() {
    let fleet = |spec: Option<&str>| {
        let regular = gateway(&[(ConnectionMode::Http, false)], spec);
        with_a_pair_family(regular, ConnectionMode::Http, [&[false], &[false]])
    };
    let pair = planned(MODEL, "pd-pair", false);
    let other = planned("other", "pd-pair", false);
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
        (Some(HELD_TO_NONE), &["http"][..]),
        (Some(pair.as_str()), &["pair"][..]),
        (Some(other.as_str()), &["http", "pair"][..]),
        (Some(pairs.as_str()), &["pair"][..]),
        (Some(both.as_str()), &["http", "pair"][..]),
    ] {
        let names = drawn(&fleet(spec), Some(MODEL)).0;
        let families = BTreeSet::from_iter(families.iter().copied());
        assert_eq!(names, families, "{spec:?}");
    }
}

#[test]
fn a_labelled_pair_binding_draws_a_pair_family_by_the_labelled_workers_of_its_sides() {
    let spec = planned_to_gold("pd-pair");
    let regular = || gateway(&[(ConnectionMode::Http, true)], Some(&spec));
    let (http, grpc) = (ConnectionMode::Http, ConnectionMode::Grpc);
    let whole = with_a_pair_family(regular(), http, [&[true], &[true]]);
    assert_eq!(drawn(&whole, Some(MODEL)).0, BTreeSet::from(["pair"]));
    for gold in [[true, false], [false, true]] {
        let short = with_a_pair_family(regular(), http, [&[gold[0]], &[gold[1]]]);
        let names = drawn(&short, Some(MODEL)).0;
        assert_eq!(names, BTreeSet::from(["pair"]), "{gold:?}");
    }
    let none = || gateway(&[], Some(&spec));
    let short = with_a_pair_family(none(), http, [&[true], &[false]]);
    let both = with_a_pair_family(short, grpc, [&[true], &[true]]);
    assert_eq!(drawn(&both, Some(MODEL)).0, BTreeSet::from(["grpc-pair"]));
    let decodes = [true, false, false, false, false];
    let wide = with_a_pair_family(none(), http, [&[true], &decodes]);
    let even = with_a_pair_family(wide, grpc, [&[true], &[true]]);
    let (names, pair) = drawn_as(&even, Some(MODEL), "pair");
    assert_eq!(names, BTreeSet::from(["grpc-pair", "pair"]));
    assert!((820..=1228).contains(&pair), "{pair} of 2,048");
}

#[test]
fn the_epd_family_is_weighed_at_the_phases_its_models_plan_places() {
    let fleet = |spec: Option<&str>, encoders: &[bool], beside: bool| {
        let (http, grpc) = (ConnectionMode::Http, ConnectionMode::Grpc);
        let pair = with_a_pair_family(gateway(&[], spec), grpc, [&[true], &[true]]);
        let other = with_a_pair_family(pair, http, [&[true], &[beside]]);
        with_encoders(other, encoders)
    };
    let (epd, pair) = (planned_to_gold("epd"), planned_to_gold("pd-pair"));
    let both = &["epd", "pair"][..];
    for (spec, encoder, beside, families) in [
        (None, true, true, both),
        (Some(HELD_TO_NONE), true, true, both),
        (Some(epd.as_str()), true, true, both),
        (Some(epd.as_str()), false, true, both),
        (Some(pair.as_str()), false, true, both),
        (Some(epd.as_str()), true, false, &["epd"][..]),
        (Some(epd.as_str()), false, false, &["epd"][..]),
        (Some(pair.as_str()), false, false, &["epd"][..]),
    ] {
        let names = drawn(&fleet(spec, &[encoder], beside), Some(MODEL)).0;
        let families = BTreeSet::from_iter(families.iter().copied());
        assert_eq!(names, families, "{spec:?} {encoder} {beside}");
    }

    let gold = [true; 3];
    let (_, counted) = drawn_as(&fleet(Some(epd.as_str()), &gold, true), Some(MODEL), "epd");
    assert!(counted > 1228, "{counted} of 2,048");
    let (_, alone) = drawn_as(&fleet(Some(pair.as_str()), &gold, true), Some(MODEL), "epd");
    assert!((820..=1228).contains(&alone), "{alone} of 2,048");

    let bare = [false; 3];
    let (_, unlabelled) = drawn_as(&fleet(Some(epd.as_str()), &bare, true), Some(MODEL), "epd");
    assert!((820..=1228).contains(&unlabelled), "{unlabelled} of 2,048");

    let regular = gateway(&[(ConnectionMode::Http, false)], Some(epd.as_str()));
    let grpc = ConnectionMode::Grpc;
    let served = with_a_pair_family(regular, grpc, [&[true], &[true]]);
    let names = drawn(&with_encoders(served, &[false]), Some(MODEL)).0;
    assert_eq!(names, BTreeSet::from(["epd"]));
}

#[test]
fn a_family_another_binding_places_with_no_label_keeps_its_pools_sizes() {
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
    let fleet = |single: bool, gold: [bool; 3]| {
        let regular = gateway(&[(http, gold[0])], Some(&spec(single)));
        with_a_pair_family(regular, http, [&[gold[1]], &[gold[2]]])
    };
    for (single, gold, families) in [
        (true, [true, false, false], &["http", "pair"][..]),
        (true, [false, false, false], &["pair"][..]),
        (false, [false, true, true], &["http", "pair"][..]),
        (false, [false, true, false], &["http"][..]),
    ] {
        let names = drawn(&fleet(single, gold), Some(MODEL)).0;
        let families = BTreeSet::from_iter(families.iter().copied());
        assert_eq!(names, families, "{single} {gold:?}");
    }
}
