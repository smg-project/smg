//! The cases of the draw of a router family under a binding that lists
//! labels. Where Grand Central places the request, a regular family is
//! weighed by the workers of its pool that carry the labels, and a family
//! that holds none takes no request. Every other draw keeps its pools'
//! sizes.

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

/// The model the cases' workers serve, and the alias they serve it under.
const MODEL: &str = "m";
const ALIAS: &str = "m-latest";

/// A spec whose one binding names [`MODEL`] and holds its workers to
/// `tier=gold`.
const HELD_TO_GOLD: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "view":{"labels":["tier=gold"]},
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "bindings":[{"match":{"model":"m","labels":["tier=gold"]},"profile":"p"}]}"#;

/// The same spec with no label.
const HELD_TO_NONE: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "bindings":[{"match":{"model":"m"},"profile":"p"}]}"#;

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

/// The families 2,048 draws for `model` name, and how many named `http`.
fn drawn(gateway: &Gateway, model: Option<&str>) -> (BTreeSet<&'static str>, usize) {
    let draw = || gateway.select_router_for_request(model);
    let names = (0..2048).map(|_| draw().expect("a router").router_type());
    let names: Vec<_> = names.collect();
    let http = names.iter().filter(|name| **name == "http").count();
    (BTreeSet::from_iter(names), http)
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
/// router is not asked in a family's place. No pair family stands here:
/// beside one that has weight the regular families take no request.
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

/// Mounts the HTTP pair family on `gateway` over one prefill and one decode
/// worker of [`MODEL`]. Neither carries a label.
fn with_a_pair_family(gateway: Gateway) -> Gateway {
    for (at, side) in [WorkerType::Prefill, WorkerType::Decode]
        .into_iter()
        .enumerate()
    {
        let worker = BasicWorkerBuilder::new(format!("http://pair-{at}:8000"))
            .connection_mode(ConnectionMode::Http)
            .worker_type(side)
            .model(ModelCard::new(MODEL).with_alias(ALIAS))
            .status(WorkerStatus::Ready);
        let worker = Arc::new(worker.build());
        gateway.worker_registry.register(worker).unwrap();
    }
    gateway.register_router(router_ids::HTTP_PD, Arc::new(Named("pair")));
    gateway
}

/// A pair family keeps its pools' sizes. Beside a regular family that
/// holds no labelled worker it takes the model's every request: the
/// regular family would shed its share under the labels' name. Where the
/// regular family holds a labelled worker, both are drawn.
#[test]
fn a_regular_family_with_no_labelled_worker_takes_no_request_beside_a_pair_family() {
    for (gold, families) in [(false, &["pair"][..]), (true, &["http", "pair"][..])] {
        let regular = gateway(&[(ConnectionMode::Http, gold)], Some(HELD_TO_GOLD));
        let (names, _) = drawn(&with_a_pair_family(regular), Some(MODEL));
        assert_eq!(
            names,
            BTreeSet::from_iter(families.iter().copied()),
            "{gold}"
        );
    }
}
