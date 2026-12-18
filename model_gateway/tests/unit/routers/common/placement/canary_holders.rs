//! A canary profile that alone reads who holds a prompt, in a gateway. A
//! `single` binding whose own profile reads no cached block names the
//! `cache_aware` preset's profile as its canary. The gateway's check takes
//! such a spec. A request the canary takes is placed by the workers that
//! hold its prompt, and every other request by the binding's own profile,
//! which is named nobody.

use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use serde_json::json;
use smg_grand_central::{document::PolicySpec, engine::fingerprint};

use super::{
    tests::{engine_on, MODEL},
    *,
};
use crate::{config::RouterConfig, routers::grpc::backend_client::BasicWorkerBuilder};

/// The tenant whose requests the canary takes.
const PILOT: &str = "auth:pilot";

/// The `least_load` preset's spec under a hash index, as a gateway is
/// supplied one. Its binding names the `cache_aware` preset's profile as
/// its canary, for the requests of [`PILOT`]. That profile stands without
/// its warm-up stage, as a gateway's own settings write it under a hash
/// index.
fn supplied() -> RouterConfig {
    let aware = PolicySpec::preset("cache_aware").expect("a stock preset");
    let aware = serde_json::to_value(aware).expect("the preset's text");
    let preset = PolicySpec::preset("least_load").expect("a stock preset");
    let mut spec = serde_json::to_value(preset).expect("the preset's text");
    spec["view"] = aware["view"].clone();
    spec["view"]["boundaries"] = json!([64, 256]);
    spec["index"] = json!({"*": {"kind": "hash"}});
    let mut next = aware["profiles"]["cache_aware"].clone();
    let stages = next["score"].as_array_mut();
    let stages = stages.expect("the preset's scorers");
    stages.retain(|stage| stage != "warmup-slice" && stage.get("warmup-slice").is_none());
    spec["profiles"]["next"] = next;
    spec["tenants"][PILOT] = json!({});
    spec["bindings"][0]["canary"] = json!({"profile": "next", "tenants": [PILOT]});
    RouterConfig {
        grand_central: true,
        policy_spec: Some(serde_json::from_value(spec).expect("a well-formed spec")),
        ..Default::default()
    }
}

/// A gateway takes a spec whose canary profile reads who holds a prompt
/// behind a profile that reads none, and names the canary's requests their
/// holders. No cache event reaches these workers, and every request stays
/// in flight.
///
/// The canary's tenant sends a prompt twice: the second goes back to the
/// worker of the first, by the engine's record of the prompts the canary
/// sent, though that worker alone has a request in flight. Another caller
/// sends the same prompt twice: each is the binding's own profile's and is
/// named nobody, so it goes to a worker with fewer requests. The canary's
/// tenant still finds its worker behind them.
#[test]
fn a_canary_that_alone_reads_the_holders_places_its_requests_by_them() {
    let config = supplied();
    let in_force = config.policy_document_in_force();
    let in_force = in_force.expect("a document in force");
    let spec = config
        .hosted_policy(&in_force, &config.stage_table(None))
        .expect("the gateway's check takes such a canary");
    let policies = PolicyRegistry::of_config(&config);
    assert!(policies.runs_supplied_document());
    engine_on(&policies, spec);

    let registry = WorkerRegistry::new();
    for url in ["http://h:1", "http://h:2", "http://h:3", "http://h:4"] {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::Sglang)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        registry
            .register(Arc::new(worker))
            .expect("worker registers");
    }
    // Sends the prompt for `tenant` and keeps it in flight: its worker's
    // address. An empty `tenant` states none.
    let prompt: Vec<u32> = (0..300).collect();
    let mut in_flight = Vec::new();
    let mut sent = |tenant: &str| {
        let inputs = PlacementInputs {
            tokens: Some(&prompt),
            ..Default::default()
        };
        let pool = RoutingPool::HttpRegular;
        let stated = || match tenant {
            "" => Stated::nothing(),
            id => Stated::nothing().of_caller(fingerprint(id.as_bytes()), 0),
        };
        let placed = select_single(&registry, &policies, MODEL, pool, None, inputs, stated);
        let placed = placed.expect("a worker is selectable");
        let url = placed.worker().url().to_owned();
        in_flight.push(placed.into_guard(None));
        url
    };
    let home = sent(PILOT);
    assert_eq!(sent(PILOT), home, "the record names the canary's send");
    for _ in 0..2 {
        assert_ne!(sent(""), home, "the binding's own profile is named nobody");
    }
    assert_eq!(sent(PILOT), home, "the record names it still");
}
