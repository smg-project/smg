//! Two profiles that read who holds a prompt by rows of their own, for one
//! model's requests, in a gateway. Its table of stages says the word of the
//! placing calls, whose sum says that their host reads holders by the
//! profile: the gateway's check takes such a spec, and each request is
//! placed by the rows of the profile that decides it.

use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use serde_json::json;
use smg_grand_central::document::PolicySpec;

use super::{
    tests::{engine_on, MODEL},
    *,
};
use crate::{config::RouterConfig, routers::grpc::backend_client::BasicWorkerBuilder};

/// The `cache_aware` preset's spec under a hash index, as a gateway is
/// supplied one, with two bindings for every model: prompts of 200 tokens
/// or more under `long` and every other request under `short`. The
/// preset's profile stands without its warm-up stage, as a gateway's own
/// settings write it under a hash index. `indexed` is that profile reading
/// the workers' cache events alone.
fn supplied(long: &str, short: &str) -> RouterConfig {
    let preset = PolicySpec::preset("cache_aware").expect("a stock preset");
    let mut spec = serde_json::to_value(preset).expect("the preset's text");
    spec["view"]["boundaries"] = json!([64, 256]);
    spec["index"] = json!({"*": {"kind": "hash"}});
    let stages = spec["profiles"]["cache_aware"]["score"].as_array_mut();
    let stages = stages.expect("the preset's scorers");
    stages.retain(|stage| stage != "warmup-slice" && stage.get("warmup-slice").is_none());
    let mut indexed = spec["profiles"]["cache_aware"].clone();
    for stage in indexed["score"].as_array_mut().expect("its scorers") {
        if let Some(affinity) = stage.get_mut("prefix-affinity") {
            affinity["source"] = json!("index");
        }
    }
    spec["profiles"]["indexed"] = indexed;
    spec["bindings"] = json!([
        {"match": {"model": "*", "prompt_tokens": {"min": 200}}, "profile": long},
        {"match": {"model": "*"}, "profile": short},
    ]);
    RouterConfig {
        grand_central: true,
        policy_spec: Some(serde_json::from_value(spec).expect("a well-formed spec")),
        ..Default::default()
    }
}

/// A gateway takes a spec that gives one model's requests two profiles
/// which read rows of their own, and places each request by its own
/// profile's rows. No cache event reaches these workers, so `indexed` is
/// named nobody. Every request stays in flight: one that is named no
/// holder goes to a worker with fewer requests than the holder of a
/// prompt has.
///
/// Each profile stands first in one spec and later in the other. Under
/// both, the prompt the preset's profile decides goes back to its worker,
/// by the engine's record of the prompts it sent. The prompt `indexed`
/// decides shares its first 64 tokens with that prompt: it goes
/// elsewhere, twice, and reads nothing of that record.
#[test]
fn two_holders_profiles_of_one_model_each_place_by_their_own_rows() {
    let long: Vec<u32> = (0..300).collect();
    let short = &long[..120];
    for (first, later) in [("cache_aware", "indexed"), ("indexed", "cache_aware")] {
        let config = supplied(first, later);
        let in_force = config.policy_document_in_force();
        let in_force = in_force.expect("a document in force");
        let spec = config
            .hosted_policy(&in_force, &config.stage_table(None))
            .expect("the gateway's check takes two such profiles");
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
        // Sends a prompt and keeps it in flight: its worker's address.
        let mut in_flight = Vec::new();
        let mut sent = |tokens: &[u32]| {
            let inputs = PlacementInputs {
                tokens: Some(tokens),
                ..Default::default()
            };
            let pool = RoutingPool::HttpRegular;
            let stated = Stated::nothing;
            let placed = select_single(&registry, &policies, MODEL, pool, None, inputs, stated);
            let placed = placed.expect("a worker is selectable");
            let url = placed.worker().url().to_owned();
            in_flight.push(placed.into_guard(None));
            url
        };
        // The prompt the preset's profile decides, and the one `indexed` does.
        let (held, other) = if first == "indexed" {
            (short, &long[..])
        } else {
            (&long[..], short)
        };
        let home = sent(held);
        assert_eq!(sent(held), home, "{later} later: the record names it");
        for _ in 0..2 {
            assert_ne!(sent(other), home, "{later} later: named nobody");
        }
    }
}
