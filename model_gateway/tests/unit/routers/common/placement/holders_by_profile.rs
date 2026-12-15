//! The gateway's stage table uses `asking_by_placing_calls` to declare holder lookup by
//! profile. Each request uses its deciding profile's rows, even for the same model.
//! Keep requests in flight to distinguish a return to a known holder from a choice by
//! lower load. See [`charged_by_estimate`] for rate limits that use the held share.

use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use serde_json::json;
use smg_grand_central::document::PolicySpec;

use super::{
    tests::{engine_on, MODEL},
    *,
};
use crate::{config::RouterConfig, routers::grpc::backend_client::BasicWorkerBuilder};

mod charged_by_estimate;

const LONG_FROM: u32 = 200;

/// For every model, `long` starts at `LONG_FROM` tokens and `short` covers the rest.
/// Omitting warm-up matches the gateway's hash index settings. For holder lookup,
/// `indexed` uses only worker cache events and `cache_aware` can use sent prompts.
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
        {"match": {"model": "*", "prompt_tokens": {"min": LONG_FROM}}, "profile": long},
        {"match": {"model": "*"}, "profile": short},
    ]);
    RouterConfig {
        grand_central: true,
        policy_spec: Some(serde_json::from_value(spec).expect("a well-formed spec")),
        ..Default::default()
    }
}

/// The prompts share the 64-token prefix. Without cache events, `indexed` sees no holder
/// even when the sent record names one, whichever profile handles long prompts.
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

/// The long binding walks the stock ring by header key. It neither reads holders nor
/// records the prompt for the short binding's `cache_aware` profile. The view omits
/// the ring preset's target source.
fn keyed_beside_a_reader() -> RouterConfig {
    let reader = supplied("cache_aware", "cache_aware").policy_spec;
    let spec = serde_json::to_value(reader.expect("the supplied spec"));
    let mut spec = spec.expect("the spec's text");
    let ring = PolicySpec::preset("consistent_hashing").expect("a stock preset");
    let ring = serde_json::to_value(ring).expect("the preset's text");
    let profiles = spec["profiles"].as_object_mut();
    let profiles = profiles.expect("the spec's profiles");
    profiles.remove("indexed");
    let walked = ring["profiles"]["consistent_hashing"].clone();
    profiles.insert("consistent_hashing".to_owned(), walked);
    let mut key = ring["view"]["routing_key"].clone();
    let sources = key["sources"].as_array_mut();
    let sources = sources.expect("the preset's sources");
    sources.retain(|source| source.get("target").is_none());
    spec["bindings"][0]["profile"] = json!("consistent_hashing");
    spec["view"]["routing_key"] = key;
    RouterConfig {
        grand_central: true,
        policy_spec: Some(serde_json::from_value(spec).expect("a well-formed spec")),
        ..Default::default()
    }
}

/// Validate the supplied spec with the same stage table the gateway uses at startup.
fn gateway_of(config: &RouterConfig, taken: &str) -> (WorkerRegistry, PolicyRegistry) {
    let in_force = config.policy_document_in_force();
    let in_force = in_force.expect("a document in force");
    let spec = config.hosted_policy(&in_force, &config.stage_table(None));
    let policies = PolicyRegistry::of_config(config);
    assert!(policies.runs_supplied_document());
    engine_on(&policies, spec.expect(taken));

    let registry = WorkerRegistry::new();
    for url in ["grpc://h:1", "grpc://h:2", "grpc://h:3", "grpc://h:4"] {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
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
    (registry, policies)
}

/// One token below the cutoff, the reader would return to the ring worker if the walk
/// recorded the prompt. Its own repeat follows its holder despite two idle workers.
#[test]
fn a_ring_walked_request_leaves_the_readers_profile_no_holder_of_its_prompt() {
    let config = keyed_beside_a_reader();
    let taken = "the gateway's check takes a ring beside a reader";
    let (registry, policies) = gateway_of(&config, taken);
    let mut keyed = HeaderMap::new();
    let key = "conversation-1".parse().expect("a header value");
    keyed.insert("x-smg-routing-key", key);
    let mut in_flight = Vec::new();
    let mut sent = |tokens: &[u32], headers: Option<&HeaderMap>| {
        let inputs = PlacementInputs {
            tokens: Some(tokens),
            headers,
            ..Default::default()
        };
        let pool = RoutingPool::GrpcPipelineRegular;
        let stated = Stated::nothing;
        let placed = select_single(&registry, &policies, MODEL, pool, None, inputs, stated);
        let placed = placed.expect("a worker is selectable");
        let url = placed.worker().url().to_owned();
        in_flight.push(placed.into_guard(None));
        url
    };
    let long: Vec<u32> = (0..200).collect();
    let short = &long[..199];
    let home = sent(&long, Some(&keyed));
    let elsewhere = sent(short, None);
    assert_ne!(elsewhere, home, "the reader is named nobody");
    assert_eq!(
        sent(short, None),
        elsewhere,
        "the reader's own record names it"
    );
}
