use std::{collections::HashMap, pin::pin};

use openai_protocol::worker::RuntimeType;
use serde_json::Value;
use smg_grand_central::engine::InProcess;
use smg_worker::load::state::{one_rank_load, TestFeed};

use super::*;
use crate::config::types::{PolicyConfig, RoutingKeyOverrideConfig};

fn engine_under(document: &PolicySpec) -> (Arc<PolicyRegistry>, &'static InProcess) {
    let config = regular_config();
    let spec = config.hosted_policy(document, &config.stage_table(None));
    let engine = Box::leak(Box::new(InProcess::new(spec.expect("a valid policy"))));
    let policies = Arc::new(PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    ));
    policies.set_engine(engine);
    (policies, engine)
}

fn limited(mut document: PolicySpec, mode: &str, limit: Value) -> PolicySpec {
    document.view.max_report_age_ms = Some(15_000);
    let admission = json!({
        "load_limits": [limit],
        "scheduler": {
            "mode": mode,
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission = serde_json::from_value(admission).expect("an admission");
    document.admissions.insert("gate".to_owned(), admission);
    document.bindings[0].admission = Some("gate".to_owned());
    document
}

fn single(mode: &str) -> PolicySpec {
    let stock = PolicySpec::preset("round_robin").expect("a preset");
    let limit = json!({
        "used": { "load.running": 1, "sent.requests": 1 },
        "capacity_per_worker": 2,
    });
    limited(stock, mode, limit)
}

fn limited_model(mut document: PolicySpec, model: &str) -> PolicySpec {
    let mut fallback = document.bindings[0].clone();
    fallback.admission = None;
    document.bindings[0].matcher.model = model.to_owned();
    document.bindings.push(fallback);
    document
}

fn probe(policies: &Arc<PolicyRegistry>) -> Arc<ProbeState> {
    ProbeState::following(InFlightRequestTracker::new(), None, Some(policies))
}

fn status_before_reports(document: &PolicySpec, worker: Arc<dyn Worker>) -> StatusCode {
    let (policies, _) = engine_under(document);
    let state = probe(&policies);
    let registry = WorkerRegistry::new();
    registry.register(worker).expect("register");
    recompute(&state, &registry, &regular_config());
    state.readiness_response().status()
}

#[tokio::test(start_paused = true)]
async fn readiness_waits_for_the_engine_to_keep_each_healthy_workers_first_report() {
    let (policies, engine) = engine_under(&single("enforce"));
    let state = probe(&policies);
    let registry = WorkerRegistry::new();
    let config = regular_config();
    let first = "http://first:8080";
    let second = "http://second:8080";
    for url in [first, second] {
        registry
            .register(http_worker(url, WorkerStatus::Ready))
            .expect("healthy");
    }
    registry
        .register(http_worker("http://down:8080", WorkerStatus::NotReady))
        .expect("unhealthy");
    let feed = TestFeed::attached_to(|channel| engine.set_loads(channel.expect("a feed")));
    let mut reports = HashMap::from([(first.to_owned(), one_rank_load(0, 0.0, 0.0))]);
    feed.publish(&reports);
    let mut task = pin!(engine.run());
    let status = || {
        recompute(&state, &registry, &config);
        state.readiness_response()
    };

    let response = status();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = json_of(response).await;
    assert_eq!(body["reason"], "load report not yet kept");
    assert_eq!(body["models"][0]["reason"], "load_report_not_kept");

    assert!(futures::poll!(task.as_mut()).is_pending());
    assert_eq!(status().status(), StatusCode::SERVICE_UNAVAILABLE);
    reports.insert(second.to_owned(), one_rank_load(0, 0.0, 0.0));
    feed.publish(&reports);
    assert_eq!(status().status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(futures::poll!(task.as_mut()).is_pending());
    let ready = status();
    assert_eq!(ready.status(), StatusCode::OK);
    assert_eq!(json_of(ready).await["models"][0]["ready"], true);

    registry
        .register(worker(
            "grpc://later:8080",
            "later",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            WorkerStatus::Ready,
        ))
        .expect("later");
    state.recompute_with(&registry, &config, |_| false, MmProcessingMode::Auto);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        json_of(response).await["reason"],
        "tokenizer not yet registered"
    );
    assert_eq!(status().status(), StatusCode::OK);
}

#[test]
fn readiness_needs_no_report_without_a_limit_that_can_hold_on_load() {
    let stock = PolicySpec::preset("round_robin").expect("a preset");
    let mut rate_only = stock.clone();
    let rate = json!({
        "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
    });
    let admission = serde_json::from_value(rate).expect("a rate limit");
    rate_only.admissions.insert("rate".to_owned(), admission);
    rate_only.bindings[0].admission = Some("rate".to_owned());
    let sends = json!({ "used": { "sent.requests": 1 }, "capacity_per_worker": 2 });
    let send_only = limited(stock.clone(), "enforce", sends);
    for document in [stock, rate_only, send_only, single("count-only")] {
        let worker = http_worker("http://w:8080", WorkerStatus::Ready);
        assert_eq!(status_before_reports(&document, worker), StatusCode::OK);
    }
}

#[test]
fn readiness_waits_for_a_report_when_a_signal_sets_capacity() {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    let signal = json!({ "unit": "tokens", "max_age_ms": 15_000 });
    let signal = serde_json::from_value(signal).expect("a signal");
    document.signals.insert("slots".to_owned(), signal);
    let limit = json!({ "used": { "sent.requests": 1 }, "capacity_per_worker": "signal.slots" });
    let document = limited(document, "enforce", limit);
    let worker = http_worker("http://w:8080", WorkerStatus::Ready);
    assert_eq!(
        status_before_reports(&document, worker),
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[test]
fn a_single_limit_counts_http_prefills_that_serve_token_counts() {
    let document = single("enforce");
    let status = |url, mode| {
        let prefill = worker(
            url,
            "llama-3",
            WorkerType::Prefill,
            mode,
            WorkerStatus::Ready,
        );
        status_before_reports(&document, prefill)
    };
    assert_eq!(
        status("http://w:8080", ConnectionMode::Http),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        status("grpc://w:8080", ConnectionMode::Grpc),
        StatusCode::OK
    );
}

#[test]
fn readiness_skips_providers_and_workers_outside_the_bindings_labels() {
    let mut document = single("enforce");
    document.view.labels = vec![
        "unused".to_owned(),
        "tier=gold".to_owned(),
        "zone".to_owned(),
    ];
    document.bindings[0].labels = vec!["tier=gold".to_owned(), "zone".to_owned()];
    let builder = |tier: &str| {
        BasicWorkerBuilder::new("http://w:8080")
            .model(ModelCard::new("llama-3"))
            .connection_mode(ConnectionMode::Http)
            .status(WorkerStatus::Ready)
            .label("tier", tier)
    };
    let status =
        |builder: BasicWorkerBuilder| status_before_reports(&document, Arc::new(builder.build()));
    let matching = || builder("gold").label("zone", "west");
    assert_eq!(status(matching()), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(status(builder("gold")), StatusCode::OK);
    assert_eq!(
        status(builder("silver").label("zone", "west")),
        StatusCode::OK
    );
    assert_eq!(
        status(matching().runtime_type(RuntimeType::External)),
        StatusCode::OK
    );
}

#[tokio::test]
async fn readiness_checks_secondary_models_and_the_model_less_http_pool() {
    let registry = WorkerRegistry::new();
    let worker = BasicWorkerBuilder::new("http://w:8080")
        .models(vec![ModelCard::new("plain"), ModelCard::new("limited")])
        .connection_mode(ConnectionMode::Http)
        .status(WorkerStatus::Ready)
        .build();
    registry.register(Arc::new(worker)).expect("both models");
    for model in ["limited", UNKNOWN_MODEL_ID, "absent"] {
        let document = limited_model(single("enforce"), model);
        let (policies, _) = engine_under(&document);
        let state = probe(&policies);
        recompute(&state, &registry, &regular_config());
        let response = state.readiness_response();
        let expected = if model == "absent" {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };
        assert_eq!(response.status(), expected, "{model}");
        let models = &json_of(response).await["models"];
        assert_eq!(models[0]["model"], "limited");
        assert_eq!(models[0]["ready"], model != "limited");
        assert_eq!(models[1]["ready"], true);
    }
}

#[test]
fn a_second_model_counts_before_the_registry_indexes_it() {
    let document = limited_model(single("enforce"), UNKNOWN_MODEL_ID);
    let (policies, _) = engine_under(&document);
    let registry = WorkerRegistry::new();
    let worker = http_worker("http://w:8080", WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).expect("first model");
    let status = |config: &RouterConfig| {
        let state = probe(&policies);
        recompute(&state, &registry, config);
        state.readiness_response().status()
    };
    let mut config = regular_config();
    assert_eq!(status(&config), StatusCode::OK);
    worker.set_models(vec![ModelCard::new("llama-3"), ModelCard::new("second")]);
    assert_eq!(registry.model_count(), 1);
    assert_eq!(status(&config), StatusCode::SERVICE_UNAVAILABLE);
    config.enable_igw = true;
    assert_eq!(status(&config), StatusCode::OK);
}

#[tokio::test(start_paused = true)]
async fn model_less_http_pairs_use_the_wildcard_limit_even_with_one_model() {
    let registry = WorkerRegistry::new();
    let prefill = "http://prefill:8080";
    let decode = "http://decode:8080";
    for (url, role) in [(prefill, WorkerType::Prefill), (decode, WorkerType::Decode)] {
        registry
            .register(worker(url, "m", role, ConnectionMode::Http, WorkerStatus::Ready))
            .expect("register side");
    }
    let mut config = config(RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    });
    for (pool, required) in [("prefill", prefill), ("decode", decode)] {
        let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair");
        let limit = json!({
            "pool": pool,
            "used": { "load.running": 1, "sent.requests": 1 },
            "capacity_per_worker": 2,
        });
        let document = limited_model(limited(pair, "enforce", limit), UNKNOWN_MODEL_ID);
        let (policies, engine) = engine_under(&document);
        let status = |state: &ProbeState, config: &RouterConfig| {
            recompute(state, &registry, config);
            state.readiness_response().status()
        };
        config.enable_igw = true;
        assert_eq!(status(&probe(&policies), &config), StatusCode::OK);
        config.enable_igw = false;
        let state = probe(&policies);
        assert_eq!(status(&state, &config), StatusCode::SERVICE_UNAVAILABLE, "{pool}");
        let feed = TestFeed::attached_to(|channel| engine.set_loads(channel.expect("a feed")));
        feed.publish(&HashMap::from([(required.to_owned(), one_rank_load(0, 0.0, 0.0))]));
        let mut task = pin!(engine.run());
        assert!(futures::poll!(task.as_mut()).is_pending());
        assert_eq!(status(&state, &config), StatusCode::OK, "{pool}");
    }

    for (url, role) in [
        ("http://untagged-p:8080", WorkerType::Prefill),
        ("http://untagged-d:8080", WorkerType::Decode),
    ] {
        registry
            .register(worker(url, UNKNOWN_MODEL_ID, role, ConnectionMode::Http, WorkerStatus::Ready))
            .expect("register untagged side");
    }
    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair");
    let limit = json!({
        "pool": "decode",
        "used": { "load.running": 1, "sent.requests": 1 },
        "capacity_per_worker": 2,
    });
    let document = limited_model(limited(pair, "enforce", limit), UNKNOWN_MODEL_ID);
    let (policies, engine) = engine_under(&document);
    let feed = TestFeed::attached_to(|channel| engine.set_loads(channel.expect("a feed")));
    feed.publish(&HashMap::from([("http://untagged-d:8080".to_owned(), one_rank_load(0, 0.0, 0.0))]));
    let mut task = pin!(engine.run());
    assert!(futures::poll!(task.as_mut()).is_pending());
    let state = probe(&policies);
    recompute(&state, &registry, &config);
    assert_eq!(state.readiness_response().status(), StatusCode::OK);
}

#[tokio::test]
async fn a_complete_epd_pipeline_reports_the_missing_load() {
    let registry = prepared_pool("mooncake");
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let limit = json!({
        "pool": "prefill",
        "used": { "load.running": 1, "sent.requests": 1 },
        "capacity_per_worker": 2,
    });
    let document = limited(presets.expect("presets"), "enforce", limit);
    let (policies, _) = engine_under(&document);
    let state = probe(&policies);
    recompute(&state, &registry, &prepared_config());
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = json_of(response).await;
    assert_eq!(body["models"][0]["reason"], "load_report_not_kept");
    assert_eq!(body["reason"], "load report not yet kept");
}
