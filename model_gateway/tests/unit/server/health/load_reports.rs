use std::pin::pin;

use openai_protocol::worker::RuntimeType;
use serde_json::Value;
use smg_grand_central::engine::InProcess;
use smg_worker::{
    load::state::{one_rank_load, LoadSnapshot},
    worker::NamedValue,
};
use tokio::{sync::watch, time::advance};
use tracing_test::traced_test;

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

fn limited(mut document: PolicySpec, mode: &str, load_limits: Value) -> PolicySpec {
    document.view.max_report_age_ms = Some(15_000);
    let admission = json!({
        "load_limits": load_limits,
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

fn running_and_sent() -> Value {
    json!({ "limit": 2, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] })
}

fn single(mode: &str) -> PolicySpec {
    let stock = PolicySpec::preset("round_robin").expect("a preset");
    limited(stock, mode, json!({ "single": [running_and_sent()] }))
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

fn reports(registry: &WorkerRegistry, urls: &[&str]) -> Arc<LoadSnapshot> {
    let sampled_at = Instant::now().into_std();
    let rows = urls.iter().map(|url| {
        let mut report = one_rank_load(0, 0.0, 0.0);
        report.sampled_at = Some(sampled_at);
        (url.to_string(), report)
    });
    LoadSnapshot::from_loads_with_sources_for_test(rows.collect(), |url| registry.get_by_url(url))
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
    let (feed, channel) = watch::channel(reports(&registry, &[first]));
    engine.set_loads(channel);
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

    advance(Duration::from_secs(1)).await;
    assert_eq!(status().status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(futures::poll!(task.as_mut()).is_pending());
    assert_eq!(status().status(), StatusCode::SERVICE_UNAVAILABLE);
    feed.send_replace(reports(&registry, &[first, second]));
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
    let sends = json!({ "limit": 2, "metrics": [{ "name": "sent.requests" }] });
    let send_only = limited(stock.clone(), "enforce", json!({ "single": [sends] }));
    for document in [stock, rate_only, send_only, single("count-only")] {
        let worker = http_worker("http://w:8080", WorkerStatus::Ready);
        assert_eq!(status_before_reports(&document, worker), StatusCode::OK);
    }
}

#[tokio::test(start_paused = true)]
async fn each_model_waits_for_its_own_reports_while_another_needs_a_tokenizer() {
    let (policies, engine) = engine_under(&limited_model(single("enforce"), "llama-3"));
    let state = probe(&policies);
    let registry = WorkerRegistry::new();
    let url = "http://http:8080";
    registry
        .register(http_worker(url, WorkerStatus::Ready))
        .expect("http");
    registry
        .register(worker(
            "grpc://grpc:8080",
            "other",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            WorkerStatus::Ready,
        ))
        .expect("grpc");
    let status = |tokenizer| {
        state.recompute_with(
            &registry,
            &regular_config(),
            |_| tokenizer,
            MmProcessingMode::Auto,
        );
        state.readiness_response()
    };
    let body = json_of(status(false)).await;
    assert_eq!(body["reason"], "tokenizer not yet registered");
    assert_eq!(body["models"][0]["model"], "llama-3");
    assert_eq!(body["models"][0]["ready"], false);
    assert_eq!(body["models"][0]["reason"], "load_report_not_kept");
    assert_eq!(body["models"][1]["reason"], "tokenizer_not_ready");

    advance(Duration::from_secs(60)).await;
    assert_eq!(status(true).status(), StatusCode::SERVICE_UNAVAILABLE);
    let (_feed, channel) = watch::channel(reports(&registry, &[url]));
    engine.set_loads(channel);
    let mut task = pin!(engine.run());
    assert!(futures::poll!(task.as_mut()).is_pending());
    let body = json_of(status(false)).await;
    assert_eq!(body["models"][0]["ready"], true);
    assert_eq!(body["models"][1]["ready"], false);
    assert_eq!(status(true).status(), StatusCode::OK);
}

#[tokio::test(start_paused = true)]
async fn readiness_waits_for_usable_signals_in_both_usage_and_capacity() {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    for name in ["occupied", "slots"] {
        let signal = json!({ "unit": "tokens", "max_age_ms": 1_000 });
        let signal = serde_json::from_value(signal).expect("a signal");
        document.signals.insert(name.to_owned(), signal);
    }
    let metrics = json!([{ "name": "sent.requests" }, { "name": "signal.occupied" }]);
    let limit = json!({ "limit": "signal.slots", "metrics": metrics });
    let document = limited(document, "enforce", json!({ "single": [limit] }));
    let (policies, engine) = engine_under(&document);
    let state = probe(&policies);
    let registry = WorkerRegistry::new();
    let url = "http://w:8080";
    registry
        .register(http_worker(url, WorkerStatus::Ready))
        .expect("healthy");
    let (feed, channel) = watch::channel(reports(&registry, &[url]));
    engine.set_loads(channel);
    let mut task = pin!(engine.run());
    let status = || {
        recompute(&state, &registry, &regular_config());
        state.readiness_response().status()
    };
    assert!(futures::poll!(task.as_mut()).is_pending());
    assert_eq!(status(), StatusCode::SERVICE_UNAVAILABLE, "no signal");
    for (unit, value, age_ms, occupied, expected) in [
        ("tokens", 1.0, 0, false, StatusCode::SERVICE_UNAVAILABLE),
        ("requests", 1.0, 0, true, StatusCode::SERVICE_UNAVAILABLE),
        ("tokens", 1.0, 1_001, true, StatusCode::SERVICE_UNAVAILABLE),
        ("tokens", 0.0, 0, true, StatusCode::SERVICE_UNAVAILABLE),
        ("tokens", 1.0, 0, true, StatusCode::OK),
    ] {
        advance(Duration::from_millis(1)).await;
        let mut report = one_rank_load(0, 0.0, 0.0);
        report.sampled_at = Some(Instant::now().into_std());
        report.loads[0].values.push(NamedValue {
            name: "slots".into(),
            unit: unit.into(),
            value,
            age_ms: Some(age_ms),
        });
        if occupied {
            report.loads[0].values.push(NamedValue {
                name: "occupied".into(),
                unit: "tokens".into(),
                value: 1.0,
                age_ms: None,
            });
        }
        feed.send_replace(LoadSnapshot::from_loads_with_sources_for_test(
            vec![(url.to_owned(), report)],
            |url| registry.get_by_url(url),
        ));
        assert!(futures::poll!(task.as_mut()).is_pending());
        assert_eq!(
            status(),
            expected,
            "{value} {unit} aged {age_ms} ms, occupied={occupied}"
        );
    }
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

#[tokio::test(start_paused = true)]
async fn a_replacement_waits_for_its_own_report_at_the_same_address() {
    let (policies, engine) = engine_under(&single("enforce"));
    let registry = WorkerRegistry::new();
    let url = "http://reused:8080";
    let register = || {
        registry
            .register(http_worker(url, WorkerStatus::Ready))
            .expect("register")
    };
    let old = register();
    let (feed, channel) = watch::channel(reports(&registry, &[url]));
    engine.set_loads(channel);
    let mut task = pin!(engine.run());
    assert!(futures::poll!(task.as_mut()).is_pending());
    registry.remove(&old);
    register();
    let state = probe(&policies);
    recompute(&state, &registry, &regular_config());
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    feed.send_replace(reports(&registry, &[url]));
    assert!(futures::poll!(task.as_mut()).is_pending());
    recompute(&state, &registry, &regular_config());
    assert_eq!(state.readiness_response().status(), StatusCode::OK);
}

#[test]
fn the_fleet_includes_secondary_models_and_the_wildcard_before_indexing() {
    let registry = WorkerRegistry::new();
    let member = http_worker("http://w:8080", WorkerStatus::Ready);
    registry.register(Arc::clone(&member)).expect("first model");
    member.set_models(vec![ModelCard::new("llama-3"), ModelCard::new("second")]);
    assert_eq!(registry.model_count(), 1);
    for (model, expected) in [
        ("second", StatusCode::SERVICE_UNAVAILABLE),
        (UNKNOWN_MODEL_ID, StatusCode::SERVICE_UNAVAILABLE),
        ("absent", StatusCode::OK),
    ] {
        let (policies, _) = engine_under(&limited_model(single("enforce"), model));
        let state = probe(&policies);
        recompute(&state, &registry, &regular_config());
        assert_eq!(state.readiness_response().status(), expected, "{model}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_model_still_in_the_index_waits_after_its_card_is_removed() {
    let registry = WorkerRegistry::new();
    let url = "http://worker:8080";
    let member = http_worker(url, WorkerStatus::Ready);
    member.set_models(vec![ModelCard::new("llama-3"), ModelCard::new("qwen")]);
    registry.register(Arc::clone(&member)).expect("register");
    assert!(registry.refresh_models(&member, vec![ModelCard::new("llama-3")]));
    assert_eq!(registry.get_by_model("qwen").len(), 1);

    let (policies, engine) = engine_under(&limited_model(single("enforce"), "qwen"));
    let state = probe(&policies);
    recompute(&state, &registry, &regular_config());
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let models = &json_of(response).await["models"];
    assert_eq!(models[0]["ready"], true);
    assert_eq!(models[1]["model"], "qwen");
    assert_eq!(models[1]["reason"], "load_report_not_kept");

    let (_feed, channel) = watch::channel(reports(&registry, &[url]));
    engine.set_loads(channel);
    let mut task = pin!(engine.run());
    assert!(futures::poll!(task.as_mut()).is_pending());
    recompute(&state, &registry, &regular_config());
    assert_eq!(state.readiness_response().status(), StatusCode::OK);
}

#[tokio::test(start_paused = true)]
async fn a_wildcard_pair_waits_for_the_limited_pool_in_either_gateway_mode() {
    let registry = WorkerRegistry::new();
    let prefill = "http://prefill:8080";
    let decode = "http://decode:8080";
    for (url, role) in [(prefill, WorkerType::Prefill), (decode, WorkerType::Decode)] {
        let member = worker(url, "m", role, ConnectionMode::Http, WorkerStatus::Ready);
        registry.register(member).expect("register side");
    }
    let mut config = config(RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    });
    for (pool, required) in [("prefill", prefill), ("decode", decode)] {
        let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair");
        let limit = json!({ pool: [running_and_sent()] });
        let document = limited_model(limited(pair, "enforce", limit), UNKNOWN_MODEL_ID);
        let (policies, engine) = engine_under(&document);
        let state = probe(&policies);
        for enabled in [false, true] {
            config.enable_igw = enabled;
            recompute(&state, &registry, &config);
            assert_eq!(
                state.readiness_response().status(),
                StatusCode::SERVICE_UNAVAILABLE
            );
        }
        let (_feed, channel) = watch::channel(reports(&registry, &[required]));
        engine.set_loads(channel);
        let mut task = pin!(engine.run());
        assert!(futures::poll!(task.as_mut()).is_pending());
        recompute(&state, &registry, &config);
        assert_eq!(
            state.readiness_response().status(),
            StatusCode::OK,
            "{pool}"
        );
    }
}

#[tokio::test(start_paused = true)]
#[traced_test]
async fn even_an_unreachable_queue_can_only_delay_startup_until_late_workers_are_named() {
    let mut document = single("enforce");
    let gate = document.admissions.get_mut("gate").expect("gate");
    let scheduler = gate.scheduler.as_mut().expect("scheduler");
    scheduler.queues[0].priority = Some(-1);
    let mut earlier = document.bindings[0].clone();
    earlier.admission = None;
    earlier.matcher.priority = Some(serde_json::from_value(json!({"max": -1})).expect("priority"));
    document.bindings.insert(0, earlier);
    let (policies, _) = engine_under(&document);
    let state = probe(&policies);
    let registry = WorkerRegistry::new();
    let status = || {
        recompute(&state, &registry, &regular_config());
        state.readiness_response().status()
    };
    assert_eq!(status(), StatusCode::SERVICE_UNAVAILABLE);
    advance(Duration::from_secs(60)).await;
    for url in ["http://late-a:8080", "http://late-b:8080"] {
        let worker = http_worker(url, WorkerStatus::Ready);
        worker.set_models(vec![ModelCard::new("first"), ModelCard::new("second")]);
        registry.register(worker).expect("register");
    }
    assert_eq!(status(), StatusCode::SERVICE_UNAVAILABLE);
    advance(Duration::from_secs(29)).await;
    assert_eq!(status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(!logs_contain("first load report is late"));
    advance(Duration::from_secs(1)).await;
    assert_eq!(status(), StatusCode::OK);
    assert_eq!(status(), StatusCode::OK);
    logs_assert(|lines: &[&str]| {
        let late: Vec<_> = lines
            .iter()
            .filter(|line| line.contains("first load report is late"))
            .collect();
        if late.len() == 2
            && ["late-a", "late-b"]
                .iter()
                .all(|name| late.iter().any(|line| line.contains(*name)))
        {
            Ok(())
        } else {
            Err(format!(
                "expected one warning per late worker, got {late:?}"
            ))
        }
    });
}

#[tokio::test]
async fn a_complete_epd_pipeline_reports_the_missing_load() {
    let registry = prepared_pool("mooncake");
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let limit = json!({ "prefill": [running_and_sent()] });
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

#[test]
fn an_http_encoder_that_placement_never_picks_needs_no_report() {
    let epd = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let limits = json!({
        "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 2, "metrics": [{ "name": "load.queued" }] }],
    });
    let document = limited(epd.expect("presets"), "enforce", limits);
    for (url, mode, waits) in [
        ("http://e:8080", ConnectionMode::Http, false),
        ("grpc://e:9000", ConnectionMode::Grpc, true),
    ] {
        let encoder = worker(
            url,
            "llama-3",
            WorkerType::Encode,
            mode,
            WorkerStatus::Ready,
        );
        let expected = if waits {
            StatusCode::SERVICE_UNAVAILABLE
        } else {
            StatusCode::OK
        };
        assert_eq!(status_before_reports(&document, encoder), expected, "{url}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_late_bound_restarts_when_workers_stop_being_ready() {
    let (policies, _) = engine_under(&single("enforce"));
    let state = probe(&policies);
    let registry = WorkerRegistry::new();
    let worker = http_worker("http://flaps:8080", WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).expect("register");
    let status = || {
        recompute(&state, &registry, &regular_config());
        state.readiness_response().status()
    };
    assert_eq!(status(), StatusCode::SERVICE_UNAVAILABLE);
    advance(Duration::from_secs(20)).await;
    worker.set_status(WorkerStatus::NotReady);
    assert_eq!(status(), StatusCode::SERVICE_UNAVAILABLE);
    advance(Duration::from_secs(20)).await;
    worker.set_status(WorkerStatus::Ready);
    assert_eq!(status(), StatusCode::SERVICE_UNAVAILABLE);
    advance(Duration::from_secs(30)).await;
    assert_eq!(status(), StatusCode::OK);
}

/// A worker that leaves readiness and comes back within one batch of events
/// restarts the bound, though the maintainer's one recompute sees only the end.
#[tokio::test(start_paused = true)]
async fn the_late_bound_restarts_when_a_batch_hides_a_lost_worker() {
    let (policies, _) = engine_under(&single("enforce"));
    let state = probe(&policies);
    let registry = Arc::new(WorkerRegistry::new());
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let worker = http_worker("http://flaps:8080", WorkerStatus::Ready);
    let id = registry.register(worker).expect("register");
    let handle = spawn_readiness_maintainer(
        Arc::clone(&state),
        Arc::clone(&registry),
        Arc::clone(&tokenizers),
        regular_config(),
    );
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    advance(Duration::from_millis(29_500)).await;
    registry.transition_status(&id, WorkerStatus::NotReady);
    registry.transition_status(&id, WorkerStatus::Ready);
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "the bound restarted at the lost worker"
    );
    tokio::time::sleep(FIRST_REPORT_WAIT).await;
    assert_eq!(state.readiness_response().status(), StatusCode::OK);
    handle.abort();
}

/// Churn on one worker that never takes the fleet out of readiness leaves the
/// bound alone: a worker that never reports is named late 30 s after the
/// fleet turned ready, however often another worker leaves and comes back.
#[tokio::test(start_paused = true)]
async fn churn_on_one_worker_never_delays_naming_another_late() {
    let mut document = single("enforce");
    document.view.max_report_age_ms = Some(600_000);
    let (policies, engine) = engine_under(&document);
    let state = probe(&policies);
    let registry = Arc::new(WorkerRegistry::new());
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let (flaps, silent, steady) = (
        "http://flaps:8080",
        "http://silent:8080",
        "http://steady:8080",
    );
    let mut flapping = None;
    for url in [flaps, silent, steady] {
        let id = registry
            .register(http_worker(url, WorkerStatus::Ready))
            .expect("register");
        if url == flaps {
            flapping = Some(id);
        }
    }
    let flapping = flapping.expect("the flapping worker");
    let (_feed, channel) = watch::channel(reports(&registry, &[flaps, steady]));
    engine.set_loads(channel);
    let mut task = pin!(engine.run());
    assert!(futures::poll!(task.as_mut()).is_pending());
    let handle = spawn_readiness_maintainer(
        Arc::clone(&state),
        Arc::clone(&registry),
        Arc::clone(&tokenizers),
        regular_config(),
    );
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "the silent worker's report is awaited"
    );
    for _ in 0..2 {
        tokio::time::sleep(Duration::from_secs(10)).await;
        registry.transition_status(&flapping, WorkerStatus::NotReady);
        registry.transition_status(&flapping, WorkerStatus::Ready);
    }
    tokio::time::sleep(Duration::from_secs(11)).await;
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::OK,
        "the silent worker is named late 30 s after it turned ready"
    );
    handle.abort();
}

/// The bound is the fleet's, not each worker's: workers that keep joining
/// without a report cannot hold startup past 30 s, and each late worker is
/// named once.
#[tokio::test(start_paused = true)]
#[traced_test]
async fn staggered_workers_cannot_extend_the_bound() {
    let (policies, _) = engine_under(&single("enforce"));
    let state = probe(&policies);
    let registry = WorkerRegistry::new();
    let status = || {
        recompute(&state, &registry, &regular_config());
        state.readiness_response().status()
    };
    for (at, url) in [(0, "http://first:8080"), (20, "http://second:8080")] {
        advance(Duration::from_secs(at)).await;
        let worker = http_worker(url, WorkerStatus::Ready);
        registry.register(worker).expect("register");
        assert_eq!(status(), StatusCode::SERVICE_UNAVAILABLE);
    }
    advance(Duration::from_secs(9)).await;
    assert_eq!(status(), StatusCode::SERVICE_UNAVAILABLE);
    advance(Duration::from_secs(1)).await;
    assert_eq!(
        status(),
        StatusCode::OK,
        "30 s after the fleet turned ready"
    );
    advance(Duration::from_secs(30)).await;
    assert_eq!(status(), StatusCode::OK);
    logs_assert(|lines: &[&str]| {
        let late = lines
            .iter()
            .filter(|line| line.contains("first load report is late"))
            .count();
        if late == 2 {
            Ok(())
        } else {
            Err(format!("expected one warning per late worker, got {late}"))
        }
    });
}

/// A batch of events that hides an outage of the fleet restarts the bound
/// for every worker: here the sole decode worker leaves and comes back
/// while a prefill worker still waits for its report.
#[tokio::test(start_paused = true)]
async fn a_batch_that_hides_a_fleet_outage_restarts_every_wait() {
    let registry = Arc::new(WorkerRegistry::new());
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let mut decode = None;
    for (url, role) in [
        ("http://prefill:8080", WorkerType::Prefill),
        ("http://decode:8080", WorkerType::Decode),
    ] {
        let member = worker(url, "m", role, ConnectionMode::Http, WorkerStatus::Ready);
        let id = registry.register(member).expect("register side");
        if role == WorkerType::Decode {
            decode = Some(id);
        }
    }
    let decode = decode.expect("the decode worker");
    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair");
    let limit = json!({ "prefill": [running_and_sent()] });
    let document = limited_model(limited(pair, "enforce", limit), UNKNOWN_MODEL_ID);
    let (policies, _) = engine_under(&document);
    let state = probe(&policies);
    let pd = config(RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    });
    let handle = spawn_readiness_maintainer(
        Arc::clone(&state),
        Arc::clone(&registry),
        Arc::clone(&tokenizers),
        pd,
    );
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    advance(Duration::from_millis(29_500)).await;
    registry.transition_status(&decode, WorkerStatus::NotReady);
    registry.transition_status(&decode, WorkerStatus::Ready);
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "the prefill worker's wait restarted with the outage"
    );
    tokio::time::sleep(FIRST_REPORT_WAIT).await;
    assert_eq!(state.readiness_response().status(), StatusCode::OK);
    handle.abort();
}

/// Two decode workers that leave and come back one after the other inside
/// one batch never take the decode role below its threshold, so the bound
/// keeps its start and the prefill worker is named late on time.
#[tokio::test(start_paused = true)]
async fn workers_that_flap_in_turn_inside_a_batch_keep_the_bound() {
    let registry = Arc::new(WorkerRegistry::new());
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let mut decodes = Vec::new();
    for (url, role) in [
        ("http://prefill:8080", WorkerType::Prefill),
        ("http://decode-a:8080", WorkerType::Decode),
        ("http://decode-b:8080", WorkerType::Decode),
    ] {
        let member = worker(url, "m", role, ConnectionMode::Http, WorkerStatus::Ready);
        let id = registry.register(member).expect("register side");
        if role == WorkerType::Decode {
            decodes.push(id);
        }
    }
    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair");
    let limit = json!({ "prefill": [running_and_sent()] });
    let document = limited_model(limited(pair, "enforce", limit), UNKNOWN_MODEL_ID);
    let (policies, _) = engine_under(&document);
    let state = probe(&policies);
    let pd = config(RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    });
    let handle = spawn_readiness_maintainer(
        Arc::clone(&state),
        Arc::clone(&registry),
        Arc::clone(&tokenizers),
        pd,
    );
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    advance(Duration::from_millis(29_500)).await;
    for decode in &decodes {
        registry.transition_status(decode, WorkerStatus::NotReady);
        registry.transition_status(decode, WorkerStatus::Ready);
    }
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::OK,
        "one decode worker was ready at every moment"
    );
    handle.abort();
}

/// Under SGLang EPD the only compatible decode worker leaving and coming back
/// inside one batch restarts the bound, though an incompatible decode worker
/// kept the decode role's count all along.
#[tokio::test(start_paused = true)]
async fn a_batch_that_hides_the_only_compatible_pipeline_restarts_the_bound() {
    let registry = Arc::new(prepared_pool("mooncake"));
    let mut cap = test_capability(WorkerType::Decode, 1);
    cap.kv_backend = "nixl".into();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9504")
                .model(ModelCard::new(PREPARED_MODEL))
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Ready)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .label("sglang_prepared", serde_json::to_string(&cap).unwrap())
                .build(),
        ))
        .expect("register the incompatible decode worker");
    let decode = registry
        .get_id_by_url(PREPARED_DECODE)
        .expect("the compatible decode worker");
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let limit = json!({ "prefill": [running_and_sent()] });
    let document = limited(presets.expect("presets"), "enforce", limit);
    let (policies, _) = engine_under(&document);
    let state = probe(&policies);
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let handle = spawn_readiness_maintainer(
        Arc::clone(&state),
        Arc::clone(&registry),
        Arc::clone(&tokenizers),
        prepared_config(),
    );
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    advance(Duration::from_millis(29_500)).await;
    registry.transition_status(&decode, WorkerStatus::NotReady);
    registry.transition_status(&decode, WorkerStatus::Ready);
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "the bound restarted when the pipeline was lost"
    );
    tokio::time::sleep(FIRST_REPORT_WAIT).await;
    assert_eq!(state.readiness_response().status(), StatusCode::OK);
    handle.abort();
}

/// A worker of the prepared-input pipeline at `url` serving `model` (any
/// model, indexed under the wildcard, for `None`), stating `role`'s prepared
/// input with `kv` as its KV backend.
fn prepared_worker(
    url: &str,
    model: Option<&str>,
    role: WorkerType,
    kv: &str,
    status: WorkerStatus,
) -> Arc<dyn Worker> {
    let mut cap = test_capability(role, 1);
    cap.kv_backend = kv.into();
    let builder = BasicWorkerBuilder::new(url);
    let builder = match model {
        Some(model) => builder.model(ModelCard::new(model)),
        None => builder,
    };
    Arc::new(
        builder
            .worker_type(role)
            .runtime_type(RuntimeType::Sglang)
            .connection_mode(ConnectionMode::Grpc)
            .status(status)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .label("sglang_prepared", serde_json::to_string(&cap).unwrap())
            .build(),
    )
}

/// An encode-prefill-decode gateway's maintainer over a registry, with a
/// limit that waits for every prefill worker's report. It holds the policy
/// and tokenizer registries, which the maintainer reads through weak
/// handles: a test binds both fields by name to keep them alive.
struct PreparedGateway {
    state: Arc<ProbeState>,
    handle: JoinHandle<()>,
    _policies: Arc<PolicyRegistry>,
    _tokenizers: Arc<TokenizerRegistry>,
}

fn prepared_gateway(registry: &Arc<WorkerRegistry>) -> PreparedGateway {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let limit = json!({ "prefill": [running_and_sent()] });
    let document = limited(presets.expect("presets"), "enforce", limit);
    let (policies, _) = engine_under(&document);
    let state = probe(&policies);
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let handle = spawn_readiness_maintainer(
        Arc::clone(&state),
        Arc::clone(registry),
        Arc::clone(&tokenizers),
        prepared_config(),
    );
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "the prefill worker's report is awaited"
    );
    PreparedGateway {
        state,
        handle,
        _policies: policies,
        _tokenizers: tokenizers,
    }
}

/// A replacement shares its status with the worker it replaced, so the
/// replaced worker counts as it was before, not as the replacement turned
/// later in the batch: here the sole ready decode worker goes down and
/// comes back while the pending one is replaced and promoted.
#[tokio::test(start_paused = true)]
async fn a_replaced_worker_counts_as_it_was_before_the_replacement() {
    let registry = Arc::new(WorkerRegistry::new());
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let mut ids = Vec::new();
    for (url, role, status) in [
        (
            "http://prefill:8080",
            WorkerType::Prefill,
            WorkerStatus::Ready,
        ),
        (
            "http://decode-a:8080",
            WorkerType::Decode,
            WorkerStatus::Ready,
        ),
        (
            "http://decode-b:8080",
            WorkerType::Decode,
            WorkerStatus::Pending,
        ),
    ] {
        let member = worker(url, "m", role, ConnectionMode::Http, status);
        ids.push(registry.register(member).expect("register side"));
    }
    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair");
    let limit = json!({ "prefill": [running_and_sent()] });
    let document = limited_model(limited(pair, "enforce", limit), UNKNOWN_MODEL_ID);
    let (policies, _) = engine_under(&document);
    let state = probe(&policies);
    let pd = config(RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    });
    let handle = spawn_readiness_maintainer(
        Arc::clone(&state),
        Arc::clone(&registry),
        Arc::clone(&tokenizers),
        pd,
    );
    advance(Duration::from_millis(29_500)).await;
    registry.transition_status(&ids[1], WorkerStatus::NotReady);
    registry.transition_status(&ids[1], WorkerStatus::Ready);
    let replacement = worker(
        "http://decode-b:8080",
        "m",
        WorkerType::Decode,
        ConnectionMode::Http,
        WorkerStatus::Pending,
    );
    assert!(registry.replace(&ids[2], replacement));
    registry.transition_status(&ids[2], WorkerStatus::Ready);
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "no decode worker was ready while the first was down"
    );
    tokio::time::sleep(FIRST_REPORT_WAIT).await;
    assert_eq!(state.readiness_response().status(), StatusCode::OK);
    handle.abort();
}

/// Under SGLang EPD a handoff between two compatible decode workers, the
/// second ready before the first goes down, keeps the bound: the first
/// counts in the pipeline by the status it had then, not its status now.
#[tokio::test(start_paused = true)]
async fn a_handoff_between_compatible_decoders_keeps_the_bound() {
    let registry = Arc::new(prepared_pool("mooncake"));
    let second = registry
        .register(prepared_worker(
            "grpc://127.0.0.1:9505",
            Some(PREPARED_MODEL),
            WorkerType::Decode,
            "mooncake",
            WorkerStatus::Pending,
        ))
        .expect("register the second decode worker");
    let first = registry
        .get_id_by_url(PREPARED_DECODE)
        .expect("the first decode worker");
    let PreparedGateway {
        state,
        handle,
        _policies,
        _tokenizers,
    } = prepared_gateway(&registry);
    advance(Duration::from_millis(29_500)).await;
    registry.transition_status(&second, WorkerStatus::Ready);
    registry.transition_status(&first, WorkerStatus::NotReady);
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::OK,
        "a compatible pipeline was ready at every moment"
    );
    handle.abort();
}

/// The events of `registry` that `act` sends, in order.
fn batch_of(registry: &WorkerRegistry, act: impl FnOnce()) -> Vec<WorkerEvent> {
    let mut events = registry.subscribe_events();
    act();
    std::iter::from_fn(|| events.try_recv().ok()).collect()
}

/// A worker replaced inside a batch counts by the status its event read,
/// even where its replacement was replaced again before the batch is
/// judged: here decoder B is ready before decoder A turns prefill.
#[test]
fn a_replacement_replaced_again_counts_as_it_stood() {
    let registry = WorkerRegistry::new();
    let http = |url, role, status| worker(url, "m", role, ConnectionMode::Http, status);
    registry
        .register(http(
            "http://prefill:8080",
            WorkerType::Prefill,
            WorkerStatus::Ready,
        ))
        .expect("register the prefill worker");
    let a = registry
        .register(http(
            "http://decode-a:8080",
            WorkerType::Decode,
            WorkerStatus::Ready,
        ))
        .expect("register decoder A");
    let b = registry
        .register(http(
            "http://decode-b:8080",
            WorkerType::Decode,
            WorkerStatus::Pending,
        ))
        .expect("register decoder B");
    let batch = batch_of(&registry, || {
        registry.transition_status(&b, WorkerStatus::Ready);
        let prefill = http(
            "http://decode-a:8080",
            WorkerType::Prefill,
            WorkerStatus::Ready,
        );
        assert!(registry.replace(&a, prefill));
    });
    let again = http(
        "http://decode-a:8080",
        WorkerType::Prefill,
        WorkerStatus::Ready,
    );
    assert!(registry.replace(&a, again));
    let pd = config(RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    });
    let pairing = PdPairingMode::default();
    assert!(
        !batch_left_readiness(&batch, &registry, &pd, pairing, &|_| true),
        "a decode worker was ready at every moment"
    );
}

/// Under SGLang EPD with overload shed, a replacement lowers the overload
/// veto of the worker it replaces, so that worker counts by the veto its
/// event read: here the only usable decoder goes down and back while its
/// overloaded standby is replaced and goes down.
#[test]
fn a_replaced_worker_keeps_the_overload_veto_it_had() {
    const STANDBY: &str = "grpc://127.0.0.1:9505";
    let registry = prepared_pool("mooncake");
    let standby = |status| {
        prepared_worker(
            STANDBY,
            Some(PREPARED_MODEL),
            WorkerType::Decode,
            "mooncake",
            status,
        )
    };
    let id = registry
        .register(standby(WorkerStatus::Ready))
        .expect("register the standby decoder");
    registry
        .get_by_url(STANDBY)
        .expect("the standby")
        .set_overloaded(true);
    let primary = registry
        .get_id_by_url(PREPARED_DECODE)
        .expect("the primary decoder");
    let batch = batch_of(&registry, || {
        registry.transition_status(&primary, WorkerStatus::NotReady);
        registry.transition_status(&primary, WorkerStatus::Ready);
        assert!(registry.replace(&id, standby(WorkerStatus::Ready)));
        registry.transition_status(&id, WorkerStatus::NotReady);
    });
    let lowered = registry.get_by_url(STANDBY).expect("the replacement");
    assert!(!lowered.is_overloaded(), "the replacement lowered the veto");
    let judge = |shed| {
        registry.set_overload_shed(shed);
        let pairing = PdPairingMode::default();
        batch_left_readiness(&batch, &registry, &prepared_config(), pairing, &|_| true)
    };
    assert!(
        judge(true),
        "no decoder was usable while the primary was down"
    );
    assert!(!judge(false), "without shed the overloaded standby serves");
}

/// Under SGLang EPD a model whose workers all move to another model, after
/// that model's own pipeline came up, served all along: the moved workers
/// count under the model they were indexed under before the move.
#[tokio::test(start_paused = true)]
async fn workers_that_move_to_a_ready_model_keep_the_bound() {
    const OTHER: &str = "other-qwen";
    let registry = Arc::new(prepared_pool("mooncake"));
    let roles = [
        ("grpc://127.0.0.1:9501", WorkerType::Encode),
        ("grpc://127.0.0.1:9502", WorkerType::Prefill),
        (PREPARED_DECODE, WorkerType::Decode),
    ];
    let mut others = Vec::new();
    for (url, role) in [
        ("grpc://127.0.0.1:9511", WorkerType::Encode),
        ("grpc://127.0.0.1:9512", WorkerType::Prefill),
        ("grpc://127.0.0.1:9513", WorkerType::Decode),
    ] {
        let member = prepared_worker(url, Some(OTHER), role, "mooncake", WorkerStatus::Pending);
        others.push(registry.register(member).expect("register the other model"));
    }
    let PreparedGateway {
        state,
        handle,
        _policies,
        _tokenizers,
    } = prepared_gateway(&registry);
    advance(Duration::from_millis(29_500)).await;
    for id in &others {
        registry.transition_status(id, WorkerStatus::Ready);
    }
    for (url, role) in roles {
        let id = registry.get_id_by_url(url).expect("a worker of the model");
        let moved = prepared_worker(url, Some(OTHER), role, "mooncake", WorkerStatus::Ready);
        assert!(registry.replace(&id, moved));
    }
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::OK,
        "one model held a compatible pipeline at every moment"
    );
    handle.abort();
}

/// Under SGLang EPD a decode worker indexed under the wildcard counts for a
/// named model only once it is registered for that model: the model's only
/// decode worker going down before the wildcard one joins restarts the
/// bound.
#[tokio::test(start_paused = true)]
async fn a_wildcard_decoder_counts_for_a_model_only_once_it_joins() {
    const WILDCARD_DECODE: &str = "grpc://127.0.0.1:9505";
    let registry = Arc::new(prepared_pool("mooncake"));
    let wildcard = registry
        .register(prepared_worker(
            WILDCARD_DECODE,
            None,
            WorkerType::Decode,
            "mooncake",
            WorkerStatus::Ready,
        ))
        .expect("register the wildcard decode worker");
    let decode = registry
        .get_id_by_url(PREPARED_DECODE)
        .expect("the model's decode worker");
    let PreparedGateway {
        state,
        handle,
        _policies,
        _tokenizers,
    } = prepared_gateway(&registry);
    advance(Duration::from_millis(29_500)).await;
    registry.transition_status(&decode, WorkerStatus::NotReady);
    let joined = prepared_worker(
        WILDCARD_DECODE,
        Some(PREPARED_MODEL),
        WorkerType::Decode,
        "mooncake",
        WorkerStatus::Ready,
    );
    assert!(registry.replace(&wildcard, joined));
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "the model had no decode worker between the two events"
    );
    tokio::time::sleep(FIRST_REPORT_WAIT).await;
    assert_eq!(state.readiness_response().status(), StatusCode::OK);
    handle.abort();
}

/// A gateway that a count of gateways is promised to (`--router-selector`).
fn counting_config() -> RouterConfig {
    use crate::config::types::{DiscoveryConfig, KubernetesDiscoveryConfig};
    let kubernetes = KubernetesDiscoveryConfig {
        router_selector: [("role".to_owned(), "router".to_owned())].into(),
        ..Default::default()
    };
    RouterConfig {
        discovery: Some(DiscoveryConfig::Kubernetes(kubernetes)),
        ..regular_config()
    }
}

/// One admission under a load limit, at `generation`, its share `share`.
fn counting_spec(
    config: &RouterConfig,
    generation: u64,
    share: Value,
) -> smg_grand_central::document::AppliedSpec {
    use crate::server::{stages_of_the_count, ServerConfig};
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = generation;
    document.view.max_report_age_ms = Some(15_000);
    let admission = json!({
        "share": share,
        "load_limits": { "single": [running_and_sent()] },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "size": 8, "timeout_ms": 1000 }] },
    });
    let admission = serde_json::from_value(admission).expect("a shared admission");
    document.admissions.insert("gate".to_owned(), admission);
    document.bindings[0].admission = Some("gate".to_owned());
    let stages = config.stage_table(stages_of_the_count(
        &ServerConfig::minimal(config.clone()),
        None,
    ));
    config
        .hosted_policy(&document, &stages)
        .expect("a valid policy")
}

/// An engine of `spec` whose loads hold a report of `reported` alone, and
/// the policy registry that holds it.
fn counting_engine(
    config: &RouterConfig,
    spec: smg_grand_central::document::AppliedSpec,
    registry: &WorkerRegistry,
    reported: &str,
) -> (
    Arc<PolicyRegistry>,
    &'static InProcess,
    watch::Sender<Arc<LoadSnapshot>>,
) {
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let policies = Arc::new(PolicyRegistry::of_config(config));
    policies.set_engine(engine);
    let (feed, channel) = watch::channel(reports(registry, &[reported]));
    engine.set_loads(channel);
    (policies, engine, feed)
}

/// The count of one gateway, kept by the engine's upkeep.
fn count_one(engine: &InProcess) {
    use smg_grand_central::engine::DecisionEngine;
    engine.set_hosts(std::num::NonZeroU32::MIN);
    engine.sweep(std::time::Instant::now());
    assert!(!engine.awaits_hosts());
}

/// While `share: auto` waits for a first count, `/readiness` answers 503 and
/// startup is judged anew at each recompute: a worker that replaces the one
/// that reported is waited for once the count arrives, up to the bound that
/// started with the first.
#[tokio::test(start_paused = true)]
#[traced_test]
async fn a_replacement_before_the_first_count_waits_for_its_own_report() {
    let config = counting_config();
    let registry = WorkerRegistry::new();
    let first = "http://first:8080";
    let old = registry
        .register(http_worker(first, WorkerStatus::Ready))
        .expect("register");
    let spec = counting_spec(&config, 1, json!("auto"));
    let (policies, engine, _feed) = counting_engine(&config, spec, &registry, first);
    assert!(engine.awaits_hosts());
    let state = probe(&policies);
    let mut task = pin!(engine.run());
    assert!(futures::poll!(task.as_mut()).is_pending());
    let status = || {
        recompute(&state, &registry, &config);
        state.readiness_response()
    };
    let response = status();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json_of(response).await["reason"], NO_COUNT_OF_GATEWAYS);
    assert!(
        state.readiness().startup_complete,
        "the first worker reported"
    );

    registry.remove(&old);
    registry
        .register(http_worker("http://second:8080", WorkerStatus::Ready))
        .expect("register");
    status();
    count_one(engine);
    let response = status();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        json_of(response).await["reason"],
        "load report not yet kept"
    );

    advance(FIRST_REPORT_WAIT).await;
    assert_eq!(status().status(), StatusCode::OK);
    assert_eq!(status().status(), StatusCode::OK);
    logs_assert(|lines: &[&str]| {
        match lines
            .iter()
            .filter(|line| line.contains("first load report is late"))
            .count()
        {
            1 => Ok(()),
            n => Err(format!("expected one late warning, got {n}")),
        }
    });
}

/// A count that arrives before any recompute has seen a replacement answers
/// no 200 from the snapshot taken before it: `/readiness` waits for a
/// recompute to record startup, and that recompute waits for the
/// replacement's report.
#[tokio::test(start_paused = true)]
async fn a_count_ahead_of_a_recompute_answers_no_ready_for_a_stale_snapshot() {
    let config = counting_config();
    let registry = WorkerRegistry::new();
    let first = "http://first:8080";
    let old = registry
        .register(http_worker(first, WorkerStatus::Ready))
        .expect("register");
    let spec = counting_spec(&config, 1, json!("auto"));
    let (policies, engine, _feed) = counting_engine(&config, spec, &registry, first);
    let state = probe(&policies);
    let mut task = pin!(engine.run());
    assert!(futures::poll!(task.as_mut()).is_pending());
    recompute(&state, &registry, &config);
    assert!(state.readiness().startup_complete, "the first reported");

    // The replacement's events are still queued when the count arrives.
    registry.remove(&old);
    registry
        .register(http_worker("http://second:8080", WorkerStatus::Ready))
        .expect("register");
    count_one(engine);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        json_of(response).await["reason"],
        "load report not yet kept"
    );
    recompute(&state, &registry, &config);
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "the replacement has not reported"
    );
}

/// A gateway that answered ready keeps its startup when a reload turns its
/// share to `auto`: `/readiness` then waits for the count alone, not for
/// the report of a worker that joined since.
#[tokio::test(start_paused = true)]
async fn a_reload_to_a_share_of_auto_keeps_a_completed_startup() {
    let config = counting_config();
    let registry = WorkerRegistry::new();
    let first = "http://first:8080";
    let old = registry
        .register(http_worker(first, WorkerStatus::Ready))
        .expect("register");
    let spec = counting_spec(&config, 1, json!(1));
    let (policies, engine, _feed) = counting_engine(&config, spec, &registry, first);
    assert!(!engine.awaits_hosts());
    let state = probe(&policies);
    let mut task = pin!(engine.run());
    assert!(futures::poll!(task.as_mut()).is_pending());
    let status = || {
        recompute(&state, &registry, &config);
        state.readiness_response()
    };
    assert_eq!(status().status(), StatusCode::OK);

    let auto = counting_spec(&config, 2, json!("auto"));
    engine.apply(auto).expect("a later generation");
    assert!(engine.awaits_hosts());
    registry.remove(&old);
    registry
        .register(http_worker("http://second:8080", WorkerStatus::Ready))
        .expect("register");
    let response = status();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json_of(response).await["reason"], NO_COUNT_OF_GATEWAYS);
    assert!(state.readiness().startup_complete, "startup stays complete");
    count_one(engine);
    assert_eq!(status().status(), StatusCode::OK);
}

/// The bound on first reports ends only where a recompute records it: an
/// outage queued just before it ran out is still replayed and restarts it,
/// so a count that arrives later waits for the replacement's report.
#[tokio::test(start_paused = true)]
async fn an_outage_queued_as_the_bound_runs_out_restarts_it() {
    let config = counting_config();
    let registry = Arc::new(WorkerRegistry::new());
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let first = "http://first:8080";
    let old = registry
        .register(http_worker(first, WorkerStatus::Ready))
        .expect("register");
    let spec = counting_spec(&config, 1, json!("auto"));
    let (policies, engine, feed) = counting_engine(&config, spec, &registry, first);
    let state = probe(&policies);
    let mut task = pin!(engine.run());
    assert!(futures::poll!(task.as_mut()).is_pending());
    let handle = spawn_readiness_maintainer(
        Arc::clone(&state),
        Arc::clone(&registry),
        Arc::clone(&tokenizers),
        config.clone(),
    );
    tokio::time::sleep(Duration::from_millis(1_500)).await;
    assert!(state.readiness().startup_complete, "the first reported");
    // Reports outlive their 15 s age only when renewed: keep the first fresh
    // so startup still reads complete when the outage is queued.
    for _ in 0..4 {
        advance(Duration::from_secs(7)).await;
        feed.send(reports(&registry, &[first]))
            .expect("the engine reads");
        assert!(futures::poll!(task.as_mut()).is_pending());
    }
    tokio::time::sleep(Duration::from_millis(1)).await;
    assert!(
        state.readiness().startup_complete,
        "complete just before the outage"
    );

    // Queued while the bound has half a second left, seen after it ran out.
    registry.remove(&old);
    registry
        .register(http_worker("http://second:8080", WorkerStatus::Ready))
        .expect("register");
    advance(Duration::from_secs(2)).await;
    count_one(engine);
    tokio::time::sleep(Duration::from_secs(2)).await;
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        json_of(response).await["reason"],
        "load report not yet kept"
    );
    tokio::time::sleep(FIRST_REPORT_WAIT).await;
    assert_eq!(state.readiness_response().status(), StatusCode::OK);
    handle.abort();
}
