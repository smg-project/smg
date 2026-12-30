use std::{
    collections::{HashMap, HashSet},
    sync::atomic::AtomicUsize,
};

use openai_protocol::UNKNOWN_MODEL_ID;
use serde_json::{json, Value};
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        Candidate, Decision, InProcess, Members, RequestFacts, Scorer, Target, TieBand, WorkerData,
    },
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Outcome, ReleaseReason, Side, TransportClass},
};
use smg_worker::{
    connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
    health::resilience::ResolvedResilience,
    inference_pool::InferencePoolKey,
};

use super::*;
use crate::{
    config::PolicyConfig,
    observability::metrics::test_support::render_with_recorder,
    routers::common::copies::{
        tests::{free, hold},
        Copies,
    },
};

struct Harness {
    registry: Arc<WorkerRegistry>,
    deps: PipelineDeps,
    comps: Arc<SharedComponents>,
    copies: &'static Copies,
    live_port: u16,
    trial_port: u16,
}

#[derive(Debug, Default)]
struct LeaseEvents {
    issued: AtomicUsize,
    dispatched: AtomicUsize,
    completed: AtomicUsize,
    released: AtomicUsize,
    outcomes: parking_lot::Mutex<Vec<(TransportClass, u16)>>,
}

impl LeaseEvents {
    fn counts(&self) -> (usize, usize, usize, usize) {
        (
            self.issued.load(Ordering::SeqCst),
            self.dispatched.load(Ordering::SeqCst),
            self.completed.load(Ordering::SeqCst),
            self.released.load(Ordering::SeqCst),
        )
    }

    fn outcomes(&self) -> Vec<(TransportClass, u16)> {
        self.outcomes.lock().clone()
    }
}

#[derive(Debug)]
struct RecordLeases(Option<Arc<LeaseEvents>>);

impl Lifecycle for RecordLeases {
    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        if let Some(seen) = &self.0 {
            seen.issued.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
        if let Some(seen) = &self.0 {
            seen.dispatched.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn on_completed(&self, _: &Lease, outcome: &Outcome) {
        if let Some(seen) = &self.0 {
            seen.completed.fetch_add(1, Ordering::SeqCst);
            seen.outcomes.lock().push((outcome.class, outcome.status));
        }
    }

    fn on_released(&self, _: &Lease, _: ReleaseReason) {
        if let Some(seen) = &self.0 {
            seen.released.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn needs_lifecycle(&self) -> bool {
        true
    }

    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }
}

impl Scorer for RecordLeases {
    fn name(&self) -> &'static str {
        "record-leases"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        out[..kept.len()].fill(1.0);
        TieBand(0.0)
    }
}

async fn setup_with_profile(
    profile: Value,
    bindings: Value,
    live: GatedScheduler,
    trial: GatedScheduler,
    timeout: Duration,
    copy_leases: Option<Arc<LeaseEvents>>,
) -> Harness {
    let registry = Arc::new(WorkerRegistry::new());
    let (live_port, trial_port) = (spawn_stub(live).await, spawn_stub(trial).await);
    reg(&registry, live_port, RuntimeType::TokenSpeed, "live");
    reg(&registry, trial_port, RuntimeType::TokenSpeed, "trial");
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "view": { "labels": ["lane=live", "lane=trial"] },
        "profiles": { "p": profile },
        "bindings": bindings
    }))
    .expect("shadow spec");
    let mut live_stages = StageRegistry::builtin().holding_labels().sending_copies();
    let mut copy_stages = StageRegistry::builtin().holding_labels().sending_copies();
    if let Some(leases) = copy_leases {
        live_stages
            .scorer("record-leases", || Box::new(RecordLeases(None)))
            .expect("register live lease scorer");
        copy_stages
            .scorer("record-leases", move || {
                Box::new(RecordLeases(Some(Arc::clone(&leases))))
            })
            .expect("register copy lease scorer");
    }
    let spec = |d, stages: &StageRegistry| AppliedSpec::validate_in(d, stages, &[]).expect("valid");
    let members = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, task) = InProcess::start(
        spec(&doc, &live_stages),
        WorkerData::of(members, None, None),
    );
    #[expect(clippy::disallowed_methods, reason = "test engine ends with runtime")]
    tokio::spawn(task);
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    policies.set_engine(engine);
    let copied = doc.for_copies().expect("copies doc");
    let c = Copies::start(
        &copied,
        spec(&copied, &copy_stages),
        Arc::clone(&registry),
        None,
        None,
    );
    let copies = *policies.copies.get_or_init(|| Box::leak(Box::new(c)));
    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        policies,
        None,
        None,
        Duration::from_secs(60),
    )
    .with_request_timeout(timeout);
    let comps = components(Arc::clone(&registry)).await;
    Harness {
        registry,
        deps,
        comps,
        copies,
        live_port,
        trial_port,
    }
}

async fn setup_with(
    bindings: Value,
    live: GatedScheduler,
    trial: GatedScheduler,
    timeout: Duration,
) -> Harness {
    setup_with_profile(
        json!({ "filter": ["healthy"], "pick": "round-robin" }),
        bindings,
        live,
        trial,
        timeout,
        None,
    )
    .await
}

async fn setup_observing_leases(
    live: GatedScheduler,
    trial: GatedScheduler,
    timeout: Duration,
) -> (Harness, Arc<LeaseEvents>) {
    let leases = Arc::new(LeaseEvents::default());
    let bindings = json!([{ "labels": ["lane=live"], "profile": "p",
        "shadow": { "labels": ["lane=trial"], "percent": 100 } }]);
    let h = setup_with_profile(
        json!({ "filter": ["healthy"], "score": ["record-leases"], "pick": "best" }),
        bindings,
        live,
        trial,
        timeout,
        Some(Arc::clone(&leases)),
    )
    .await;
    (h, leases)
}

async fn setup(live: GatedScheduler, trial: GatedScheduler, timeout: Duration) -> Harness {
    let bindings = json!([{ "labels": ["lane=live"], "profile": "p",
        "shadow": { "labels": ["lane=trial"], "percent": 100 } }]);
    setup_with(bindings, live, trial, timeout).await
}

fn worker_builder(port: u16, rt: RuntimeType, lane: &str) -> BasicWorkerBuilder {
    BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(rt)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .label("lane", lane)
}

fn reg(reg: &WorkerRegistry, port: u16, rt: RuntimeType, lane: &str) {
    reg.register_or_replace(Arc::new(worker_builder(port, rt, lane).build()));
}

fn one_failure_opens() -> CircuitBreakerConfig {
    CircuitBreakerConfig {
        failure_threshold: 1,
        ..CircuitBreakerConfig::DEFAULT
    }
}

fn under_old_tls(b: BasicWorkerBuilder) -> BasicWorker {
    let pool = InferencePoolKey::new("ml", "pool").expect("pool");
    let reg = Arc::new(PoolBackendTlsRegistry::new());
    let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&reg), pool);
    reg.replace_snapshot(HashMap::new(), HashSet::new());
    b.http_client_policy_guard(guard).build()
}

fn page_of<F: Future<Output = ()>>(run: F) -> String {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    render_with_recorder(|| rt.block_on(run))
}

async fn until(what: &str, holds: impl Fn() -> bool) {
    for _ in 0..1_000 {
        if holds() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("never held: {what}");
}

fn dropped(page: &str) -> Vec<&str> {
    let mut rows: Vec<_> = page
        .lines()
        .filter(|l| l.starts_with("smg_mirror_dropped_total{"))
        .collect();
    rows.sort_unstable();
    rows
}

fn dropped_at(binding: u32, reason: &str, count: u32) -> String {
    format!(r#"smg_mirror_dropped_total{{binding="{binding}",reason="{reason}"}} {count}"#)
}

fn dropped_as(reason: &str, count: u32) -> String {
    dropped_at(0, reason, count)
}

fn plain_chat() -> Value {
    json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hello" }], "max_tokens": 4 })
}

async fn chat_with(
    h: &Harness,
    headers: Option<http::HeaderMap>,
    body: Value,
    retry: Option<&RetryConfig>,
) -> http::StatusCode {
    let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("chat");
    let req: Arc<ChatCompletionRequest> = Arc::new(serde_json::from_value(body).expect("chat"));
    let model = req.model.clone();
    let prov = ProviderProfile::for_model(&model);
    p.execute_chat(
        req,
        None,
        headers,
        model,
        prov,
        Arc::clone(&h.comps),
        None,
        None,
        retry,
    )
    .await
    .status()
}

async fn messages(h: &Harness, body: Value) -> http::StatusCode {
    let p = RequestPipeline::build(Endpoint::Messages, Mode::Regular, &h.deps).expect("msg");
    let req: Arc<CreateMessageRequest> = Arc::new(serde_json::from_value(body).expect("msg"));
    let tools = MessagesTools::from(&*req);
    p.execute_messages(
        req,
        tools,
        None,
        MODEL.into(),
        Arc::clone(&h.comps),
        None,
        None,
        None,
    )
    .await
    .status()
}

async fn completion(h: &Harness, body: Value) -> http::StatusCode {
    let p = RequestPipeline::build(Endpoint::Completion, Mode::Regular, &h.deps).expect("comp");
    let req: Arc<CompletionRequest> = Arc::new(serde_json::from_value(body).expect("comp"));
    p.execute_completion(
        req,
        None,
        MODEL.into(),
        Arc::clone(&h.comps),
        None,
        None,
        None,
    )
    .await
    .status()
}

async fn generate_as(h: &Harness, model_id: &str, body: Value) -> http::StatusCode {
    let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("gen");
    let req: Arc<GenerateRequest> = Arc::new(serde_json::from_value(body).expect("gen"));
    p.execute_generate(
        req,
        None,
        model_id.into(),
        Arc::clone(&h.comps),
        None,
        None,
        None,
    )
    .await
    .status()
}

#[test]
fn plain_grpc_requests_are_copied_without_waiting_on_a_slow_or_failing_trial_set() {
    let page = page_of(async {
        let (live, trial) = (GatedScheduler::default(), GatedScheduler::default());
        let h = setup(live.clone(), trial.clone(), Duration::from_secs(10)).await;
        assert_eq!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        let comp = json!({ "model": MODEL, "prompt": "hi", "max_tokens": 4 });
        assert_eq!(completion(&h, comp).await, http::StatusCode::OK);
        assert_eq!(
            generate_as(&h, MODEL, json!({ "model": MODEL, "text": "hi" })).await,
            http::StatusCode::OK
        );
        until("three copies done", || {
            trial.started.load(Ordering::SeqCst) == 3 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(live.started.load(Ordering::SeqCst), 3);
    });
    assert!(dropped(&page).is_empty(), "{page}");
    let picks: u64 = page
        .lines()
        .filter(|l| l.starts_with("smg_worker_selection_total{"))
        .filter_map(|l| l.split_whitespace().last()?.parse::<u64>().ok())
        .sum();
    assert_eq!(picks, 3, "{page}");

    for (fail_always, hold_after_first) in [(true, false), (false, true)] {
        let page = page_of(async {
            let trial = GatedScheduler {
                fail_always,
                hold_after_first,
                ..Default::default()
            };
            let h = setup(
                GatedScheduler::default(),
                trial.clone(),
                Duration::from_millis(120),
            )
            .await;
            if hold_after_first {
                let res = ResolvedResilience {
                    retryable_status_codes: HashSet::from([504]),
                    ..ResolvedResilience::default()
                };
                let timed = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
                    .resilience(res)
                    .circuit_breaker_config(one_failure_opens())
                    .build();
                h.registry.register_or_replace(Arc::new(timed));
            }
            assert_eq!(
                chat_with(&h, None, plain_chat(), None).await,
                http::StatusCode::OK
            );
            until("failed copy released", || {
                free(h.copies) == (1024, 64 << 20)
            })
            .await;
            if hold_after_first {
                until("hung copy aborted", || {
                    !trial
                        .aborted_request_ids
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .is_empty()
                })
                .await;
                let url = format!("grpc://127.0.0.1:{}", h.trial_port);
                assert!(!h.registry.get_by_url(&url).expect("trial").is_available());
            }
        });
        assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
    }
}

#[test]
fn a_grpc_retry_sends_no_second_copy() {
    let page = page_of(async {
        let live = GatedScheduler {
            fail_first: true,
            ..Default::default()
        };
        let trial = GatedScheduler::default();
        let h = setup(live.clone(), trial.clone(), Duration::from_secs(10)).await;
        let retry = fast_retry_config(2);
        assert_eq!(
            chat_with(&h, None, plain_chat(), Some(&retry)).await,
            http::StatusCode::OK
        );
        until("copy done", || free(h.copies) == (1024, 64 << 20)).await;
        assert_eq!(
            (
                live.started.load(Ordering::SeqCst),
                trial.started.load(Ordering::SeqCst)
            ),
            (2, 1)
        );
    });
    assert!(dropped(&page).is_empty(), "{page}");
}

#[test]
fn no_grpc_copy_goes_to_a_worker_that_moved_to_the_live_side() {
    let page = page_of(async {
        let trial = GatedScheduler {
            hold_after_first: true,
            ..Default::default()
        };
        let h = setup(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(30),
        )
        .await;
        assert_eq!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        until("trial started", || {
            trial.started.load(Ordering::SeqCst) == 1
        })
        .await;
        reg(&h.registry, h.trial_port, RuntimeType::TokenSpeed, "live");
        until("running copy aborted", || {
            free(h.copies) == (1024, 64 << 20)
                && !trial
                    .aborted_request_ids
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .is_empty()
        })
        .await;
        assert_eq!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        until("second copy dropped", || free(h.copies) == (1024, 64 << 20)).await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 1);
    });
    assert_eq!(
        dropped(&page),
        [dropped_as("no_worker", 1), dropped_as("worker_changed", 1)]
    );

    let page = page_of(async {
        let gate = Arc::new(AtomicBool::new(false));
        let trial = GatedScheduler {
            call_gate: Some(Arc::clone(&gate)),
            fail_always: true,
            ..Default::default()
        };
        let h = setup(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let with_brk = |lane| {
            worker_builder(h.trial_port, RuntimeType::TokenSpeed, lane)
                .circuit_breaker_config(one_failure_opens())
                .build()
        };
        h.registry.register_or_replace(Arc::new(with_brk("trial")));
        assert_eq!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        until("trial started", || {
            trial.started.load(Ordering::SeqCst) == 1
        })
        .await;
        h.registry.register_or_replace(Arc::new(with_brk("live")));
        gate.store(true, Ordering::SeqCst);
        until("copy ended", || free(h.copies) == (1024, 64 << 20)).await;
        let url = format!("grpc://127.0.0.1:{}", h.trial_port);
        assert!(h.registry.get_by_url(&url).expect("live").is_available());
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
}

#[test]
fn unjudged_grpc_requests_and_other_engine_trials_are_counted() {
    let page = page_of(async {
        let bindings = json!([
            { "match": { "model": MODEL }, "labels": ["lane=live"], "profile": "p",
              "shadow": { "labels": ["lane=trial"], "percent": 100 } },
            { "match": { "model": "*" }, "labels": ["lane=live"], "profile": "p",
              "shadow": { "labels": ["lane=trial"], "percent": 100 } }
        ]);
        let trial = GatedScheduler::default();
        let h = setup_with(
            bindings,
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let mcp = json!({ "model": MODEL, "max_tokens": 4, "messages": [{ "role": "user", "content": "hi" }],
            "mcp_servers": [{ "type": "url", "name": "mail", "url": "https://mcp.example", "authorization_token": "secret" }] });
        assert_eq!(messages(&h, mcp).await, http::StatusCode::OK);
        let search = json!({ "model": MODEL, "max_tokens": 4, "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "type": "web_search_20250305", "name": "web_search" }] });
        assert_eq!(messages(&h, search).await, http::StatusCode::OK);
        let mut extra = plain_chat();
        extra["x_custom"] = json!("secret");
        assert_eq!(chat_with(&h, None, extra, None).await, http::StatusCode::OK);
        let mut unknown_chat = plain_chat();
        unknown_chat["model"] = json!(UNKNOWN_MODEL_ID);
        h.comps
            .tokenizer_registry
            .load("unknown-tok", UNKNOWN_MODEL_ID, "test", || async {
                Ok(Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>)
            })
            .await
            .expect("unknown tokenizer");
        assert_eq!(
            chat_with(&h, None, unknown_chat, None).await,
            http::StatusCode::OK
        );
        assert!(!RequestType::Chat(Arc::new(
            serde_json::from_value(one_pixel_image_chat()).expect("mm")
        ))
        .copy_ok(None));
        let batch = json!({ "model": MODEL, "prompt": ["a", "b"], "max_tokens": 4 });
        assert_eq!(completion(&h, batch).await, http::StatusCode::OK);
        assert_eq!(
            generate_as(&h, MODEL, json!({ "text": "hi" })).await,
            http::StatusCode::OK
        );
        assert_eq!(
            generate_as(&h, UNKNOWN_MODEL_ID, json!({ "text": "hi" })).await,
            http::StatusCode::OK
        );
        // Plain /v1/messages and /v1/responses turns count as unjudged (not copied in this part).
        let msg = json!({ "model": MODEL, "max_tokens": 4, "messages": [{ "role": "user", "content": "hi" }] });
        assert_eq!(messages(&h, msg).await, http::StatusCode::OK);
        let resp_pipe = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("r");
        let resp_req: Arc<ChatCompletionRequest> =
            Arc::new(serde_json::from_value(plain_chat()).expect("chat"));
        let prov = ProviderProfile::for_model(&resp_req.model);
        assert_eq!(
            resp_pipe
                .execute_chat(
                    resp_req,
                    Some(ResponsesInputs(Arc::new(vec![]))),
                    None,
                    MODEL.into(),
                    prov,
                    Arc::clone(&h.comps),
                    None,
                    None,
                    None,
                )
                .await
                .status(),
            http::StatusCode::OK
        );
        // Body names alias "a", resolved model_id is UNKNOWN_MODEL_ID -> must count unjudged.
        assert_eq!(
            generate_as(&h, UNKNOWN_MODEL_ID, json!({ "model": "a", "text": "hi" })).await,
            http::StatusCode::OK
        );
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);

        reg(&h.registry, h.trial_port, RuntimeType::Vllm, "trial");
        assert_eq!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        until("other_engine dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(
        dropped(&page),
        [
            dropped_at(0, "other_engine", 1),
            dropped_at(0, "unjudged", 7),
            dropped_at(1, "unjudged", 3),
        ]
    );
}

#[test]
fn a_grpc_copy_past_either_bound_is_dropped_at_once() {
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let mut unjudged = plain_chat();
        unjudged["x_custom"] = json!("secret");
        let held_places = hold(h.copies, 1024, 0);
        assert_eq!(
            chat_with(&h, None, unjudged.clone(), None).await,
            http::StatusCode::OK
        );
        drop(held_places);
        let held_bytes = hold(h.copies, 0, 64 << 20);
        assert_eq!(
            chat_with(&h, None, unjudged, None).await,
            http::StatusCode::OK
        );
        drop(held_bytes);

        let long = "a".repeat(64 << 10);
        let mut large = http::HeaderMap::new();
        large.insert("x-long", http::HeaderValue::from_str(&long).expect("hdr"));
        let mut with_rid = plain_chat();
        with_rid["rid"] = json!(long);
        for (headers, body) in [(Some(large), plain_chat()), (None, with_rid)] {
            let full = hold(h.copies, 0, (64 << 20) - (32 << 10));
            assert_eq!(
                chat_with(&h, headers, body, None).await,
                http::StatusCode::OK
            );
            drop(full);
        }
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
        assert_eq!(free(h.copies), (1024, 64 << 20));
    });
    assert_eq!(
        dropped(&page),
        [dropped_as("too_many", 1), dropped_as("too_many_bytes", 3)]
    );
}

#[test]
fn a_grpc_worker_under_an_old_tls_policy_starts_no_copy_and_gets_none() {
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let stale = under_old_tls(worker_builder(h.live_port, RuntimeType::TokenSpeed, "live"));
        h.registry.register_or_replace(Arc::new(stale));
        assert_ne!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        until("no copy in flight", || free(h.copies) == (1024, 64 << 20)).await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert!(dropped(&page).is_empty(), "{page}");

    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let stale = under_old_tls(worker_builder(
            h.trial_port,
            RuntimeType::TokenSpeed,
            "trial",
        ));
        h.registry.register_or_replace(Arc::new(stale));
        assert_eq!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        until("stale_tls dropped", || free(h.copies) == (1024, 64 << 20)).await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("stale_tls", 1)]);
}

#[test]
fn grpc_router_keeps_body_model_and_messages_tools_out_of_copies() {
    use crate::{
        app_context::AppContext,
        config::RouterConfig,
        middleware::TenantRequestMeta,
        routers::{grpc::router::GrpcRouter, RouterTrait},
    };

    let page = page_of(async {
        let (live, trial) = (GatedScheduler::default(), GatedScheduler::default());
        let (lp, tp) = (
            spawn_stub(live.clone()).await,
            spawn_stub(trial.clone()).await,
        );
        let doc: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "view": { "labels": ["lane=live", "lane=trial"] },
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [{ "labels": ["lane=live"], "profile": "p",
                "shadow": { "labels": ["lane=trial"], "percent": 100 } }]
        }))
        .expect("shadow spec");
        let cfg = RouterConfig {
            grand_central: true,
            connection_mode: ConnectionMode::Grpc,
            policy_spec: Some(doc),
            ..RouterConfig::default()
        };
        let ctx = Arc::new(
            Box::pin(AppContext::from_config(cfg, 60, None, None))
                .await
                .expect("app context"),
        );
        reg(&ctx.worker_registry, lp, RuntimeType::TokenSpeed, "live");
        reg(&ctx.worker_registry, tp, RuntimeType::TokenSpeed, "trial");
        ctx.tokenizer_registry
            .load("tok", MODEL, "test", || async {
                Ok(Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>)
            })
            .await
            .expect("tok");
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("grpc router");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let no_model =
            || serde_json::from_value::<GenerateRequest>(json!({ "text": "hi" })).expect("gen");
        // Both direct single-model defaulting and IGW-resolved model_id keep body.model unknown.
        assert_eq!(
            router
                .route_generate(None, &tenant, no_model(), UNKNOWN_MODEL_ID)
                .await
                .status(),
            http::StatusCode::OK
        );
        assert_eq!(
            router
                .route_generate(None, &tenant, no_model(), MODEL)
                .await
                .status(),
            http::StatusCode::OK
        );
        // gRPC /v1/messages is excluded from copies in this part (#15034).
        let search: CreateMessageRequest = serde_json::from_value(json!({
            "model": MODEL, "max_tokens": 4, "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "type": "web_search_20250305", "name": "web_search" }]
        }))
        .expect("msg");
        assert_eq!(
            router
                .route_messages(None, &tenant, Arc::new(search), MODEL)
                .await
                .status(),
            http::StatusCode::OK
        );
        // Alias "a" resolving to canonical UNKNOWN_MODEL_ID gets no copy.
        let alias_live = GatedScheduler::default();
        let alp = spawn_stub(alias_live.clone()).await;
        let alias_w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{alp}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .models(vec![ModelCard::new(UNKNOWN_MODEL_ID).with_alias("a")])
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .label("lane", "live")
            .build();
        ctx.worker_registry.register_or_replace(Arc::new(alias_w));
        ctx.tokenizer_registry
            .load("unk-tok", UNKNOWN_MODEL_ID, "test", || async {
                Ok(Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>)
            })
            .await
            .expect("unk tok");
        let aliased: GenerateRequest =
            serde_json::from_value(json!({ "model": "a", "text": "hi" })).expect("gen");
        assert_eq!(
            router
                .route_generate(None, &tenant, aliased, "a")
                .await
                .status(),
            http::StatusCode::OK
        );
        let copies = ctx.policy_registry.copies.get().expect("copies");
        until("no copy in flight", || free(copies) == (1024, 64 << 20)).await;
        assert_eq!(
            (
                live.started.load(Ordering::SeqCst) + alias_live.started.load(Ordering::SeqCst),
                trial.started.load(Ordering::SeqCst)
            ),
            (4, 0)
        );
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 4)]);
}

#[test]
fn trial_copy_restamps_sampling_defaults_and_rejects_empty_stream() {
    use smg_worker::identity::sampling_defaults::DEFAULT_SAMPLING_PARAMS_LABEL;

    let page = page_of(async {
        let (live, trial) = (GatedScheduler::default(), GatedScheduler::default());
        let h = setup(live.clone(), trial.clone(), Duration::from_secs(10)).await;
        let live_w = worker_builder(h.live_port, RuntimeType::TokenSpeed, "live")
            .label(DEFAULT_SAMPLING_PARAMS_LABEL, r#"{"temperature":0.2}"#)
            .build();
        let trial_w = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .label(DEFAULT_SAMPLING_PARAMS_LABEL, r#"{"temperature":0.9}"#)
            .build();
        h.registry.register_or_replace(Arc::new(live_w));
        h.registry.register_or_replace(Arc::new(trial_w));
        assert_eq!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        until("copy done", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let live_t = live
            .seen_temperatures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let trial_t = trial
            .seen_temperatures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        assert_eq!(live_t, [Some(0.2)]);
        assert_eq!(trial_t, [Some(0.9)]);
    });
    assert!(dropped(&page).is_empty(), "{page}");

    let page = page_of(async {
        let trial = GatedScheduler {
            empty_stream: true,
            ..Default::default()
        };
        let h = setup(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let brk_w = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(one_failure_opens())
            .build();
        h.registry.register_or_replace(Arc::new(brk_w));
        assert_eq!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        until("empty stream ended", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let url = format!("grpc://127.0.0.1:{}", h.trial_port);
        assert!(
            !h.registry.get_by_url(&url).expect("trial").is_available(),
            "empty stream without Complete must fail breaker"
        );
        // A stream dropped unmarked spawns its abort asynchronously: wait before checking.
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            trial
                .aborted_request_ids
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty(),
            "clean EOF without Complete must not send a spurious Abort RPC"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);

    // Engine-reported errors skip the breaker for collected answers, and charge it for streamed ones.
    for (stream, fail_engine_report, fail_mid_stream, still_up) in
        [(false, true, false, true), (true, false, true, false)]
    {
        let page = page_of(async {
            let trial = GatedScheduler {
                fail_mid_stream,
                fail_engine_report,
                ..Default::default()
            };
            let h = setup(
                GatedScheduler::default(),
                trial.clone(),
                Duration::from_secs(10),
            )
            .await;
            let brk_w = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
                .circuit_breaker_config(one_failure_opens())
                .build();
            h.registry.register_or_replace(Arc::new(brk_w));
            let mut body = plain_chat();
            body["stream"] = json!(stream);
            assert_eq!(chat_with(&h, None, body, None).await, http::StatusCode::OK);
            until("engine report ended", || {
                trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
            })
            .await;
            let url = format!("grpc://127.0.0.1:{}", h.trial_port);
            assert_eq!(
                h.registry.get_by_url(&url).expect("trial").is_available(),
                still_up,
                "stream={stream} breaker availability mismatch"
            );
        });
        assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
    }
}

#[test]
fn trial_copy_filters_by_context_window_and_cache_partition() {
    use smg_worker::labels::CACHE_PARTITION_FIELDS_LABEL;
    use vllm_proto::vllm_engine_server::VllmEngineServer;

    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let live_w = worker_builder(h.live_port, RuntimeType::TokenSpeed, "live")
            .models(vec![ModelCard::new(MODEL).with_context_length(65536)])
            .build();
        let small_trial = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .models(vec![ModelCard::new(MODEL).with_context_length(2)])
            .build();
        h.registry.register_or_replace(Arc::new(live_w));
        h.registry.register_or_replace(Arc::new(small_trial));
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "input_ids": [1, 2, 3, 4, 5, 6] })
            )
            .await,
            http::StatusCode::OK
        );
        until("incompatible trial dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);

        // When every worker's window fits, left_by elides the filter and the copy succeeds.
        let big_trial = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .models(vec![ModelCard::new(MODEL).with_context_length(65536)])
            .build();
        h.registry.register_or_replace(Arc::new(big_trial));
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "input_ids": [1, 2, 3, 4, 5, 6] })
            )
            .await,
            http::StatusCode::OK
        );
        until("compatible trial copied", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(dropped(&page), [dropped_as("no_worker", 1)]);

    // End-to-end salted vLLM request: live supports cache_salt, trial does not -> no_worker.
    let page = page_of(async {
        let (live, trial) = (GatedScheduler::default(), GatedScheduler::default());
        let lp =
            serve_on_loopback(Server::builder().add_service(VllmEngineServer::new(live.clone())))
                .await
                .0
                .port();
        let tp =
            serve_on_loopback(Server::builder().add_service(VllmEngineServer::new(trial.clone())))
                .await
                .0
                .port();
        let h = setup(
            GatedScheduler::default(),
            GatedScheduler::default(),
            Duration::from_secs(10),
        )
        .await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.live_port));
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let salted_live = worker_builder(lp, RuntimeType::Vllm, "live")
            .models(vec![ModelCard::new(MODEL).with_context_length(65536)])
            .label(CACHE_PARTITION_FIELDS_LABEL, "cache_salt")
            .build();
        let unsalted_trial = worker_builder(tp, RuntimeType::Vllm, "trial")
            .models(vec![ModelCard::new(MODEL).with_context_length(65536)])
            .build();
        h.registry.register_or_replace(Arc::new(salted_live));
        h.registry.register_or_replace(Arc::new(unsalted_trial));
        let mut salted = plain_chat();
        salted["cache_salt"] = json!("s1");
        assert_eq!(
            chat_with(&h, None, salted, None).await,
            http::StatusCode::OK
        );
        until("unsalted trial dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(live.started.load(Ordering::SeqCst), 1);
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("no_worker", 1)]);
}

#[test]
fn grpc_copy_charges_non_token_plus_token_bytes_and_retains_request_id_until_stream_ends() {
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        // 32,768 small token IDs (32 KiB wire, 128 KiB u32 buf) + 64 KiB rid (64 KiB in proto +
        // 64 KiB separate rid) exceeds 220 KiB only when wire_len and token buf are summed.
        let ids = vec![1_u32; 32_768];
        let rid = "a".repeat(64 << 10);
        let full = hold(h.copies, 0, (64 << 20) - (220 << 10));
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "input_ids": ids, "rid": rid })
            )
            .await,
            http::StatusCode::OK
        );
        drop(full);
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("too_many_bytes", 1)]);

    let page = page_of(async {
        let gate = Arc::new(AtomicBool::new(false));
        let trial = GatedScheduler {
            gate_after_first: Some(Arc::clone(&gate)),
            ..Default::default()
        };
        let h = setup(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let mut body = plain_chat();
        body["rid"] = json!("r".repeat(64 << 10));
        let req: Arc<ChatCompletionRequest> = Arc::new(serde_json::from_value(body).expect("chat"));
        let weak_plain = Arc::downgrade(&req);
        let prov = ProviderProfile::for_model(&req.model);
        let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("chat");
        assert_eq!(
            p.execute_chat(
                req,
                None,
                None,
                MODEL.into(),
                prov,
                Arc::clone(&h.comps),
                None,
                None,
                None
            )
            .await
            .status(),
            http::StatusCode::OK
        );
        // Once the RPC opens, no Arc<ChatCompletionRequest> survives and only request_id stays held.
        until("exact request_id bytes retained while stream open", || {
            trial.started.load(Ordering::SeqCst) == 1 && (64 << 20) - free(h.copies).1 == (64 << 10)
        })
        .await;
        assert!(
            weak_plain.upgrade().is_none(),
            "live ChatCompletionRequest must not stay alive during open trial stream"
        );
        gate.store(true, Ordering::SeqCst);
        until("permit freed when stream ends", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");

    // A tool-calling chat under constrained_decoding=always gets an AutoTag that holds the live
    // Arc<ChatCompletionRequest>: the copy is dropped as unjudged and keeps nothing alive.
    let page = page_of(async {
        const QWEN: &str = "Qwen/Qwen2.5-7B-Instruct";
        let trial = GatedScheduler::default();
        let h = setup(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let qwen_worker = |port, lane| {
            BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(QWEN))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .label("lane", lane)
                .label("constrained_decoding", "always")
                .build()
        };
        h.registry
            .register_or_replace(Arc::new(qwen_worker(h.live_port, "live")));
        h.registry
            .register_or_replace(Arc::new(qwen_worker(h.trial_port, "trial")));
        h.comps
            .tokenizer_registry
            .load("qwen-tok", QWEN, "test", || async {
                Ok(Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>)
            })
            .await
            .expect("qwen tok");
        let req: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": QWEN,
                "messages": [{ "role": "user", "content": "hello" }],
                "max_tokens": 4,
                "tool_choice": "auto",
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "strict": true,
                        "parameters": { "type": "object", "properties": {} }
                    }
                }]
            }))
            .expect("tool chat"),
        );
        let weak_req = Arc::downgrade(&req);
        let prov = ProviderProfile::for_model(QWEN);
        let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("chat");
        assert_eq!(
            p.execute_chat(
                req,
                None,
                None,
                QWEN.into(),
                prov,
                Arc::clone(&h.comps),
                None,
                None,
                None
            )
            .await
            .status(),
            http::StatusCode::OK
        );
        assert!(
            weak_req.upgrade().is_none(),
            "AutoTag / CopyStamp must not retain Arc<ChatCompletionRequest> after live request ends"
        );
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 1)]);
}

#[test]
fn grpc_copy_handles_relabel_during_load_and_huge_timeout() {
    use smg_worker::runtime::WorkerLoadObserver;

    #[derive(Debug)]
    struct RelabelOnLoad {
        registry: Arc<WorkerRegistry>,
        port: u16,
    }
    impl WorkerLoadObserver for RelabelOnLoad {
        fn on_load_incremented(&self) {
            reg(&self.registry, self.port, RuntimeType::TokenSpeed, "live");
        }
        fn on_load_decremented(&self) {}
    }

    // Relabeling during load acquisition drops the unsent copy as worker_changed with zero RPCs
    // and releases the placement in the copy engine without reporting a dispatch.
    let mut trial_url = String::new();
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let (h, leases) = setup_observing_leases(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        trial_url = format!("grpc://127.0.0.1:{}", h.trial_port);
        let tw = h.registry.get_by_url(&trial_url).expect("trial");
        let obs = Arc::new(RelabelOnLoad {
            registry: Arc::clone(&h.registry),
            port: h.trial_port,
        });
        let _obs_guard = tw
            .runtime_state()
            .expect("runtime")
            .register_load_observer(obs);
        assert_eq!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        until("unsent copy dropped", || free(h.copies) == (1024, 64 << 20)).await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
        assert_eq!(
            leases.counts(),
            (1, 0, 0, 1),
            "relabelled unsent copy must be issued and released without a dispatch (issued, dispatched, completed, released)"
        );
        assert!(leases.outcomes().is_empty());
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
    let trial_reqs: u64 = page
        .lines()
        .filter(|l| l.starts_with("smg_worker_requests_total{") && l.contains(&trial_url))
        .filter_map(|l| l.split_whitespace().last()?.parse::<u64>().ok())
        .sum();
    assert_eq!(
        trial_reqs, 0,
        "relabelled trial worker must not be counted or dispatched: {page}"
    );

    // A u64::MAX timeout saturates cleanly via RequestDeadline::after instead of panicking,
    // its sent copy reports Ok/200 without release, and gRPC copies emit no HTTP comparison series.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let (h, leases) = setup_observing_leases(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(u64::MAX),
        )
        .await;
        assert_eq!(
            chat_with(&h, None, plain_chat(), None).await,
            http::StatusCode::OK
        );
        until("copy with huge timeout done", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(
            leases.counts(),
            (1, 1, 1, 0),
            "sent copy must be issued, dispatched and completed without release (issued, dispatched, completed, released)"
        );
        assert_eq!(
            leases.outcomes(),
            vec![(TransportClass::Ok, 200)],
            "sent copy must report Ok/200 rather than a drop-synthesized cancellation"
        );
        let streamed = json!({
            "model": MODEL,
            "messages": [{ "role": "user", "content": "hello" }],
            "max_tokens": 4,
            "stream": true
        });
        assert_eq!(
            chat_with(&h, None, streamed, None).await,
            http::StatusCode::OK
        );
        until("streamed grpc copy done", || {
            trial.started.load(Ordering::SeqCst) == 2 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(
            leases.outcomes(),
            vec![(TransportClass::Ok, 200), (TransportClass::Ok, 200)]
        );
    });
    assert!(dropped(&page).is_empty(), "{page}");
    for series in [
        "smg_mirror_answers_total",
        "smg_mirror_first_token_seconds",
        "smg_mirror_duration_seconds",
    ] {
        assert!(
            !page.lines().any(|l| l.starts_with(series)),
            "gRPC copies must not record HTTP comparison series `{series}`: {page}"
        );
    }
}
