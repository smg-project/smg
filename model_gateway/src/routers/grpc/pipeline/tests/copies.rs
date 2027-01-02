use std::collections::{HashMap, HashSet};

use bytes::Bytes;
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
    connection::{
        backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        engine::{EngineConnection, EngineConnector, ZmqLink},
    },
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        resilience::ResolvedResilience,
    },
    identity::{error::WorkerResult, metadata::WorkerMetadata},
    inference_pool::InferencePoolKey,
    runtime::{RoutingState, StallReason, WorkerLoadObserver, WorkerRuntime},
    worker::EngineConnectError,
};

use super::*;
use crate::{
    config::PolicyConfig,
    observability::metrics::test_support::render_with_recorder,
    routers::{
        common::{
            copies::{
                tests::{free, mirror_answer_in, mirror_count_in, mirror_labels, mirror_rows},
                Copies, GrpcCopy, GrpcMirror, LiveMirror, RequestCopy,
            },
            placement::{PipelinePin, Stated, WireConstraint},
            request_lease::RoutingDerivatives,
        },
        grpc::{common::stages::ContextRequirements, proto_wrapper::ProtoGenerateRequest},
    },
};

struct TransportHarness {
    registry: Arc<WorkerRegistry>,
    policies: Arc<PolicyRegistry>,
    copies: &'static Copies,
    trial_port: u16,
}

#[derive(Debug, Default)]
struct LeaseEvents {
    issued: AtomicUsize,
    dispatched: AtomicUsize,
    completed: AtomicUsize,
    released: AtomicUsize,
    prompt_tokens: AtomicUsize,
    outcomes: parking_lot::Mutex<Vec<(TransportClass, u16)>>,
    tokens: parking_lot::Mutex<Vec<(u32, u32, u32)>>,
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

    fn tokens(&self) -> Vec<(u32, u32, u32)> {
        self.tokens.lock().clone()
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
            seen.tokens
                .lock()
                .push((outcome.tokens_in, outcome.tokens_out, outcome.tokens_cached));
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
        facts: &RequestFacts<'_>,
        _: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        if let Some(seen) = &self.0 {
            seen.prompt_tokens
                .store(facts.prompt_tokens as usize, Ordering::SeqCst);
        }
        out[..kept.len()].fill(1.0);
        TieBand(0.0)
    }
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

async fn setup_transport(
    trial: GatedScheduler,
    copy_leases: Option<Arc<LeaseEvents>>,
) -> TransportHarness {
    let registry = Arc::new(WorkerRegistry::new());
    let live_port = spawn_stub(GatedScheduler::default()).await;
    let trial_port = spawn_stub(trial).await;
    reg(&registry, live_port, RuntimeType::TokenSpeed, "live");
    reg(&registry, trial_port, RuntimeType::TokenSpeed, "trial");
    let profile: Value = if copy_leases.is_some() {
        json!({ "filter": ["healthy"], "score": ["record-leases"], "pick": "best" })
    } else {
        json!({ "filter": ["healthy"], "pick": "round-robin" })
    };
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "view": { "labels": ["lane=live", "lane=trial"] },
        "profiles": { "p": profile },
        "bindings": [{
            "labels": ["lane=live"],
            "profile": "p",
            "shadow": { "labels": ["lane=trial"], "percent": 100 }
        }]
    }))
    .expect("shadow spec");
    let mut live_stages = StageRegistry::builtin().holding_labels().sending_copies();
    let mut copy_stages = StageRegistry::builtin().holding_labels().sending_copies();
    if let Some(leases) = copy_leases {
        live_stages
            .scorer("record-leases", || Box::new(RecordLeases(None)))
            .expect("live scorer");
        copy_stages
            .scorer("record-leases", move || {
                Box::new(RecordLeases(Some(Arc::clone(&leases))))
            })
            .expect("copy scorer");
    }
    let spec = |d, s: &StageRegistry| AppliedSpec::validate_in(d, s, &[]).expect("valid");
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
    let c = Copies::of(
        copied,
        Box::new(move |d| {
            AppliedSpec::validate_in(d, &copy_stages, &[]).map_err(|e| e.to_string())
        }),
        Arc::clone(&registry),
        None,
        None,
    );
    let copies = *policies.copies.get_or_init(|| Box::leak(Box::new(c)));
    TransportHarness {
        registry,
        policies,
        copies,
        trial_port,
    }
}

fn wire_of(runtime: RuntimeType) -> WireConstraint {
    WireConstraint {
        runtime,
        connection: ConnectionMode::Grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    }
}

fn grpc_req(request_id: &str, stream: bool) -> ProtoGenerateRequest {
    ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
        request_id: request_id.to_owned(),
        stream,
        ..Default::default()
    }))
}

fn start_copy(
    h: &TransportHarness,
    req: ProtoGenerateRequest,
    rid: Option<&str>,
    held: usize,
    timeout: Option<Duration>,
) -> Option<LiveMirror> {
    start_copy_opts(h, req, (rid, held), false, timeout)
}

fn start_copy_opts(
    h: &TransportHarness,
    req: ProtoGenerateRequest,
    (rid, held): (Option<&str>, usize),
    hides_first_token: bool,
    timeout: Option<Duration>,
) -> Option<LiveMirror> {
    let sets = h.copies.sets((0, true), MODEL);
    let mut slot = None;
    h.copies
        .send(sets, (0, 0), (held, None), &h.policies, &mut slot, || {
            Some(grpc_copy(&req, rid, hides_first_token, timeout))
        });
    slot
}

fn grpc_copy(
    req: &ProtoGenerateRequest,
    rid: Option<&str>,
    hides_first_token: bool,
    timeout: Option<Duration>,
) -> RequestCopy {
    RequestCopy {
        model: MODEL.to_owned(),
        edit: 0,
        route: "",
        headers: http::HeaderMap::new(),
        body: Bytes::new(),
        grpc: Some(Box::new(GrpcCopy(
            req.clone(),
            wire_of(RuntimeType::TokenSpeed),
            false,
            ContextRequirements::default(),
            timeout,
        ))),
        routing: Arc::new(RoutingDerivatives::default()),
        rid: rid.map(str::to_owned),
        stated: Stated::nothing(),
        is_stream: req.stream(),
        hides_first_token,
        samples: 1,
        logged_id: None,
    }
}

fn send_copy(
    h: &TransportHarness,
    req: ProtoGenerateRequest,
    rid: Option<&str>,
    held: usize,
    timeout: Option<Duration>,
) {
    if let Some(mirror) = start_copy(h, req, rid, held, timeout) {
        mirror.finish(("ok", None));
    }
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

fn dropped_as(reason: &str, count: u32) -> String {
    format!(r#"smg_mirror_dropped_total{{binding="0",reason="{reason}"}} {count}"#)
}

fn one_failure_opens() -> CircuitBreakerConfig {
    CircuitBreakerConfig {
        failure_threshold: 1,
        ..CircuitBreakerConfig::DEFAULT
    }
}

/// The trial worker, re-registered half-open under a breaker that one success closes.
/// `send_grpc` records that success on the copy's first frame, after its first-token stamp,
/// so `Closed` means the copy has read frame 0.
fn half_open_trial(h: &TransportHarness) -> Arc<dyn Worker> {
    let one_success_closes = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::ZERO,
        ..CircuitBreakerConfig::DEFAULT
    };
    let brk = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
        .circuit_breaker_config(one_success_closes)
        .build();
    let url = brk.url().to_owned();
    h.registry.register_or_replace(Arc::new(brk));
    let w = h.registry.get_by_url(&url).expect("trial worker");
    w.record_outcome(503);
    assert_eq!(w.circuit_breaker_state(), CircuitState::HalfOpen);
    w
}

fn under_old_tls(b: BasicWorkerBuilder) -> BasicWorker {
    let pool = InferencePoolKey::new("ml", "pool").expect("pool");
    let reg = Arc::new(PoolBackendTlsRegistry::new());
    let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&reg), pool);
    reg.replace_snapshot(HashMap::new(), HashSet::new());
    b.http_client_policy_guard(guard).build()
}

#[test]
fn grpc_copy_transport_dispatches_restamps_dp_rank_and_guards_runtime_and_tls() {
    // Dispatches gRPC copy, restamps worker dp_rank, and records mirror comparison series.
    let page = page_of(async {
        let seen_dp = Arc::new(Mutex::new(Vec::new()));
        let trial = GatedScheduler {
            seen_dp_ranks: Arc::clone(&seen_dp),
            ..Default::default()
        };
        let h = setup_transport(trial.clone(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let ranked = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .dp_config(3, 4)
            .build();
        h.registry.register_or_replace(Arc::new(ranked));
        send_copy(
            &h,
            grpc_req("req-1", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("ranked copy done", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(*seen_dp.lock().unwrap(), vec![Some(3)]);
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "ok", 1),
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_first_token_seconds_count{"),
        [mirror_count("smg_mirror_first_token_seconds", "shadow", 1)]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [mirror_count("smg_mirror_duration_seconds", "shadow", 1)]
    );

    // Mismatched trial runtime sheds as other_engine.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_transport(trial.clone(), None).await;
        reg(&h.registry, h.trial_port, RuntimeType::Vllm, "trial");
        send_copy(
            &h,
            grpc_req("req-other", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("other_engine dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("other_engine", 1)]);

    // Stale BackendTLSPolicy on trial worker drops as stale_tls before dialing.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_transport(trial.clone(), None).await;
        let stale = under_old_tls(worker_builder(
            h.trial_port,
            RuntimeType::TokenSpeed,
            "trial",
        ));
        h.registry.register_or_replace(Arc::new(stale));
        send_copy(
            &h,
            grpc_req("req-tls", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("stale_tls dropped", || free(h.copies) == (1024, 64 << 20)).await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("stale_tls", 1)]);
}

#[test]
fn grpc_copy_transport_relabel_releases_unsent_lease_and_huge_timeout_reports_ok() {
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

    // Relabeling during placed.ahead drops as worker_changed, sends zero RPCs, leaves
    // smg_worker_requests_total at zero, and releases the copy lease without a dispatch.
    let mut trial_url = String::new();
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let leases = Arc::new(LeaseEvents::default());
        let h = setup_transport(trial.clone(), Some(Arc::clone(&leases))).await;
        trial_url = format!("grpc://127.0.0.1:{}", h.trial_port);
        let tw = h.registry.get_by_url(&trial_url).expect("trial");
        let obs = Arc::new(RelabelOnLoad {
            registry: Arc::clone(&h.registry),
            port: h.trial_port,
        });
        let _guard = tw
            .runtime_state()
            .expect("runtime")
            .register_load_observer(obs);
        send_copy(
            &h,
            grpc_req("req-relabel", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("unsent copy dropped", || free(h.copies) == (1024, 64 << 20)).await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
        assert_eq!(
            leases.counts(),
            (1, 0, 0, 1),
            "relabelled unsent copy must be issued and released without dispatch"
        );
        assert!(leases.outcomes().is_empty());
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
    let trial_reqs: u64 = page
        .lines()
        .filter(|l| l.starts_with("smg_worker_requests_total{") && l.contains(&trial_url))
        .filter_map(|l| l.split_whitespace().last()?.parse::<u64>().ok())
        .sum();
    assert_eq!(trial_reqs, 0, "{page}");

    // u64::MAX timeout saturates cleanly and reports (TransportClass::Ok, 200) on completion.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let leases = Arc::new(LeaseEvents::default());
        let h = setup_transport(trial.clone(), Some(Arc::clone(&leases))).await;
        send_copy(
            &h,
            grpc_req("req-huge", false),
            None,
            64,
            Some(Duration::from_secs(u64::MAX)),
        );
        until("huge timeout copy done", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(leases.counts(), (1, 1, 1, 0));
        assert_eq!(
            leases.outcomes(),
            vec![(TransportClass::Ok, 200)],
            "sent copy must report Ok/200 rather than drop-synthesized cancellation"
        );
    });
    assert!(dropped(&page).is_empty(), "{page}");
}

#[test]
fn grpc_copy_transport_suffixes_reused_client_rid_and_retains_request_id_bytes() {
    let page = page_of(async {
        let gate = Arc::new(AtomicBool::new(false));
        let seen_ids = Arc::new(Mutex::new(Vec::new()));
        let trial = GatedScheduler {
            gate_after_first: Some(Arc::clone(&gate)),
            seen_request_ids: Arc::clone(&seen_ids),
            ..Default::default()
        };
        let h = setup_transport(trial.clone(), None).await;
        let rid = "r".repeat(64 << 10);
        let suffix_len = 1 + uuid::fmt::Hyphenated::LENGTH;
        let expected_id_bytes = rid.len() + suffix_len;
        let held = expected_id_bytes + 4096;

        send_copy(
            &h,
            grpc_req(&rid, true),
            Some(&rid),
            held,
            Some(Duration::from_secs(10)),
        );
        until(
            "first copy open retaining full byte reservation across stream",
            || trial.started.load(Ordering::SeqCst) == 1 && (64 << 20) - free(h.copies).1 == held,
        )
        .await;

        send_copy(
            &h,
            grpc_req(&rid, true),
            Some(&rid),
            held,
            Some(Duration::from_secs(10)),
        );
        until("second copy open concurrently", || {
            trial.started.load(Ordering::SeqCst) == 2
        })
        .await;

        gate.store(true, Ordering::SeqCst);
        until("both copies done", || free(h.copies) == (1024, 64 << 20)).await;

        let ids = seen_ids.lock().unwrap().clone();
        assert_eq!(ids.len(), 2);
        assert_ne!(
            ids[0], ids[1],
            "reused client rid must produce distinct copy request IDs"
        );
        let prefix = format!("{rid}-");
        for id in &ids {
            assert!(id.starts_with(&prefix));
            assert_eq!(id.len(), expected_id_bytes);
        }

        // Copies with rid: None also receive distinct suffixed request IDs so multi-set or
        // shared-server DP copies never collide on AbortRequest.
        send_copy(
            &h,
            grpc_req("req-shared", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        send_copy(
            &h,
            grpc_req("req-shared", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("both rid:None copies done", || {
            trial.started.load(Ordering::SeqCst) == 4 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let all_ids = seen_ids.lock().unwrap().clone();
        assert_eq!(all_ids.len(), 4);
        assert_ne!(
            all_ids[2], all_ids[3],
            "rid:None copies must still receive distinct suffixed request IDs"
        );
        assert!(all_ids[2].starts_with("req-shared-"));
        assert!(all_ids[3].starts_with("req-shared-"));
    });
    assert!(dropped(&page).is_empty(), "{page}");

    // On timeout abort, the byte reservation stays held until AbortOnDropStream's detached cleanup
    // task finishes its abort RPC and stream drain.
    let page = page_of(async {
        let abort_gate = Arc::new(AtomicBool::new(false));
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let trial = GatedScheduler {
            hold_after_first: true,
            abort_closes_stream: true,
            abort_gate: Some(Arc::clone(&abort_gate)),
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        };
        let h = setup_transport(trial.clone(), None).await;
        let held = 64 << 10;
        send_copy(
            &h,
            grpc_req("req-abort-hold", true),
            Some("req-abort-hold"),
            held,
            Some(Duration::from_millis(80)),
        );
        until("abort rpc started while copy task already returned", || {
            !aborted.lock().unwrap().is_empty() && free(h.copies).0 == 1024
        })
        .await;
        assert_eq!(
            (64 << 20) - free(h.copies).1,
            held,
            "byte permit must stay held while detached abort cleanup is in flight"
        );
        abort_gate.store(true, Ordering::SeqCst);
        until("byte permit released once abort cleanup ends", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
}

#[test]
fn grpc_copy_transport_handles_eof_timeout_relabel_and_engine_error_breaker() {
    // Clean empty EOF without frames matches the live path: marks stream completed (zero Abort
    // RPCs), reports Ok/200 to the placement lease, records no drop, and skips breaker 200 so a
    // prior failure streak is NOT cleared (matching TrackedStream::book).
    let page = page_of(async {
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let trial = GatedScheduler {
            empty_stream: true,
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        };
        let leases = Arc::new(LeaseEvents::default());
        let h = setup_transport(trial.clone(), Some(Arc::clone(&leases))).await;
        let two_failures = CircuitBreakerConfig {
            failure_threshold: 2,
            ..one_failure_opens()
        };
        let brk = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(two_failures)
            .build();
        let trial_url = brk.url().to_owned();
        h.registry.register_or_replace(Arc::new(brk));
        let w = h.registry.get_by_url(&trial_url).expect("trial");
        w.record_outcome(503);
        assert!(w.is_available(), "one failure below threshold 2");
        send_copy(
            &h,
            grpc_req("req-eof", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("eof copy finished", || free(h.copies) == (1024, 64 << 20)).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            aborted.lock().unwrap().is_empty(),
            "clean EOF must not send Abort RPC"
        );
        assert!(w.is_available(), "empty EOF must not open breaker");
        assert_eq!(leases.outcomes(), vec![(TransportClass::Ok, 200)]);
        w.record_outcome(503);
        assert!(
            !w.is_available(),
            "empty clean EOF must not record breaker success or reset failure streak"
        );
    });
    assert!(dropped(&page).is_empty(), "{page}");

    // Mid-stream failure after a valid first frame records 200 before the failure sample (matching
    // TrackedStream::book), resetting a prior failure streak before charging the stream error.
    let page = page_of(async {
        let trial = GatedScheduler {
            fail_mid_stream: true,
            ..Default::default()
        };
        let h = setup_transport(trial.clone(), None).await;
        let two_failures = CircuitBreakerConfig {
            failure_threshold: 2,
            ..one_failure_opens()
        };
        let brk = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(two_failures)
            .build();
        let trial_url = brk.url().to_owned();
        h.registry.register_or_replace(Arc::new(brk));
        let w = h.registry.get_by_url(&trial_url).expect("trial");
        w.record_outcome(503);
        send_copy(
            &h,
            grpc_req("req-mid-after-first", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("mid-stream copy dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert!(
            w.is_available(),
            "first non-error frame must sample 200 before mid-stream error so streak resets to 1"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);

    // Timeout aborts stream, charges 504 on breaker, reports (Timeout, 504) on lease, and drops as
    // send_failed.
    let page = page_of(async {
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let trial = GatedScheduler {
            hold_after_first: true,
            abort_closes_stream: true,
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        };
        let leases = Arc::new(LeaseEvents::default());
        let h = setup_transport(trial.clone(), Some(Arc::clone(&leases))).await;
        let res = ResolvedResilience {
            retryable_status_codes: HashSet::from([504]),
            ..ResolvedResilience::default()
        };
        let brk = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .resilience(res)
            .circuit_breaker_config(one_failure_opens())
            .build();
        let trial_url = brk.url().to_owned();
        h.registry.register_or_replace(Arc::new(brk));
        send_copy(
            &h,
            grpc_req("req-timeout", true),
            None,
            64,
            Some(Duration::from_millis(100)),
        );
        until("timed-out copy dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        until("abort rpc reached trial", || {
            !aborted.lock().unwrap().is_empty()
        })
        .await;
        let w = h.registry.get_by_url(&trial_url).expect("trial");
        assert!(!w.is_available(), "explicit timeout must charge 504");
        assert_eq!(
            leases.outcomes(),
            vec![(TransportClass::Timeout, 504)],
            "explicit timeout must report (Timeout, 504) to placement lease"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);

    // Mid-stream relabel within the 1s poll window: when the stream errors before replaced() wakes,
    // with_current_worker rejects the stale outcome so neither the shared breaker nor the
    // placement lease receives an outcome (lease ends Cancelled, copy drops as worker_changed).
    let page = page_of(async {
        let gate = Arc::new(AtomicBool::new(false));
        let trial = GatedScheduler {
            fail_mid_stream: true,
            gate_after_first: Some(Arc::clone(&gate)),
            ..Default::default()
        };
        let leases = Arc::new(LeaseEvents::default());
        let h = setup_transport(trial.clone(), Some(Arc::clone(&leases))).await;
        let initial_trial = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(one_failure_opens())
            .build();
        h.registry.register_or_replace(Arc::new(initial_trial));
        send_copy(
            &h,
            grpc_req("req-mid", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("copy in flight", || {
            trial.started.load(Ordering::SeqCst) == 1
        })
        .await;
        let live_now = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "live")
            .circuit_breaker_config(one_failure_opens())
            .build();
        let url = live_now.url().to_owned();
        h.registry.register_or_replace(Arc::new(live_now));
        gate.store(true, Ordering::SeqCst);
        until("relabelled copy settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let w = h.registry.get_by_url(&url).expect("relabeled");
        assert!(
            w.is_available(),
            "shared breaker on relabelled worker must stay closed"
        );
        assert_eq!(
            leases.outcomes(),
            vec![(TransportClass::Cancelled, 0)],
            "stale worker_changed copy must leave placement lease Cancelled"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);

    // Stuck mid-stream copy on a relabelled worker is cancelled by replaced() within ~1s and
    // sends an Abort RPC without moving the shared breaker.
    let page = page_of(async {
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let trial = GatedScheduler {
            hold_after_first: true,
            abort_closes_stream: true,
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        };
        let h = setup_transport(trial.clone(), None).await;
        let initial_trial = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(one_failure_opens())
            .build();
        h.registry.register_or_replace(Arc::new(initial_trial));
        send_copy(
            &h,
            grpc_req("req-mid-stuck", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("stuck copy in flight", || {
            trial.first_sent.load(Ordering::SeqCst)
        })
        .await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        let live_now = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "live")
            .circuit_breaker_config(one_failure_opens())
            .build();
        let url = live_now.url().to_owned();
        h.registry.register_or_replace(Arc::new(live_now));
        until("relabelled copy aborted", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        until("abort rpc sent", || !aborted.lock().unwrap().is_empty()).await;
        assert!(h
            .registry
            .get_by_url(&url)
            .expect("relabeled")
            .is_available());
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "cut", 1),
        ]
    );

    // Engine-reported errors skip the breaker on collected copies and charge it on streamed copies.
    for (streamed, fail_engine_report, fail_mid_stream, still_up) in
        [(false, true, false, true), (true, false, true, false)]
    {
        let page = page_of(async {
            let trial = GatedScheduler {
                fail_mid_stream,
                fail_engine_report,
                ..Default::default()
            };
            let h = setup_transport(trial.clone(), None).await;
            let brk = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
                .circuit_breaker_config(one_failure_opens())
                .build();
            let trial_url = brk.url().to_owned();
            h.registry.register_or_replace(Arc::new(brk));
            send_copy(
                &h,
                grpc_req("req-eng", streamed),
                None,
                64,
                Some(Duration::from_secs(10)),
            );
            until("engine-error copy dropped", || {
                free(h.copies) == (1024, 64 << 20)
            })
            .await;
            let w = h.registry.get_by_url(&trial_url).expect("trial");
            assert_eq!(
                w.is_available(),
                still_up,
                "streamed={streamed}: breaker state mismatch"
            );
        });
        assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
    }
}

#[test]
fn grpc_copy_transport_handles_dial_errors_client_cut_and_stream_deadline() {
    // ConnectRefused (grpcs:// without TLS config) drops as send_failed and never charges breaker.
    let page = page_of(async {
        let h = setup_transport(GatedScheduler::default(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let refused_url = format!("grpcs://127.0.0.1:{}", h.trial_port);
        let refused = BasicWorkerBuilder::new(refused_url.clone())
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .label("lane", "trial")
            .circuit_breaker_config(one_failure_opens())
            .build();
        h.registry.register_or_replace(Arc::new(refused));
        send_copy(
            &h,
            grpc_req("req-refused", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("refused dial dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let w = h.registry.get_by_url(&refused_url).expect("trial");
        assert!(
            w.is_available(),
            "local ConnectRefused must never charge trial worker breaker"
        );
        assert_eq!(
            w.runtime_state().unwrap().stall_reason(),
            None,
            "local ConnectRefused must never start transport cooldown"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);

    // Genuine gRPC dial failure (closed port, NetworkError) starts regular-worker transport
    // cooldown even below the breaker threshold (matching client_acquisition.rs), and charges the
    // breaker unconditionally even when 502 is not in the worker's retryable status codes.
    let page = page_of(async {
        let h = setup_transport(GatedScheduler::default(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let closed_port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            listener.local_addr().expect("addr").port()
        };
        let closed_url = format!("grpc://127.0.0.1:{closed_port}");
        let res = ResolvedResilience {
            retryable_status_codes: HashSet::new(),
            ..ResolvedResilience::default()
        };
        let high_threshold = CircuitBreakerConfig {
            failure_threshold: 5,
            ..one_failure_opens()
        };
        let dead = worker_builder(closed_port, RuntimeType::TokenSpeed, "trial")
            .resilience(res.clone())
            .circuit_breaker_config(high_threshold)
            .build();
        h.registry.register_or_replace(Arc::new(dead));
        send_copy(
            &h,
            grpc_req("req-dead-cooldown", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("failed dial cooldown dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let w = h.registry.get_by_url(&closed_url).expect("trial");
        assert_eq!(
            w.circuit_breaker_state(),
            CircuitState::Closed,
            "single dial error must stay below failure_threshold 5"
        );
        assert_eq!(
            w.runtime_state().unwrap().stall_reason(),
            Some(StallReason::Unreachable),
            "regular-worker NetworkError dial failure must start transport cooldown"
        );
        assert!(
            !w.is_available(),
            "worker in transport cooldown must be unavailable"
        );

        let dead_one = worker_builder(closed_port, RuntimeType::TokenSpeed, "trial")
            .resilience(res)
            .circuit_breaker_config(one_failure_opens())
            .build();
        h.registry.register_or_replace(Arc::new(dead_one));
        send_copy(
            &h,
            grpc_req("req-dead", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("failed dial dropped", || free(h.copies) == (1024, 64 << 20)).await;
        let w = h.registry.get_by_url(&closed_url).expect("trial");
        assert_eq!(
            w.circuit_breaker_state(),
            CircuitState::Open,
            "genuine gRPC dial failure must charge breaker unconditionally"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 2)]);
    assert!(
        !page.contains("smg_worker_errors_total"),
        "shadow dial failure must not pollute live smg_worker_errors_total: {page}"
    );

    // Request timeout starts after dial (matching live client_acquisition): a short timeout does
    // not cut a slow dial into record_outcome(504), which with empty retryable_status_codes would
    // record a breaker success instead of an unconditional dial failure.
    let page = page_of(async {
        #[derive(Debug)]
        struct SlowFailConnector;

        #[async_trait::async_trait]
        impl EngineConnector for SlowFailConnector {
            async fn connect_grpc(
                &self,
                _base_url: &str,
                _runtime: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
                tokio::time::sleep(Duration::from_millis(30)).await;
                Err(EngineConnectError::failed("connect timed out"))
            }

            async fn connect_zmq(
                &self,
                _link: ZmqLink,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".to_owned())
            }

            async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
                Err("unused".to_owned())
            }
        }

        let h = setup_transport(GatedScheduler::default(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let slow_url = "grpc://127.0.0.1:1".to_owned();
        let res = ResolvedResilience {
            retryable_status_codes: HashSet::new(),
            ..ResolvedResilience::default()
        };
        let two_failures = CircuitBreakerConfig {
            failure_threshold: 2,
            ..one_failure_opens()
        };
        let slow = BasicWorkerBuilder::new(slow_url.clone())
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .label("lane", "trial")
            .engine_connector(Arc::new(SlowFailConnector))
            .resilience(res)
            .circuit_breaker_config(two_failures)
            .build();
        h.registry.register_or_replace(Arc::new(slow));
        let w = h.registry.get_by_url(&slow_url).expect("trial");
        w.record_circuit_breaker_outcome(false);
        assert_eq!(w.circuit_breaker_state(), CircuitState::Closed);
        send_copy(
            &h,
            grpc_req("req-slow-dial", false),
            None,
            64,
            Some(Duration::from_millis(5)),
        );
        until("slow dial settled", || free(h.copies) == (1024, 64 << 20)).await;
        assert_eq!(
            w.circuit_breaker_state(),
            CircuitState::Open,
            "dial must not be bounded by request_timeout into record_outcome(504)"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);

    // Worker-issued DEADLINE_EXCEEDED with timeout: None still charges 504 on the breaker
    // (only locally stamped fallback timeouts match is_request_timeout(s)).
    let page = page_of(async {
        let trial = GatedScheduler {
            fail_deadline: true,
            ..Default::default()
        };
        let h = setup_transport(trial.clone(), None).await;
        let res = ResolvedResilience {
            retryable_status_codes: HashSet::from([504]),
            ..ResolvedResilience::default()
        };
        let brk = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .resilience(res)
            .circuit_breaker_config(one_failure_opens())
            .build();
        let trial_url = brk.url().to_owned();
        h.registry.register_or_replace(Arc::new(brk));
        send_copy(&h, grpc_req("req-worker-deadline", true), None, 64, None);
        until("worker deadline copy dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let w = h.registry.get_by_url(&trial_url).expect("trial");
        assert!(
            !w.is_available(),
            "worker-issued DEADLINE_EXCEEDED must charge 504 even with timeout: None"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);

    // Client disconnect (dropping LiveMirror without finish) cancels pre-dial (without dialing)
    // and mid-stream copies without charging the breaker or counting a mirror drop.
    let page = page_of(async {
        let h = setup_transport(GatedScheduler::default(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let closed_port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            listener.local_addr().expect("addr").port()
        };
        let closed_url = format!("grpc://127.0.0.1:{closed_port}");
        let dead = worker_builder(closed_port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(one_failure_opens())
            .build();
        h.registry.register_or_replace(Arc::new(dead));

        // Pre-dial cut against closed port: dial must not even start.
        let mirror = start_copy(
            &h,
            grpc_req("req-cut-pre", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        drop(mirror);
        until("pre-dial cut settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let w = h.registry.get_by_url(&closed_url).expect("trial");
        assert!(
            w.is_available(),
            "pre-dial cut must skip dialing and leave closed-port worker untouched"
        );

        let aborted = Arc::new(Mutex::new(Vec::new()));
        let trial = GatedScheduler {
            hold_after_first: true,
            abort_closes_stream: true,
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        };
        let h = setup_transport(trial.clone(), None).await;
        let brk = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(one_failure_opens())
            .build();
        let trial_url = brk.url().to_owned();
        h.registry.register_or_replace(Arc::new(brk));

        // Mid-stream cut: wait for copy to start on trial, then drop mirror.
        let mirror = start_copy(
            &h,
            grpc_req("req-cut-mid", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("copy running on trial", || {
            trial.first_sent.load(Ordering::SeqCst)
        })
        .await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        drop(mirror);
        until("mid-stream cut settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        until("abort rpc sent on cut", || {
            !aborted.lock().unwrap().is_empty()
        })
        .await;
        let w = h.registry.get_by_url(&trial_url).expect("trial");
        assert!(
            w.is_available(),
            "client-disconnect cut must not charge trial worker breaker"
        );
    });
    assert!(dropped(&page).is_empty(), "{page}");

    // Deadline applied to AbortOnDropStream beats a buffered Complete + EOF already sitting in the
    // stream when polled past expiry (504 + send_failed + Abort RPC).
    let page = page_of(async {
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(AtomicBool::new(false));
        let trial = GatedScheduler {
            gate_after_first: Some(Arc::clone(&gate)),
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        };
        // Host the gRPC server on its own OS thread so it sends Complete + EOF into the socket
        // while the single-threaded client runtime is held past the deadline.
        use std::sync::mpsc as std_mpsc;

        use tokio::sync::oneshot;
        let (port_tx, port_rx) = std_mpsc::channel();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let server_trial = trial.clone();
        let server_thread = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("server rt");
            rt.block_on(async move {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("bind");
                let port = listener.local_addr().expect("addr").port();
                let _ = port_tx.send(port);
                tokio::select! {
                    _ = stop_rx => {}
                    _ = Server::builder()
                        .add_service(TokenSpeedSchedulerServer::new(server_trial))
                        .serve_with_incoming(
                            tokio_stream::wrappers::TcpListenerStream::new(listener),
                        ) => {}
                }
            });
        });
        let port = port_rx.recv().expect("server port");
        let h = setup_transport(GatedScheduler::default(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let res = ResolvedResilience {
            retryable_status_codes: HashSet::from([504]),
            ..ResolvedResilience::default()
        };
        let brk = worker_builder(port, RuntimeType::TokenSpeed, "trial")
            .resilience(res)
            .circuit_breaker_config(one_failure_opens())
            .build();
        let trial_url = brk.url().to_owned();
        h.registry.register_or_replace(Arc::new(brk));

        // Pre-warm the client connection so the timed copy opens the stream immediately.
        gate.store(true, Ordering::SeqCst);
        send_copy(
            &h,
            grpc_req("req-warm", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("warm copy done", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        gate.store(false, Ordering::SeqCst);
        trial.first_sent.store(false, Ordering::SeqCst);

        // Start copy with 50ms deadline; frame 0 arrives immediately so stream opens and calls
        // apply_deadline, then we release Complete + EOF on the server thread and hold this
        // single-threaded runtime past 50ms so Complete + EOF are buffered when polled past expiry.
        send_copy(
            &h,
            grpc_req("req-deadline", true),
            None,
            64,
            Some(Duration::from_millis(50)),
        );
        until("deadline copy opened stream", || {
            trial.first_sent.load(Ordering::SeqCst)
        })
        .await;
        // Let call.await return Ok(stream), apply_deadline run, and frame 0 be read.
        tokio::time::sleep(Duration::from_millis(10)).await;
        gate.store(true, Ordering::SeqCst);
        // Server thread writes Complete + EOF while client runtime is blocked past 50ms deadline.
        std::thread::sleep(Duration::from_millis(80));
        until("deadline copy dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        until("abort rpc sent on buffered-completion expiry", || {
            !aborted.lock().unwrap().is_empty()
        })
        .await;
        let w = h.registry.get_by_url(&trial_url).expect("trial");
        assert!(
            !w.is_available(),
            "expired explicit deadline must beat buffered Complete + EOF and charge 504"
        );
        let _ = stop_tx.send(());
        let _ = server_thread.join();
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
}

#[test]
fn grpc_copy_transport_handles_overlapping_mid_stream_failures_stalled_dial_tokens_fallback_and_stream_cooldown(
) {
    use tokio::sync::{watch, Semaphore};

    use crate::routers::{
        common::{copies::tests::send_grpc_with_fallback, placement::Placed},
        grpc::testing::{peer_ending, PeerEnd},
    };

    // 1. Overlapping copies that both receive frame 0 and then fail mid-stream record 200, 200,
    //    500, 500 (sampling 200 once at first valid frame, matching TrackedStream::book), opening
    //    a threshold-2 breaker deterministically via gate_after_first instead of racing wall clock.
    let page = page_of(async {
        let gate = Arc::new(AtomicBool::new(false));
        let trial = GatedScheduler {
            fail_mid_stream: true,
            gate_after_first: Some(Arc::clone(&gate)),
            ..Default::default()
        };
        let h = setup_transport(trial.clone(), None).await;
        let two_failures = CircuitBreakerConfig {
            failure_threshold: 2,
            ..one_failure_opens()
        };
        let brk = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(two_failures)
            .build();
        let trial_url = brk.url().to_owned();
        h.registry.register_or_replace(Arc::new(brk));
        send_copy(
            &h,
            grpc_req("req-overlap-1", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        send_copy(
            &h,
            grpc_req("req-overlap-2", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("both overlapping copies received frame 0", || {
            trial.first_sent_count.load(Ordering::SeqCst) == 2
        })
        .await;
        // Let both clients read frame 0 and sample 200 before releasing both mid-stream errors.
        tokio::time::sleep(Duration::from_millis(30)).await;
        gate.store(true, Ordering::SeqCst);
        until("both overlapping copies settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let w = h.registry.get_by_url(&trial_url).expect("trial");
        assert_eq!(
            w.circuit_breaker_state(),
            CircuitState::Open,
            "overlapping mid-stream failures after frame 0 must open threshold-2 breaker"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 2)]);

    // 2. Stalled host connector is bounded by COPY_FALLBACK without charging the worker's breaker
    //    or starting transport cooldown, releasing the byte permit promptly.
    let page = page_of(async {
        #[derive(Debug)]
        struct StalledConnector;

        #[async_trait::async_trait]
        impl EngineConnector for StalledConnector {
            async fn connect_grpc(
                &self,
                _base_url: &str,
                _runtime: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
                std::future::pending().await
            }

            async fn connect_zmq(
                &self,
                _link: ZmqLink,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".to_owned())
            }

            async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
                Err("unused".to_owned())
            }
        }

        let h = setup_transport(GatedScheduler::default(), None).await;
        let stalled_url = "grpc://127.0.0.1:2".to_owned();
        let stalled: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(stalled_url.clone())
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .label("lane", "trial")
                .engine_connector(Arc::new(StalledConnector))
                .circuit_breaker_config(one_failure_opens())
                .build(),
        );
        h.registry.register_or_replace(Arc::clone(&stalled));
        let placed = Placed::from(Arc::clone(&stalled));
        let sem: &'static Semaphore = Box::leak(Box::new(Semaphore::new(64)));
        let permit = sem.try_acquire_many(64).expect("permit");
        let (tx, rx) = watch::channel(false);
        let res = tokio::time::timeout(
            Duration::from_secs(2),
            send_grpc_with_fallback(
                h.copies,
                &placed,
                GrpcCopy(
                    grpc_req("req-stalled-dial", true),
                    wire_of(RuntimeType::TokenSpeed),
                    false,
                    ContextRequirements::default(),
                    Some(Duration::from_secs(10)),
                ),
                None,
                permit,
                (tx, rx),
                (MODEL, Duration::from_millis(40)),
            ),
        )
        .await
        .expect("stalled dial must end at fallback bound");
        assert_eq!(res, Err("send_failed"));
        assert_eq!(sem.available_permits(), 64, "byte permit must be released");
        assert_eq!(
            stalled.circuit_breaker_state(),
            CircuitState::Closed,
            "stalled-dial fallback timeout must not charge breaker"
        );
        assert_eq!(stalled.runtime_state().unwrap().stall_reason(), None);
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "error", 1),
        ]
    );

    // 3. Accumulated input, output, and cached token counts are committed to RequestEnd after
    //    with_current_worker succeeds (matching ReportedStream).
    let page = page_of(async {
        let trial = GatedScheduler {
            cached: 2,
            ..Default::default()
        };
        let leases = Arc::new(LeaseEvents::default());
        let h = setup_transport(trial.clone(), Some(Arc::clone(&leases))).await;
        let req = ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
            request_id: "req-tokens".to_owned(),
            stream: true,
            tokenized: Some(ts::TokenizedInput {
                original_text: "hello world".to_owned(),
                input_ids: vec![1, 2, 3, 4],
            }),
            ..Default::default()
        }));
        send_copy(&h, req, None, 64, Some(Duration::from_secs(10)));
        until("token-counted copy finished", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(leases.outcomes(), vec![(TransportClass::Ok, 200)]);
        assert_eq!(
            leases.tokens(),
            vec![(4, 1, 2)],
            "copy lease must receive accumulated prompt, output, and cached token counts"
        );
    });
    assert!(dropped(&page).is_empty(), "{page}");

    // 4. Fallback cap with timeout: None applies stream.apply_deadline so buffered Complete + EOF
    //    cannot override it, aborts cleanly, and charges no 504 on the breaker.
    let page = page_of(async {
        use std::sync::mpsc as std_mpsc;

        use tokio::sync::oneshot;

        let aborted = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(AtomicBool::new(false));
        let trial = GatedScheduler {
            gate_after_first: Some(Arc::clone(&gate)),
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        };
        let (port_tx, port_rx) = std_mpsc::channel();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let server_trial = trial.clone();
        let server_thread = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("server rt");
            rt.block_on(async move {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("bind");
                let port = listener.local_addr().expect("addr").port();
                let _ = port_tx.send(port);
                tokio::select! {
                    _ = stop_rx => {}
                    _ = Server::builder()
                        .add_service(TokenSpeedSchedulerServer::new(server_trial))
                        .serve_with_incoming(
                            tokio_stream::wrappers::TcpListenerStream::new(listener),
                        ) => {}
                }
            });
        });
        let port = port_rx.recv().expect("server port");
        let h = setup_transport(GatedScheduler::default(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let res_cfg = ResolvedResilience {
            retryable_status_codes: HashSet::from([504]),
            ..ResolvedResilience::default()
        };
        let brk: Arc<dyn Worker> = Arc::new(
            worker_builder(port, RuntimeType::TokenSpeed, "trial")
                .resilience(res_cfg)
                .circuit_breaker_config(one_failure_opens())
                .build(),
        );
        h.registry.register_or_replace(Arc::clone(&brk));

        // Pre-warm connection.
        gate.store(true, Ordering::SeqCst);
        send_copy(
            &h,
            grpc_req("req-fb-warm", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("fb warm done", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        gate.store(false, Ordering::SeqCst);
        trial.first_sent.store(false, Ordering::SeqCst);

        // Run send_grpc directly with timeout: None and a 50ms fallback cap.
        let placed = Placed::from(Arc::clone(&brk));
        let sem: &'static Semaphore = Box::leak(Box::new(Semaphore::new(64)));
        let permit = sem.try_acquire_many(64).expect("permit");
        let (cut_tx, cut_rx) = watch::channel(false);
        let copies = h.copies;
        #[expect(clippy::disallowed_methods, reason = "test task awaited below")]
        let task = tokio::spawn(async move {
            send_grpc_with_fallback(
                copies,
                &placed,
                GrpcCopy(
                    grpc_req("req-fb-buffered", true),
                    wire_of(RuntimeType::TokenSpeed),
                    false,
                    ContextRequirements::default(),
                    None,
                ),
                None,
                permit,
                (cut_tx, cut_rx),
                (MODEL, Duration::from_millis(50)),
            )
            .await
        });
        until("fb stream opened", || {
            trial.first_sent.load(Ordering::SeqCst)
        })
        .await;
        tokio::time::sleep(Duration::from_millis(10)).await;
        gate.store(true, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(80));
        let out = task.await.expect("task");
        assert_eq!(
            out,
            Err("send_failed"),
            "fallback cap must beat buffered Complete + EOF via apply_deadline"
        );
        until("abort rpc sent on fallback expiry", || {
            !aborted.lock().unwrap().is_empty()
        })
        .await;
        assert!(
            brk.is_available(),
            "fallback cap expiry must not charge 504 on breaker"
        );
        let _ = stop_tx.send(());
        let _ = server_thread.join();
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 2),
            mirror_answer("shadow", "error", 1),
            mirror_answer("shadow", "ok", 1),
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_first_token_seconds_count{"),
        [mirror_count("smg_mirror_first_token_seconds", "shadow", 1)]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [mirror_count("smg_mirror_duration_seconds", "shadow", 1)]
    );

    // 5. Stream-level transport disconnect cools down a regular trial worker below its breaker
    //    threshold (matching live cool_down_if_disconnected).
    let page = page_of(async {
        let dead_url = peer_ending(PeerEnd::Dies).await;
        let port: u16 = dead_url
            .rsplit(':')
            .next()
            .expect("port")
            .parse()
            .expect("u16");
        let h = setup_transport(GatedScheduler::default(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let high_threshold = CircuitBreakerConfig {
            failure_threshold: 5,
            ..one_failure_opens()
        };
        let dying = worker_builder(port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(high_threshold)
            .build();
        let url = dying.url().to_owned();
        h.registry.register_or_replace(Arc::new(dying));
        send_copy(
            &h,
            grpc_req("req-stream-disc", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("stream disconnect copy settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let w = h.registry.get_by_url(&url).expect("trial");
        assert_eq!(
            w.circuit_breaker_state(),
            CircuitState::Closed,
            "single disconnect stays below failure_threshold 5"
        );
        assert_eq!(
            w.runtime_state().unwrap().stall_reason(),
            Some(StallReason::Unreachable),
            "stream transport disconnect must cool down regular trial worker"
        );
        assert!(!w.is_available());
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
}

#[test]
fn grpc_copy_transport_counts_error_complete_and_cut_tokens_guards_media_and_partition_and_skips_http_inspect(
) {
    use smg_grpc_client::vllm_proto as vllm;
    use smg_worker::labels::{CACHE_PARTITION_FIELDS_LABEL, SUPPORTS_VISION_LABEL};

    use crate::routers::common::copies::tests::hold;

    // 1. Raw Complete with finish_reason="error" preserves prompt, output, and cached token counts
    //    on the copy lease before converting to Status (matching ReportedStream), without sampling
    //    breaker 200.
    let page = page_of(async {
        let trial = GatedScheduler {
            error_complete: true,
            cached: 1,
            ..Default::default()
        };
        let leases = Arc::new(LeaseEvents::default());
        let h = setup_transport(trial.clone(), Some(Arc::clone(&leases))).await;
        let req = ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
            request_id: "req-err-complete".to_owned(),
            stream: true,
            tokenized: Some(ts::TokenizedInput {
                original_text: "hello world".to_owned(),
                input_ids: vec![1, 2, 3, 4],
            }),
            ..Default::default()
        }));
        send_copy(&h, req, None, 64, Some(Duration::from_secs(10)));
        until("error-complete copy settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(leases.outcomes(), vec![(TransportClass::ServerError, 500)]);
        assert_eq!(
            leases.tokens(),
            vec![(4, 2, 1)],
            "engine-error Complete frame must preserve prompt, output, and cached token counts"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);

    // 2. Copy whose WireConstraint sets requires_media_refs is filtered against live
    //    MediaDemands::accepts_refs so an incapable worker is never selected.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_transport(trial.clone(), None).await;
        let mut wire = wire_of(RuntimeType::TokenSpeed);
        wire.requires_media_refs = true;
        let sets = h.copies.sets((0, true), MODEL);
        let mut slot = None;
        h.copies
            .send(sets, (0, 0), (64, None), &h.policies, &mut slot, || {
                Some(RequestCopy {
                    model: MODEL.to_owned(),
                    edit: 0,
                    route: "",
                    headers: http::HeaderMap::new(),
                    body: Bytes::new(),
                    grpc: Some(Box::new(GrpcCopy(
                        grpc_req("req-media-refs", true),
                        wire,
                        false,
                        ContextRequirements::default(),
                        Some(Duration::from_secs(10)),
                    ))),
                    routing: Arc::new(RoutingDerivatives::default()),
                    rid: None,
                    stated: Stated::nothing(),
                    is_stream: true,
                    hides_first_token: false,
                    samples: 1,
                    logged_id: None,
                })
            });
        if let Some(m) = slot {
            m.finish(("ok", None));
        }
        until("media-ref copy shed", || free(h.copies) == (1024, 64 << 20)).await;
        assert_eq!(
            trial.started.load(Ordering::SeqCst),
            0,
            "worker without media-ref capability must not receive requires_media_refs copy"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("no_worker", 1)]);

    // 3. Salted vLLM gRPC copy requires CachePartitionDemand::met_by so a same-runtime vLLM worker
    //    without cache_partition_fields is skipped as no_worker, while a capable worker is admitted.
    let page = page_of(async {
        let h = setup_transport(GatedScheduler::default(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let closed_port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            l.local_addr().expect("addr").port()
        };
        let incapable = worker_builder(closed_port, RuntimeType::Vllm, "trial").build();
        h.registry.register_or_replace(Arc::new(incapable));
        let salted = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "req-salted".to_owned(),
            cache_salt: Some("tenant-a".to_owned()),
            ..Default::default()
        }));
        let sets = h.copies.sets((0, true), MODEL);
        let mut slot = None;
        h.copies
            .send(sets, (0, 0), (64, None), &h.policies, &mut slot, || {
                Some(RequestCopy {
                    model: MODEL.to_owned(),
                    edit: 0,
                    route: "",
                    headers: http::HeaderMap::new(),
                    body: Bytes::new(),
                    grpc: Some(Box::new(GrpcCopy(
                        salted.clone(),
                        wire_of(RuntimeType::Vllm),
                        false,
                        ContextRequirements::default(),
                        Some(Duration::from_secs(10)),
                    ))),
                    routing: Arc::new(RoutingDerivatives::default()),
                    rid: None,
                    stated: Stated::nothing(),
                    is_stream: false,
                    hides_first_token: false,
                    samples: 1,
                    logged_id: None,
                })
            });
        if let Some(m) = slot {
            m.finish(("ok", None));
        }
        until("unsalted-worker copy shed", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;

        // Now add cache_salt support to the vLLM trial worker: placement must accept it (and fail
        // at dial against the closed port, proving placement admitted it).
        let capable = worker_builder(closed_port, RuntimeType::Vllm, "trial")
            .label(CACHE_PARTITION_FIELDS_LABEL, "cache_salt")
            .build();
        h.registry.register_or_replace(Arc::new(capable));
        let sets = h.copies.sets((0, true), MODEL);
        let mut slot = None;
        h.copies
            .send(sets, (0, 0), (64, None), &h.policies, &mut slot, || {
                Some(RequestCopy {
                    model: MODEL.to_owned(),
                    edit: 0,
                    route: "",
                    headers: http::HeaderMap::new(),
                    body: Bytes::new(),
                    grpc: Some(Box::new(GrpcCopy(
                        salted.clone(),
                        wire_of(RuntimeType::Vllm),
                        false,
                        ContextRequirements::default(),
                        Some(Duration::from_secs(10)),
                    ))),
                    routing: Arc::new(RoutingDerivatives::default()),
                    rid: None,
                    stated: Stated::nothing(),
                    is_stream: false,
                    hides_first_token: false,
                    samples: 1,
                    logged_id: None,
                })
            });
        if let Some(m) = slot {
            m.finish(("ok", None));
        }
        until("capable-worker copy dialled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(
        dropped(&page),
        [dropped_as("no_worker", 1), dropped_as("send_failed", 1)]
    );

    // 4. Mid-stream client disconnect flushes already-gathered token counts to RequestEnd for a
    //    still-current dispatched worker before returning Ok(()) (Cancelled).
    let page = page_of(async {
        let trial = GatedScheduler {
            hold_after_first: true,
            abort_closes_stream: true,
            cached: 2,
            ..Default::default()
        };
        let leases = Arc::new(LeaseEvents::default());
        let h = setup_transport(trial.clone(), Some(Arc::clone(&leases))).await;
        let req = ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
            request_id: "req-cut-tokens".to_owned(),
            stream: true,
            tokenized: Some(ts::TokenizedInput {
                original_text: "hello world".to_owned(),
                input_ids: vec![1, 2, 3, 4],
            }),
            ..Default::default()
        }));
        let mirror = start_copy(&h, req, None, 64, Some(Duration::from_secs(10)));
        until("cut-tokens frame 0 sent", || {
            trial.first_sent.load(Ordering::SeqCst)
        })
        .await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        drop(mirror);
        until("cut-tokens copy settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(leases.outcomes(), vec![(TransportClass::Cancelled, 0)]);
        assert_eq!(
            leases.tokens(),
            vec![(4, 1, 2)],
            "mid-stream cut must preserve gathered prompt, output, and cached token counts"
        );
    });
    assert!(dropped(&page).is_empty(), "{page}");

    // 5. Non-streaming gRPC copy is admitted when only 32 KiB is free (< 64 KiB HTTP
    //    collected-answer inspection permit), without returning too_many_bytes.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_transport(trial.clone(), None).await;
        let _occupied = hold(h.copies, 0, (64 << 20) - (32 << 10));
        send_copy(
            &h,
            grpc_req("req-nonstream-32k", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("non-streaming gRPC copy finished under 32 KiB free", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies).0 == 1024
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");

    // 6. Pixel-media gRPC copy (needs_vision = true) is rejected by a supports_vision=false trial
    //    worker as no_worker and admitted once a vision-capable worker is registered.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_transport(trial.clone(), None).await;
        let lm_only = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .label(SUPPORTS_VISION_LABEL, "false")
            .build();
        h.registry.register_or_replace(Arc::new(lm_only));
        let send_vision = |req_id: &str| {
            let sets = h.copies.sets((0, true), MODEL);
            let mut slot = None;
            h.copies
                .send(sets, (0, 0), (64, None), &h.policies, &mut slot, || {
                    Some(RequestCopy {
                        model: MODEL.to_owned(),
                        edit: 0,
                        route: "",
                        headers: http::HeaderMap::new(),
                        body: Bytes::new(),
                        grpc: Some(Box::new(GrpcCopy(
                            grpc_req(req_id, true),
                            wire_of(RuntimeType::TokenSpeed),
                            true,
                            ContextRequirements::default(),
                            Some(Duration::from_secs(10)),
                        ))),
                        routing: Arc::new(RoutingDerivatives::default()),
                        rid: None,
                        stated: Stated::nothing(),
                        is_stream: true,
                        hides_first_token: false,
                        samples: 1,
                        logged_id: None,
                    })
                });
            if let Some(m) = slot {
                m.finish(("ok", None));
            }
        };
        send_vision("req-vision-rejected");
        until("vision copy shed on lm-only worker", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(
            trial.started.load(Ordering::SeqCst),
            0,
            "supports_vision=false worker must not receive pixel-media gRPC copy"
        );

        let capable = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .label(SUPPORTS_VISION_LABEL, "true")
            .build();
        h.registry.register_or_replace(Arc::new(capable));
        send_vision("req-vision-accepted");
        until("vision copy accepted by vision-capable worker", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(dropped(&page), [dropped_as("no_worker", 1)]);

    // 7. Context-window check: a 12K-token gRPC copy is rejected by an 8K context_length trial
    //    worker as no_worker and admitted once a 32K trial worker is registered.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_transport(trial.clone(), None).await;
        let small = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", h.trial_port))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL).with_context_length(8_192))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .label("lane", "trial")
            .build();
        h.registry.register_or_replace(Arc::new(small));
        let send_ctx = |req_id: &str| {
            let sets = h.copies.sets((0, true), MODEL);
            let mut slot = None;
            h.copies
                .send(sets, (0, 0), (64, None), &h.policies, &mut slot, || {
                    Some(RequestCopy {
                        model: MODEL.to_owned(),
                        edit: 0,
                        route: "",
                        headers: http::HeaderMap::new(),
                        body: Bytes::new(),
                        grpc: Some(Box::new(GrpcCopy(
                            grpc_req(req_id, true),
                            wire_of(RuntimeType::TokenSpeed),
                            false,
                            ContextRequirements::of_counts(12_000, 64),
                            Some(Duration::from_secs(10)),
                        ))),
                        routing: Arc::new(RoutingDerivatives::default()),
                        rid: None,
                        stated: Stated::nothing(),
                        is_stream: true,
                        hides_first_token: false,
                        samples: 1,
                        logged_id: None,
                    })
                });
            if let Some(m) = slot {
                m.finish(("ok", None));
            }
        };
        send_ctx("req-ctx-too-small");
        until("oversized copy shed on 8K worker", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(
            trial.started.load(Ordering::SeqCst),
            0,
            "8K context_length worker must not receive 12K-token gRPC copy"
        );

        let big = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", h.trial_port))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL).with_context_length(32_768))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .label("lane", "trial")
            .build();
        h.registry.register_or_replace(Arc::new(big));
        send_ctx("req-ctx-fits");
        until("12K copy accepted by 32K worker", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(dropped(&page), [dropped_as("no_worker", 1)]);
}

#[test]
fn grpc_copy_cancels_on_shadow_swap_without_breaker_charge() {
    let page = page_of(async {
        let trial = GatedScheduler {
            hold_after_first: true,
            abort_closes_stream: true,
            ..Default::default()
        };
        let h = setup_transport(trial.clone(), None).await;
        let brk = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(one_failure_opens())
            .build();
        let trial_url = brk.url().to_owned();
        h.registry.register_or_replace(Arc::new(brk));
        let trial_w = h.registry.get_by_url(&trial_url).expect("trial worker");
        let _live = start_copy(
            &h,
            grpc_req("req-swap-cancel", true),
            None,
            64,
            Some(Duration::from_secs(30)),
        );
        until("gRPC copy in flight", || {
            trial.first_sent.load(Ordering::SeqCst)
        })
        .await;
        assert_eq!((trial_w.load(), free(h.copies).0), (1, 1023));

        let check_w = Arc::clone(&trial_w);
        let copies = h.copies;
        let swap = copies.swap(None, move || {
            assert_eq!(
                check_w.load(),
                0,
                "running gRPC copy must cancel and release load before apply_live"
            );
            assert_eq!(free(copies).0, 1024);
            Ok(())
        });
        tokio::time::timeout(Duration::from_secs(10), swap)
            .await
            .expect("the swap cancels the copy rather than wait out its 30 s deadline")
            .expect("swap succeeds");
        assert!(trial_w.is_available());
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
}

fn mirror_answer(side: &str, outcome: &str, count: u32) -> String {
    mirror_answer_in((MODEL, ""), side, outcome, count)
}

fn mirror_count(family: &str, side: &str, count: u32) -> String {
    mirror_count_in((MODEL, ""), family, side, count)
}

fn mirror_sum(page: &str, family: &str, side: &str) -> f64 {
    let labels = mirror_labels((MODEL, ""), side);
    let prefix = format!("{family}_sum{{{labels}}} ");
    page.lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .expect("histogram sum row")
        .parse()
        .expect("f64 sum")
}

fn ts_frame(response: Option<ts::generate_response::Response>) -> ts::GenerateResponse {
    ts::GenerateResponse {
        request_id: "scripted".to_owned(),
        response,
    }
}

#[test]
fn grpc_copy_records_streaming_ttft_duration_and_failure_comparisons() {
    use ts::generate_response::Response as GenResp;
    const HELD: Duration = Duration::from_millis(150);
    const GAP: Duration = Duration::from_millis(100);

    let assert_clean_stream = |page: &str| {
        assert!(dropped(page).is_empty(), "{page}");
        assert_eq!(
            mirror_rows(page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "ok", 1),
                mirror_answer("shadow", "ok", 1)
            ]
        );
        assert_eq!(
            mirror_rows(page, "smg_mirror_first_token_seconds_count{"),
            [
                mirror_count("smg_mirror_first_token_seconds", "live", 1),
                mirror_count("smg_mirror_first_token_seconds", "shadow", 1),
            ]
        );
        assert_eq!(
            mirror_rows(page, "smg_mirror_duration_seconds_count{"),
            [
                mirror_count("smg_mirror_duration_seconds", "live", 1),
                mirror_count("smg_mirror_duration_seconds", "shadow", 1),
            ]
        );
    };

    // 1a. Control frame and empty chunk before a held token chunk must not stamp shadow TTFT.
    let page = page_of(async {
        let arrived = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let frames = vec![
            ts_frame(None),
            ts_frame(Some(GenResp::Chunk(ts::GenerateStreamChunk {
                token_ids: vec![],
                prompt_tokens: 4,
                completion_tokens: 0,
                ..Default::default()
            }))),
            ts_frame(Some(GenResp::Chunk(ts::GenerateStreamChunk {
                token_ids: vec![42],
                prompt_tokens: 4,
                completion_tokens: 1,
                ..Default::default()
            }))),
            ts_frame(Some(GenResp::Complete(ts::GenerateComplete {
                output_ids: vec![42],
                finish_reason: "stop".to_owned(),
                prompt_tokens: 4,
                completion_tokens: 1,
                ..Default::default()
            }))),
        ];
        let trial = GatedScheduler {
            scripted_frames: Some(frames),
            pause_after: Some((1, Arc::clone(&arrived), Arc::clone(&release))),
            ..Default::default()
        };
        let h = setup_transport(trial, None).await;
        let w = half_open_trial(&h);
        let mirror = start_copy_opts(
            &h,
            grpc_req("req-stream-skip-non-token", true),
            (None, 64),
            false,
            Some(Duration::from_secs(10)),
        )
        .expect("live mirror");
        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .expect("empty chunk sent");
        until("leading control frame consumed by copy", || {
            w.circuit_breaker_state() == CircuitState::Closed
        })
        .await;
        mirror.finish((
            "ok",
            Some((Some(Duration::from_millis(12)), Duration::from_millis(45))),
        ));
        tokio::time::sleep(HELD).await;
        release.notify_one();
        until("streamed copy settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert_clean_stream(&page);
    let shadow_ttft = mirror_sum(&page, "smg_mirror_first_token_seconds", "shadow");
    let shadow_dur = mirror_sum(&page, "smg_mirror_duration_seconds", "shadow");
    assert!(
        shadow_ttft >= HELD.as_secs_f64(),
        "shadow ttft {shadow_ttft} must skip the control frame and the empty chunk"
    );
    assert!(
        shadow_dur >= shadow_ttft,
        "shadow duration {shadow_dur} must include wait for first token ({shadow_ttft})"
    );

    // 1b. Confirm token-chunk consumption before sleeping GAP, then release Complete so a reader
    //     stall cannot collapse `shadow_dur - shadow_ttft`; also proves live finish never cuts copy.
    let page = page_of(async {
        let arrived = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let trial = GatedScheduler {
            pause_after: Some((0, Arc::clone(&arrived), Arc::clone(&release))),
            ..Default::default()
        };
        let h = setup_transport(trial, None).await;
        let w = half_open_trial(&h);
        let mirror = start_copy_opts(
            &h,
            grpc_req("req-stream-ok", true),
            (None, 64),
            false,
            Some(Duration::from_secs(10)),
        )
        .expect("live mirror");
        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .expect("token chunk sent");
        until("token chunk consumed by copy", || {
            w.circuit_breaker_state() == CircuitState::Closed
        })
        .await;
        mirror.finish((
            "ok",
            Some((Some(Duration::from_millis(12)), Duration::from_millis(45))),
        ));
        assert_eq!(
            free(h.copies).0,
            1023,
            "normal live finish must not cut copy"
        );
        tokio::time::sleep(GAP).await;
        release.notify_one();
        until("streamed copy settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert_clean_stream(&page);
    let shadow_ttft = mirror_sum(&page, "smg_mirror_first_token_seconds", "shadow");
    let shadow_dur = mirror_sum(&page, "smg_mirror_duration_seconds", "shadow");
    assert!(
        shadow_dur - shadow_ttft >= GAP.as_secs_f64() / 2.0,
        "shadow ttft {shadow_ttft} must be the first token's, not the last (duration {shadow_dur})"
    );

    // 2. Streaming with zero output tokens or hides_first_token omits shadow TTFT but keeps duration.
    for (label, hides, frames) in [
        (
            "zero-tokens",
            false,
            Some(vec![
                ts_frame(None),
                ts_frame(Some(GenResp::Chunk(ts::GenerateStreamChunk {
                    token_ids: vec![],
                    ..Default::default()
                }))),
                ts_frame(Some(GenResp::Complete(ts::GenerateComplete {
                    finish_reason: "stop".to_owned(),
                    completion_tokens: 0,
                    ..Default::default()
                }))),
            ]),
        ),
        ("hides-ttft", true, None),
    ] {
        let page = page_of(async {
            let trial = GatedScheduler {
                scripted_frames: frames,
                ..Default::default()
            };
            let h = setup_transport(trial, None).await;
            let mirror = start_copy_opts(
                &h,
                grpc_req(label, true),
                (None, 64),
                hides,
                Some(Duration::from_secs(10)),
            )
            .expect("live mirror");
            mirror.finish(("ok", Some((None, Duration::from_millis(20)))));
            until("no-ttft copy settled", || {
                free(h.copies) == (1024, 64 << 20)
            })
            .await;
        });
        assert!(dropped(&page).is_empty(), "{label}: {page}");
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "ok", 1),
                mirror_answer("shadow", "ok", 1)
            ],
            "{label}"
        );
        assert!(
            mirror_rows(&page, "smg_mirror_first_token_seconds_count{").is_empty(),
            "{label}: expected no TTFT: {page}"
        );
        assert_eq!(
            mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
            [
                mirror_count("smg_mirror_duration_seconds", "live", 1),
                mirror_count("smg_mirror_duration_seconds", "shadow", 1),
            ],
            "{label}"
        );
    }

    // 3. Streamed failures (mid-stream status after chunk 0, error Complete, timeout, abort Complete)
    //    record shadow outcome="error" with no shadow TTFT or duration.
    let abort_frames = vec![ts_frame(Some(GenResp::Complete(ts::GenerateComplete {
        output_ids: vec![42],
        finish_reason: "abort".to_owned(),
        completion_tokens: 1,
        ..Default::default()
    })))];
    for (label, trial, timeout, expect_drop) in [
        (
            "mid-stream",
            GatedScheduler {
                fail_mid_stream: true,
                ..Default::default()
            },
            Some(Duration::from_secs(10)),
            Some("send_failed"),
        ),
        (
            "error-complete",
            GatedScheduler {
                error_complete: true,
                ..Default::default()
            },
            Some(Duration::from_secs(10)),
            Some("send_failed"),
        ),
        (
            "timeout",
            GatedScheduler {
                hold_after_first: true,
                abort_closes_stream: true,
                ..Default::default()
            },
            Some(Duration::from_millis(80)),
            Some("send_failed"),
        ),
        (
            "abort-complete",
            GatedScheduler {
                scripted_frames: Some(abort_frames),
                ..Default::default()
            },
            Some(Duration::from_secs(10)),
            None,
        ),
    ] {
        let page = page_of(async {
            let h = setup_transport(trial, None).await;
            let mirror =
                start_copy(&h, grpc_req(label, true), None, 64, timeout).expect("live mirror");
            mirror.finish((
                "ok",
                Some((Some(Duration::from_millis(5)), Duration::from_millis(20))),
            ));
            until("failed streamed copy settled", || {
                free(h.copies) == (1024, 64 << 20)
            })
            .await;
        });
        let expected_drops: Vec<String> =
            expect_drop.into_iter().map(|r| dropped_as(r, 1)).collect();
        assert_eq!(dropped(&page), expected_drops, "{label}: {page}");
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "ok", 1),
                mirror_answer("shadow", "error", 1),
            ],
            "{label}: {page}"
        );
        assert_eq!(
            mirror_rows(&page, "smg_mirror_first_token_seconds_count{"),
            [mirror_count("smg_mirror_first_token_seconds", "live", 1)],
            "{label}: shadow failure must omit TTFT: {page}"
        );
        assert_eq!(
            mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
            [mirror_count("smg_mirror_duration_seconds", "live", 1)],
            "{label}: shadow failure must omit duration: {page}"
        );
    }
}

#[test]
fn grpc_copy_records_non_streaming_duration_failures_and_disagreement() {
    use smg_worker::labels::SHADOW_LABEL;
    use ts::generate_response::Response as GenResp;

    use crate::routers::common::copies::tests::free_of;

    // 1. Clean non-streaming copy records ok + duration on both sides and zero TTFT.
    let page = page_of(async {
        let h = setup_transport(GatedScheduler::default(), None).await;
        let mirror = start_copy(
            &h,
            grpc_req("req-coll-ok", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        )
        .expect("live mirror");
        mirror.finish(("ok", Some((None, Duration::from_millis(30)))));
        until("collected copy settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "ok", 1)
        ]
    );
    assert!(
        mirror_rows(&page, "smg_mirror_first_token_seconds_count{").is_empty(),
        "non-streaming gRPC copy must not record TTFT: {page}"
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [
            mirror_count("smg_mirror_duration_seconds", "live", 1),
            mirror_count("smg_mirror_duration_seconds", "shadow", 1),
        ]
    );

    // 2. Non-streaming dial failure (closed port), error Complete, empty EOF and a lone Chunk (no
    //    Complete) record shadow outcome="error" with no shadow duration.
    let page = page_of(async {
        let h = setup_transport(GatedScheduler::default(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let closed_port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            listener.local_addr().expect("addr").port()
        };
        reg(&h.registry, closed_port, RuntimeType::TokenSpeed, "trial");
        let mirror = start_copy(
            &h,
            grpc_req("req-coll-dial", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        )
        .expect("live mirror");
        mirror.finish(("ok", Some((None, Duration::from_millis(15)))));
        until("dial failure settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "error", 1),
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [mirror_count("smg_mirror_duration_seconds", "live", 1)]
    );

    for (label, trial, expect_drop) in [
        (
            "coll-error-complete",
            GatedScheduler {
                error_complete: true,
                ..Default::default()
            },
            Some("send_failed"),
        ),
        (
            "coll-empty-eof",
            GatedScheduler {
                empty_stream: true,
                ..Default::default()
            },
            None,
        ),
        (
            "coll-chunk-only",
            GatedScheduler {
                scripted_frames: Some(vec![ts_frame(Some(GenResp::Chunk(
                    ts::GenerateStreamChunk {
                        token_ids: vec![42],
                        completion_tokens: 1,
                        ..Default::default()
                    },
                )))]),
                ..Default::default()
            },
            None,
        ),
    ] {
        let page = page_of(async {
            let h = setup_transport(trial, None).await;
            let mirror = start_copy(
                &h,
                grpc_req(label, false),
                None,
                64,
                Some(Duration::from_secs(10)),
            )
            .expect("live mirror");
            mirror.finish(("ok", Some((None, Duration::from_millis(15)))));
            until("coll failure settled", || {
                free(h.copies) == (1024, 64 << 20)
            })
            .await;
        });
        let expected_drops: Vec<String> =
            expect_drop.into_iter().map(|r| dropped_as(r, 1)).collect();
        assert_eq!(dropped(&page), expected_drops, "{label}: {page}");
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "ok", 1),
                mirror_answer("shadow", "error", 1),
            ],
            "{label}: {page}"
        );
        assert!(mirror_rows(&page, "smg_mirror_first_token_seconds_count{").is_empty());
        assert_eq!(
            mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
            [mirror_count("smg_mirror_duration_seconds", "live", 1)],
            "{label}: {page}"
        );
    }

    // 3. Live error while gRPC copy succeeds (both streamed and non-streamed).
    for streamed in [true, false] {
        let page = page_of(async {
            let h = setup_transport(GatedScheduler::default(), None).await;
            let mirror = start_copy(
                &h,
                grpc_req("req-live-err", streamed),
                None,
                64,
                Some(Duration::from_secs(10)),
            )
            .expect("live mirror");
            mirror.finish(("error", None));
            until("disagreement copy settled", || {
                free(h.copies) == (1024, 64 << 20)
            })
            .await;
        });
        assert!(dropped(&page).is_empty(), "{page}");
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "error", 1),
                mirror_answer("shadow", "ok", 1),
            ]
        );
        assert_eq!(
            mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
            [mirror_count("smg_mirror_duration_seconds", "shadow", 1)]
        );
        let expected_ttft = if streamed {
            vec![mirror_count("smg_mirror_first_token_seconds", "shadow", 1)]
        } else {
            vec![]
        };
        assert_eq!(
            mirror_rows(&page, "smg_mirror_first_token_seconds_count{"),
            expected_ttft
        );
    }

    // 4. Named shadow set carries set="canary" on both sides and timing histograms.
    let page = page_of(async {
        let registry = Arc::new(WorkerRegistry::new());
        let live_port = spawn_stub(GatedScheduler::default()).await;
        let trial_port = spawn_stub(GatedScheduler::default()).await;
        reg(&registry, live_port, RuntimeType::TokenSpeed, "live");
        let canary = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{trial_port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .label(SHADOW_LABEL, "canary")
            .build();
        registry.register_or_replace(Arc::new(canary));
        let doc: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [{
                "profile": "p",
                "shadow": { "percent": 100 }
            }]
        }))
        .expect("named shadow spec");
        let stages = StageRegistry::builtin().holding_labels().sending_copies();
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid");
        let members = Arc::clone(&registry) as Arc<dyn Members>;
        let (engine, task) = InProcess::start(spec, WorkerData::of(members, None, None));
        #[expect(clippy::disallowed_methods, reason = "test engine ends with runtime")]
        tokio::spawn(task);
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        policies.set_engine(engine);
        let copied = doc.for_copies().expect("copies doc");
        let c = Copies::of(
            copied,
            Box::new(move |d| AppliedSpec::validate_in(d, &stages, &[]).map_err(|e| e.to_string())),
            Arc::clone(&registry),
            None,
            None,
        );
        let copies = *policies.copies.get_or_init(|| Box::leak(Box::new(c)));
        let sets = copies.sets((0, false), MODEL);
        let mut slot = None;
        let req = grpc_req("req-named", true);
        copies.send(sets, (0, 0), (64, None), &policies, &mut slot, || {
            Some(grpc_copy(&req, None, false, Some(Duration::from_secs(10))))
        });
        slot.expect("mirror").finish((
            "ok",
            Some((Some(Duration::from_millis(5)), Duration::from_millis(15))),
        ));
        until("named set copy settled", || {
            free_of(copies, "canary") == (1024, 64 << 20)
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");
    let canary = (MODEL, "canary");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer_in(canary, "live", "ok", 1),
            mirror_answer_in(canary, "shadow", "ok", 1),
        ]
    );
    let ttft = "smg_mirror_first_token_seconds";
    assert_eq!(
        mirror_rows(&page, "smg_mirror_first_token_seconds_count{"),
        [
            mirror_count_in(canary, ttft, "live", 1),
            mirror_count_in(canary, ttft, "shadow", 1),
        ]
    );
}

#[test]
fn grpc_copy_client_disconnect_and_worker_replacement_metrics() {
    // 1. Pre-dispatch client disconnect emits neither comparison metrics nor drop reasons.
    let page = page_of(async {
        let h = setup_transport(GatedScheduler::default(), None).await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let closed_port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            listener.local_addr().expect("addr").port()
        };
        let dead = worker_builder(closed_port, RuntimeType::TokenSpeed, "trial")
            .circuit_breaker_config(one_failure_opens())
            .build();
        let closed_url = dead.url().to_owned();
        h.registry.register_or_replace(Arc::new(dead));
        let mirror = start_copy(
            &h,
            grpc_req("req-pre-cut", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        drop(mirror);
        until("pre-dispatch cut settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert!(h
            .registry
            .get_by_url(&closed_url)
            .expect("w")
            .is_available());
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert!(
        mirror_rows(&page, "smg_mirror_answers_total{").is_empty(),
        "{page}"
    );
    assert!(mirror_rows(&page, "smg_mirror_first_token_seconds_count{").is_empty());
    assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());

    // 2. Mid-stream client disconnect aborts the trial RPC and records cut on both sides with no times.
    let page = page_of(async {
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let arrived = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let trial = GatedScheduler {
            abort_closes_stream: true,
            aborted_request_ids: Arc::clone(&aborted),
            pause_after: Some((0, Arc::clone(&arrived), Arc::clone(&release))),
            ..Default::default()
        };
        let h = setup_transport(trial, None).await;
        let w = half_open_trial(&h);
        let mirror = start_copy(
            &h,
            grpc_req("req-mid-cut", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .expect("frame 0 sent");
        until("frame 0 received on AbortOnDropStream", || {
            w.circuit_breaker_state() == CircuitState::Closed
        })
        .await;
        drop(mirror);
        until("mid-stream cut settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        until("abort rpc delivered", || {
            !aborted.lock().unwrap().is_empty()
        })
        .await;
        assert_eq!(w.circuit_breaker_state(), CircuitState::Closed);
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "cut", 1),
            mirror_answer("shadow", "cut", 1),
        ]
    );
    assert!(mirror_rows(&page, "smg_mirror_first_token_seconds_count{").is_empty());
    assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());

    // 3. Fast copy that finishes before the live client disconnects still records cut on both sides.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_transport(trial.clone(), None).await;
        let mirror = start_copy(
            &h,
            grpc_req("req-fast-cut", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        );
        until("fast copy finished", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        drop(mirror);
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "cut", 1),
            mirror_answer("shadow", "cut", 1),
        ]
    );
    assert!(mirror_rows(&page, "smg_mirror_first_token_seconds_count{").is_empty());
    assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());

    // 4. Pre-dispatch worker_changed (relabel during placed.ahead) skips comparison completely.
    #[derive(Debug)]
    struct RelabelOnAhead {
        registry: Arc<WorkerRegistry>,
        port: u16,
    }
    impl WorkerLoadObserver for RelabelOnAhead {
        fn on_load_incremented(&self) {
            reg(&self.registry, self.port, RuntimeType::TokenSpeed, "live");
        }
        fn on_load_decremented(&self) {}
    }
    let page = page_of(async {
        let h = setup_transport(GatedScheduler::default(), None).await;
        let trial_url = format!("grpc://127.0.0.1:{}", h.trial_port);
        let tw = h.registry.get_by_url(&trial_url).expect("trial");
        let _guard = tw
            .runtime_state()
            .expect("runtime")
            .register_load_observer(Arc::new(RelabelOnAhead {
                registry: Arc::clone(&h.registry),
                port: h.trial_port,
            }));
        let mirror = start_copy(
            &h,
            grpc_req("req-relabel-pre", false),
            None,
            64,
            Some(Duration::from_secs(10)),
        )
        .expect("live mirror");
        mirror.finish(("ok", Some((None, Duration::from_millis(10)))));
        until("pre-dispatch worker_changed settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
    assert!(
        mirror_rows(&page, "smg_mirror_answers_total{").is_empty(),
        "pre-dispatch worker_changed must skip comparison: {page}"
    );
    assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());

    // 5. Post-dispatch worker_changed (completion-time with_current_worker rejection) never records
    //    the stale worker's outcome or timings on shadow; matches HTTP (live ok, shadow cut + drop).
    let page = page_of(async {
        let arrived = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let trial = GatedScheduler {
            pause_after: Some((0, Arc::clone(&arrived), Arc::clone(&release))),
            ..Default::default()
        };
        let h = setup_transport(trial, None).await;
        let w = half_open_trial(&h);
        let mirror = start_copy(
            &h,
            grpc_req("req-relabel-post", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        )
        .expect("live mirror");
        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .expect("frame 0 sent");
        until("frame 0 consumed before relabel", || {
            w.circuit_breaker_state() == CircuitState::Closed
        })
        .await;
        let replacement = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "live")
            .circuit_breaker_config(one_failure_opens())
            .build();
        h.registry.register_or_replace(Arc::new(replacement));
        mirror.finish((
            "ok",
            Some((Some(Duration::from_millis(5)), Duration::from_millis(20))),
        ));
        release.notify_one();
        until("post-dispatch worker_changed settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert!(h.registry.get_by_url(w.url()).expect("w").is_available());
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "cut", 1),
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_first_token_seconds_count{"),
        [mirror_count("smg_mirror_first_token_seconds", "live", 1)]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [mirror_count("smg_mirror_duration_seconds", "live", 1)]
    );

    // 6. Pre-transport drop (other_engine) skips comparison completely.
    let page = page_of(async {
        let h = setup_transport(GatedScheduler::default(), None).await;
        reg(&h.registry, h.trial_port, RuntimeType::Vllm, "trial");
        let mirror = start_copy(
            &h,
            grpc_req("req-other-eng", true),
            None,
            64,
            Some(Duration::from_secs(10)),
        )
        .expect("live mirror");
        mirror.finish((
            "ok",
            Some((Some(Duration::from_millis(5)), Duration::from_millis(20))),
        ));
        until("other_engine dropped", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(dropped(&page), [dropped_as("other_engine", 1)]);
    assert!(
        mirror_rows(&page, "smg_mirror_answers_total{").is_empty(),
        "{page}"
    );
}

struct PipelineHarness {
    registry: Arc<WorkerRegistry>,
    deps: PipelineDeps,
    comps: Arc<SharedComponents>,
    copies: &'static Copies,
    live_port: u16,
    trial_port: u16,
}

async fn setup_pipeline(
    live: GatedScheduler,
    trial: GatedScheduler,
    timeout: Duration,
) -> PipelineHarness {
    let registry = Arc::new(WorkerRegistry::new());
    let (live_port, trial_port) = (spawn_stub(live).await, spawn_stub(trial).await);
    reg(&registry, live_port, RuntimeType::TokenSpeed, "live");
    reg(&registry, trial_port, RuntimeType::TokenSpeed, "trial");
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "view": { "labels": ["lane=live", "lane=trial"] },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "bindings": [{
            "labels": ["lane=live"],
            "profile": "p",
            "shadow": { "labels": ["lane=trial"], "percent": 100 }
        }]
    }))
    .expect("shadow spec");
    let stages = StageRegistry::builtin().holding_labels().sending_copies();
    let copy_stages = StageRegistry::builtin().holding_labels().sending_copies();
    let spec = |d| AppliedSpec::validate_in(d, &stages, &[]).expect("valid");
    let members = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, task) = InProcess::start(spec(&doc), WorkerData::of(members, None, None));
    #[expect(clippy::disallowed_methods, reason = "test engine ends with runtime")]
    tokio::spawn(task);
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    policies.set_engine(engine);
    let copied = doc.for_copies().expect("copies doc");
    let c = Copies::of(
        copied,
        Box::new(move |d| {
            AppliedSpec::validate_in(d, &copy_stages, &[]).map_err(|e| e.to_string())
        }),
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
    PipelineHarness {
        registry,
        deps,
        comps,
        copies,
        live_port,
        trial_port,
    }
}

async fn generate_as(
    h: &PipelineHarness,
    model_id: &str,
    body: Value,
    tenant: Option<TenantRequestMeta>,
    retry: Option<&RetryConfig>,
) -> http::StatusCode {
    let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("gen");
    let req: Arc<GenerateRequest> = Arc::new(serde_json::from_value(body).expect("gen"));
    p.execute_generate(
        req,
        None,
        model_id.into(),
        Arc::clone(&h.comps),
        tenant,
        None,
        retry,
    )
    .await
    .status()
}

async fn chat_via(h: &PipelineHarness, body: Value) -> http::StatusCode {
    let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("chat");
    let req: Arc<ChatCompletionRequest> = Arc::new(serde_json::from_value(body).expect("chat"));
    let model = req.model.clone();
    let prov = ProviderProfile::for_model(&model);
    p.execute_chat(
        req,
        None,
        None,
        model,
        prov,
        Arc::clone(&h.comps),
        None,
        None,
        None,
    )
    .await
    .status()
}

async fn completion_via(h: &PipelineHarness, body: Value) -> http::StatusCode {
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

#[test]
fn grpc_generate_copies_plain_and_streamed_without_delaying_live() {
    use http_body_util::BodyExt as _;

    let page = page_of(async {
        let gate = Arc::new(AtomicBool::new(false));
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let (live, trial) = (
            GatedScheduler::default(),
            GatedScheduler {
                gate_after_first: Some(Arc::clone(&gate)),
                aborted_request_ids: Arc::clone(&aborted),
                ..Default::default()
            },
        );
        let h = setup_pipeline(live.clone(), trial.clone(), Duration::from_secs(10)).await;
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "text": "hello", "sampling_params": { "max_new_tokens": 4 } }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        // Drain the streaming /generate response body to EOF so MirrorBody::poll_frame finishes
        // cleanly without cutting the in-flight copy.
        let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("gen");
        let stream_req: Arc<GenerateRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL,
                "text": "hello",
                "stream": true,
                "sampling_params": { "max_new_tokens": 4 }
            }))
            .expect("stream gen req"),
        );
        let resp = p
            .execute_generate(
                stream_req,
                None,
                MODEL.into(),
                Arc::clone(&h.comps),
                None,
                None,
                None,
            )
            .await;
        assert_eq!(resp.status(), http::StatusCode::OK);
        let collected = resp
            .into_body()
            .collect()
            .await
            .expect("drain streaming /generate response to EOF")
            .to_bytes();
        assert!(!collected.is_empty());

        assert_eq!(live.started.load(Ordering::SeqCst), 2);
        until("both copies reached trial while gated", || {
            trial.started.load(Ordering::SeqCst) == 2
        })
        .await;
        assert_eq!(
            free(h.copies).0,
            1022,
            "both collected and streamed copies must stay in flight after live ends (not cut)"
        );
        assert!(
            aborted.lock().unwrap().is_empty(),
            "neither copy may be aborted when live finishes normally"
        );
        gate.store(true, Ordering::SeqCst);
        until("both copies finished", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert!(
            aborted.lock().unwrap().is_empty(),
            "copies must finish cleanly without abort"
        );
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 2),
            mirror_answer("shadow", "ok", 2),
        ],
        "{page}"
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_first_token_seconds_count{"),
        [mirror_count("smg_mirror_first_token_seconds", "shadow", 1)],
        "{page}"
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [mirror_count("smg_mirror_duration_seconds", "shadow", 2)],
        "{page}"
    );

    // Post-ingress live failure (after copy_grpc started) still lets the in-flight copy finish
    // normally without cutting or aborting it.
    let page = page_of(async {
        let gate = Arc::new(AtomicBool::new(false));
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let live = GatedScheduler {
            fail_internal: true,
            ..Default::default()
        };
        let trial = GatedScheduler {
            gate_after_first: Some(Arc::clone(&gate)),
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        };
        let h = setup_pipeline(live.clone(), trial.clone(), Duration::from_secs(10)).await;
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "text": "hello" }),
                None,
                None,
            )
            .await,
            http::StatusCode::INTERNAL_SERVER_ERROR
        );
        until("copy running on trial despite live 500", || {
            trial.started.load(Ordering::SeqCst) == 1
        })
        .await;
        assert_eq!(
            free(h.copies).0,
            1023,
            "post-ingress live error must finish LiveMirror rather than cutting copy"
        );
        assert!(aborted.lock().unwrap().is_empty());
        gate.store(true, Ordering::SeqCst);
        until("copy finished after live 500", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert!(aborted.lock().unwrap().is_empty());
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "error", 1),
            mirror_answer("shadow", "ok", 1),
        ],
        "{page}"
    );
}

#[test]
fn grpc_generate_model_less_direct_and_igw_count_as_unjudged() {
    use openai_protocol::{generate::GenerateRequest, UNKNOWN_MODEL_ID};

    use crate::{
        app_context::AppContext,
        config::RouterConfig,
        routers::{gateway::Gateway, grpc::router::GrpcRouter, RouterTrait},
        server::ServerConfig,
    };

    let spec_doc = || -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "view": { "labels": ["lane=live", "lane=trial"] },
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [{
                "labels": ["lane=live"],
                "profile": "p",
                "shadow": { "labels": ["lane=trial"], "percent": 100 }
            }]
        }))
        .expect("shadow spec")
    };

    // 1. Direct GrpcRouter::route_generate with no model defaults live to sole model, copies 0.
    let page = page_of(async {
        let (live, trial) = (GatedScheduler::default(), GatedScheduler::default());
        let (lp, tp) = (
            spawn_stub(live.clone()).await,
            spawn_stub(trial.clone()).await,
        );
        let config = RouterConfig {
            grand_central: true,
            connection_mode: ConnectionMode::Grpc,
            policy_spec: Some(spec_doc()),
            ..RouterConfig::default()
        };
        let ctx = Arc::new(
            Box::pin(AppContext::from_config(config, 60, None, None))
                .await
                .expect("app context"),
        );
        let tok = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        ctx.tokenizer_registry
            .load("tok-id", MODEL, "test", || async move { Ok(tok) })
            .await
            .expect("tokenizer");
        reg(&ctx.worker_registry, lp, RuntimeType::TokenSpeed, "live");
        reg(&ctx.worker_registry, tp, RuntimeType::TokenSpeed, "trial");
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("grpc router");
        let req: GenerateRequest =
            serde_json::from_value(json!({ "text": "hello" })).expect("gen req");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let resp = router
            .route_generate(None, &tenant, req, UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(resp.status(), http::StatusCode::OK);
        let copies = ctx.policy_registry.copies.get().expect("copies");
        until("direct model-less settled", || free(copies).0 == 1024).await;
        assert_eq!(live.started.load(Ordering::SeqCst), 1);
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 1)]);

    // 2. IGW Gateway::route_generate with no model resolves sole model for live, copies 0.
    let page = page_of(async {
        let (live, trial) = (GatedScheduler::default(), GatedScheduler::default());
        let (lp, tp) = (
            spawn_stub(live.clone()).await,
            spawn_stub(trial.clone()).await,
        );
        let config = RouterConfig {
            grand_central: true,
            enable_igw: true,
            connection_mode: ConnectionMode::Grpc,
            policy_spec: Some(spec_doc()),
            ..RouterConfig::default()
        };
        let ctx = Arc::new(
            Box::pin(AppContext::from_config(config.clone(), 60, None, None))
                .await
                .expect("app context"),
        );
        let tok = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        ctx.tokenizer_registry
            .load("tok-id", MODEL, "test", || async move { Ok(tok) })
            .await
            .expect("tokenizer");
        reg(&ctx.worker_registry, lp, RuntimeType::TokenSpeed, "live");
        reg(&ctx.worker_registry, tp, RuntimeType::TokenSpeed, "trial");
        let gateway = Box::pin(Gateway::from_config(&ServerConfig::minimal(config), &ctx))
            .await
            .expect("igw gateway");
        let req: GenerateRequest =
            serde_json::from_value(json!({ "text": "hello" })).expect("gen req");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let resp = gateway
            .route_generate(None, &tenant, req, UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(resp.status(), http::StatusCode::OK);
        let copies = ctx.policy_registry.copies.get().expect("copies");
        until("igw model-less settled", || free(copies).0 == 1024).await;
        assert_eq!(live.started.load(Ordering::SeqCst), 1);
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 1)]);

    // 3. Resolved unknown model_id counts as unjudged.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_pipeline(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let tok = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        h.comps
            .tokenizer_registry
            .load(
                "unk-tok",
                UNKNOWN_MODEL_ID,
                "test",
                || async move { Ok(tok) },
            )
            .await
            .expect("unk tokenizer");
        let live_w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", h.live_port))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(UNKNOWN_MODEL_ID))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .label("lane", "live")
            .build();
        h.registry.register_or_replace(Arc::new(live_w));
        assert_eq!(
            generate_as(
                &h,
                UNKNOWN_MODEL_ID,
                json!({ "model": MODEL, "text": "hello" }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        until("resolved unknown settled", || free(h.copies).0 == 1024).await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 1)]);
}

#[test]
fn grpc_generate_excludes_unjudged_sglang_stops_partitions_defaults_and_other_routes() {
    use smg_grpc_client::{
        common_proto,
        sglang_proto::{
            self as sg,
            sglang_scheduler_server::{SglangScheduler, SglangSchedulerServer},
        },
    };
    use smg_worker::{
        identity::sampling_defaults::DEFAULT_SAMPLING_PARAMS_LABEL,
        labels::CACHE_PARTITION_FIELDS_LABEL,
    };

    #[derive(Clone, Default)]
    struct SglangStub {
        started: Arc<AtomicUsize>,
    }

    type SgStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

    #[tonic::async_trait]
    impl SglangScheduler for SglangStub {
        type GenerateStream = SgStream<sg::GenerateResponse>;
        type GetTokenizerStream = SgStream<common_proto::GetTokenizerChunk>;
        type SubscribeKvEventsStream = SgStream<common_proto::KvEventBatch>;

        async fn generate(
            &self,
            request: TonicRequest<sg::GenerateRequest>,
        ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
            let request = request.into_inner();
            self.started.fetch_add(1, Ordering::SeqCst);
            let complete = sg::GenerateComplete {
                output_ids: vec![1],
                prompt_tokens: 1,
                completion_tokens: 1,
                finish_reason: "stop".to_string(),
                ..Default::default()
            };
            let reply = sg::GenerateResponse {
                media_identity: None,
                request_id: request.request_id,
                prepared_input: Vec::new(),
                response: Some(sg::generate_response::Response::Complete(complete)),
            };
            Ok(TonicResponse::new(Box::pin(futures::stream::iter([Ok(
                reply,
            )]))))
        }
        async fn embed(
            &self,
            _: TonicRequest<sg::EmbedRequest>,
        ) -> Result<TonicResponse<sg::EmbedResponse>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn health_check(
            &self,
            _: TonicRequest<sg::HealthCheckRequest>,
        ) -> Result<TonicResponse<sg::HealthCheckResponse>, Status> {
            Ok(TonicResponse::new(sg::HealthCheckResponse::default()))
        }
        async fn abort(
            &self,
            _: TonicRequest<sg::AbortRequest>,
        ) -> Result<TonicResponse<sg::AbortResponse>, Status> {
            Ok(TonicResponse::new(sg::AbortResponse {
                success: true,
                ..Default::default()
            }))
        }
        async fn get_model_info(
            &self,
            _: TonicRequest<sg::GetModelInfoRequest>,
        ) -> Result<TonicResponse<sg::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn get_server_info(
            &self,
            _: TonicRequest<sg::GetServerInfoRequest>,
        ) -> Result<TonicResponse<sg::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn get_loads(
            &self,
            _: TonicRequest<sg::GetLoadsRequest>,
        ) -> Result<TonicResponse<sg::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn flush_cache(
            &self,
            _: TonicRequest<common_proto::FlushCacheRequest>,
        ) -> Result<TonicResponse<common_proto::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn start_profile(
            &self,
            _: TonicRequest<common_proto::StartProfileRequest>,
        ) -> Result<TonicResponse<common_proto::ProfileResponse>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn stop_profile(
            &self,
            _: TonicRequest<common_proto::StopProfileRequest>,
        ) -> Result<TonicResponse<common_proto::ProfileResponse>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn get_tokenizer(
            &self,
            _: TonicRequest<common_proto::GetTokenizerRequest>,
        ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn subscribe_kv_events(
            &self,
            _: TonicRequest<common_proto::SubscribeKvEventsRequest>,
        ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn load_lo_ra_adapter(
            &self,
            _: TonicRequest<sg::LoadLoRaAdapterRequest>,
        ) -> Result<TonicResponse<sg::LoadLoRaAdapterResponse>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn unload_lo_ra_adapter(
            &self,
            _: TonicRequest<sg::UnloadLoRaAdapterRequest>,
        ) -> Result<TonicResponse<sg::UnloadLoRaAdapterResponse>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
        async fn list_loaded_lo_ra_adapters(
            &self,
            _: TonicRequest<sg::ListLoadedLoRaAdaptersRequest>,
        ) -> Result<TonicResponse<sg::ListLoadedLoRaAdaptersResponse>, Status> {
            Err(Status::unimplemented("sglang stub"))
        }
    }

    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_pipeline(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        assert_eq!(
            chat_via(
                &h,
                json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4 })
            )
            .await,
            http::StatusCode::OK
        );
        assert_eq!(
            completion_via(
                &h,
                json!({ "model": MODEL, "prompt": "hi", "max_tokens": 4 })
            )
            .await,
            http::StatusCode::OK
        );
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "text": "hi", "mystery_field": 1 }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        until("all excluded requests settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 3)]);

    #[cfg(feature = "gateway-api")]
    {
        use smg_worker::{
            inference_pool::INFERENCE_POOL_DISCOVERY_PROVIDER,
            labels::{DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_LABEL},
        };

        use crate::routers::inference_pool::InferencePoolScope;

        let page = page_of(async {
            let (live, trial) = (GatedScheduler::default(), GatedScheduler::default());
            let h = setup_pipeline(live.clone(), trial.clone(), Duration::from_secs(10)).await;
            let pool_key = InferencePoolKey::new("ml", "pool").expect("pool");
            let live_pool = worker_builder(h.live_port, RuntimeType::TokenSpeed, "live")
                .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
                .label(INFERENCE_POOL_LABEL, "ml/pool")
                .build();
            h.registry.register_or_replace(Arc::new(live_pool));
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"))
                .with_extension(Arc::new(InferencePoolScope::new(pool_key, None)));
            assert_eq!(
                generate_as(
                    &h,
                    MODEL,
                    json!({ "model": MODEL, "text": "hi" }),
                    Some(tenant),
                    None,
                )
                .await,
                http::StatusCode::OK
            );
            until("pool excluded settled", || {
                free(h.copies) == (1024, 64 << 20)
            })
            .await;
            assert_eq!(trial.started.load(Ordering::SeqCst), 0);
        });
        assert_eq!(dropped(&page), [dropped_as("inference_pool", 1)]);
    }

    for mark_live in [true, false] {
        let page = page_of(async {
            let trial = GatedScheduler::default();
            let h = setup_pipeline(
                GatedScheduler::default(),
                trial.clone(),
                Duration::from_secs(10),
            )
            .await;
            let (port, lane) = if mark_live {
                (h.live_port, "live")
            } else {
                (h.trial_port, "trial")
            };
            let with_defaults = worker_builder(port, RuntimeType::TokenSpeed, lane)
                .label(DEFAULT_SAMPLING_PARAMS_LABEL, r#"{"temperature":0.5}"#)
                .build();
            h.registry.register_or_replace(Arc::new(with_defaults));
            assert_eq!(
                generate_as(
                    &h,
                    MODEL,
                    json!({ "model": MODEL, "text": "hi" }),
                    None,
                    None,
                )
                .await,
                http::StatusCode::OK
            );
            until("defaults request settled", || {
                free(h.copies) == (1024, 64 << 20)
            })
            .await;
            assert_eq!(trial.started.load(Ordering::SeqCst), 0);
        });
        assert_eq!(dropped(&page), [dropped_as("unjudged", 1)]);
    }

    let page = page_of(async {
        let (live, trial) = (SglangStub::default(), SglangStub::default());
        let lp = serve_on_loopback(
            Server::builder().add_service(SglangSchedulerServer::new(live.clone())),
        )
        .await
        .0
        .port();
        let tp = serve_on_loopback(
            Server::builder().add_service(SglangSchedulerServer::new(trial.clone())),
        )
        .await
        .0
        .port();
        let h = setup_pipeline(
            GatedScheduler::default(),
            GatedScheduler::default(),
            Duration::from_secs(10),
        )
        .await;
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.live_port));
        h.registry
            .remove_by_url(&format!("grpc://127.0.0.1:{}", h.trial_port));
        let live_sg = worker_builder(lp, RuntimeType::Sglang, "live")
            .label(CACHE_PARTITION_FIELDS_LABEL, "cache_salt,extra_key")
            .build();
        h.registry.register_or_replace(Arc::new(live_sg));
        reg(&h.registry, tp, RuntimeType::Sglang, "trial");
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "text": "hello", "sampling_params": { "stop": ["ab"] } }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "text": "hello", "extra_key": "part-a" }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        until("sglang stop and partition settled", || {
            free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(live.started.load(Ordering::SeqCst), 2);
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 2)]);
}

#[test]
fn grpc_generate_reused_rid_and_byte_bounds() {
    use crate::routers::common::copies::tests::hold;

    let page = page_of(async {
        let gate = Arc::new(AtomicBool::new(false));
        let seen_ids = Arc::new(Mutex::new(Vec::new()));
        let trial = GatedScheduler {
            gate_after_first: Some(Arc::clone(&gate)),
            seen_request_ids: Arc::clone(&seen_ids),
            ..Default::default()
        };
        let h = setup_pipeline(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let body = json!({ "model": MODEL, "text": "hi", "rid": "same-rid" });
        assert_eq!(
            generate_as(&h, MODEL, body.clone(), None, None).await,
            http::StatusCode::OK
        );
        until("first copy open", || {
            trial.started.load(Ordering::SeqCst) == 1
        })
        .await;
        assert_eq!(
            generate_as(&h, MODEL, body, None, None).await,
            http::StatusCode::OK
        );
        until("second copy open concurrently", || {
            trial.started.load(Ordering::SeqCst) == 2
        })
        .await;
        gate.store(true, Ordering::SeqCst);
        until("both copies done", || free(h.copies) == (1024, 64 << 20)).await;
        let ids = seen_ids.lock().unwrap().clone();
        assert_eq!(ids.len(), 2);
        assert_ne!(ids[0], ids[1]);
        for id in &ids {
            assert!(id.starts_with("same-rid-"));
        }
    });
    assert!(dropped(&page).is_empty(), "{page}");

    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_pipeline(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let ids = vec![1_u32; 32_768];
        let rid = "a".repeat(64 << 10);
        let full = hold(h.copies, 0, (64 << 20) - (220 << 10));
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "input_ids": ids, "rid": rid }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        drop(full);
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("too_many_bytes", 1)]);

    // Sampling vectors (`stop_token_ids` packs 1 B/id on the wire but occupies 4 B/id as Vec<u32>;
    // `stop` strings own 24 B headers plus text) must be charged against the remaining 64 MiB cap.
    for body in [
        json!({
            "model": MODEL,
            "text": "hi",
            "sampling_params": { "stop_token_ids": vec![1_u32; 32_768] }
        }),
        json!({
            "model": MODEL,
            "text": "hi",
            "sampling_params": { "stop": vec!["x"; 8_192] }
        }),
    ] {
        let page = page_of(async {
            let trial = GatedScheduler::default();
            let h = setup_pipeline(
                GatedScheduler::default(),
                trial.clone(),
                Duration::from_secs(10),
            )
            .await;
            let full = hold(h.copies, 0, (64 << 20) - (100 << 10));
            assert_eq!(
                generate_as(&h, MODEL, body, None, None).await,
                http::StatusCode::OK
            );
            drop(full);
            assert_eq!(trial.started.load(Ordering::SeqCst), 0);
        });
        assert_eq!(dropped(&page), [dropped_as("too_many_bytes", 1)]);
    }
}

#[test]
fn grpc_generate_respects_context_window_retries_presend_and_no_shadow_path() {
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_pipeline(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let live_w = worker_builder(h.live_port, RuntimeType::TokenSpeed, "live")
            .models(vec![ModelCard::new(MODEL).with_context_length(1024)])
            .build();
        let small_trial = worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
            .models(vec![ModelCard::new(MODEL).with_context_length(16)])
            .build();
        h.registry.register_or_replace(Arc::new(live_w));
        h.registry.register_or_replace(Arc::new(small_trial));
        let long_ids = vec![1_u32; 64];
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "input_ids": long_ids }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        until("small trial dropped", || free(h.copies) == (1024, 64 << 20)).await;
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("no_worker", 1)]);

    let page = page_of(async {
        let (live, trial) = (
            GatedScheduler {
                fail_first: true,
                ..Default::default()
            },
            GatedScheduler::default(),
        );
        let h = setup_pipeline(live.clone(), trial.clone(), Duration::from_secs(10)).await;
        let retry = RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..Default::default()
        };
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "text": "hello" }),
                None,
                Some(&retry),
            )
            .await,
            http::StatusCode::OK
        );
        until("single copy finished", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!(live.started.load(Ordering::SeqCst), 2);
        assert_eq!(trial.started.load(Ordering::SeqCst), 1);
    });
    assert!(dropped(&page).is_empty(), "{page}");

    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_pipeline(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let stale_live =
            under_old_tls(worker_builder(h.live_port, RuntimeType::TokenSpeed, "live"));
        h.registry.register_or_replace(Arc::new(stale_live));
        assert_ne!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "text": "hello" }),
                None,
                None
            )
            .await,
            http::StatusCode::OK
        );
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert!(dropped(&page).is_empty(), "{page}");

    let page = page_of(async {
        let registry = Arc::new(WorkerRegistry::new());
        let live = GatedScheduler::default();
        let live_port = spawn_stub(live.clone()).await;
        reg(&registry, live_port, RuntimeType::TokenSpeed, "live");
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        assert!(policies.copies.get().is_none());
        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            policies,
            None,
            None,
            Duration::from_secs(60),
        );
        let comps = components(Arc::clone(&registry)).await;
        let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("gen");
        let req: Arc<GenerateRequest> =
            Arc::new(serde_json::from_value(json!({ "model": MODEL, "text": "hello" })).unwrap());
        assert_eq!(
            p.execute_generate(req, None, MODEL.into(), comps, None, None, None)
                .await
                .status(),
            http::StatusCode::OK
        );
        assert_eq!(live.started.load(Ordering::SeqCst), 1);
    });
    assert!(dropped(&page).is_empty(), "{page}");

    // Dropping a streaming /generate response body before EOF cancels the in-flight shadow copy
    // as a client disconnect without charging the trial worker's breaker.
    let page = page_of(async {
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let live = GatedScheduler {
            hold_after_first: true,
            abort_closes_stream: true,
            ..Default::default()
        };
        let trial = GatedScheduler {
            hold_after_first: true,
            abort_closes_stream: true,
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        };
        let h = setup_pipeline(live.clone(), trial.clone(), Duration::from_secs(10)).await;
        let brk = Arc::new(
            worker_builder(h.trial_port, RuntimeType::TokenSpeed, "trial")
                .circuit_breaker_config(one_failure_opens())
                .build(),
        );
        let trial_url = brk.url().to_owned();
        h.registry
            .register_or_replace(Arc::clone(&brk) as Arc<dyn Worker>);
        let req: Arc<GenerateRequest> = Arc::new(
            serde_json::from_value(json!({ "model": MODEL, "text": "hello", "stream": true }))
                .expect("stream gen req"),
        );
        let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("gen");
        let resp = p
            .execute_generate(
                req,
                None,
                MODEL.into(),
                Arc::clone(&h.comps),
                None,
                None,
                None,
            )
            .await;
        assert_eq!(resp.status(), http::StatusCode::OK);
        use http_body_util::BodyExt as _;
        let mut body = resp.into_body();
        assert!(
            body.frame().await.is_some(),
            "read first live SSE frame before client disconnects mid-stream"
        );
        until("shadow stream received first frame", || {
            brk.circuit_breaker.load().total_successes() >= 1
        })
        .await;
        drop(body);
        until("shadow cut settled", || free(h.copies) == (1024, 64 << 20)).await;
        until("shadow abort rpc sent", || {
            !aborted.lock().unwrap().is_empty()
        })
        .await;
        assert!(
            h.registry
                .get_by_url(&trial_url)
                .expect("trial")
                .is_available(),
            "streaming /generate client disconnect must not charge trial breaker"
        );
    });
    assert!(dropped(&page).is_empty(), "{page}");
}

#[test]
fn grpc_generate_honors_live_workers_passes_prompt_tokens_and_excludes_direct_zmq_workers() {
    use crate::routers::{
        common::{copies::tests::free_of, placement::Placed},
        grpc::{
            context::{
                ExecutionPlan, RequestContext, RoutingSnapshot as GrpcRoutingSnapshot,
                WorkerSelection,
            },
            proto_wrapper::ProtoRequest,
        },
    };

    // 1. shadow: { live_workers: 1 } across 2 live gRPC workers copies requests from exactly 1
    //    followed live worker and sends 0 copies for the other live worker.
    let page = page_of(async {
        let (live1, live2, trial) = (
            GatedScheduler::default(),
            GatedScheduler::default(),
            GatedScheduler::default(),
        );
        let (p1, p2, pt) = (
            spawn_stub(live1.clone()).await,
            spawn_stub(live2.clone()).await,
            spawn_stub(trial.clone()).await,
        );
        let registry = Arc::new(WorkerRegistry::new());
        let mk_live = |port| {
            BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build()
        };
        let mk_shadow = |port| {
            BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .label("smg.ai/shadow", "trial")
                .build()
        };
        registry.register_or_replace(Arc::new(mk_live(p1)));
        registry.register_or_replace(Arc::new(mk_live(p2)));
        registry.register_or_replace(Arc::new(mk_shadow(pt)));
        let doc: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [{
                "profile": "p",
                "shadow": { "live_workers": 1 }
            }]
        }))
        .expect("live_workers spec");
        let stages = StageRegistry::builtin().sending_copies();
        let copy_stages = StageRegistry::builtin().sending_copies();
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid");
        let members = Arc::clone(&registry) as Arc<dyn Members>;
        let (engine, task) = InProcess::start(spec, WorkerData::of(members, None, None));
        #[expect(clippy::disallowed_methods, reason = "test engine ends with runtime")]
        tokio::spawn(task);
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        policies.set_engine(engine);
        let copied = doc.for_copies().expect("copies doc");
        let c = Copies::of(
            copied,
            Box::new(move |d| {
                AppliedSpec::validate_in(d, &copy_stages, &[]).map_err(|e| e.to_string())
            }),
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
        );
        let comps = components(Arc::clone(&registry)).await;
        let h = PipelineHarness {
            registry,
            deps,
            comps,
            copies,
            live_port: p1,
            trial_port: pt,
        };
        for _ in 0..2 {
            assert_eq!(
                generate_as(
                    &h,
                    MODEL,
                    json!({ "model": MODEL, "text": "hello" }),
                    None,
                    None,
                )
                .await,
                http::StatusCode::OK
            );
        }
        assert_eq!(live1.started.load(Ordering::SeqCst), 1);
        assert_eq!(live2.started.load(Ordering::SeqCst), 1);
        until("followed live worker copy finished", || {
            trial.started.load(Ordering::SeqCst) == 1
                && free_of(h.copies, "trial") == (1024, 64 << 20)
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");

    // 2. Copy engine receives prompt.tokens from ProtoGenerateRequest::token_ids() so the copy
    //    engine's scorer receives prompt_tokens > 0 matching live placement.
    let page = page_of(async {
        let (live, trial) = (GatedScheduler::default(), GatedScheduler::default());
        let (lp, tp) = (
            spawn_stub(live.clone()).await,
            spawn_stub(trial.clone()).await,
        );
        let registry = Arc::new(WorkerRegistry::new());
        reg(&registry, lp, RuntimeType::TokenSpeed, "live");
        reg(&registry, tp, RuntimeType::TokenSpeed, "trial");
        let doc: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "view": { "labels": ["lane=live", "lane=trial"] },
            "profiles": {
                "p": { "filter": ["healthy"], "score": ["record-leases"], "pick": "best" }
            },
            "bindings": [{
                "labels": ["lane=live"],
                "profile": "p",
                "shadow": { "labels": ["lane=trial"], "percent": 100 }
            }]
        }))
        .expect("prompt_tokens spec");
        let live_seen = Arc::new(LeaseEvents::default());
        let copy_seen = Arc::new(LeaseEvents::default());
        let mut stages = StageRegistry::builtin().holding_labels().sending_copies();
        let mut copy_stages = StageRegistry::builtin().holding_labels().sending_copies();
        let ls = Arc::clone(&live_seen);
        stages
            .scorer("record-leases", move || {
                Box::new(RecordLeases(Some(Arc::clone(&ls))))
            })
            .expect("live scorer");
        let cs = Arc::clone(&copy_seen);
        copy_stages
            .scorer("record-leases", move || {
                Box::new(RecordLeases(Some(Arc::clone(&cs))))
            })
            .expect("copy scorer");
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid");
        let members = Arc::clone(&registry) as Arc<dyn Members>;
        let (engine, task) = InProcess::start(spec, WorkerData::of(members, None, None));
        #[expect(clippy::disallowed_methods, reason = "test engine ends with runtime")]
        tokio::spawn(task);
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        policies.set_engine(engine);
        let copied = doc.for_copies().expect("copies doc");
        let c = Copies::of(
            copied,
            Box::new(move |d| {
                AppliedSpec::validate_in(d, &copy_stages, &[]).map_err(|e| e.to_string())
            }),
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
        );
        let comps = components(Arc::clone(&registry)).await;
        let h = PipelineHarness {
            registry,
            deps,
            comps,
            copies,
            live_port: lp,
            trial_port: tp,
        };
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "text": "hello world" }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        until("prompt_tokens copy placed and finished", || {
            trial.started.load(Ordering::SeqCst) == 1 && free(h.copies) == (1024, 64 << 20)
        })
        .await;
        let live_tokens = live_seen.prompt_tokens.load(Ordering::SeqCst);
        let copy_tokens = copy_seen.prompt_tokens.load(Ordering::SeqCst);
        assert!(live_tokens > 0, "live scorer should receive prompt tokens");
        assert_eq!(copy_tokens, live_tokens);
    });
    assert!(dropped(&page).is_empty(), "{page}");

    // 3. Direct-ZMQ worker under an IGW/gRPC pipeline counts as unjudged and sends no copy.
    let page = page_of(async {
        let trial = GatedScheduler::default();
        let h = setup_pipeline(
            GatedScheduler::default(),
            trial.clone(),
            Duration::from_secs(10),
        )
        .await;
        let zmq_w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("zmq://127.0.0.1:5555")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .label("lane", "live")
                .build(),
        );
        let req: Arc<GenerateRequest> = Arc::new(
            serde_json::from_value(json!({ "model": MODEL, "text": "hello" })).expect("gen req"),
        );
        let mut ctx =
            RequestContext::for_generate(req, None, MODEL.to_owned(), Arc::clone(&h.comps));
        ctx.state.workers = Some(WorkerSelection::Single {
            worker: Placed::from(zmq_w),
        });
        ctx.state.routing_snapshot = Some(GrpcRoutingSnapshot {
            context_requirements: ContextRequirements::default(),
            routing_text: None,
            prefill_image_prefix: None,
            rid: None,
            cache_namespace: None,
            needs_vision: false,
            decode_needs_vision: false,
            language_model_reads_grids: false,
            cache_partition: Default::default(),
            runtime_pin: None,
            compiled_reading: false,
        });
        let plan = ExecutionPlan::Single(ProtoRequest::Generate(grpc_req("req-zmq", false)));
        let mut mirror = GrpcMirror::new(&h.deps.policy_registry, &ctx, None);
        let dctx = Box::new(ctx).into_dispatch().expect("dispatch");
        mirror.start(&h.deps.policy_registry, &dctx, &plan, None);
        assert!(
            !mirror.is_live(),
            "direct-ZMQ live worker must not start a gRPC shadow copy"
        );
        assert_eq!(trial.started.load(Ordering::SeqCst), 0);
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 1)]);
}

#[test]
fn grpc_responses_tool_loop_counts_unjudged_once_per_request() {
    use axum::{
        extract::State, http::StatusCode, response::IntoResponse, routing::post, Json, Router,
    };
    use http_body_util::BodyExt as _;
    use llm_tokenizer::{
        chat_template::ChatTemplateParams,
        traits::{Encoder, Encoding, SpecialTokens},
    };
    use smg_mcp::{McpServerConfig, McpTransport};

    struct ToolCallThenDoneTokenizer {
        base: MockTokenizer,
        started: Arc<AtomicUsize>,
        tool_calls_until: usize,
    }

    impl Encoder for ToolCallThenDoneTokenizer {
        fn encode(&self, text: &str, add_special: bool) -> anyhow::Result<Encoding> {
            self.base.encode(text, add_special)
        }

        fn encode_batch(&self, texts: &[&str], add_special: bool) -> anyhow::Result<Vec<Encoding>> {
            self.base.encode_batch(texts, add_special)
        }
    }

    impl Decoder for ToolCallThenDoneTokenizer {
        fn decode(&self, ids: &[u32], _skip_special: bool) -> anyhow::Result<String> {
            if ids.is_empty() {
                return Ok(String::new());
            }
            if self.started.load(Ordering::SeqCst) <= self.tool_calls_until {
                Ok(r#"<tool_call>{"name":"echo","arguments":{}}</tool_call>"#.to_string())
            } else {
                Ok("done".to_string())
            }
        }
    }

    impl Tokenizer for ToolCallThenDoneTokenizer {
        fn vocab_size(&self) -> usize {
            self.base.vocab_size()
        }

        fn get_special_tokens(&self) -> &SpecialTokens {
            self.base.get_special_tokens()
        }

        fn token_to_id(&self, token: &str) -> Option<u32> {
            self.base.token_to_id(token)
        }

        fn id_to_token(&self, id: u32) -> Option<String> {
            self.base.id_to_token(id)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn apply_chat_template(
            &self,
            messages: &[Value],
            params: ChatTemplateParams,
        ) -> anyhow::Result<String> {
            self.base.apply_chat_template(messages, params)
        }
    }

    async fn spawn_echo_mcp() -> (String, tokio::task::AbortHandle) {
        async fn handle_mcp(
            State(call_result): State<Value>,
            Json(request): Json<Value>,
        ) -> Response {
            let method = request["method"].as_str().unwrap_or_default();
            if request.get("id").is_none() {
                return StatusCode::ACCEPTED.into_response();
            }
            let result = match method {
                "initialize" => json!({
                    "protocolVersion": request["params"]["protocolVersion"],
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "test-mcp", "version": "0" },
                }),
                "tools/list" => json!({
                    "tools": [{
                        "name": "echo",
                        "description": "test tool",
                        "inputSchema": { "type": "object" },
                    }]
                }),
                "prompts/list" => json!({ "prompts": [] }),
                "resources/list" => json!({ "resources": [] }),
                "tools/call" => call_result,
                _ => json!({}),
            };
            (
                StatusCode::OK,
                Json(json!({
                    "jsonrpc": "2.0",
                    "id": request["id"],
                    "result": result,
                })),
            )
                .into_response()
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub mcp server");
        let port = listener.local_addr().expect("stub mcp addr").port();
        let app = Router::new()
            .route("/mcp", post(handle_mcp))
            .with_state(json!({ "content": [{ "type": "text", "text": "echo-ok" }] }));
        #[expect(
            clippy::disallowed_methods,
            reason = "bounded test fixture; stub MCP server task is explicitly aborted"
        )]
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://127.0.0.1:{port}/mcp"), task.abort_handle())
    }

    for (expected_turns, tool_calls_until) in [(1_usize, 0_usize), (2, 1)] {
        for stream in [false, true] {
            let page = page_of(async {
                let (live, trial) = (GatedScheduler::default(), GatedScheduler::default());
                let h = setup_pipeline(live.clone(), trial.clone(), Duration::from_secs(10)).await;
                let tokenizer_registry = Arc::new(TokenizerRegistry::new());
                let tok: Arc<dyn Tokenizer> = Arc::new(ToolCallThenDoneTokenizer {
                    base: MockTokenizer::new(),
                    started: Arc::clone(&live.started),
                    tool_calls_until,
                });
                tokenizer_registry
                    .load("tok", MODEL, "test", move || async move { Ok(tok) })
                    .await
                    .expect("load tool-call tokenizer");
                let comps = Arc::new(SharedComponents {
                    templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
                    tokenizer_registry,
                    worker_registry: Arc::clone(&h.registry),
                    parser_resolver: utils::ParserResolver::with_flags(
                        Arc::clone(&h.registry),
                        Some("qwen3".to_string()),
                        None,
                    ),
                    multimodal: None,
                    tokenizer_autoload: false,
                    tokenizer_load_failures: Arc::default(),
                });
                let pipeline = Arc::new(
                    RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("p"),
                );
                let (mcp_url, mcp_server) = spawn_echo_mcp().await;
                let orchestrator = Arc::new(
                    McpOrchestrator::new(McpConfig {
                        servers: vec![McpServerConfig {
                            name: "test-mcp".to_string(),
                            transport: McpTransport::Streamable {
                                url: mcp_url,
                                token: None,
                                headers: HashMap::new(),
                            },
                            proxy: None,
                            required: true,
                            tools: None,
                            builtin_type: None,
                            builtin_tool_name: None,
                            internal: false,
                        }],
                        ..McpConfig::default()
                    })
                    .await
                    .expect("mcp orchestrator"),
                );
                let ctx = ResponsesContext::new(
                    pipeline,
                    comps,
                    Arc::new(MemoryResponseStorage::new()),
                    Arc::new(MemoryConversationStorage::new()),
                    Arc::new(MemoryConversationItemStorage::new()),
                    orchestrator,
                    FormatRegistry::new(),
                    None,
                    Arc::new(BackgroundResponses::new(4)),
                );
                let req: Arc<ResponsesRequest> = Arc::new(
                    serde_json::from_value(json!({
                        "model": MODEL,
                        "input": "hi",
                        "stream": stream,
                        "store": false,
                        "max_output_tokens": 8,
                        "tools": [{
                            "type": "mcp",
                            "server_label": "test-mcp",
                            "require_approval": "never"
                        }]
                    }))
                    .expect("responses req"),
                );
                let resp = route_responses(
                    &ctx,
                    req,
                    None,
                    TenantRequestMeta::new(TenantKey::new("test-tenant")),
                    MODEL.to_owned(),
                    ResponsesProfile {
                        provider: ProviderProfile::for_model(MODEL),
                        prompt_effort: None,
                    },
                )
                .await;
                assert_eq!(
                    resp.status(),
                    StatusCode::OK,
                    "turns={expected_turns} stream={stream}"
                );
                let _ = resp
                    .into_body()
                    .collect()
                    .await
                    .expect("drain responses body");
                mcp_server.abort();
                assert_eq!(
                    live.started.load(Ordering::SeqCst),
                    expected_turns,
                    "turns={expected_turns} stream={stream}: unexpected pipeline turn count"
                );
                assert_eq!(
                    trial.started.load(Ordering::SeqCst),
                    0,
                    "turns={expected_turns} stream={stream}"
                );
            });
            assert_eq!(
                dropped(&page),
                [dropped_as("unjudged", 1)],
                "turns={expected_turns} stream={stream}: Responses must count unjudged once on turn 1:\n{page}"
            );
        }
    }
}

#[test]
fn grpc_igw_mixed_transport_live_workers_follows_one_across_transports() {
    use axum::{extract::State, http::StatusCode, routing::post, Json, Router};

    use crate::{
        app_context::AppContext,
        config::RouterConfig,
        routers::{common::copies::tests::free_of, gateway::Gateway, RouterTrait},
        server::ServerConfig,
    };

    async fn spawn_http_gen() -> (u16, Arc<AtomicUsize>, tokio::task::AbortHandle) {
        let hits = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/generate",
                post(|State(hits): State<Arc<AtomicUsize>>| async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    (
                        StatusCode::OK,
                        Json(json!({
                            "text": "ok",
                            "meta_info": { "prompt_tokens": 1, "completion_tokens": 1 }
                        })),
                    )
                }),
            )
            .with_state(Arc::clone(&hits));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind http stub");
        let port = listener.local_addr().expect("http stub addr").port();
        #[expect(
            clippy::disallowed_methods,
            reason = "bounded test fixture; HTTP stub task is explicitly aborted"
        )]
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (port, hits, task.abort_handle())
    }

    let page = page_of(async {
        let (http_live_port, http_live_hits, http_live_srv) = spawn_http_gen().await;
        let (http_trial_port, http_trial_hits, http_trial_srv) = spawn_http_gen().await;
        let (grpc_live, grpc_trial) = (GatedScheduler::default(), GatedScheduler::default());
        let (grpc_live_port, grpc_trial_port) = (
            spawn_stub(grpc_live.clone()).await,
            spawn_stub(grpc_trial.clone()).await,
        );
        let spec_doc: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [{
                "profile": "p",
                "shadow": { "live_workers": 1 }
            }]
        }))
        .expect("mixed live_workers spec");
        let config = RouterConfig {
            grand_central: true,
            enable_igw: true,
            connection_mode: ConnectionMode::Grpc,
            policy_spec: Some(spec_doc),
            ..RouterConfig::default()
        };
        let ctx = Arc::new(
            Box::pin(AppContext::from_config(config.clone(), 60, None, None))
                .await
                .expect("app context"),
        );
        let tok = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        ctx.tokenizer_registry
            .load("tok-id", MODEL, "test", || async move { Ok(tok) })
            .await
            .expect("tokenizer");
        let no_hc = HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        };
        let http_live = BasicWorkerBuilder::new(format!("http://127.0.0.1:{http_live_port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new(MODEL))
            .health_config(no_hc.clone())
            .build();
        let http_trial = BasicWorkerBuilder::new(format!("http://127.0.0.1:{http_trial_port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new(MODEL))
            .health_config(no_hc.clone())
            .label("smg.ai/shadow", "trial")
            .build();
        let grpc_live_w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{grpc_live_port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(no_hc.clone())
            .build();
        let grpc_trial_w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{grpc_trial_port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(no_hc)
            .label("smg.ai/shadow", "trial")
            .build();
        for w in [http_live, http_trial, grpc_live_w, grpc_trial_w] {
            ctx.worker_registry.register_or_replace(Arc::new(w));
        }
        let gateway = Box::pin(Gateway::from_config(&ServerConfig::minimal(config), &ctx))
            .await
            .expect("igw gateway");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        for _ in 0..64 {
            let req: GenerateRequest =
                serde_json::from_value(json!({ "model": MODEL, "text": "hello" }))
                    .expect("gen req");
            let resp = gateway.route_generate(None, &tenant, req, MODEL).await;
            assert_eq!(resp.status(), StatusCode::OK);
            if http_live_hits.load(Ordering::SeqCst) >= 1
                && grpc_live.started.load(Ordering::SeqCst) >= 1
            {
                break;
            }
        }
        let copies = ctx.policy_registry.copies.get().expect("copies");
        until("mixed IGW copies settled", || {
            free_of(copies, "trial") == (1024, 64 << 20)
        })
        .await;
        http_live_srv.abort();
        http_trial_srv.abort();
        let hl = http_live_hits.load(Ordering::SeqCst);
        let gl = grpc_live.started.load(Ordering::SeqCst);
        let ht = http_trial_hits.load(Ordering::SeqCst);
        let gt = grpc_trial.started.load(Ordering::SeqCst);
        assert!(
            hl >= 1 && gl >= 1,
            "both transports must serve live: {hl}/{gl}"
        );
        assert!(
            (ht == hl && gt == 0) || (gt == gl && ht == 0),
            "live_workers: 1 must follow exactly one live worker across HTTP+gRPC \
             (live={hl}/{gl}, trial={ht}/{gt})"
        );
    });
    assert!(dropped(&page).is_empty(), "{page}");
}

#[test]
fn grpc_copy_over_narrow_window_drops_without_reading_narrow_worker() {
    use smg_worker::test_support::{count_worker_reads, counting_url_and_metadata_reads};

    use crate::routers::common::copies::tests::free_of;

    let page = page_of(async {
        let (live, trial_8k_s, trial_32k_s) = (
            GatedScheduler::default(),
            GatedScheduler::default(),
            GatedScheduler::default(),
        );
        let (lp, p8, p32) = (
            spawn_stub(live.clone()).await,
            spawn_stub(trial_8k_s.clone()).await,
            spawn_stub(trial_32k_s.clone()).await,
        );
        let registry = Arc::new(WorkerRegistry::new());
        let mk = |port: u16, ctx_len: u32, shadow: bool| {
            let mut b = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(MODEL).with_context_length(ctx_len))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                });
            if shadow {
                b = b.label("smg.ai/shadow", "trial");
            }
            Arc::new(b.build()) as Arc<dyn Worker>
        };
        let (url_reads, meta_reads, worker_reads) = (
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        );
        let trial_8k = count_worker_reads(
            counting_url_and_metadata_reads(
                mk(p8, 8_192, true),
                Arc::clone(&url_reads),
                Arc::clone(&meta_reads),
            ),
            Arc::clone(&worker_reads),
        );
        registry.register_or_replace(mk(lp, 65_536, false));
        registry.register_or_replace(trial_8k);
        registry.register_or_replace(mk(p32, 32_768, true));

        let doc: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" } },
            "bindings": [{
                "profile": "p",
                "shadow": { "percent": 100 }
            }]
        }))
        .expect("shadow spec");
        let stages = StageRegistry::builtin().sending_copies();
        let copy_stages = StageRegistry::builtin().sending_copies();
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid");
        let members = Arc::clone(&registry) as Arc<dyn Members>;
        let (engine, task) = InProcess::start(spec, WorkerData::of(members, None, None));
        #[expect(clippy::disallowed_methods, reason = "test engine ends with runtime")]
        tokio::spawn(task);
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        policies.set_engine(engine);
        let copied = doc.for_copies().expect("copies doc");
        let c = Copies::of(
            copied,
            Box::new(move |d| {
                AppliedSpec::validate_in(d, &copy_stages, &[]).map_err(|e| e.to_string())
            }),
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
        );
        let comps = components(Arc::clone(&registry)).await;
        let h = PipelineHarness {
            registry,
            deps,
            comps,
            copies,
            live_port: lp,
            trial_port: p32,
        };

        // Warm up the named set's lazy copy engine with one 12K request, then reset read
        // counters so only steady-state per-request placement reads are measured.
        let ids_12k = vec![1_u32; 12_000];
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "input_ids": ids_12k }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        until("warm-up 12K copy settled on 32K trial worker", || {
            trial_32k_s.started.load(Ordering::SeqCst) == 1
                && free_of(h.copies, "trial") == (1024, 64 << 20)
        })
        .await;
        url_reads.store(0, Ordering::SeqCst);
        meta_reads.store(0, Ordering::SeqCst);
        worker_reads.store(0, Ordering::SeqCst);

        for _ in 0..4 {
            assert_eq!(
                generate_as(
                    &h,
                    MODEL,
                    json!({ "model": MODEL, "input_ids": ids_12k }),
                    None,
                    None,
                )
                .await,
                http::StatusCode::OK
            );
        }
        until("12K copies settled on 32K trial worker", || {
            trial_32k_s.started.load(Ordering::SeqCst) == 5
                && free_of(h.copies, "trial") == (1024, 64 << 20)
        })
        .await;
        assert_eq!(trial_8k_s.started.load(Ordering::SeqCst), 0);
        assert_eq!(
            (
                url_reads.load(Ordering::SeqCst),
                meta_reads.load(Ordering::SeqCst),
                worker_reads.load(Ordering::SeqCst),
            ),
            (0, 0, 0),
            "12K copies on 8K/32K round-robin trial pool must not scan the 8K worker per request"
        );

        let ids_40k = vec![1_u32; 40_000];
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "input_ids": ids_40k }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        until("40K oversized copy dropped cleanly", || {
            free_of(h.copies, "trial") == (1024, 64 << 20)
        })
        .await;
        assert_eq!(trial_32k_s.started.load(Ordering::SeqCst), 5);
        assert_eq!(trial_8k_s.started.load(Ordering::SeqCst), 0);
        assert_eq!(
            (
                url_reads.load(Ordering::SeqCst),
                meta_reads.load(Ordering::SeqCst),
                worker_reads.load(Ordering::SeqCst),
            ),
            (0, 0, 0),
            "oversized copy must drop from published window facts without reading the 8K worker"
        );
    });
    assert_eq!(
        dropped(&page),
        [r#"smg_mirror_dropped_total{binding="0",set="trial",reason="no_worker"} 1"#],
        "{page}"
    );
}

#[derive(Debug)]
struct RefreshableCountingWorker {
    inner: Arc<dyn Worker>,
    url_reads: Arc<AtomicUsize>,
    meta_reads: Arc<AtomicUsize>,
    worker_reads: Arc<AtomicUsize>,
    ctx_reads: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl Worker for RefreshableCountingWorker {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn url(&self) -> &str {
        self.url_reads.fetch_add(1, Ordering::SeqCst);
        self.inner.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        self.inner.worker_type()
    }
    fn connection_mode(&self) -> &ConnectionMode {
        self.inner.connection_mode()
    }
    fn status(&self) -> openai_protocol::worker::WorkerStatus {
        self.inner.status()
    }
    fn set_status(&self, status: openai_protocol::worker::WorkerStatus) {
        self.inner.set_status(status);
    }
    fn is_overloaded(&self) -> bool {
        self.inner.is_overloaded()
    }
    fn set_overloaded(&self, overloaded: bool) -> bool {
        self.inner.set_overloaded(overloaded)
    }
    fn stall_reason(&self) -> Option<StallReason> {
        self.inner.stall_reason()
    }
    fn set_stall(&self, reason: Option<StallReason>) -> bool {
        self.inner.set_stall(reason)
    }
    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        self.inner.runtime_state()
    }
    fn routing_state(&self) -> RoutingState {
        self.worker_reads.fetch_add(1, Ordering::SeqCst);
        self.inner.routing_state()
    }
    fn published_available(&self) -> bool {
        self.worker_reads.fetch_add(1, Ordering::SeqCst);
        self.inner.published_available()
    }
    fn load(&self) -> usize {
        self.worker_reads.fetch_add(1, Ordering::SeqCst);
        self.inner.load()
    }
    fn increment_load(&self) {
        self.inner.increment_load();
    }
    fn decrement_load(&self) {
        self.inner.decrement_load();
    }
    fn routing_key_load(&self) -> usize {
        self.inner.routing_key_load()
    }
    fn routing_key_inflight(&self, key: &str) -> usize {
        self.inner.routing_key_inflight(key)
    }
    fn increment_routing_key_load(&self, key: &str) {
        self.inner.increment_routing_key_load(key);
    }
    fn decrement_routing_key_load(&self, key: &str) {
        self.inner.decrement_routing_key_load(key);
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
    }
    fn metadata(&self) -> &WorkerMetadata {
        self.meta_reads.fetch_add(1, Ordering::SeqCst);
        self.inner.metadata()
    }
    fn supports_model(&self, model_id: &str) -> bool {
        self.inner.supports_model(model_id)
    }
    fn canonical_model_id(&self, model_id: &str) -> Option<String> {
        self.inner.canonical_model_id(model_id)
    }
    fn models(&self) -> Vec<ModelCard> {
        self.inner.models()
    }
    fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
        self.inner.any_model(pred)
    }
    fn context_length(&self, model_id: &str) -> Option<u32> {
        self.ctx_reads.fetch_add(1, Ordering::SeqCst);
        self.worker_reads.fetch_add(1, Ordering::SeqCst);
        self.inner.context_length(model_id)
    }
    fn set_models(&self, models: Vec<ModelCard>) {
        self.inner.set_models(models);
    }
    fn circuit_breaker_state(&self) -> CircuitState {
        self.inner.circuit_breaker_state()
    }
    fn circuit_breaker_can_execute(&self) -> bool {
        self.inner.circuit_breaker_can_execute()
    }
    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.inner.record_circuit_breaker_outcome(success);
    }
    fn resilience(&self) -> &ResolvedResilience {
        self.inner.resilience()
    }
    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.inner.http_client_handle_if_initialized()
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }
}

#[test]
fn grpc_copy_after_refresh_does_not_read_retained_workers() {
    use crate::routers::common::copies::tests::free_of;

    for (policy_name, doc_val) in [
        (
            "round-robin",
            json!({
                "apiVersion": "smg.policy/v1",
                "profiles": {
                    "p": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
                },
                "bindings": [{
                    "profile": "p",
                    "shadow": { "percent": 100 }
                }]
            }),
        ),
        (
            "consistent-hash",
            json!({
                "apiVersion": "smg.policy/v1",
                "view": { "routing_key": { "sources": [{ "rid": true }] } },
                "profiles": {
                    "p": {
                        "filter": ["healthy", "not-overloaded"],
                        "score": ["consistent-hash"],
                        "pick": "best"
                    }
                },
                "bindings": [{
                    "profile": "p",
                    "shadow": { "percent": 100 }
                }]
            }),
        ),
    ] {
        let page = page_of(async {
            let (live, s8, s16, s32) = (
                GatedScheduler::default(),
                GatedScheduler::default(),
                GatedScheduler::default(),
                GatedScheduler::default(),
            );
            let (lp, p8, p16, p32) = (
                spawn_stub(live.clone()).await,
                spawn_stub(s8.clone()).await,
                spawn_stub(s16.clone()).await,
                spawn_stub(s32.clone()).await,
            );
            let registry = Arc::new(WorkerRegistry::new());
            let mk = |port: u16, ctx_len: u32, shadow: bool| {
                let mut b = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .model(ModelCard::new(MODEL).with_context_length(ctx_len))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    });
                if shadow {
                    b = b.label("smg.ai/shadow", "trial");
                }
                Arc::new(b.build()) as Arc<dyn Worker>
            };
            let mk_counted = |port: u16, ctx_len: u32| {
                let c: [Arc<AtomicUsize>; 4] =
                    std::array::from_fn(|_| Arc::new(AtomicUsize::new(0)));
                let w: Arc<dyn Worker> = Arc::new(RefreshableCountingWorker {
                    inner: mk(port, ctx_len, true),
                    url_reads: Arc::clone(&c[0]),
                    meta_reads: Arc::clone(&c[1]),
                    worker_reads: Arc::clone(&c[2]),
                    ctx_reads: Arc::clone(&c[3]),
                });
                (w, c)
            };
            let (w8, c8) = mk_counted(p8, 8_192);
            let (w16, c16) = mk_counted(p16, 16_384);
            let (w32, c32) = mk_counted(p32, 32_768);
            registry.register_or_replace(mk(lp, 65_536, false));
            registry.register_or_replace(Arc::clone(&w8));
            registry.register_or_replace(w16);
            registry.register_or_replace(w32);

            let doc: PolicySpec = serde_json::from_value(doc_val).expect("shadow spec");
            let stages = StageRegistry::builtin().sending_copies();
            let copy_stages = StageRegistry::builtin().sending_copies();
            let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid");
            let members = Arc::clone(&registry) as Arc<dyn Members>;
            let (engine, task) = InProcess::start(spec, WorkerData::of(members, None, None));
            #[expect(clippy::disallowed_methods, reason = "test engine ends with runtime")]
            tokio::spawn(task);
            let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
            policies.set_engine(engine);
            let copied = doc.for_copies().expect("copies doc");
            let c = Copies::of(
                copied,
                Box::new(move |d| {
                    AppliedSpec::validate_in(d, &copy_stages, &[]).map_err(|e| e.to_string())
                }),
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
            );
            let comps = components(Arc::clone(&registry)).await;
            let h = PipelineHarness {
                registry: Arc::clone(&registry),
                deps,
                comps,
                copies,
                live_port: lp,
                trial_port: p32,
            };
            let reset = |c: &[Arc<AtomicUsize>; 4]| {
                for slot in c {
                    slot.store(0, Ordering::SeqCst);
                }
            };
            let reads = |c: &[Arc<AtomicUsize>; 4]| {
                (
                    c[0].load(Ordering::SeqCst),
                    c[1].load(Ordering::SeqCst),
                    c[2].load(Ordering::SeqCst),
                    c[3].load(Ordering::SeqCst),
                )
            };
            let ids_9k = vec![1_u32; 9_000];
            let ids_12k = vec![1_u32; 12_000];

            for phase in ["initial", "after_refresh"] {
                if phase == "after_refresh" {
                    assert!(registry.refresh_models(
                        &w8,
                        vec![ModelCard::new(MODEL).with_context_length(10_000)],
                    ));
                    assert_eq!(w8.context_length(MODEL), Some(10_000));
                } else {
                    assert_eq!(w8.context_length(MODEL), Some(8_192));
                }

                reset(&c8);
                reset(&c16);
                reset(&c32);
                let (w16_0, w32_0) = (
                    s16.started.load(Ordering::SeqCst),
                    s32.started.load(Ordering::SeqCst),
                );
                let s8_0 = s8.started.load(Ordering::SeqCst);
                assert_eq!(
                    generate_as(
                        &h,
                        MODEL,
                        json!({ "model": MODEL, "input_ids": ids_12k }),
                        None,
                        None,
                    )
                    .await,
                    http::StatusCode::OK
                );
                until("first 12K copy settled", || {
                    s16.started.load(Ordering::SeqCst) + s32.started.load(Ordering::SeqCst)
                        == w16_0 + w32_0 + 1
                        && free_of(h.copies, "trial") == (1024, 64 << 20)
                })
                .await;
                assert_eq!(s8.started.load(Ordering::SeqCst), s8_0);
                assert_eq!(
                    (reads(&c8).3, reads(&c16).3, reads(&c32).3),
                    (0, 0, 0),
                    "{policy_name}/{phase}: first copy after publication must not call context_length"
                );
                if policy_name == "consistent-hash" {
                    let set_snap = registry
                        .shadow_sets(MODEL)
                        .and_then(|s| s.get("trial").cloned())
                        .expect("trial snapshot");
                    assert!(
                        set_snap.hash_ring_is_filled(),
                        "{phase}: shared shadow snapshot must hold the hash ring"
                    );
                }

                let (w16_1, w32_1) = (
                    s16.started.load(Ordering::SeqCst),
                    s32.started.load(Ordering::SeqCst),
                );
                let mut unselected_checks = 0usize;
                for step in 0..4 {
                    reset(&c8);
                    reset(&c16);
                    reset(&c32);
                    let (b16, b32) = (
                        s16.started.load(Ordering::SeqCst),
                        s32.started.load(Ordering::SeqCst),
                    );
                    assert_eq!(
                        generate_as(
                            &h,
                            MODEL,
                            json!({ "model": MODEL, "input_ids": ids_12k }),
                            None,
                            None,
                        )
                        .await,
                        http::StatusCode::OK
                    );
                    until("repeated 12K copy settled", || {
                        s16.started.load(Ordering::SeqCst) + s32.started.load(Ordering::SeqCst)
                            == b16 + b32 + 1
                            && free_of(h.copies, "trial") == (1024, 64 << 20)
                    })
                    .await;
                    assert_eq!(s8.started.load(Ordering::SeqCst), s8_0);
                    if policy_name == "round-robin" {
                        assert_eq!(
                            reads(&c8),
                            (0, 0, 0, 0),
                            "{policy_name}/{phase}/{step}: repeated 12K copy must not read narrow worker"
                        );
                    } else {
                        assert_eq!(
                            (reads(&c8).0, reads(&c8).1, reads(&c8).3),
                            (0, 0, 0),
                            "{policy_name}/{phase}/{step}: repeated 12K copy must not rebuild facts/ring on narrow"
                        );
                    }
                    assert_eq!(
                        (reads(&c16).3, reads(&c32).3),
                        (0, 0),
                        "{policy_name}/{phase}/{step}: repeated 12K copy must not read context_length"
                    );
                    let (d16, d32) = (
                        s16.started.load(Ordering::SeqCst) - b16,
                        s32.started.load(Ordering::SeqCst) - b32,
                    );
                    assert_eq!(d16 + d32, 1);
                    if d16 == 0 {
                        assert_eq!(
                            (reads(&c16).0, reads(&c16).1),
                            (0, 0),
                            "{policy_name}/{phase}/{step}: unselected 16K must not rebuild facts/ring"
                        );
                        unselected_checks += 1;
                    } else if d32 == 0 {
                        assert_eq!(
                            (reads(&c32).0, reads(&c32).1),
                            (0, 0),
                            "{policy_name}/{phase}/{step}: unselected 32K must not rebuild facts/ring"
                        );
                        unselected_checks += 1;
                    }
                }
                assert_eq!(unselected_checks, 4);
                if policy_name == "round-robin" {
                    assert_eq!(s16.started.load(Ordering::SeqCst) - w16_1, 2);
                    assert_eq!(s32.started.load(Ordering::SeqCst) - w32_1, 2);
                }

                // 9K is ineligible under 8K before refresh, and becomes eligible under 10K after.
                if phase == "initial" {
                    let total_0 = s8.started.load(Ordering::SeqCst)
                        + s16.started.load(Ordering::SeqCst)
                        + s32.started.load(Ordering::SeqCst);
                    for i in 0..4 {
                        assert_eq!(
                            generate_as(
                                &h,
                                MODEL,
                                json!({ "model": MODEL, "input_ids": ids_9k, "rid": format!("pre-9k-{i}") }),
                                None,
                                None,
                            )
                            .await,
                            http::StatusCode::OK
                        );
                    }
                    until("pre-refresh 9K copies settled", || {
                        s8.started.load(Ordering::SeqCst)
                            + s16.started.load(Ordering::SeqCst)
                            + s32.started.load(Ordering::SeqCst)
                            == total_0 + 4
                            && free_of(h.copies, "trial") == (1024, 64 << 20)
                    })
                    .await;
                    assert_eq!(
                        s8.started.load(Ordering::SeqCst),
                        s8_0,
                        "{policy_name}: 8K worker must remain ineligible for 9K before refresh"
                    );
                } else {
                    let limit = if policy_name == "round-robin" { 3 } else { 64 };
                    for i in 0..limit {
                        let before_all = s8.started.load(Ordering::SeqCst)
                            + s16.started.load(Ordering::SeqCst)
                            + s32.started.load(Ordering::SeqCst);
                        assert_eq!(
                            generate_as(
                                &h,
                                MODEL,
                                json!({ "model": MODEL, "input_ids": ids_9k, "rid": format!("post-9k-{i}") }),
                                None,
                                None,
                            )
                            .await,
                            http::StatusCode::OK
                        );
                        until("post-refresh 9K copy settled", || {
                            s8.started.load(Ordering::SeqCst)
                                + s16.started.load(Ordering::SeqCst)
                                + s32.started.load(Ordering::SeqCst)
                                == before_all + 1
                                && free_of(h.copies, "trial") == (1024, 64 << 20)
                        })
                        .await;
                        if s8.started.load(Ordering::SeqCst) > s8_0 {
                            break;
                        }
                    }
                    assert!(
                        s8.started.load(Ordering::SeqCst) > s8_0,
                        "{policy_name}: 9K prompt must become eligible on w8 after 10K refresh"
                    );
                }
            }
        });
        assert!(dropped(&page).is_empty(), "{policy_name}: {page}");
    }
}

#[test]
fn grpc_copy_over_narrow_incompatible_engine_drops_as_other_engine() {
    use crate::routers::common::copies::tests::free_of;

    let page = page_of(async {
        let (live, trial) = (GatedScheduler::default(), GatedScheduler::default());
        let (lp, tp) = (spawn_stub(live).await, spawn_stub(trial).await);
        let registry = Arc::new(WorkerRegistry::new());
        let mk = |port: u16, rt: RuntimeType, ctx_len: u32, shadow: bool| {
            let mut b = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(rt)
                .model(ModelCard::new(MODEL).with_context_length(ctx_len))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                });
            if shadow {
                b = b.label("smg.ai/shadow", "trial");
            }
            Arc::new(b.build()) as Arc<dyn Worker>
        };
        registry.register_or_replace(mk(lp, RuntimeType::TokenSpeed, 65_536, false));
        registry.register_or_replace(mk(tp, RuntimeType::Vllm, 8_192, true));

        let doc: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
            "bindings": [{
                "profile": "p",
                "shadow": { "percent": 100 }
            }]
        }))
        .expect("shadow spec");
        let stages = StageRegistry::builtin().sending_copies();
        let copy_stages = StageRegistry::builtin().sending_copies();
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid");
        let members = Arc::clone(&registry) as Arc<dyn Members>;
        let (engine, task) = InProcess::start(spec, WorkerData::of(members, None, None));
        #[expect(clippy::disallowed_methods, reason = "test engine ends with runtime")]
        tokio::spawn(task);
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        policies.set_engine(engine);
        let copied = doc.for_copies().expect("copies doc");
        let c = Copies::of(
            copied,
            Box::new(move |d| {
                AppliedSpec::validate_in(d, &copy_stages, &[]).map_err(|e| e.to_string())
            }),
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
        );
        let comps = components(Arc::clone(&registry)).await;
        let h = PipelineHarness {
            registry,
            deps,
            comps,
            copies,
            live_port: lp,
            trial_port: tp,
        };
        let ids_12k = vec![1_u32; 12_000];
        assert_eq!(
            generate_as(
                &h,
                MODEL,
                json!({ "model": MODEL, "input_ids": ids_12k }),
                None,
                None,
            )
            .await,
            http::StatusCode::OK
        );
        until("incompatible engine copy dropped", || {
            free_of(h.copies, "trial") == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(
        dropped(&page),
        [r#"smg_mirror_dropped_total{binding="0",set="trial",reason="other_engine"} 1"#],
        "{page}"
    );
}

#[test]
fn grpc_generate_stream_live_midstream_failure_counts_live_error() {
    use http_body_util::BodyExt as _;

    let page = page_of(async {
        let live = GatedScheduler {
            fail_mid_stream: true,
            ..Default::default()
        };
        let trial = GatedScheduler::default();
        let h = setup_pipeline(live, trial, Duration::from_secs(10)).await;
        let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("gen");
        let req: Arc<GenerateRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL,
                "text": "hello",
                "stream": true,
                "sampling_params": { "max_new_tokens": 4 }
            }))
            .expect("gen"),
        );
        let resp = p
            .execute_generate(
                req,
                None,
                MODEL.into(),
                Arc::clone(&h.comps),
                None,
                None,
                None,
            )
            .await;
        assert_eq!(resp.status(), http::StatusCode::OK);
        let bytes = resp.into_body().collect().await.expect("body").to_bytes();
        let body = String::from_utf8_lossy(&bytes);
        assert!(body.contains("data: [DONE]"), "body={body}");
        until("shadow copy settled", || free(h.copies) == (1024, 64 << 20)).await;
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "error", 1),
            mirror_answer("shadow", "ok", 1),
        ],
        "midstream live gRPC failure must record live outcome=error: {page}"
    );
}

#[test]
fn grpc_generate_aborted_completion_counts_live_error_collected_and_streamed() {
    use http_body_util::BodyExt as _;
    use ts::generate_response::Response as GenResp;

    use crate::middleware::edge_body::BodyFailure;

    let abort_frames = || {
        vec![ts_frame(Some(GenResp::Complete(ts::GenerateComplete {
            output_ids: vec![42],
            finish_reason: "abort".to_owned(),
            completion_tokens: 1,
            ..Default::default()
        })))]
    };

    for stream in [false, true] {
        let page = page_of(async {
            let live = GatedScheduler {
                scripted_frames: Some(abort_frames()),
                ..Default::default()
            };
            let trial = GatedScheduler {
                scripted_frames: Some(abort_frames()),
                ..Default::default()
            };
            let h = setup_pipeline(live, trial, Duration::from_secs(10)).await;
            let p = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &h.deps).expect("gen");
            let req: Arc<GenerateRequest> = Arc::new(
                serde_json::from_value(json!({
                    "model": MODEL,
                    "text": "hello",
                    "stream": stream,
                    "sampling_params": { "max_new_tokens": 4 }
                }))
                .expect("gen"),
            );
            let resp = p
                .execute_generate(
                    req,
                    None,
                    MODEL.into(),
                    Arc::clone(&h.comps),
                    None,
                    None,
                    None,
                )
                .await;
            assert_eq!(resp.status(), http::StatusCode::OK);
            let body_failure = BodyFailure::of(&resp);
            let bytes = resp.into_body().collect().await.expect("body").to_bytes();
            let body = String::from_utf8_lossy(&bytes);
            assert!(
                body.contains("\"abort\""),
                "stream={stream}: client response must keep abort finish_reason: {body}"
            );
            assert!(
                !body_failure.as_ref().is_some_and(BodyFailure::told),
                "stream={stream}: aborted completion must not flip EdgeBody failure metrics"
            );
            until("aborted shadow copy settled", || {
                free(h.copies) == (1024, 64 << 20)
            })
            .await;
        });
        assert!(dropped(&page).is_empty(), "stream={stream}: {page}");
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "error", 1),
                mirror_answer("shadow", "error", 1),
            ],
            "stream={stream}: live abort completion must match shadow outcome=error: {page}"
        );
    }
}

#[test]
fn grpc_generate_preempted_during_client_acquisition_defers_shadow_until_live_dispatch() {
    use smg_worker::worker::EngineDial;
    use tokio::sync::Notify;

    use crate::{
        middleware::TenantRequestMeta,
        routers::{common::placement, grpc::backend_client::BackendConnector},
        tenant::TenantKey,
    };

    #[derive(Debug)]
    struct GatedConnector {
        entered: Arc<Notify>,
        release: Arc<Notify>,
        arm: AtomicBool,
    }

    #[async_trait::async_trait]
    impl EngineConnector for GatedConnector {
        async fn connect_grpc(
            &self,
            url: &str,
            rt: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            if self.arm.swap(false, Ordering::SeqCst) {
                self.entered.notify_one();
                self.release.notified().await;
            }
            BackendConnector::shared().connect_grpc(url, rt).await
        }

        async fn connect_grpc_with(
            &self,
            url: &str,
            rt: RuntimeType,
            dial: &EngineDial,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            if self.arm.swap(false, Ordering::SeqCst) {
                self.entered.notify_one();
                self.release.notified().await;
            }
            BackendConnector::shared()
                .connect_grpc_with(url, rt, dial)
                .await
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector::shared().connect_zmq(link).await
        }

        async fn dial_grpc(&self, url: &str, timeout: Duration) -> Result<(), String> {
            BackendConnector::shared().dial_grpc(url, timeout).await
        }
    }

    for requeue_succeeds in [false, true] {
        let timeout_ms: u32 = if requeue_succeeds { 30_000 } else { 100 };
        let page = page_of(async {
            let (live_entered, live_release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
            let live = GatedScheduler {
                call_gates: vec![(
                    0,
                    Arc::clone(&live_entered),
                    Arc::clone(&live_release),
                    false,
                )],
                ..Default::default()
            };
            let trial = GatedScheduler::default();
            let (lp, tp) = (
                spawn_stub(live.clone()).await,
                spawn_stub(trial.clone()).await,
            );

            let (acq_entered, acq_release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
            let connector = Arc::new(GatedConnector {
                entered: Arc::clone(&acq_entered),
                release: Arc::clone(&acq_release),
                arm: AtomicBool::new(true),
            });
            let registry = Arc::new(WorkerRegistry::new());
            registry.register_or_replace(Arc::new(
                worker_builder(lp, RuntimeType::TokenSpeed, "live")
                    .engine_connector(connector)
                    .build(),
            ));
            reg(&registry, tp, RuntimeType::TokenSpeed, "trial");

            let doc: PolicySpec = serde_json::from_value(json!({
                "apiVersion": "smg.policy/v1",
                "generation": 1,
                "tenants": { "*": { "max_priority": 100 } },
                "view": { "labels": ["lane=live", "lane=trial"] },
                "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
                "admissions": {
                    "gate": {
                        "load_limits": {
                            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                        },
                        "scheduler": {
                            "retry_after_s": { "min": 1, "max": 1 },
                            "queues": [
                                {
                                    "priority": 0,
                                    "size": 4,
                                    "timeout_ms": timeout_ms,
                                    "preemptible": "before_first_byte"
                                },
                                { "size": 4, "timeout_ms": 30000, "can_preempt": true }
                            ]
                        }
                    }
                },
                "bindings": [
                    {
                        "match": { "model": "*" },
                        "labels": ["lane=live"],
                        "profile": "p",
                        "admission": "gate",
                        "shadow": { "labels": ["lane=trial"], "percent": 100 }
                    }
                ]
            }))
            .expect("preemption shadow spec");

            let stages = crate::config::RouterConfig::default().stage_table(None);
            let copy_stages = crate::config::RouterConfig::default().stage_table(None);
            let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid");
            let members = Arc::clone(&registry) as Arc<dyn Members>;
            let (engine, task) = InProcess::start(spec, WorkerData::of(members, None, None));
            #[expect(clippy::disallowed_methods, reason = "test engine ends with runtime")]
            tokio::spawn(task);
            let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
            policies.set_engine(engine);
            let copied = doc.for_copies().expect("copies doc");
            let c = Copies::of(
                copied,
                Box::new(move |d| {
                    AppliedSpec::validate_in(d, &copy_stages, &[]).map_err(|e| e.to_string())
                }),
                Arc::clone(&registry),
                None,
                None,
            );
            let copies = *policies.copies.get_or_init(|| Box::leak(Box::new(c)));
            let deps = PipelineDeps::new(
                Arc::clone(&registry),
                Arc::clone(&policies),
                None,
                None,
                Duration::from_secs(60),
            );
            let pipeline = Arc::new(
                RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("pipeline"),
            );
            let comps = components(Arc::clone(&registry)).await;

            let gen_req = |ids: &[u32]| -> Arc<GenerateRequest> {
                Arc::new(
                    serde_json::from_value(json!({
                        "model": MODEL,
                        "input_ids": ids,
                        "sampling_params": { "max_new_tokens": 4 }
                    }))
                    .expect("gen"),
                )
            };
            let high_ids = vec![1_u32, 2];
            let victim_ids = vec![1_u32, 2, 3];

            let (vp, vpol, vcomps) = (
                Arc::clone(&pipeline),
                Arc::clone(&policies),
                Arc::clone(&comps),
            );
            let v_req = gen_req(&victim_ids);
            #[expect(clippy::disallowed_methods, reason = "concurrent victim task")]
            let victim = tokio::spawn(async move {
                placement::watched(
                    &vpol,
                    vp.execute_generate(
                        v_req,
                        None,
                        MODEL.into(),
                        vcomps,
                        Some(TenantRequestMeta::new(TenantKey::new("low"))),
                        None,
                        None,
                    ),
                )
                .await
            });

            tokio::time::timeout(Duration::from_secs(5), acq_entered.notified())
                .await
                .expect("victim entered client acquisition");

            let (hp, hpol, hcomps) = (
                Arc::clone(&pipeline),
                Arc::clone(&policies),
                Arc::clone(&comps),
            );
            let h_req = gen_req(&high_ids);
            #[expect(clippy::disallowed_methods, reason = "concurrent preemptor task")]
            let high = tokio::spawn(async move {
                placement::watched(
                    &hpol,
                    hp.execute_generate(
                        h_req,
                        Some(interactive_headers()),
                        MODEL.into(),
                        hcomps,
                        Some(TenantRequestMeta::new(TenantKey::new("high"))),
                        None,
                        None,
                    ),
                )
                .await
            });

            until("high preempts victim during client acquisition", || {
                engine_metric_total(&policies, "smg_policy_admission_preempted_total{") == 1
            })
            .await;

            acq_release.notify_waiters();
            tokio::time::timeout(Duration::from_secs(5), live_entered.notified())
                .await
                .expect("high reached live worker");

            if requeue_succeeds {
                until("victim entered requeue hold and high copy finished", || {
                    engine_metric_total(&policies, "smg_policy_admission_held{") == 1
                        && trial.started.load(Ordering::SeqCst) >= 1
                })
                .await;
                assert_eq!(
                    trial.started.load(Ordering::SeqCst),
                    1,
                    "shadow must not start while preempted victim waits in requeue hold"
                );
                assert_eq!(
                    *trial.seen_input_ids.lock().expect("trial ids"),
                    vec![high_ids.clone()],
                    "victim copy must wait until requeue dispatches live"
                );
                live_release.notify_one();
                let high_resp = tokio::time::timeout(Duration::from_secs(5), high)
                    .await
                    .expect("high finished")
                    .expect("high task");
                assert_eq!(high_resp.status(), http::StatusCode::OK);
                let victim_resp = tokio::time::timeout(Duration::from_secs(5), victim)
                    .await
                    .expect("requeued victim finished")
                    .expect("victim task");
                assert_eq!(victim_resp.status(), http::StatusCode::OK);
                until("requeued shadow copy settled", || {
                    trial.started.load(Ordering::SeqCst) == 2 && free(copies) == (1024, 64 << 20)
                })
                .await;
                assert_eq!(live.started.load(Ordering::SeqCst), 2);
                assert_eq!(trial.started.load(Ordering::SeqCst), 2);
                let mut seen = trial.seen_input_ids.lock().expect("trial ids").clone();
                seen.sort();
                assert_eq!(seen, vec![high_ids, victim_ids]);
            } else {
                let victim_resp = tokio::time::timeout(Duration::from_secs(5), victim)
                    .await
                    .expect("victim timed out in requeue")
                    .expect("victim task");
                assert_eq!(victim_resp.status(), http::StatusCode::TOO_MANY_REQUESTS);
                live_release.notify_one();
                let high_resp = tokio::time::timeout(Duration::from_secs(5), high)
                    .await
                    .expect("high finished")
                    .expect("high task");
                assert_eq!(high_resp.status(), http::StatusCode::OK);
                until("copies idle after 429 preemption", || {
                    trial.started.load(Ordering::SeqCst) >= 1 && free(copies) == (1024, 64 << 20)
                })
                .await;
                assert_eq!(
                    live.started.load(Ordering::SeqCst),
                    1,
                    "only the high-priority request should reach the live worker"
                );
                assert_eq!(
                    trial.started.load(Ordering::SeqCst),
                    1,
                    "preempted /generate that times out with 429 must never reach a shadow worker"
                );
                assert_eq!(
                    *trial.seen_input_ids.lock().expect("trial ids"),
                    vec![high_ids],
                    "shadow must see only the dispatched live request"
                );
            }
        });
        assert!(
            dropped(&page).is_empty(),
            "requeue_succeeds={requeue_succeeds}: {page}"
        );
        let expected_count = if requeue_succeeds { 2 } else { 1 };
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "ok", expected_count),
                mirror_answer("shadow", "ok", expected_count),
            ],
            "requeue_succeeds={requeue_succeeds}: {page}"
        );
    }
}
