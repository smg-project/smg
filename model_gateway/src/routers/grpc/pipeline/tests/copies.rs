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
    inference_pool::InferencePoolKey,
    runtime::{StallReason, WorkerLoadObserver},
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
                Copies, GrpcCopy, LiveMirror, RequestCopy,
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
        _: &RequestFacts<'_>,
        _: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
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
