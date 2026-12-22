use axum::http::header::RETRY_AFTER;
use futures::future::{select, Either};
use openai_protocol::model_card::ModelCard;

use super::*;
use crate::app_context::worker_follower_tests::{
    front_address, lease_dir, replica_over, unproven_list::scripted::ScriptedController,
};

const MODEL_A: &str = "model-a";
const MODEL_B: &str = "model-b";
const GHOST: &str = "ghost-model";

fn holding_spec_wide(mode: WorkerSelectionMode) -> PolicySpec {
    let (pool, plan) = match mode {
        WorkerSelectionMode::Regular => ("single", r#""profile":"p""#),
        WorkerSelectionMode::PrefillDecode => (
            "prefill",
            r#""plan":"pd-pair","profile":{"prefill":"p","decode":"p"}"#,
        ),
        WorkerSelectionMode::EncodePrefillDecode => (
            "prefill",
            r#""plan":"epd","profile":{"encode":"p","prefill":"p","decode":"p"}"#,
        ),
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{{"*":{{"max_priority":100}}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{
                "load_limits":{{"{pool}":[{{"limit":4,"metrics":[{{"name":"sent.requests"}}]}}]}},
                "scheduler":{{"mode":"enforce","retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":4,"timeout_ms":30000}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},{plan},"admission":"batch"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

fn ctx_for(app: &AppContext, model: &str, epd: bool) -> RequestContext {
    let body = serde_json::json!({"model": model, "text": "Hello"});
    let registry = Arc::clone(&app.worker_registry);
    let mut ctx = prepared_ctx_of(registry, Some(AcceptedAt::clock_now()), body);
    ctx.input.model_id = model.to_owned();
    if epd {
        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
    }
    ctx
}

async fn while_pending<S: Future, R: std::fmt::Debug>(
    held: &mut (impl Future<Output = R> + Unpin),
    step: S,
) -> S::Output {
    let step = std::pin::pin!(step);
    match select(step, held).await {
        Either::Left((done, _)) => done,
        Either::Right((answered, _)) => panic!("the held request is answered {answered:?}"),
    }
}

struct LiveVllmEngines {
    stops: Vec<oneshot::Sender<()>>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl LiveVllmEngines {
    // Live vLLM gRPC endpoints keep the controller's load/KV dials from vetoing model-a
    // Unreachable while waiting for the restarted controller's worker list to prove.
    #[expect(
        clippy::disallowed_methods,
        reason = "test helper spawns mock gRPC servers stopped and joined before test exit"
    )]
    async fn start(count: usize) -> (Vec<u16>, Self) {
        let mut ports = Vec::with_capacity(count);
        let mut stops = Vec::with_capacity(count);
        let mut tasks = Vec::with_capacity(count);
        for _ in 0..count {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind mock vllm gRPC listener");
            let port = listener.local_addr().expect("mock listener addr").port();
            let config = Arc::new(mock_worker::config::Config {
                http_count: 0,
                grpc_base_port: port,
                grpc_count: 1,
                grpc_wire: mock_worker::config::SchedulerWire::Vllm,
                ..mock_worker::config::Config::default()
            });
            mock_worker::overrides::fresh_for_port(port);
            let (stop, stopped) = oneshot::channel::<()>();
            let task = tokio::spawn(mock_worker::grpc::serve_with_listener_until(
                config,
                listener,
                async move {
                    let _ = stopped.await;
                },
            ));
            ports.push(port);
            stops.push(stop);
            tasks.push(task);
        }
        (ports, Self { stops, tasks })
    }

    async fn stop(self) {
        for stop in self.stops {
            stop.send(()).expect("mock vllm server stopped prematurely");
        }
        for task in self.tasks {
            task.await.expect("mock vllm server task panicked");
        }
    }
}

fn tell_model(
    store: &MemoryStore,
    holder: &Objects<Members>,
    mode: WorkerSelectionMode,
    model: &str,
    ports: &[u16],
) {
    match mode {
        WorkerSelectionMode::Regular => {
            let url = format!("grpc://127.0.0.1:{}", ports[0]);
            tell_over(store, holder, &url, Role::Single, model, WireModes::GRPC);
        }
        WorkerSelectionMode::PrefillDecode => {
            let prefill = format!("grpc://127.0.0.1:{}", ports[0]);
            let decode = format!("grpc://127.0.0.1:{}", ports[1]);
            tell_over(
                store,
                holder,
                &prefill,
                Role::Prefill,
                model,
                WireModes::GRPC,
            );
            tell_over(store, holder, &decode, Role::Decode, model, WireModes::GRPC);
        }
        WorkerSelectionMode::EncodePrefillDecode => {
            let fleet = ec_registry(
                model,
                &[
                    (ports[0], WorkerType::Encode, "ECCPUConnector"),
                    (ports[1], WorkerType::Prefill, "ECCPUConnector"),
                    (ports[2], WorkerType::Decode, "ECCPUConnector"),
                ],
            );
            for worker in fleet.get_all() {
                let mut stated = worker_host::facts(worker.as_ref(), None);
                stated.incarnation = 1;
                stated.encode = encode_offer(worker.as_ref());
                let id = holder
                    .upsert(store, stated, Registrant::Control)
                    .expect("the controller's store takes the row")
                    .id();
                let revision = holder.read_row(id).expect("the row stands").revision;
                holder.connect_row(store, id, revision);
            }
        }
    }
}

fn pool_empty(app: &AppContext, mode: WorkerSelectionMode, model: &str) -> bool {
    let snapshot = app.worker_registry.get_canonical_routing_snapshot(model);
    match mode {
        WorkerSelectionMode::Regular => snapshot.pool(RoutingPool::GrpcPipelineRegular).is_empty(),
        WorkerSelectionMode::PrefillDecode => {
            snapshot.pool(RoutingPool::GrpcPrefill).is_empty()
                && snapshot.pool(RoutingPool::GrpcDecode).is_empty()
        }
        WorkerSelectionMode::EncodePrefillDecode => {
            snapshot.pool(RoutingPool::GrpcEncode).is_empty()
                && snapshot.pool(RoutingPool::GrpcPrefill).is_empty()
                && snapshot.pool(RoutingPool::GrpcDecode).is_empty()
        }
    }
}

fn assert_503_with_retry_after(refusal: &Response, label: &str) {
    assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE, "{label}");
    assert_eq!(
        error::extract_error_code_from_response(refusal),
        placement::NO_AVAILABLE_WORKERS_CODE,
        "{label}"
    );
    let hint = refusal
        .headers()
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok());
    assert_eq!(hint, Some("1"), "{label}");
}

fn assert_404_not_found(refusal: &Response, label: &str) {
    assert_eq!(refusal.status(), StatusCode::NOT_FOUND, "{label}");
    assert_eq!(
        error::extract_error_code_from_response(refusal),
        placement::MODEL_NOT_FOUND_CODE,
        "{label}"
    );
    assert!(!refusal.headers().contains_key(RETRY_AFTER), "{label}");
}

async fn held_grpc_missing_model_after_restart(
    mode: WorkerSelectionMode,
    base_ports: Option<[u16; 2]>,
) {
    let epd = matches!(mode, WorkerSelectionMode::EncodePrefillDecode);
    let (ports_a, ports_b, engines) = match mode {
        WorkerSelectionMode::Regular => {
            let [a, b] = base_ports.expect("regular ports");
            (vec![a], vec![b], None)
        }
        WorkerSelectionMode::PrefillDecode => {
            let [a, b] = base_ports.expect("pair ports");
            (vec![a, a + 1], vec![b, b + 1], None)
        }
        WorkerSelectionMode::EncodePrefillDecode => {
            let (live, engines) = LiveVllmEngines::start(6).await;
            (live[0..3].to_vec(), live[3..6].to_vec(), Some(engines))
        }
    };
    let spec_doc = holding_spec_wide(mode);
    let pushed = spec_doc.digest().expect("the spec's digest");
    let dir = lease_dir();
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    let written = serde_json::to_vec(&spec_doc).expect("the spec's text");
    std::fs::write(&spec, written).expect("the spec is written");

    let first = replica_over(&lease, &spec).await;
    let first_addr = first
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut first_ready = first.readiness();
    let (store1, holder1) = (first.store(), first.workers());
    let (stop1, stopped1) = oneshot::channel::<()>();
    let served1 = first.serve(async {
        let _ = stopped1.await;
    });

    let body = async {
        assert_eq!(
            first_ready.wait_for(State::Leader).await,
            Some(State::Leader)
        );
        tell_model(&store1, &holder1, mode, MODEL_A, &ports_a);
        tell_model(&store1, &holder1, mode, MODEL_B, &ports_b);
        let (front, behind) = front_address(first_addr).await;
        let expected_workers = match mode {
            WorkerSelectionMode::Regular => 2,
            WorkerSelectionMode::PrefillDecode => 4,
            WorkerSelectionMode::EncodePrefillDecode => 6,
        };
        let settings = if epd {
            encode_config(None)
        } else {
            RouterConfig::default()
        };
        let (app, stage) = stage_at(front, settings, pushed, expected_workers, mode).await;
        let led = app
            .policy_registry
            .controller()
            .expect("the controller link")
            .link
            .term_floor();

        stop1.send(()).expect("the first run still serves");
        until("the session's end", || !stands(&app)).await;

        let second = replica_over(&lease, &spec).await;
        let second_addr = second
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut second_ready = second.readiness();
        let (store2, holder2) = (second.store(), second.workers());
        let (stop2, stopped2) = oneshot::channel::<()>();
        let served2 = second.serve(async {
            let _ = stopped2.await;
        });

        let under_second = async {
            assert_eq!(
                second_ready.wait_for(State::Leader).await,
                Some(State::Leader)
            );
            behind.send_replace(second_addr);
            let reconnected = || {
                stands(&app)
                    && app
                        .policy_registry
                        .controller()
                        .is_some_and(|under| under.link.term_floor() > led)
            };
            until("the session with the restarted controller", reconnected).await;
            tell_model(&store2, &holder2, mode, MODEL_A, &ports_a);

            let mut ctx_b = ctx_for(&app, MODEL_B, epd);
            let mut held_b = Box::pin(stage.execute(&mut ctx_b));
            let past_one_ask = Duration::from_millis(1_300);
            while_pending(&mut held_b, tokio::time::sleep(past_one_ask)).await;

            // Leave `held_b` unpolled until the proven list's relist drops `MODEL_B`.
            until("the restarted controller drops model-b", || {
                pool_empty(&app, mode, MODEL_B)
            })
            .await;

            let refusal_b = tokio::time::timeout(WITHIN, held_b)
                .await
                .expect("the held request answers once the list is proven")
                .expect_err("model-b was not registered again");
            assert_503_with_retry_after(&refusal_b, "held gRPC request for missing model-b");
            assert!(ctx_b.state.workers.is_none());

            let mut fresh_a = ctx_for(&app, MODEL_A, epd);
            stage
                .execute(&mut fresh_a)
                .await
                .expect("re-registered model-a still serves");

            let mut fresh_b = ctx_for(&app, MODEL_B, epd);
            let refusal_fresh = stage
                .execute(&mut fresh_b)
                .await
                .expect_err("fresh request after relist sees no model-b");
            assert_404_not_found(&refusal_fresh, "fresh gRPC request after relist");

            let mut fresh_ghost = ctx_for(&app, GHOST, epd);
            let refusal_ghost = stage
                .execute(&mut fresh_ghost)
                .await
                .expect_err("unknown model stays 404");
            assert_404_not_found(&refusal_ghost, "unknown gRPC model");

            stop2.send(()).expect("the second run still serves");
        };
        let (served2, ()) = tokio::join!(served2, under_second);
        served2.expect("the second run stops clean");
    };
    let (served1, ()) = tokio::join!(served1, body);
    served1.expect("the first run stops clean");
    if let Some(engines) = engines {
        engines.stop().await;
    }
}

#[tokio::test]
async fn a_held_grpc_single_request_whose_model_is_absent_once_proven_answers_503() {
    Box::pin(held_grpc_missing_model_after_restart(
        WorkerSelectionMode::Regular,
        Some([8501, 8503]),
    ))
    .await;
}

#[tokio::test]
async fn a_held_grpc_pair_request_whose_model_is_absent_once_proven_answers_503() {
    Box::pin(held_grpc_missing_model_after_restart(
        WorkerSelectionMode::PrefillDecode,
        Some([8511, 8513]),
    ))
    .await;
}

#[tokio::test]
async fn a_held_grpc_epd_request_whose_model_is_absent_once_proven_answers_503() {
    Box::pin(held_grpc_missing_model_after_restart(
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    ))
    .await;
}

fn unheld_regular_spec() -> PolicySpec {
    serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("unheld regular spec")
}

fn register_grpc_mode_workers(
    app: &AppContext,
    mode: WorkerSelectionMode,
    model: &str,
    base_port: u16,
) -> Vec<String> {
    match mode {
        WorkerSelectionMode::Regular => {
            let url = format!("grpc://127.0.0.1:{base_port}");
            let worker = grpc_worker(&url, model, RuntimeType::Sglang, &[]);
            app.worker_registry.register(worker);
            vec![url]
        }
        WorkerSelectionMode::PrefillDecode => {
            let prefill = format!("grpc://127.0.0.1:{base_port}");
            let decode = format!("grpc://127.0.0.1:{}", base_port + 1);
            for (url, role) in [
                (&prefill, WorkerType::Prefill),
                (&decode, WorkerType::Decode),
            ] {
                let worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new(model))
                        .worker_type(role)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::Sglang)
                        .build(),
                );
                worker.set_status(WorkerStatus::Ready);
                app.worker_registry.register(worker);
            }
            vec![prefill, decode]
        }
        WorkerSelectionMode::EncodePrefillDecode => {
            let fleet = ec_registry(
                model,
                &[
                    (base_port, WorkerType::Encode, "ECCPUConnector"),
                    (base_port + 1, WorkerType::Prefill, "ECCPUConnector"),
                    (base_port + 2, WorkerType::Decode, "ECCPUConnector"),
                ],
            );
            let mut urls = Vec::new();
            for worker in fleet.get_all() {
                urls.push(worker.url().to_owned());
                app.worker_registry.register(worker);
            }
            urls
        }
    }
}

async fn check_initial_busy_relist_and_late(
    mode: WorkerSelectionMode,
    spec_doc: PolicySpec,
    base_port: u16,
) {
    let epd = matches!(mode, WorkerSelectionMode::EncodePrefillDecode);
    let pushed = spec_doc.digest().expect("spec digest");
    let spec_json = serde_json::to_string(&spec_doc).expect("spec json");
    let mut ctrl = ScriptedController::start(4, Some(&spec_json)).await;
    let settings = if epd {
        encode_config(None)
    } else {
        RouterConfig::default()
    };
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        ..settings
    };
    let app = AppContext::from_config(config, 60, None, None)
        .await
        .expect("gateway starts");
    until("session open", || stands(&app)).await;
    let engine = app.policy_registry.engine().expect("engine runs");
    until("spec applied", || engine.spec().digest() == Some(pushed)).await;
    let stage = WorkerSelectionStage::new(
        Arc::clone(&app.worker_registry),
        Arc::clone(&app.policy_registry),
        mode,
        None,
    );

    let urls = register_grpc_mode_workers(&app, mode, MODEL_B, base_port);
    placement::controller_answers_within(WITHIN, async {
        let mut ctx_busy = ctx_for(&app, MODEL_B, epd);
        let mut exec_busy = Box::pin(stage.execute(&mut ctx_busy));
        let req = while_pending(&mut exec_busy, ctrl.next_request()).await;
        for url in &urls {
            app.worker_registry.remove_by_url(url);
        }
        ctrl.send_busy(&req, 2);
        let refusal = tokio::time::timeout(WITHIN, exec_busy)
            .await
            .expect("busy request finishes")
            .expect_err("relisted pool refuses");
        assert_503_with_retry_after(&refusal, "initial Busy before relist answers 503");
    })
    .await;

    let urls = register_grpc_mode_workers(&app, mode, MODEL_B, base_port);
    placement::controller_answers_within(Duration::from_millis(30), async {
        let mut ctx_late = ctx_for(&app, MODEL_B, epd);
        let mut exec_late = Box::pin(stage.execute(&mut ctx_late));
        assert!(
            futures::poll!(&mut exec_late).is_pending(),
            "late ask stays pending until deadline"
        );
        let _req = ctrl.next_request().await;
        for url in &urls {
            app.worker_registry.remove_by_url(url);
        }
        let refusal = tokio::time::timeout(WITHIN, exec_late)
            .await
            .expect("late request finishes")
            .expect_err("emptied pool refuses");
        assert_404_not_found(&refusal, "unheld Late timeout over emptied pool stays 404");
    })
    .await;
}

#[tokio::test]
async fn initial_busy_before_relist_answers_503_while_unheld_late_stays_404() {
    Box::pin(check_initial_busy_relist_and_late(
        WorkerSelectionMode::PrefillDecode,
        holding_spec_wide(WorkerSelectionMode::PrefillDecode),
        8531,
    ))
    .await;
    Box::pin(check_initial_busy_relist_and_late(
        WorkerSelectionMode::EncodePrefillDecode,
        holding_spec_wide(WorkerSelectionMode::EncodePrefillDecode),
        8541,
    ))
    .await;
    Box::pin(check_initial_busy_relist_and_late(
        WorkerSelectionMode::Regular,
        unheld_regular_spec(),
        8551,
    ))
    .await;
}
