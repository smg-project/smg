#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{collections::BTreeMap, future::Future, net::SocketAddr, sync::Arc, time::Duration};

use futures::FutureExt;
use llm_tokenizer::registry::TokenizerRegistry;
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use openai_protocol::generate::GenerateRequest;
use smg_grand_central::{
    document::PolicySpec,
    engine::{Role, WireModes, WorkerId as StoreWorkerId},
    service::controller::{Controller, Scope, State},
    store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts},
    worker_host::{Members, Objects},
};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerType},
    metrics::series::{self as worker_series, WorkerSeries, WorkerSeriesRecorder},
    model_card::ModelCard,
    registry::RemoteWorkerState,
    test_support::no_health_check,
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerSpec},
};
use tokio::{runtime::Builder, sync::oneshot};

use super::spawn_worker_event_reactions;
use crate::{
    app_context::{
        worker_follower_tests::{controller_config, link, until, ANSWER_WAIT_MS, MODEL},
        AppContext,
    },
    config::RouterConfig,
    observability::logging::test_support::every_line,
    routers::{
        common::pd_admission,
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::stages::{WorkerSelectionMode, WorkerSelectionStage},
            context::{PreparationOutput, RequestContext, SharedComponents, WorkerSelection},
            regular::symphony::template::Templates,
            utils::ParserResolver,
        },
    },
};

struct ScrapedMetrics {
    handle: PrometheusHandle,
    series: Arc<WorkerSeries>,
}

impl ScrapedMetrics {
    fn render(&self) -> String {
        let mut out = self.handle.render();
        self.series.render_into(&mut out);
        out
    }
}

fn counted_alone<F: Future<Output = ()>>(turns: impl FnOnce(ScrapedMetrics) -> F) {
    let series = Arc::clone(worker_series::installed_or_default());
    let inner = PrometheusBuilder::new().build_recorder();
    let handle = inner.handle();
    let recorder = WorkerSeriesRecorder::new(inner, Arc::clone(&series));
    let runtime = Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    let scraped = ScrapedMetrics { handle, series };
    metrics::with_local_recorder(&recorder, || runtime.block_on(turns(scraped)));
}

async fn pair_controller() -> (Controller, tempfile::NamedTempFile) {
    let spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    let written = serde_json::to_vec(&spec).expect("pair spec json");
    let file = tempfile::NamedTempFile::new().expect("spec file");
    std::fs::write(file.path(), written).expect("write spec");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("controller binds");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    controller
        .spec_file(file.path())
        .await
        .expect("controller loads spec");
    (controller, file)
}

fn upsert_ready_with_wire(
    store: &MemoryStore,
    holder: &Objects<Members>,
    url: &str,
    role: Role,
    wire_modes: WireModes,
    max_running: Option<u32>,
    labels: BTreeMap<String, String>,
) -> StoreWorkerId {
    let facts = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        wire_modes,
        labels,
        max_running,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let id = holder
        .upsert(store, facts, Registrant::Control)
        .expect("controller takes row")
        .id();
    let revision = holder.read_row(id).expect("row stands").revision;
    holder.connect_row(store, id, revision);
    id
}

fn upsert_ready(
    store: &MemoryStore,
    holder: &Objects<Members>,
    url: &str,
    role: Role,
    max_running: Option<u32>,
    labels: BTreeMap<String, String>,
) -> StoreWorkerId {
    upsert_ready_with_wire(
        store,
        holder,
        url,
        role,
        WireModes::GRPC,
        max_running,
        labels,
    )
}

fn gauge_value(rendered: &str, worker_url: &str) -> Option<f64> {
    let needle = format!("worker=\"{worker_url}\"");
    rendered
        .lines()
        .find(|line| line.starts_with("smg_pd_admission_window{") && line.contains(&needle))
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, val)| val.parse::<f64>().ok())
}

fn waits_total(rendered: &str) -> u64 {
    rendered
        .lines()
        .find(|line| {
            line.starts_with("smg_pd_admission_waits_total ")
                || line.starts_with("smg_pd_admission_waits_total{")
        })
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, val)| val.parse::<u64>().ok())
        .unwrap_or(0)
}

fn generate_ctx(app: &AppContext) -> RequestContext {
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizers))),
        tokenizer_registry: tokenizers,
        worker_registry: Arc::clone(&app.worker_registry),
        parser_resolver: ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: false,
        tokenizer_load_failures: Arc::default(),
    });
    let request: GenerateRequest =
        serde_json::from_value(serde_json::json!({ "model": MODEL, "text": "hello" }))
            .expect("generate request");
    let mut ctx =
        RequestContext::for_generate(Arc::new(request), None, MODEL.to_owned(), components);
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![1, 2, 3],
    });
    ctx
}

async fn remote_gateway(address: SocketAddr, urls: &[&str]) -> Arc<AppContext> {
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(address.to_string()),
        grand_central_answer_wait_ms: ANSWER_WAIT_MS,
        disable_tokenizer_autoload: true,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    spawn_worker_event_reactions(&app);
    until("followed workers ready", || {
        let workers = app.worker_registry.get_all();
        workers.len() == urls.len()
            && urls
                .iter()
                .all(|url| workers.iter().any(|w| w.url() == *url && w.is_healthy()))
    })
    .await;
    until("controller session stands", || link(&app).stands()).await;
    app
}

/// A remote gateway holds a second PD decode request past a worker's `WorkerFacts.max_running`
/// window and publishes `smg_pd_admission_window`.
#[test]
fn remote_gateway_holds_decode_past_row_max_running_and_publishes_window() {
    const PREFILL: &str = "grpc://127.0.0.1:18401";
    const DECODE: &str = "grpc://127.0.0.1:18402";

    counted_alone(|counted| async move {
        let (controller, _spec) = pair_controller().await;
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("gateway scope");
        let mut readiness = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = controller.serve(async {
            let _ = stopped.await;
        });

        let gateway = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            upsert_ready(
                &store,
                &holder,
                PREFILL,
                Role::Prefill,
                None,
                BTreeMap::new(),
            );
            upsert_ready(
                &store,
                &holder,
                DECODE,
                Role::Decode,
                Some(1),
                BTreeMap::new(),
            );
            let app = remote_gateway(address, &[PREFILL, DECODE]).await;
            let pushed = PolicySpec::pair_presets("round_robin", "round_robin")
                .expect("pair presets")
                .digest()
                .expect("digest");
            let engine = app.policy_registry.engine().expect("engine runs");
            until("pair spec pushed", || {
                engine.spec().digest() == Some(pushed)
            })
            .await;

            let stage = WorkerSelectionStage::new(
                Arc::clone(&app.worker_registry),
                Arc::clone(&app.policy_registry),
                WorkerSelectionMode::PrefillDecode,
                None,
            );
            let mut ctx = generate_ctx(&app);
            stage.execute(&mut ctx).await.expect("remote pair selected");
            let Some(WorkerSelection::Disaggregated { decode, .. }) = ctx.state.workers.take()
            else {
                panic!("expected disaggregated selection");
            };
            let decode_worker = Arc::clone(decode.worker());
            assert_eq!(decode_worker.url(), DECODE);
            assert_eq!(decode_worker.max_running_requests(), Some(1));

            let first = pd_admission::admit_decode(&decode_worker, || None, MODEL, 1)
                .await
                .expect("first admitted")
                .expect("first holds a claim");

            let mut second = Box::pin(pd_admission::admit_decode(
                &decode_worker,
                || None,
                MODEL,
                1,
            ));
            assert!(
                second.as_mut().now_or_never().is_none(),
                "second request must wait while the single decode room is held"
            );
            assert_eq!(decode_worker.pd_admitted(), 1);
            assert_eq!(decode_worker.pd_waiting_rooms(), 1);

            let waits_before = waits_total(&counted.render());
            drop(first);
            let _second_guard = tokio::time::timeout(Duration::from_secs(2), second)
                .await
                .expect("second admitted after release")
                .expect("second not shed")
                .expect("second holds a claim");
            assert_eq!(waits_total(&counted.render()), waits_before + 1);

            until("decode window gauge published", || {
                gauge_value(&counted.render(), DECODE) == Some(1.0)
            })
            .await;
            assert_eq!(gauge_value(&counted.render(), PREFILL), None);

            stop.send(()).expect("stop controller");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("controller stops cleanly");
    });
}

/// A remote gateway publishes `smg_pd_admission_window` for a labelled decode worker and updates
/// it without warning when the controller rebuilds the row.
#[test]
fn remote_gateway_publishes_and_follows_rebuilt_decode_window() {
    const DECODE: &str = "grpc://127.0.0.1:18403";

    counted_alone(|counted| async move {
        let logs = every_line();
        let (controller, _spec) = pair_controller().await;
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("gateway scope");
        let mut readiness = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = controller.serve(async {
            let _ = stopped.await;
        });

        let gateway = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            upsert_ready(
                &store,
                &holder,
                DECODE,
                Role::Decode,
                None,
                BTreeMap::from([("max_running_requests".to_owned(), "64".to_owned())]),
            );
            let app = remote_gateway(address, &[DECODE]).await;
            until("initial window gauge", || {
                gauge_value(&counted.render(), DECODE) == Some(64.0)
            })
            .await;

            upsert_ready(
                &store,
                &holder,
                DECODE,
                Role::Decode,
                None,
                BTreeMap::from([("max_running_requests".to_owned(), "32".to_owned())]),
            );
            until("rebuilt label window gauge", || {
                gauge_value(&counted.render(), DECODE) == Some(32.0)
            })
            .await;

            upsert_ready(
                &store,
                &holder,
                DECODE,
                Role::Decode,
                Some(16),
                BTreeMap::new(),
            );
            until("rebuilt row max_running gauge", || {
                gauge_value(&counted.render(), DECODE) == Some(16.0)
            })
            .await;
            assert!(!logs.contain("PD admission is off for this decode worker"));
            drop(app);
            stop.send(()).expect("stop controller");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("controller stops cleanly");
    });
}

/// A followed decode worker without a running limit publishes zero and warns once, not again on
/// rebuild; a prefill worker without a limit is neither published nor warned.
#[test]
fn remote_gateway_warns_once_and_publishes_zero_for_unbounded_decode() {
    const PREFILL: &str = "grpc://127.0.0.1:18404";
    const DECODE: &str = "grpc://127.0.0.1:18405";

    counted_alone(|counted| async move {
        let logs = every_line();
        let (controller, _spec) = pair_controller().await;
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("gateway scope");
        let mut readiness = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = controller.serve(async {
            let _ = stopped.await;
        });

        let gateway = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            upsert_ready(
                &store,
                &holder,
                PREFILL,
                Role::Prefill,
                None,
                BTreeMap::new(),
            );
            upsert_ready(&store, &holder, DECODE, Role::Decode, None, BTreeMap::new());
            let app = remote_gateway(address, &[PREFILL, DECODE]).await;
            until("zero decode gauge published", || {
                gauge_value(&counted.render(), DECODE) == Some(0.0)
            })
            .await;
            assert_eq!(gauge_value(&counted.render(), PREFILL), None);

            // Rebuilding the same decode worker with another label must not repeat the warning.
            upsert_ready(
                &store,
                &holder,
                DECODE,
                Role::Decode,
                None,
                BTreeMap::from([("tier".to_owned(), "gold".to_owned())]),
            );
            until("rebuilt worker carries new label", || {
                app.worker_registry.get_by_url(DECODE).is_some_and(|w| {
                    w.metadata().spec.labels.get("tier").map(String::as_str) == Some("gold")
                })
            })
            .await;
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            logs.assert(|lines| {
                let decode_lines: Vec<&&str> = lines
                    .iter()
                    .filter(|line| {
                        line.contains("PD admission is off for this decode worker")
                            && line.contains(DECODE)
                    })
                    .collect();
                let prefill_warns = lines
                    .iter()
                    .filter(|line| {
                        line.contains("PD admission is off for this decode worker")
                            && line.contains(PREFILL)
                    })
                    .count();
                match (decode_lines.as_slice(), prefill_warns) {
                    ([line], 0)
                        if line.contains("max_running")
                            && line.contains("controller row")
                            && !line.contains("--disable-load-monitoring") =>
                    {
                        Ok(())
                    }
                    _ => Err(format!(
                        "expected 1 remote decode warning naming max_running/controller row and 0 prefill warnings, got ({decode_lines:?}, {prefill_warns})"
                    )),
                }
            });

            // Adding a running window later moves the gauge off zero.
            upsert_ready(
                &store,
                &holder,
                DECODE,
                Role::Decode,
                Some(8),
                BTreeMap::new(),
            );
            until("updated window gauge", || {
                gauge_value(&counted.render(), DECODE) == Some(8.0)
            })
            .await;

            stop.send(()).expect("stop controller");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("controller stops cleanly");
    });
}

fn load_stating(window: i32) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            max_running_requests: window,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn mesh_decode_state(
    worker_id: &str,
    url: &str,
    version: u64,
    label_window: Option<&str>,
) -> RemoteWorkerState {
    let mut spec = WorkerSpec::new(url);
    spec.worker_type = WorkerType::Decode;
    spec.connection_mode = ConnectionMode::Grpc;
    spec.models = vec![ModelCard::new(MODEL)].into();
    spec.health.disable_health_check = Some(true);
    if let Some(window) = label_window {
        spec.labels
            .insert("max_running_requests".to_owned(), window.to_owned());
    }
    RemoteWorkerState {
        worker_id: worker_id.to_owned(),
        model_id: MODEL.to_owned(),
        url: url.to_owned(),
        health: true,
        version,
        spec: serde_json::to_vec(&spec).expect("encode spec"),
    }
}

async fn standalone_gateway() -> Arc<AppContext> {
    let config = RouterConfig {
        disable_tokenizer_autoload: true,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("standalone gateway starts"),
    );
    spawn_worker_event_reactions(&app);
    tokio::task::yield_now().await;
    app
}

/// Reducing a followed decoder's `max_running` from 2 to 1 prevents a waiter
/// queued on the predecessor handle from reclaiming the second slot when one
/// of two outstanding claims drops.
#[test]
fn remote_gateway_enforces_reduced_controller_window_on_queued_waiter() {
    const DECODE: &str = "grpc://127.0.0.1:18406";

    counted_alone(|counted| async move {
        let (controller, _spec) = pair_controller().await;
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("gateway scope");
        let mut readiness = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = controller.serve(async {
            let _ = stopped.await;
        });

        let gateway = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            upsert_ready(
                &store,
                &holder,
                DECODE,
                Role::Decode,
                Some(2),
                BTreeMap::new(),
            );
            let app = remote_gateway(address, &[DECODE]).await;
            until("initial window 2 gauge", || {
                gauge_value(&counted.render(), DECODE) == Some(2.0)
            })
            .await;

            let old_decode = app
                .worker_registry
                .get_by_url(DECODE)
                .expect("decode worker present");
            let first = pd_admission::admit_decode(&old_decode, || None, MODEL, 1)
                .await
                .expect("first admitted")
                .expect("first holds a claim");
            let second = pd_admission::admit_decode(&old_decode, || None, MODEL, 1)
                .await
                .expect("second admitted")
                .expect("second holds a claim");
            assert_eq!(old_decode.pd_admitted(), 2);

            // Queue a third dispatch on the predecessor handle before the row narrows.
            let mut third = Box::pin(pd_admission::admit_decode(&old_decode, || None, MODEL, 1));
            assert!(
                third.as_mut().now_or_never().is_none(),
                "third request must wait while both rooms are held"
            );
            assert_eq!(old_decode.pd_waiting_rooms(), 1);

            // Narrow the controller row's window from 2 to 1.
            upsert_ready(
                &store,
                &holder,
                DECODE,
                Role::Decode,
                Some(1),
                BTreeMap::new(),
            );
            until("rebuilt worker carries window 1", || {
                app.worker_registry
                    .get_by_url(DECODE)
                    .is_some_and(|w| w.max_running_requests() == Some(1))
            })
            .await;
            until("narrowed gauge 1", || {
                gauge_value(&counted.render(), DECODE) == Some(1.0)
            })
            .await;

            // Dropping one claim brings admitted to 1, which still fills the reduced window.
            drop(first);
            tokio::time::sleep(Duration::from_millis(80)).await;
            assert!(
                third.as_mut().now_or_never().is_none(),
                "queued waiter must not claim a second slot after window shrank 2 -> 1"
            );
            assert_eq!(old_decode.pd_admitted(), 1);

            // Dropping the second claim frees the single room for the queued waiter.
            drop(second);
            let third_guard = tokio::time::timeout(Duration::from_secs(2), third)
                .await
                .expect("third admitted once window empties")
                .expect("third not shed")
                .expect("third holds a claim");
            assert_eq!(old_decode.pd_admitted(), 1);
            drop(third_guard);
            assert_eq!(old_decode.pd_admitted(), 0);

            stop.send(()).expect("stop controller");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("controller stops cleanly");
    });
}

/// Followed HTTP decode workers never claim decode rooms, so admission is off
/// (gauge = 0) and no missing-window warning is logged.
#[test]
fn remote_gateway_reports_http_decode_admission_off_without_warning() {
    const HTTP_DECODE: &str = "http://127.0.0.1:18407";

    counted_alone(|counted| async move {
        let logs = every_line();
        let (controller, _spec) = pair_controller().await;
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("gateway scope");
        let mut readiness = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = controller.serve(async {
            let _ = stopped.await;
        });

        let gateway = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            upsert_ready_with_wire(
                &store,
                &holder,
                HTTP_DECODE,
                Role::Decode,
                WireModes::HTTP,
                Some(8),
                BTreeMap::new(),
            );
            let app = remote_gateway(address, &[HTTP_DECODE]).await;
            until("http decode gauge published", || {
                gauge_value(&counted.render(), HTTP_DECODE).is_some()
            })
            .await;
            assert_eq!(gauge_value(&counted.render(), HTTP_DECODE), Some(0.0));
            let worker = app
                .worker_registry
                .get_by_url(HTTP_DECODE)
                .expect("http decode worker");
            assert_eq!(pd_admission::admission_window(worker.as_ref()), None);
            assert!(!logs.contain(HTTP_DECODE));

            stop.send(()).expect("stop controller");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("controller stops cleanly");
    });
}

/// Replacing a followed decode worker at the same URL with a prefill or
/// regular worker removes its `smg_pd_admission_window` gauge.
#[test]
fn remote_gateway_removes_decode_window_gauge_on_same_url_role_change() {
    const WORKER: &str = "grpc://127.0.0.1:18408";

    counted_alone(|counted| async move {
        let (controller, _spec) = pair_controller().await;
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("gateway scope");
        let mut readiness = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = controller.serve(async {
            let _ = stopped.await;
        });

        let gateway = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            upsert_ready(
                &store,
                &holder,
                WORKER,
                Role::Decode,
                Some(8),
                BTreeMap::new(),
            );
            let app = remote_gateway(address, &[WORKER]).await;
            until("decode gauge published", || {
                gauge_value(&counted.render(), WORKER) == Some(8.0)
            })
            .await;

            // Change the role at the same URL from Decode to Prefill.
            upsert_ready(
                &store,
                &holder,
                WORKER,
                Role::Prefill,
                Some(8),
                BTreeMap::new(),
            );
            until("worker replaced as prefill", || {
                app.worker_registry
                    .get_by_url(WORKER)
                    .is_some_and(|w| matches!(w.worker_type(), WorkerType::Prefill))
            })
            .await;
            until("decode gauge removed after role change", || {
                gauge_value(&counted.render(), WORKER).is_none()
            })
            .await;

            // Returning to Decode publishes again, then changing to Regular removes it again.
            upsert_ready(
                &store,
                &holder,
                WORKER,
                Role::Decode,
                Some(4),
                BTreeMap::new(),
            );
            until("decode gauge restored", || {
                gauge_value(&counted.render(), WORKER) == Some(4.0)
            })
            .await;
            upsert_ready(
                &store,
                &holder,
                WORKER,
                Role::Single,
                Some(4),
                BTreeMap::new(),
            );
            until("decode gauge removed for regular role", || {
                gauge_value(&counted.render(), WORKER).is_none()
            })
            .await;

            stop.send(()).expect("stop controller");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("controller stops cleanly");
    });
}

/// A retired mesh decoder's pending load notification cannot overwrite its
/// fixed-window replacement's `smg_pd_admission_window` gauge.
#[test]
fn retired_mesh_decoder_pending_load_move_does_not_overwrite_replacement_gauge() {
    const MESH_DECODE: &str = "grpc://127.0.0.1:18409";

    counted_alone(|counted| async move {
        let app = standalone_gateway().await;
        app.worker_registry
            .on_remote_worker_state(&mesh_decode_state("mesh-race-1", MESH_DECODE, 1, None));
        until("initial mesh decode zero gauge", || {
            gauge_value(&counted.render(), MESH_DECODE) == Some(0.0)
        })
        .await;

        let old = app
            .worker_registry
            .get_by_url(MESH_DECODE)
            .expect("mesh decode present");

        // Record a load move on `old` without yielding so its publisher wake is
        // queued behind the replacement that immediately follows.
        old.record_running_window(&load_stating(16));
        app.worker_registry
            .on_remote_worker_state(&mesh_decode_state("mesh-race-1", MESH_DECODE, 2, Some("4")));

        until("replacement carries fixed window 4", || {
            app.worker_registry
                .get_by_url(MESH_DECODE)
                .is_some_and(|w| w.max_running_requests() == Some(4))
        })
        .await;
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        assert_eq!(gauge_value(&counted.render(), MESH_DECODE), Some(4.0));

        // Even a later move recorded on the still-held retired Arc cannot overwrite 4.
        old.record_running_window(&load_stating(32));
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        assert_eq!(gauge_value(&counted.render(), MESH_DECODE), Some(4.0));
    });
}

/// Importing a windowless decode worker with `WorkerOrigin::Mesh` on a
/// standalone gateway publishes zero and logs the standalone warning once.
#[test]
fn mesh_decode_worker_publishes_zero_and_warns_with_standalone_advice() {
    const MESH_DECODE: &str = "grpc://127.0.0.1:18410";

    counted_alone(|counted| async move {
        let logs = every_line();
        let app = standalone_gateway().await;
        app.worker_registry
            .on_remote_worker_state(&mesh_decode_state("mesh-unbounded", MESH_DECODE, 1, None));
        until("mesh decode zero gauge published", || {
            gauge_value(&counted.render(), MESH_DECODE) == Some(0.0)
        })
        .await;
        logs.assert(|lines| {
            let warns: Vec<&&str> = lines
                .iter()
                .filter(|line| {
                    line.contains("PD admission is off for this decode worker")
                        && line.contains(MESH_DECODE)
                })
                .collect();
            match warns.as_slice() {
                [line] if line.contains("--disable-load-monitoring") => Ok(()),
                _ => Err(format!(
                    "expected 1 standalone decode warning for mesh worker, got {warns:?}"
                )),
            }
        });
    });
}

/// Removing and re-registering a followed decode worker announces it again;
/// channel lag recovery does not double-warn, prunes removed workers, and
/// drops the gauge for a same-URL role change that occurred during lag.
#[test]
fn followed_decode_reannounces_after_removal_and_recovers_after_lag() {
    const REJOIN: &str = "grpc://127.0.0.1:18411";
    const STAY: &str = "grpc://127.0.0.1:18412";
    const ROLE_FLIP: &str = "grpc://127.0.0.1:18413";
    const CHURN: &str = "grpc://127.0.0.1:18414";

    counted_alone(|counted| async move {
        let logs = every_line();
        let (controller, _spec) = pair_controller().await;
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("gateway scope");
        let mut readiness = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = controller.serve(async {
            let _ = stopped.await;
        });

        let gateway = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            let rejoin_id =
                upsert_ready(&store, &holder, REJOIN, Role::Decode, None, BTreeMap::new());
            upsert_ready(&store, &holder, STAY, Role::Decode, None, BTreeMap::new());
            upsert_ready(
                &store,
                &holder,
                ROLE_FLIP,
                Role::Decode,
                Some(6),
                BTreeMap::new(),
            );
            let app = remote_gateway(address, &[REJOIN, STAY, ROLE_FLIP]).await;
            until("initial decode gauges published", || {
                gauge_value(&counted.render(), REJOIN) == Some(0.0)
                    && gauge_value(&counted.render(), STAY) == Some(0.0)
                    && gauge_value(&counted.render(), ROLE_FLIP) == Some(6.0)
            })
            .await;

            // Remove and re-register REJOIN: it must be announced (and warned) a second time.
            let rev = holder.read_row(rejoin_id).expect("row stands").revision;
            assert!(holder.remove(&store, rejoin_id, rev).is_some());
            until("rejoin removed from gateway", || {
                app.worker_registry.get_by_url(REJOIN).is_none()
            })
            .await;
            until("rejoin gauge retired", || {
                gauge_value(&counted.render(), REJOIN).is_none()
            })
            .await;
            upsert_ready(&store, &holder, REJOIN, Role::Decode, None, BTreeMap::new());
            until("rejoin re-announced", || {
                gauge_value(&counted.render(), REJOIN) == Some(0.0)
            })
            .await;

            // Drive the event broadcast past its 1024-event capacity without yielding so
            // the task enters the `RecvError::Lagged` (`None`) walk while ROLE_FLIP
            // becomes Prefill and REJOIN is removed and absent during the walk.
            let role_flip_id = app
                .worker_registry
                .get_id_by_url(ROLE_FLIP)
                .expect("role flip id");
            let prefill: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(ROLE_FLIP)
                    .model(ModelCard::new(MODEL))
                    .worker_type(WorkerType::Prefill)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            assert!(app.worker_registry.replace(&role_flip_id, prefill));

            let rejoin_reg_id = app
                .worker_registry
                .get_id_by_url(REJOIN)
                .expect("rejoin reg id");
            assert!(app.worker_registry.remove(&rejoin_reg_id).is_some());

            let churn_worker = || -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(CHURN)
                        .model(ModelCard::new(MODEL))
                        .worker_type(WorkerType::Prefill)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .build(),
                )
            };
            let churn_id = app
                .worker_registry
                .register(churn_worker())
                .expect("register churn worker");
            for _ in 0..1_100 {
                assert!(app.worker_registry.replace(&churn_id, churn_worker()));
            }
            assert!(app.worker_registry.remove(&churn_id).is_some());

            until("lag walk clears role-flipped decode gauge", || {
                gauge_value(&counted.render(), ROLE_FLIP).is_none()
            })
            .await;
            for _ in 0..16 {
                tokio::task::yield_now().await;
            }

            // Re-registering REJOIN after the lag walk pruned it announces it a third time.
            let rejoin_again: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(REJOIN)
                    .model(ModelCard::new(MODEL))
                    .worker_type(WorkerType::Decode)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            assert!(app.worker_registry.register(rejoin_again).is_some());
            until("rejoin announced after lag prune", || {
                gauge_value(&counted.render(), REJOIN) == Some(0.0)
            })
            .await;

            logs.assert(|lines| {
                let stay_warns = lines
                    .iter()
                    .filter(|line| {
                        line.contains("PD admission is off for this decode worker")
                            && line.contains(STAY)
                    })
                    .count();
                let rejoin_warns = lines
                    .iter()
                    .filter(|line| {
                        line.contains("PD admission is off for this decode worker")
                            && line.contains(REJOIN)
                    })
                    .count();
                if stay_warns == 1 && rejoin_warns == 3 {
                    Ok(())
                } else {
                    Err(format!(
                        "expected STAY=1 warning (no lag duplicate) and REJOIN=3 warnings (initial + removal + lag prune), got ({stay_warns}, {rejoin_warns})"
                    ))
                }
            });

            stop.send(()).expect("stop controller");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("controller stops cleanly");
    });
}
