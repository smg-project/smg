#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{collections::BTreeMap, future::Future, net::SocketAddr, sync::Arc, time::Duration};

use futures::FutureExt;
use llm_tokenizer::registry::TokenizerRegistry;
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use openai_protocol::generate::GenerateRequest;
use smg_grand_central::{
    document::PolicySpec,
    engine::{Role, WireModes},
    service::controller::{Controller, Scope, State},
    store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts},
    worker_host::{Members, Objects},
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
            common::stages::{WorkerSelectionMode, WorkerSelectionStage},
            context::{PreparationOutput, RequestContext, SharedComponents, WorkerSelection},
            regular::symphony::template::Templates,
            utils::ParserResolver,
        },
    },
};

fn counted_alone<F: Future<Output = ()>>(turns: impl FnOnce(PrometheusHandle) -> F) {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let runtime = Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    metrics::with_local_recorder(&recorder, || runtime.block_on(turns(handle)));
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

fn upsert_ready(
    store: &MemoryStore,
    holder: &Objects<Members>,
    url: &str,
    role: Role,
    max_running: Option<u32>,
    labels: BTreeMap<String, String>,
) {
    let facts = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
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
                let decode_warns = lines
                    .iter()
                    .filter(|line| {
                        line.contains("PD admission is off for this decode worker")
                            && line.contains(DECODE)
                    })
                    .count();
                let prefill_warns = lines
                    .iter()
                    .filter(|line| {
                        line.contains("PD admission is off for this decode worker")
                            && line.contains(PREFILL)
                    })
                    .count();
                if decode_warns == 1 && prefill_warns == 0 {
                    Ok(())
                } else {
                    Err(format!(
                        "expected 1 decode warning and 0 prefill warnings, got ({decode_warns}, {prefill_warns})"
                    ))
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
