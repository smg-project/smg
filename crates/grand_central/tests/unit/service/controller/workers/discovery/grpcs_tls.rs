use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use smg_grpc_client::{
    common_proto::{
        self as common, kv_cache_event::Data, EngineLoad, KvBlock, KvBlocksStored, KvCacheEvent,
        KvEventBatch,
    },
    vllm_proto::{
        self,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
};
use smg_worker::worker::LoadReportSource;
use tokio::{net::TcpListener, sync::mpsc};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{
    transport::{Certificate, Identity, Server, ServerTlsConfig},
    Request, Response, Status,
};

use super::*;
use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::WireModes,
    service::controller::tls::install_crypto_provider,
    store::WorkerStatus,
};

#[derive(Clone)]
struct GrpcTlsEngine {
    model: &'static str,
    push_loads: bool,
    health_calls: Arc<AtomicUsize>,
    load_calls: Arc<AtomicUsize>,
    kv_calls: Arc<AtomicUsize>,
}

#[tonic::async_trait]
impl VllmEngine for GrpcTlsEngine {
    type GenerateStream = ReceiverStream<Result<vllm_proto::GenerateResponse, Status>>;
    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
    type SubscribeKvEventsStream = ReceiverStream<Result<KvEventBatch, Status>>;

    async fn generate(
        &self,
        _: Request<vllm_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn embed(
        &self,
        _: Request<vllm_proto::EmbedRequest>,
    ) -> Result<Response<vllm_proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn health_check(
        &self,
        _: Request<vllm_proto::HealthCheckRequest>,
    ) -> Result<Response<vllm_proto::HealthCheckResponse>, Status> {
        self.health_calls.fetch_add(1, Relaxed);
        Ok(Response::new(vllm_proto::HealthCheckResponse {
            healthy: true,
            message: "grpcs-ok".to_owned(),
        }))
    }

    async fn abort(
        &self,
        _: Request<vllm_proto::AbortRequest>,
    ) -> Result<Response<vllm_proto::AbortResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn get_model_info(
        &self,
        _: Request<vllm_proto::GetModelInfoRequest>,
    ) -> Result<Response<vllm_proto::GetModelInfoResponse>, Status> {
        Ok(Response::new(vllm_proto::GetModelInfoResponse {
            model_path: self.model.to_owned(),
            is_generation: true,
            max_context_length: 4096,
            vocab_size: 32_000,
            served_model_name: self.model.to_owned(),
            model_type: "mock".to_owned(),
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _: Request<vllm_proto::GetServerInfoRequest>,
    ) -> Result<Response<vllm_proto::GetServerInfoResponse>, Status> {
        Ok(Response::new(vllm_proto::GetServerInfoResponse {
            server_type: "vllm".to_owned(),
            data_parallel_size: 1,
            ..Default::default()
        }))
    }

    async fn get_loads(
        &self,
        _: Request<vllm_proto::GetLoadsRequest>,
    ) -> Result<Response<vllm_proto::GetLoadsResponse>, Status> {
        self.load_calls.fetch_add(1, Relaxed);
        Ok(Response::new(vllm_proto::GetLoadsResponse {
            version: "mock".to_owned(),
            dp_rank_count: 1,
            dp_rank_count_verified: true,
            loads: vec![vllm_proto::SchedulerLoad {
                num_running_reqs: 1,
                num_waiting_reqs: 2,
                num_total_reqs: 3,
                ..Default::default()
            }],
            ..Default::default()
        }))
    }

    async fn flush_cache(
        &self,
        _: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn start_profile(
        &self,
        _: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn stop_profile(
        &self,
        _: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn get_tokenizer(
        &self,
        _: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        if !self.push_loads {
            return Err(Status::unimplemented("load push disabled"));
        }
        let loads_only = request.into_inner().loads_only;
        let (tx, rx) = mpsc::channel(4);
        let events = if loads_only {
            Vec::new()
        } else {
            self.kv_calls.fetch_add(1, Relaxed);
            vec![KvCacheEvent {
                data: Some(Data::Stored(KvBlocksStored {
                    blocks: vec![KvBlock {
                        block_hash: 42,
                        token_ids: (1..=16).collect(),
                        block_size: 16,
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
                ..Default::default()
            }]
        };
        let batch = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            events,
            load: Some(EngineLoad {
                sample: 1,
                running_requests: 3,
                waiting_requests: 5,
                ..Default::default()
            }),
            ..Default::default()
        };
        let _ = tx.try_send(Ok(batch));
        let mut keeper = JoinSet::new();
        keeper.spawn(async move {
            tx.closed().await;
        });
        keeper.detach_all();
        Ok(Response::new(ReceiverStream::new(rx)))
    }
}

struct GrpcTlsCounts {
    accepted: Arc<AtomicUsize>,
    health: Arc<AtomicUsize>,
    loads: Arc<AtomicUsize>,
    kv: Arc<AtomicUsize>,
}

async fn start_grpcs_engine(
    authority: &Authority,
    model: &'static str,
    require_client_cert: bool,
) -> (String, GrpcTlsCounts, JoinSet<()>) {
    start_grpcs_engine_with_push(authority, model, require_client_cert, true).await
}

async fn start_grpcs_engine_with_push(
    authority: &Authority,
    model: &'static str,
    require_client_cert: bool,
    push_loads: bool,
) -> (String, GrpcTlsCounts, JoinSet<()>) {
    install_crypto_provider();
    let (cert, key) = authority.issue("engine");
    let mut tls = ServerTlsConfig::new().identity(Identity::from_pem(cert, key));
    if require_client_cert {
        tls = tls.client_ca_root(Certificate::from_pem(&authority.pem));
    }
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("local addr");
    let counts = GrpcTlsCounts {
        accepted: Arc::new(AtomicUsize::new(0)),
        health: Arc::new(AtomicUsize::new(0)),
        loads: Arc::new(AtomicUsize::new(0)),
        kv: Arc::new(AtomicUsize::new(0)),
    };
    let service = GrpcTlsEngine {
        model,
        push_loads,
        health_calls: Arc::clone(&counts.health),
        load_calls: Arc::clone(&counts.loads),
        kv_calls: Arc::clone(&counts.kv),
    };
    let accepted = Arc::clone(&counts.accepted);
    let (tx, rx) = mpsc::channel(16);
    let mut task = JoinSet::new();
    task.spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let _ = stream.set_nodelay(true);
            accepted.fetch_add(1, Relaxed);
            if tx.send(Ok::<_, io::Error>(stream)).await.is_err() {
                break;
            }
        }
    });
    task.spawn(async move {
        let mut server = Server::builder().tls_config(tls).expect("engine TLS");
        let _ = server
            .add_service(VllmEngineServer::new(service))
            .serve_with_incoming(ReceiverStream::new(rx))
            .await;
    });
    (format!("grpcs://{addr}"), counts, task)
}

#[tokio::test]
async fn a_leading_controller_dials_a_found_grpcs_worker_over_mtls_for_health_loads_and_kv_events(
) -> Result<(), Box<dyn Error>> {
    let authority = Authority::mint("grpcs-engines");
    let (url, counts, _engine) = start_grpcs_engine(&authority, "served", true).await;
    let (cert, key) = authority.issue("controller");
    let identity = format!("{cert}{key}");
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    config.load_poll_interval = Duration::from_secs(1);
    let dial = ClientTls::for_test(Some(&identity), &[&authority.pem]);
    let settings = DiscoverySettings::new(file.settings(), None, None)?;
    config.discovery = Some(settings.dialing_with(dial));
    let controller = Controller::bind(config).await?;
    let spec = AppliedSpec::validate_in(
        &PolicySpec::preset("cache_aware").expect("cache_aware preset"),
        &StageRegistry::builtin(),
        &[],
    )?;
    controller.store().apply(spec)?;
    let objects = controller.workers.holder();
    let loads = controller.loads();
    let kv_tables = controller.kv_tables();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let checks = async {
        let found = until(SERVED, || {
            objects
                .read_row_under(&url)
                .filter(|row| row.status == WorkerStatus::Ready)
        })
        .await;
        let object = found
            .as_ref()
            .and_then(|row| objects.registry().get_by_url(&row.facts.key));
        let health_before = counts.health.load(Relaxed);
        let healthy = match &object {
            Some(object) => Some(object.check_health_async().await),
            None => None,
        };
        let load = until(SERVED, || {
            let reports = loads.borrow();
            let (report, _) = reports.report(&url)?;
            if report.source != LoadReportSource::Events {
                return None;
            }
            let rank = report.loads.first()?;
            Some((report.source, rank.num_running_reqs, rank.num_waiting_reqs))
        })
        .await;
        let indexed = match &found {
            Some(row) => until(SERVED, || {
                (counts.kv.load(Relaxed) > 0 && kv_tables.indexed_blocks(row.id, 0) > 0)
                    .then_some(kv_tables.indexed_blocks(row.id, 0))
            })
            .await
            .unwrap_or(0),
            None => 0,
        };
        let _ = stop.send(());
        (found, health_before, healthy, load, indexed)
    };
    let (served, (found, health_before, healthy, load, indexed)) = tokio::join!(serve, checks);
    served?;
    let row = found.expect("the leader registered the grpcs:// worker behind mTLS");
    assert_eq!(row.facts.models, ["served"]);
    assert!(matches!(healthy, Some(Ok(()))), "{healthy:?}");
    assert!(
        counts.health.load(Relaxed) > health_before,
        "health probe did not reach the grpcs:// engine"
    );
    assert_eq!(
        load,
        Some((LoadReportSource::Events, 3, 5)),
        "pushed load report from the grpcs:// engine"
    );
    assert!(
        indexed > 0,
        "KV-event stream did not deliver stored blocks over mTLS"
    );
    Ok(())
}

#[tokio::test]
async fn a_leading_controller_dials_a_found_grpcs_worker_over_server_tls_without_client_cert(
) -> Result<(), Box<dyn Error>> {
    let authority = Authority::mint("grpcs-tls-only");
    let (url, counts, _engine) = start_grpcs_engine(&authority, "served", false).await;
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    config.load_poll_interval = Duration::from_secs(1);
    let dial = ClientTls::for_test(None, &[&authority.pem]);
    let settings = DiscoverySettings::new(file.settings(), None, None)?;
    config.discovery = Some(settings.dialing_with(dial));
    let controller = Controller::bind(config).await?;
    let objects = controller.workers.holder();
    let loads = controller.loads();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let checks = async {
        let found = until(SERVED, || {
            objects
                .read_row_under(&url)
                .filter(|row| row.status == WorkerStatus::Ready)
        })
        .await;
        let load = until(SERVED, || {
            let reports = loads.borrow();
            let (report, _) = reports.report(&url)?;
            if report.source != LoadReportSource::Events {
                return None;
            }
            let rank = report.loads.first()?;
            Some((report.source, rank.num_running_reqs, rank.num_waiting_reqs))
        })
        .await;
        let _ = stop.send(());
        (found, load)
    };
    let (served, (found, load)) = tokio::join!(serve, checks);
    served?;
    let row = found.expect("the leader registered the server-TLS grpcs:// worker");
    assert_eq!(row.facts.models, ["served"]);
    assert_eq!(load, Some((LoadReportSource::Events, 3, 5)));
    assert!(counts.health.load(Relaxed) > 0);
    Ok(())
}

#[tokio::test]
async fn a_leading_controller_falls_back_to_polling_loads_over_grpcs_tls_when_push_is_unavailable(
) -> Result<(), Box<dyn Error>> {
    let authority = Authority::mint("grpcs-tls-poll");
    let (url, counts, _engine) =
        start_grpcs_engine_with_push(&authority, "served", false, false).await;
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    config.load_poll_interval = Duration::from_secs(1);
    let dial = ClientTls::for_test(None, &[&authority.pem]);
    let settings = DiscoverySettings::new(file.settings(), None, None)?;
    config.discovery = Some(settings.dialing_with(dial));
    let controller = Controller::bind(config).await?;
    let objects = controller.workers.holder();
    let loads = controller.loads();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let checks = async {
        let found = until(SERVED, || {
            objects
                .read_row_under(&url)
                .filter(|row| row.status == WorkerStatus::Ready)
        })
        .await;
        let load = until(SERVED, || {
            let reports = loads.borrow();
            let (report, _) = reports.report(&url)?;
            if report.source != LoadReportSource::Poll {
                return None;
            }
            let rank = report.loads.first()?;
            Some((report.source, rank.num_running_reqs, rank.num_waiting_reqs))
        })
        .await;
        let _ = stop.send(());
        (found, load)
    };
    let (served, (found, load)) = tokio::join!(serve, checks);
    served?;
    assert!(found.is_some());
    assert_eq!(load, Some((LoadReportSource::Poll, 1, 2)));
    assert!(counts.loads.load(Relaxed) > 0);
    Ok(())
}

#[tokio::test]
async fn a_grpcs_worker_rejects_missing_client_cert_and_untrusted_ca() -> Result<(), Box<dyn Error>>
{
    let authority = Authority::mint("trusted-grpcs");
    let other = Authority::mint("untrusted-grpcs");

    for (require_client_cert, ca) in [(true, &authority), (false, &other)] {
        let (url, counts, _engine) =
            start_grpcs_engine(&authority, "served", require_client_cert).await;
        let file = ManifestFile(tempfile::tempdir()?);
        file.publish(&[url.as_str()])?;
        let mut config = valid();
        let dial = ClientTls::for_test(None, &[&ca.pem]);
        let settings = DiscoverySettings::new(file.settings(), None, None)?;
        config.discovery = Some(settings.dialing_with(dial));
        let controller = Controller::bind(config).await?;
        let objects = controller.workers.holder();

        let (stop, stopped) = oneshot::channel();
        let serve = controller.serve(async {
            let _ = stopped.await;
        });
        let passes = async {
            let dialed = until(SERVED, || (counts.accepted.load(Relaxed) > 0).then_some(()))
                .await
                .is_some();
            if dialed {
                time::sleep(PASS).await;
            }
            let row = objects.read_row_under(&url);
            let _ = stop.send(());
            (dialed, row)
        };
        let (served, (dialed, row)) = tokio::join!(serve, passes);
        served?;
        assert!(
            dialed,
            "controller never attempted to dial the grpcs:// worker"
        );
        assert!(row.is_none(), "unexpected row registered: {row:?}");
        assert_eq!(
            counts.health.load(Relaxed),
            0,
            "engine answered an unauthorized grpcs:// caller"
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_control_registered_grpcs_worker_does_not_receive_discoverys_mtls_identity(
) -> Result<(), Box<dyn Error>> {
    let authority = Authority::mint("control-isolation");
    let (url, counts, _engine) = start_grpcs_engine(&authority, "served", true).await;
    let (cert, key) = authority.issue("controller");
    let identity = format!("{cert}{key}");
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[])?;
    let mut config = valid();
    let dial = ClientTls::for_test(Some(&identity), &[&authority.pem]);
    let settings = DiscoverySettings::new(file.settings(), None, None)?;
    config.discovery = Some(settings.dialing_with(dial));
    let controller = Controller::bind(config).await?;
    let store = controller.store();
    let objects = controller.workers.holder();

    let stated = WorkerFacts {
        key: url.clone(),
        engine: url.clone(),
        incarnation: 1,
        wire_modes: WireModes::GRPC,
        engine_kind: "vllm".to_owned(),
        models: vec!["served".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    objects
        .upsert(&store, stated, Registrant::Control)
        .expect("control row inserted");
    let worker = objects
        .registry()
        .get_by_url(&url)
        .expect("control worker object");
    let connector = worker.engine_connector().expect("connector set");
    assert!(
        !connector.supports_tls(),
        "RegisterWorker row must not receive discovery's mTLS connector"
    );
    assert!(worker.engine_connection().await.is_err());
    assert_eq!(counts.health.load(Relaxed), 0);
    Ok(())
}

#[tokio::test]
async fn a_bad_client_identity_beside_a_valid_ca_is_refused_under_client_cert_path(
) -> Result<(), Box<dyn Error>> {
    let authority = Authority::mint("valid-ca");
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[WORKER])?;
    let mut config = valid();
    let dial = ClientTls::for_test(Some("not-a-valid-pem-secret\n"), &[&authority.pem]);
    let settings = DiscoverySettings::new(file.settings(), None, None)?;
    config.discovery = Some(settings.dialing_with(dial));
    let refused = Controller::bind(config)
        .await
        .err()
        .expect("invalid identity alongside valid CA must be refused");
    let text = refused.to_string();
    assert!(text.contains("--client-cert-path"), "{text}");
    assert!(!text.contains("not-a-valid-pem-secret"), "{text}");

    let mut bad_ca_config = valid();
    let bad_ca = ClientTls::for_test(None, &["not-a-ca-pem\n"]);
    let bad_ca_settings = DiscoverySettings::new(file.settings(), None, None)?;
    bad_ca_config.discovery = Some(bad_ca_settings.dialing_with(bad_ca));
    let bad_ca_refused = Controller::bind(bad_ca_config)
        .await
        .err()
        .expect("invalid CA PEM must be refused");
    assert!(
        bad_ca_refused.to_string().contains("--ca-cert-paths"),
        "{bad_ca_refused}"
    );

    let (cert, key) = authority.issue("controller");
    let valid_identity = format!("{cert}{key}");
    let mut bad_ca_with_id_config = valid();
    let bad_ca_with_id =
        ClientTls::for_test(Some(&valid_identity), &[&format!(" {}\n", authority.pem)]);
    let bad_ca_with_id_settings = DiscoverySettings::new(file.settings(), None, None)?;
    bad_ca_with_id_config.discovery = Some(bad_ca_with_id_settings.dialing_with(bad_ca_with_id));
    let bad_ca_with_id_refused = Controller::bind(bad_ca_with_id_config)
        .await
        .err()
        .expect("bad CA framing beside valid client identity must be refused");
    assert!(
        bad_ca_with_id_refused
            .to_string()
            .contains("--ca-cert-paths"),
        "{bad_ca_with_id_refused}"
    );
    Ok(())
}

#[tokio::test]
async fn a_custom_connector_overrides_discoverys_grpcs_tls_and_gates_supports_grpcs(
) -> Result<(), Box<dyn Error>> {
    use async_trait::async_trait;
    use smg_service_discovery::DiscoveryHost;
    use smg_worker::{
        connection::engine::{EngineConnection, EngineConnector, ZmqLink},
        worker::RuntimeType,
    };

    #[derive(Debug)]
    struct CustomConnector {
        tls: bool,
        dial_attempts: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl EngineConnector for CustomConnector {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            self.dial_attempts.fetch_add(1, Relaxed);
            Err("custom connector invoked".to_owned())
        }

        async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("no zmq".to_owned())
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            self.dial_attempts.fetch_add(1, Relaxed);
            Err("custom dial invoked".to_owned())
        }

        fn supports_tls(&self) -> bool {
            self.tls
        }
    }

    let authority = Authority::mint("custom-override");
    let (url, counts, _engine) = start_grpcs_engine(&authority, "served", false).await;

    for supports_tls in [false, true] {
        let attempts = Arc::new(AtomicUsize::new(0));
        let custom: Arc<dyn EngineConnector> = Arc::new(CustomConnector {
            tls: supports_tls,
            dial_attempts: Arc::clone(&attempts),
        });
        let file = ManifestFile(tempfile::tempdir()?);
        file.publish(&[url.as_str()])?;
        let mut config = valid();
        let dial = ClientTls::for_test(None, &[&authority.pem]);
        let settings = DiscoverySettings::new(file.settings(), None, None)?;
        config.discovery = Some(settings.dialing_with(dial));
        let controller =
            Controller::bind_dialing(config, StageRegistry::builtin(), Arc::clone(&custom)).await?;
        assert!(Arc::ptr_eq(
            &controller.workers.holder().registration_connector(),
            &custom
        ));
        let host = Host::new(controller.workers(), None);
        assert_eq!(host.supports_grpcs(), supports_tls);

        let (stop, stopped) = oneshot::channel();
        let serve = controller.serve(async {
            let _ = stopped.await;
        });
        let probe = async {
            let dialed = if supports_tls {
                until(SERVED, || (attempts.load(Relaxed) > 0).then_some(()))
                    .await
                    .is_some()
            } else {
                time::sleep(PASS * 2).await;
                attempts.load(Relaxed) > 0
            };
            let _ = stop.send(());
            dialed
        };
        let (served, dialed) = tokio::join!(serve, probe);
        served?;
        if supports_tls {
            assert!(
                dialed,
                "custom TLS-capable connector should dial found grpcs:// entries"
            );
        } else {
            assert!(
                !dialed,
                "custom non-TLS connector must reject grpcs:// in manifest without dialing"
            );
        }
        assert_eq!(
            counts.accepted.load(Relaxed),
            0,
            "stock discovery connector must not bypass Controller::bind_dialing"
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_grpcs_replacement_beside_api_key_keeps_the_healthy_worker_registered(
) -> Result<(), Box<dyn Error>> {
    let authority = Authority::mint("keyed-conflict");
    let (http_url, _refused, _http_engine) = keyed_engine("served").await;
    let (grpcs_url, counts, _grpcs_engine) = start_grpcs_engine(&authority, "served", false).await;
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[http_url.as_str()])?;
    let mut config = valid();
    let dial = ClientTls::for_test(None, &[&authority.pem]);
    let settings = DiscoverySettings::new(file.settings(), None, Some(Credential::for_test(KEY)))?;
    config.discovery = Some(settings.dialing_with(dial));
    let controller = Controller::bind(config).await?;
    let objects = controller.workers.holder();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        let initial = until(SERVED, || {
            objects
                .read_row_under(&http_url)
                .filter(|row| row.status == WorkerStatus::Ready)
        })
        .await;
        if initial.is_some() {
            file.publish(&[grpcs_url.as_str()]).expect("publish grpcs");
            time::sleep(PASS * 2).await;
        }
        let kept = objects.read_row_under(&http_url);
        let grpcs = objects.read_row_under(&grpcs_url);
        let _ = stop.send(());
        (initial, kept, grpcs)
    };
    let (served, (initial, kept, grpcs)) = tokio::join!(serve, passes);
    served?;
    assert!(initial.is_some(), "healthy HTTP worker registered first");
    assert_eq!(
        kept.as_ref().map(|row| row.status),
        Some(WorkerStatus::Ready),
        "healthy worker must survive a conflicting grpcs:// + --api-key manifest replacement"
    );
    assert!(
        grpcs.is_none(),
        "keyed grpcs:// worker must not be registered: {grpcs:?}"
    );
    assert_eq!(counts.accepted.load(Relaxed), 0);
    Ok(())
}

#[cfg(feature = "follower")]
#[tokio::test]
async fn a_non_tls_follower_excludes_grpcs_workers_from_decisions_and_local_fallback(
) -> Result<(), Box<dyn Error>> {
    use smg_grpc_client::{engine_port::GrpcConnector, GrpcTlsConfig};
    use smg_worker::{
        connection::engine::EngineConnector,
        registry::{Generation, WorkerRegistry},
        UNKNOWN_MODEL_ID,
    };
    use tonic::transport::Endpoint;

    use crate::{
        engine::{
            decision::ShedReason, InProcess, LentList, ListCell, PlaceRequest, Unplaced,
            WorkerData, WorkerLists,
        },
        service::{
            client::Link,
            controller::Scope,
            watcher::Watcher,
            worker_follower::{LinkKeeper, WorkerFollowerSettings},
        },
        worker_host::{Members, Objects},
    };

    let authority = Authority::mint("follower-grpcs");
    let (tls_url, _tls_counts, _tls_engine) = start_grpcs_engine(&authority, "served", false).await;
    let (tls_only_url, _tls_only_counts, _tls_only_engine) =
        start_grpcs_engine(&authority, "tls-only", false).await;
    let (plain_url, _plain_stop, _plain_engine) = grpc_engine("served").await;

    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[tls_url.as_str(), tls_only_url.as_str(), plain_url.as_str()])?;
    let mut config = valid();
    let dial = ClientTls::for_test(None, &[&authority.pem]);
    let settings = DiscoverySettings::new(file.settings(), None, None)?;
    config.discovery = Some(settings.dialing_with(dial));
    let mut controller = Controller::bind(config).await?;
    controller.identity_as_told("gateway")?;
    let spec = AppliedSpec::validate_in(
        &PolicySpec::preset("round_robin").expect("round_robin preset"),
        &StageRegistry::builtin(),
        &[],
    )?;
    controller.store().apply(spec)?;
    let objects = controller.workers.holder();
    let gw_addr = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway listener");

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let checks = async {
        let ready = until(SERVED, || {
            let all_ready = [&tls_url, &tls_only_url, &plain_url].iter().all(|u| {
                objects
                    .read_row_under(u)
                    .is_some_and(|row| row.status == WorkerStatus::Ready)
            });
            all_ready.then_some(())
        })
        .await;
        assert!(
            ready.is_some(),
            "all three workers reached Ready on controller"
        );

        let endpoint = Endpoint::from_shared(format!("http://{gw_addr}")).expect("gw endpoint");
        let plain_link = Link::connect(endpoint, "gw-no-tls")
            .await
            .expect("plain link");
        let plain_registry = Arc::new(WorkerRegistry::<Members>::new());
        let plain_store = Arc::new(MemoryStore::new());
        let plain_objects = Arc::new(Objects::new(Arc::clone(&plain_registry)));
        let mut plain_watcher = Watcher::new(Arc::clone(&plain_store), Arc::clone(&plain_objects));
        let mut plain_watch = plain_watcher
            .open_on(&plain_link)
            .await
            .expect("open watch");
        while plain_watch.watcher().snapshots() == 0 {
            assert!(plain_watch.next().await.expect("watch event"));
        }
        drop(plain_watch);

        assert!(
            plain_registry.get_by_url(&plain_url).is_some(),
            "plain grpc:// worker must be in non-TLS follower registry"
        );
        assert!(
            plain_registry.get_by_url(&tls_url).is_none(),
            "grpcs:// worker must stay out of non-TLS follower registry"
        );
        assert!(
            plain_registry.get_by_url(&tls_only_url).is_none(),
            "tls-only grpcs:// worker must stay out of non-TLS follower registry"
        );

        let gw_spec =
            AppliedSpec::validate(&PolicySpec::preset("round_robin").expect("round_robin preset"))
                .expect("gw spec");
        let (gw_engine, gw_task) = InProcess::start(
            gw_spec,
            WorkerData::of(Arc::clone(&plain_registry) as _, None, None),
        );
        #[expect(clippy::disallowed_methods, reason = "aborted at test end")]
        let gw_task = tokio::spawn(gw_task);

        let served_workers = plain_registry.get_by_model("served");
        let cell = ListCell::default();
        for i in 0..4 {
            let mut req = PlaceRequest::of(
                "served",
                WorkerLists::Single(LentList::of(&served_workers, &cell)),
            );
            let id = format!("plain-{i}");
            req.request_id = Some(&id);
            let asked = gw_engine
                .place_asked(&plain_link, &plain_objects, &req, Duration::from_secs(5))
                .await;
            assert!(
                asked.by_host().is_none(),
                "expected controller decision for named model, got {:?}",
                asked.by_host()
            );
            let (placed, gave_up) = asked.place_saying(&req);
            assert_eq!(gave_up, None, "controller must exclude grpcs:// directly");
            let placed = placed.expect("placed on plain worker");
            assert_eq!(
                placed.worker.url(),
                plain_url,
                "controller decision must never pick grpcs:// for non-TLS follower"
            );
            let local = gw_engine.place(&req).expect("local fallback placed");
            assert_eq!(
                local.worker.url(),
                plain_url,
                "local fallback must never pick grpcs:// for non-TLS follower"
            );
        }

        let all_workers = Arc::clone(plain_registry.global_generation().members());
        let all_cell = ListCell::default();
        for idx in 0..4 {
            let mut req = PlaceRequest::of(
                UNKNOWN_MODEL_ID,
                WorkerLists::Single(LentList::of(&all_workers, &all_cell)),
            );
            let id = format!("plain-wildcard-{idx}");
            req.request_id = Some(&id);
            let asked = gw_engine
                .place_asked(&plain_link, &plain_objects, &req, Duration::from_secs(5))
                .await;
            assert!(
                asked.by_host().is_none(),
                "expected controller decision for wildcard model, got {:?}",
                asked.by_host()
            );
            let (placed, gave_up) = asked.place_saying(&req);
            assert_eq!(
                gave_up, None,
                "controller must exclude grpcs:// on wildcard model"
            );
            let placed = placed.expect("wildcard placed on plain worker");
            assert_eq!(
                placed.worker.url(),
                plain_url,
                "wildcard decision must never pick grpcs:// for non-TLS follower"
            );
            let local = gw_engine
                .place(&req)
                .expect("wildcard local fallback placed");
            assert_eq!(
                local.worker.url(),
                plain_url,
                "wildcard local fallback must never pick grpcs:// for non-TLS follower"
            );
        }

        let empty_workers = plain_registry.get_by_model("tls-only");
        assert!(empty_workers.is_empty());
        let empty_cell = ListCell::default();
        let mut tls_only_req = PlaceRequest::of(
            "tls-only",
            WorkerLists::Single(LentList::of(&empty_workers, &empty_cell)),
        );
        tls_only_req.request_id = Some("plain-tls-only");
        let asked = gw_engine
            .place_asked(
                &plain_link,
                &plain_objects,
                &tls_only_req,
                Duration::from_secs(5),
            )
            .await;
        assert!(
            asked.by_host().is_none(),
            "expected controller shed for tls-only model, got {:?}",
            asked.by_host()
        );
        assert!(
            asked.shed_no_endpoints(),
            "controller must shed tls-only model for non-TLS follower"
        );
        assert!(matches!(
            asked.place(&tls_only_req),
            Err(Unplaced::Shed {
                reason: ShedReason::NoEndpoints,
                ..
            })
        ));
        assert!(matches!(
            gw_engine.place(&tls_only_req),
            Err(Unplaced::Shed {
                reason: ShedReason::NoEndpoints,
                ..
            })
        ));
        gw_task.abort();

        let tls_cfg = GrpcTlsConfig::from_pem(&[authority.pem.as_bytes().to_vec()], None)
            .expect("follower tls config");
        let tls_connector: Arc<dyn EngineConnector> = Arc::new(GrpcConnector::with_tls(tls_cfg));

        // A follower with a TLS connector but without inference opt-in must not register grpcs://
        // workers or advertise x-smg-grpc-tls: 1.
        let gated_registry = Arc::new(WorkerRegistry::<Members>::new());
        let gated_store = Arc::new(MemoryStore::new());
        let gated_objects = Arc::new(
            Objects::new(Arc::clone(&gated_registry)).with_connector(Arc::clone(&tls_connector)),
        );
        assert!(!gated_objects.supports_grpc_tls());
        let gated_settings =
            WorkerFollowerSettings::of(gw_addr.to_string(), None, "gw-gated-tls".to_owned());
        let gated_keeper = LinkKeeper::start(
            gated_settings,
            Arc::clone(&gated_store),
            Arc::clone(&gated_objects),
            || {},
        );
        let gated_synced = until(SERVED, || {
            (gated_keeper.has_first_snapshot() && gated_registry.get_by_url(&plain_url).is_some())
                .then_some(())
        })
        .await;
        assert!(gated_synced.is_some(), "gated follower synced plain worker");
        assert!(
            gated_registry.get_by_url(&tls_only_url).is_none(),
            "gated follower without inference opt-in must not register grpcs:// worker"
        );
        let gated_spec =
            AppliedSpec::validate(&PolicySpec::preset("round_robin").expect("round_robin preset"))
                .expect("gated gw spec");
        let (gated_engine, gated_task) = InProcess::start(
            gated_spec,
            WorkerData::of(Arc::clone(&gated_registry) as _, None, None),
        );
        #[expect(clippy::disallowed_methods, reason = "aborted at test end")]
        let gated_task = tokio::spawn(gated_task);
        let gated_empty = gated_registry.get_by_model("tls-only");
        let gated_cell = ListCell::default();
        let mut gated_req = PlaceRequest::of(
            "tls-only",
            WorkerLists::Single(LentList::of(&gated_empty, &gated_cell)),
        );
        gated_req.request_id = Some("gated-tls-only");
        let asked = gated_engine
            .place_asked(
                gated_keeper.link(),
                &gated_objects,
                &gated_req,
                Duration::from_secs(5),
            )
            .await;
        assert!(
            asked.by_host().is_none(),
            "expected controller shed for gated follower, got {:?}",
            asked.by_host()
        );
        assert!(
            asked.shed_no_endpoints(),
            "controller must withhold grpcs:// workers from follower without inference opt-in"
        );
        gated_task.abort();
        gated_keeper.stop().await;

        let tls_registry = Arc::new(WorkerRegistry::<Members>::new());
        let tls_store = Arc::new(MemoryStore::new());
        let tls_objects = Arc::new(
            Objects::new(Arc::clone(&tls_registry))
                .with_connector(tls_connector)
                .with_followed_grpc_tls(true),
        );
        let tls_settings =
            WorkerFollowerSettings::of(gw_addr.to_string(), None, "gw-with-tls".to_owned());
        let tls_keeper = LinkKeeper::start(
            tls_settings,
            Arc::clone(&tls_store),
            Arc::clone(&tls_objects),
            || {},
        );
        let synced = until(SERVED, || {
            (tls_keeper.has_first_snapshot() && tls_registry.get_by_url(&tls_only_url).is_some())
                .then_some(())
        })
        .await;
        assert!(
            synced.is_some(),
            "TLS-capable follower must register grpcs:// worker"
        );
        let tls_spec =
            AppliedSpec::validate(&PolicySpec::preset("round_robin").expect("round_robin preset"))
                .expect("tls gw spec");
        let (tls_engine, tls_task) = InProcess::start(
            tls_spec,
            WorkerData::of(Arc::clone(&tls_registry) as _, None, None),
        );
        #[expect(clippy::disallowed_methods, reason = "aborted at test end")]
        let tls_task = tokio::spawn(tls_task);
        let tls_workers = tls_registry.get_by_model("tls-only");
        let tls_cell = ListCell::default();
        let mut tls_req = PlaceRequest::of(
            "tls-only",
            WorkerLists::Single(LentList::of(&tls_workers, &tls_cell)),
        );
        tls_req.request_id = Some("tls-follower-req");
        let asked = tls_engine
            .place_asked(
                tls_keeper.link(),
                &tls_objects,
                &tls_req,
                Duration::from_secs(5),
            )
            .await;
        assert!(
            asked.by_host().is_none(),
            "expected controller decision for TLS-capable follower, got {:?}",
            asked.by_host()
        );
        let (placed, gave_up) = asked.place_saying(&tls_req);
        assert_eq!(gave_up, None);
        let placed = placed.expect("TLS-capable follower must place on grpcs:// worker");
        assert_eq!(placed.worker.url(), tls_only_url);
        assert!(
            placed.worker.engine_connection().await.is_ok(),
            "TLS-capable follower must dial grpcs:// worker"
        );
        tls_task.abort();
        tls_keeper.stop().await;

        let _ = stop.send(());
    };
    let (served, ()) = tokio::join!(serve, checks);
    served?;
    Ok(())
}

#[cfg(feature = "follower")]
#[tokio::test]
async fn a_public_tls_follower_using_link_and_watcher_receives_grpcs_workers_across_redials(
) -> Result<(), Box<dyn Error>> {
    use smg_grpc_client::{engine_port::GrpcConnector, GrpcTlsConfig};
    use smg_worker::{connection::engine::EngineConnector, registry::WorkerRegistry};
    use tonic::transport::Endpoint;

    use crate::{
        engine::{InProcess, LentList, ListCell, PlaceRequest, WorkerData, WorkerLists},
        service::{client::Link, controller::Scope, watcher::Watcher},
        worker_host::{Members, Objects},
    };

    let authority = Authority::mint("public-tls-follower");
    let (tls_only_url, _counts, _engine) = start_grpcs_engine(&authority, "tls-only", false).await;

    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[tls_only_url.as_str()])?;
    let mut config = valid();
    let dial = ClientTls::for_test(None, &[&authority.pem]);
    let settings = DiscoverySettings::new(file.settings(), None, None)?;
    config.discovery = Some(settings.dialing_with(dial));
    let mut controller = Controller::bind(config).await?;
    controller.identity_as_told("gateway")?;
    let spec = AppliedSpec::validate_in(
        &PolicySpec::preset("round_robin").expect("round_robin preset"),
        &StageRegistry::builtin(),
        &[],
    )?;
    controller.store().apply(spec)?;
    let objects = controller.workers.holder();
    let gw_addr = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway listener");

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let checks = async {
        let ready = until(SERVED, || {
            objects
                .read_row_under(&tls_only_url)
                .is_some_and(|row| row.status == WorkerStatus::Ready)
                .then_some(())
        })
        .await;
        assert!(ready.is_some(), "tls-only worker reached Ready");

        let tls_cfg = GrpcTlsConfig::from_pem(&[authority.pem.as_bytes().to_vec()], None)
            .expect("follower tls config");
        let tls_connector: Arc<dyn EngineConnector> = Arc::new(GrpcConnector::with_tls(tls_cfg));
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let store = Arc::new(MemoryStore::new());
        let follower_objects = Arc::new(
            Objects::new(Arc::clone(&registry))
                .with_connector(tls_connector)
                .with_followed_grpc_tls(true),
        );
        assert!(follower_objects.supports_grpc_tls());

        let endpoint = Endpoint::from_shared(format!("http://{gw_addr}")).expect("gw endpoint");
        let plain_link = Link::connect(endpoint.clone(), "gw-public-plain")
            .await
            .expect("plain link");
        let link = Link::connect_with_grpc_tls(
            endpoint.clone(),
            "gw-public-tls",
            follower_objects.supports_grpc_tls(),
        )
        .await
        .expect("public tls link");
        let mut watcher = Watcher::new(Arc::clone(&store), Arc::clone(&follower_objects));
        let mut watch = watcher.open_on(&link).await.expect("open watch");
        while watch.watcher().snapshots() == 0 {
            assert!(watch.next().await.expect("watch event"));
        }
        drop(watch);

        assert!(
            registry.get_by_url(&tls_only_url).is_some(),
            "TLS-capable public follower must register grpcs:// worker"
        );
        let gw_spec =
            AppliedSpec::validate(&PolicySpec::preset("round_robin").expect("round_robin preset"))
                .expect("gw spec");
        let (gw_engine, gw_task) = InProcess::start(
            gw_spec,
            WorkerData::of(Arc::clone(&registry) as _, None, None),
        );
        #[expect(clippy::disallowed_methods, reason = "aborted at test end")]
        let gw_task = tokio::spawn(gw_task);

        let workers = registry.get_by_model("tls-only");
        let cell = ListCell::default();
        let mut req = PlaceRequest::of(
            "tls-only",
            WorkerLists::Single(LentList::of(&workers, &cell)),
        );
        req.request_id = Some("public-plain-shed");
        let plain_asked = gw_engine
            .place_asked(&plain_link, &follower_objects, &req, Duration::from_secs(5))
            .await;
        assert!(plain_asked.by_host().is_none());
        assert!(
            plain_asked.shed_no_endpoints(),
            "Link::connect without TLS capability must still be shed on tls-only"
        );

        for (phase, redial) in [("initial", false), ("after-redial", true)] {
            if redial {
                link.redial(endpoint.clone(), "gw-public-tls")
                    .await
                    .expect("redial retains TLS capability");
            }
            let id = format!("public-tls-{phase}");
            let mut tls_req = PlaceRequest::of(
                "tls-only",
                WorkerLists::Single(LentList::of(&workers, &cell)),
            );
            tls_req.request_id = Some(&id);
            let asked = gw_engine
                .place_asked(&link, &follower_objects, &tls_req, Duration::from_secs(5))
                .await;
            assert!(
                asked.by_host().is_none(),
                "expected controller decision ({phase}), got {:?}",
                asked.by_host()
            );
            let (placed, gave_up) = asked.place_saying(&tls_req);
            assert_eq!(gave_up, None);
            let placed = placed.expect("public TLS follower must place on grpcs:// worker");
            assert_eq!(placed.worker.url(), tls_only_url);
        }

        gw_task.abort();
        let _ = stop.send(());
    };
    let (served, ()) = tokio::join!(serve, checks);
    served?;
    Ok(())
}
