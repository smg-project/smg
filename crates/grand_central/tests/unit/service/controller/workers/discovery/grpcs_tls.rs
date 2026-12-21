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
use tokio::{net::TcpListener, sync::mpsc};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{
    transport::{server::TcpIncoming, Certificate, Identity, Server, ServerTlsConfig},
    Request, Response, Status,
};

use super::*;
use crate::{
    engine::WireModes, service::controller::tls::install_crypto_provider, store::WorkerStatus,
};

#[derive(Clone)]
struct GrpcTlsEngine {
    model: &'static str,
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
                num_running_reqs: 3,
                num_waiting_reqs: 5,
                num_total_reqs: 8,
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
        _: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.kv_calls.fetch_add(1, Relaxed);
        let (tx, rx) = mpsc::channel(4);
        let batch = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            events: vec![KvCacheEvent {
                data: Some(Data::Stored(KvBlocksStored {
                    blocks: vec![KvBlock {
                        block_hash: 42,
                        token_ids: vec![1, 2, 3, 4],
                        block_size: 16,
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
                ..Default::default()
            }],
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
    health: Arc<AtomicUsize>,
    loads: Arc<AtomicUsize>,
    kv: Arc<AtomicUsize>,
}

async fn start_grpcs_engine(
    authority: &Authority,
    model: &'static str,
    require_client_cert: bool,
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
        health: Arc::new(AtomicUsize::new(0)),
        loads: Arc::new(AtomicUsize::new(0)),
        kv: Arc::new(AtomicUsize::new(0)),
    };
    let service = GrpcTlsEngine {
        model,
        health_calls: Arc::clone(&counts.health),
        load_calls: Arc::clone(&counts.loads),
        kv_calls: Arc::clone(&counts.kv),
    };
    let mut task = JoinSet::new();
    task.spawn(async move {
        let mut server = Server::builder().tls_config(tls).expect("engine TLS");
        let _ = server
            .add_service(VllmEngineServer::new(service))
            .serve_with_incoming(TcpIncoming::from(listener))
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
    let objects = controller.workers.holder();
    let loads = controller.loads();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let checks = async {
        let found = until(Duration::from_secs(8), || {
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
        let load = until(Duration::from_secs(8), || {
            let reports = loads.borrow();
            let (report, _) = reports.report(&url)?;
            let rank = report.loads.first()?;
            Some((rank.num_running_reqs, rank.num_waiting_reqs))
        })
        .await;
        let kv_seen = until(Duration::from_secs(8), || {
            (counts.kv.load(Relaxed) > 0).then_some(())
        })
        .await
        .is_some();
        let _ = stop.send(());
        (found, health_before, healthy, load, kv_seen)
    };
    let (served, (found, health_before, healthy, load, kv_seen)) = tokio::join!(serve, checks);
    served?;
    let row = found.expect("the leader registered the grpcs:// worker behind mTLS");
    assert_eq!(row.facts.models, ["served"]);
    assert!(matches!(healthy, Some(Ok(()))), "{healthy:?}");
    assert!(
        counts.health.load(Relaxed) > health_before,
        "health probe did not reach the grpcs:// engine"
    );
    assert_eq!(load, Some((3, 5)), "load report from the grpcs:// engine");
    assert!(
        kv_seen,
        "SubscribeKvEvents did not connect to the grpcs:// engine"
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
        let found = until(Duration::from_secs(8), || {
            objects
                .read_row_under(&url)
                .filter(|row| row.status == WorkerStatus::Ready)
        })
        .await;
        let load = until(Duration::from_secs(8), || {
            let reports = loads.borrow();
            let (report, _) = reports.report(&url)?;
            let rank = report.loads.first()?;
            Some((rank.num_running_reqs, rank.num_waiting_reqs))
        })
        .await;
        let _ = stop.send(());
        (found, load)
    };
    let (served, (found, load)) = tokio::join!(serve, checks);
    served?;
    let row = found.expect("the leader registered the server-TLS grpcs:// worker");
    assert_eq!(row.facts.models, ["served"]);
    assert_eq!(load, Some((3, 5)));
    assert!(counts.health.load(Relaxed) > 0);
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
            time::sleep(PASS * 2).await;
            let row = objects.read_row_under(&url);
            let _ = stop.send(());
            row
        };
        let (served, row) = tokio::join!(serve, passes);
        served?;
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
    Ok(())
}
