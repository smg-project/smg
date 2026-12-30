#![expect(
    clippy::expect_used,
    reason = "integration test helpers panic on setup failure"
)]

use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    task::{Context, Poll},
    time::Duration,
};

use rcgen::{
    BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair,
    SanType,
};
use rustls::{
    crypto::ring,
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
    server::WebPkiClientVerifier,
    version::{TLS12, TLS13},
    ClientConfig, RootCertStore, ServerConfig,
};
use smg_grpc_client::{
    common_proto as common, connect_channel_with_tls, dial_failure_without_peer,
    engine_port::{connect_with_tls, GrpcConnector, NO_HOST_LOCAL_WIRE},
    is_transport_failure,
    sglang_proto::{
        self,
        sglang_scheduler_server::{SglangScheduler, SglangSchedulerServer},
    },
    vllm_proto::{
        self,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
    GrpcTlsConfig, NoopTraceInjector, VllmEngineClient, DEFAULT_CONNECT_TIMEOUT,
};
use smg_worker::{
    connection::engine::{EngineConnector, ZmqLink},
    identity::{
        basic::Worker,
        builder::BasicWorkerBuilder,
        url_door::{worker_url_refusal_under, DoorSettings},
    },
    worker::{ConnectionMode, EngineDial, RuntimeType, WorkerType},
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot},
};
use tokio_rustls::{server::TlsStream, TlsAcceptor};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::{
    codegen::http,
    transport::{server::Connected, Server},
    Request, Response, Status,
};

struct TestPki {
    ca_pem: Vec<u8>,
    issuer: Issuer<'static, KeyPair>,
}

impl TestPki {
    fn new(cn: &str) -> Self {
        let mut params = CertificateParams::default();
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params.distinguished_name.push(DnType::CommonName, cn);
        let key = KeyPair::generate().expect("ca key");
        let cert = params.self_signed(&key).expect("ca cert");
        let ca_pem = cert.pem().into_bytes();
        let issuer = Issuer::new(params, key);
        Self { ca_pem, issuer }
    }

    fn issue_server(&self, ips: &[IpAddr], dns: &[&str]) -> (Vec<u8>, Vec<u8>) {
        let mut params = CertificateParams::default();
        params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        for ip in ips {
            params.subject_alt_names.push(SanType::IpAddress(*ip));
        }
        for name in dns {
            params
                .subject_alt_names
                .push(SanType::DnsName((*name).try_into().expect("dns san")));
        }
        let key = KeyPair::generate().expect("server key");
        let cert = params.signed_by(&key, &self.issuer).expect("server cert");
        (cert.pem().into_bytes(), key.serialize_pem().into_bytes())
    }

    fn issue_client_identity(&self, cn: &str) -> Vec<u8> {
        let mut params = CertificateParams::default();
        params.distinguished_name.push(DnType::CommonName, cn);
        params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
        let key = KeyPair::generate().expect("client key");
        let cert = params.signed_by(&key, &self.issuer).expect("client cert");
        let mut pem = cert.pem().into_bytes();
        pem.extend_from_slice(key.serialize_pem().as_bytes());
        pem
    }
}

struct TlsIo(TlsStream<TcpStream>);

impl Connected for TlsIo {
    type ConnectInfo = ();

    fn connect_info(&self) -> Self::ConnectInfo {}
}

impl AsyncRead for TlsIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}

impl AsyncWrite for TlsIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

#[derive(Clone, Default)]
struct StubEngine {
    seen_auth: Arc<Mutex<Vec<Option<String>>>>,
}

#[tonic::async_trait]
impl VllmEngine for StubEngine {
    type GenerateStream = ReceiverStream<Result<vllm_proto::GenerateResponse, Status>>;
    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
    type SubscribeKvEventsStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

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
        req: Request<vllm_proto::HealthCheckRequest>,
    ) -> Result<Response<vllm_proto::HealthCheckResponse>, Status> {
        let auth = req
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        self.seen_auth.lock().expect("auth lock").push(auth);
        Ok(Response::new(vllm_proto::HealthCheckResponse {
            healthy: true,
            message: "tls-ok".to_string(),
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
        Err(Status::unimplemented("stub"))
    }

    async fn get_server_info(
        &self,
        _: Request<vllm_proto::GetServerInfoRequest>,
    ) -> Result<Response<vllm_proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn get_loads(
        &self,
        _: Request<vllm_proto::GetLoadsRequest>,
    ) -> Result<Response<vllm_proto::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("stub"))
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
        Err(Status::unimplemented("stub"))
    }
}

#[tonic::async_trait]
impl SglangScheduler for StubEngine {
    type GenerateStream = ReceiverStream<Result<sglang_proto::GenerateResponse, Status>>;
    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
    type SubscribeKvEventsStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

    async fn generate(
        &self,
        _: Request<sglang_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn embed(
        &self,
        _: Request<sglang_proto::EmbedRequest>,
    ) -> Result<Response<sglang_proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn health_check(
        &self,
        _: Request<sglang_proto::HealthCheckRequest>,
    ) -> Result<Response<sglang_proto::HealthCheckResponse>, Status> {
        Ok(Response::new(sglang_proto::HealthCheckResponse {
            healthy: true,
            message: "sglang-tls-ok".to_string(),
        }))
    }

    async fn abort(
        &self,
        _: Request<sglang_proto::AbortRequest>,
    ) -> Result<Response<sglang_proto::AbortResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn get_model_info(
        &self,
        _: Request<sglang_proto::GetModelInfoRequest>,
    ) -> Result<Response<sglang_proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn get_server_info(
        &self,
        _: Request<sglang_proto::GetServerInfoRequest>,
    ) -> Result<Response<sglang_proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn get_loads(
        &self,
        _: Request<sglang_proto::GetLoadsRequest>,
    ) -> Result<Response<sglang_proto::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("stub"))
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
        Err(Status::unimplemented("stub"))
    }

    async fn load_lo_ra_adapter(
        &self,
        _: Request<sglang_proto::LoadLoRaAdapterRequest>,
    ) -> Result<Response<sglang_proto::LoadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn unload_lo_ra_adapter(
        &self,
        _: Request<sglang_proto::UnloadLoRaAdapterRequest>,
    ) -> Result<Response<sglang_proto::UnloadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }

    async fn list_loaded_lo_ra_adapters(
        &self,
        _: Request<sglang_proto::ListLoadedLoRaAdaptersRequest>,
    ) -> Result<Response<sglang_proto::ListLoadedLoRaAdaptersResponse>, Status> {
        Err(Status::unimplemented("stub"))
    }
}

struct TlsServerHandle {
    addr: SocketAddr,
    seen_auth: Arc<Mutex<Vec<Option<String>>>>,
    seen_sni: Arc<Mutex<Vec<Option<String>>>>,
    seen_client_certs: Arc<Mutex<Vec<Option<Vec<u8>>>>>,
}

fn build_server_acceptor(
    cert_pem: &[u8],
    key_pem: &[u8],
    client_ca_pem: Option<&[u8]>,
    alpn: Vec<Vec<u8>>,
) -> TlsAcceptor {
    let provider = Arc::new(ring::default_provider());
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(cert_pem)
        .collect::<Result<Vec<_>, _>>()
        .expect("server certs");
    let key = PrivateKeyDer::from_pem_slice(key_pem).expect("server key");
    let builder = ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_protocol_versions(&[&TLS13, &TLS12])
        .expect("tls versions");
    let mut config = match client_ca_pem {
        Some(ca_pem) => {
            let mut roots = RootCertStore::empty();
            for cert in CertificateDer::pem_slice_iter(ca_pem) {
                roots.add(cert.expect("ca cert")).expect("add ca");
            }
            let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                .build()
                .expect("client verifier");
            builder
                .with_client_cert_verifier(verifier)
                .with_single_cert(certs, key)
                .expect("mtls server config")
        }
        None => builder
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .expect("tls server config"),
    };
    config.alpn_protocols = alpn;
    TlsAcceptor::from(Arc::new(config))
}

async fn spawn_tls_engine(
    cert_pem: &[u8],
    key_pem: &[u8],
    client_ca_pem: Option<&[u8]>,
) -> TlsServerHandle {
    let acceptor = build_server_acceptor(cert_pem, key_pem, client_ca_pem, vec![b"h2".to_vec()]);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let seen_sni = Arc::new(Mutex::new(Vec::new()));
    let sni_rec = Arc::clone(&seen_sni);
    let seen_client_certs = Arc::new(Mutex::new(Vec::new()));
    let cert_rec = Arc::clone(&seen_client_certs);
    let (tx, rx) = mpsc::channel::<std::io::Result<TlsIo>>(16);
    #[expect(
        clippy::disallowed_methods,
        reason = "test TLS listener lives for the duration of the test"
    )]
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let acceptor = acceptor.clone();
            let tx = tx.clone();
            let sni_rec = Arc::clone(&sni_rec);
            let cert_rec = Arc::clone(&cert_rec);
            #[expect(
                clippy::disallowed_methods,
                reason = "per-connection test TLS handshake task"
            )]
            tokio::spawn(async move {
                if let Ok(tls) = acceptor.accept(stream).await {
                    let sni = tls.get_ref().1.server_name().map(str::to_owned);
                    sni_rec.lock().expect("sni lock").push(sni);
                    let cert = tls
                        .get_ref()
                        .1
                        .peer_certificates()
                        .and_then(|certs| certs.first())
                        .map(|c| c.as_ref().to_vec());
                    cert_rec.lock().expect("cert lock").push(cert);
                    let _ = tx.send(Ok(TlsIo(tls))).await;
                }
            });
        }
    });
    let engine = StubEngine::default();
    let seen_auth = Arc::clone(&engine.seen_auth);
    #[expect(
        clippy::disallowed_methods,
        reason = "test tonic gRPC server lives for the duration of the test"
    )]
    tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(VllmEngineServer::new(engine.clone()))
            .add_service(SglangSchedulerServer::new(engine))
            .serve_with_incoming(ReceiverStream::new(rx))
            .await;
    });
    TlsServerHandle {
        addr,
        seen_auth,
        seen_sni,
        seen_client_certs,
    }
}

#[tokio::test]
async fn grpcs_server_tls_loopback_channel_connector_and_door() {
    let pki = TestPki::new("server-tls-ca");
    let (cert, key) = pki.issue_server(&[IpAddr::V4(Ipv4Addr::LOCALHOST)], &[]);
    let server = spawn_tls_engine(&cert, &key, None).await;
    let url = format!("grpcs://{}", server.addr);

    assert_eq!(
        worker_url_refusal_under(&url, DoorSettings::default().with_grpcs(true)),
        None
    );

    let tls = GrpcTlsConfig::from_pem(&[pki.ca_pem], None).expect("tls config");
    let ch = connect_channel_with_tls(
        &url,
        DEFAULT_CONNECT_TIMEOUT,
        &EngineDial::default(),
        Some(tls.clone()),
    )
    .await
    .expect("grpcs channel");
    let vllm = VllmEngineClient::from_channel(ch, Arc::new(NoopTraceInjector));
    let health = vllm.health_check().await.expect("health over grpcs");
    assert!(health.healthy);
    assert_eq!(health.message, "tls-ok");

    assert!(!GrpcConnector.supports_tls());
    let connector = GrpcConnector::with_tls(tls);
    assert!(connector.supports_tls());
    connector
        .dial_grpc(&url, Duration::from_secs(5))
        .await
        .expect("dial_grpc over grpcs");
    connector
        .dial_grpc(&url, Duration::MAX)
        .await
        .expect("dial_grpc over grpcs with Duration::MAX");

    let conn = connector
        .connect_grpc(&url, RuntimeType::Vllm)
        .await
        .expect("connect_grpc over grpcs");
    assert!(conn.health_check().await.expect("connector health"));

    let keyed = connector
        .connect_grpc_with(
            &url,
            RuntimeType::Vllm,
            &EngineDial::for_key(Some("tls-tok")),
        )
        .await
        .expect("keyed connect_grpc_with over grpcs");
    assert!(keyed.health_check().await.expect("keyed health"));
    assert_eq!(
        server.seen_auth.lock().expect("auth").last().cloned(),
        Some(Some("Bearer tls-tok".to_string()))
    );

    let sglang = connector
        .connect_grpc(&url, RuntimeType::Sglang)
        .await
        .expect("sglang connect_grpc over grpcs");
    assert_eq!(
        sglang.health_answer().await.expect("sglang health").message,
        "sglang-tls-ok"
    );

    use smg_worker::worker::EngineConnectError;
    let bad_rt = connect_with_tls(&url, RuntimeType::Unspecified, &EngineDial::default(), None)
        .await
        .err()
        .expect("unknown runtime");
    assert!(
        matches!(&bad_rt, EngineConnectError::NotDialed(msg) if msg.contains("Unknown runtime type")),
        "{bad_rt:?}"
    );

    let zmq = ZmqLink {
        base_url: "tcp://127.0.0.1:1".to_string(),
        model_id: "m".to_string(),
        runtime: RuntimeType::Vllm,
        worker_type: WorkerType::Regular,
        handshake_address: None,
        engine_count: None,
        pinned_by_rank: false,
        startup: Duration::from_secs(1),
        request_timeout: None,
    };
    assert_eq!(
        connector.connect_zmq(zmq).await.err().as_deref(),
        Some(NO_HOST_LOCAL_WIRE)
    );
}

#[tokio::test]
async fn grpcs_mtls_accepts_trusted_client_and_rejects_missing_or_untrusted_client() {
    let server_pki = TestPki::new("mtls-server-ca");
    let client_pki = TestPki::new("mtls-client-ca");
    let rogue_pki = TestPki::new("rogue-client-ca");
    let (cert, key) = server_pki.issue_server(&[IpAddr::V4(Ipv4Addr::LOCALHOST)], &[]);
    let server = spawn_tls_engine(&cert, &key, Some(&client_pki.ca_pem)).await;
    let url = format!("grpcs://{}", server.addr);

    let trusted_id = client_pki.issue_client_identity("gateway");
    let trusted_tls =
        GrpcTlsConfig::from_pem(std::slice::from_ref(&server_pki.ca_pem), Some(&trusted_id))
            .expect("trusted mTLS");
    let trusted = GrpcConnector::with_tls(trusted_tls);
    trusted
        .dial_grpc(&url, Duration::from_secs(5))
        .await
        .expect("mTLS dial_grpc succeeds");
    let conn = trusted
        .connect_grpc(&url, RuntimeType::Vllm)
        .await
        .expect("mTLS connect_grpc succeeds");
    assert!(conn.health_check().await.expect("mTLS health"));

    let no_cert_tls = GrpcTlsConfig::from_pem(std::slice::from_ref(&server_pki.ca_pem), None)
        .expect("no-cert config");
    let no_cert = GrpcConnector::with_tls(no_cert_tls);
    assert!(no_cert
        .dial_grpc(&url, Duration::from_secs(2))
        .await
        .is_err());
    assert!(no_cert.connect_grpc(&url, RuntimeType::Vllm).await.is_err());

    let rogue_id = rogue_pki.issue_client_identity("rogue");
    let rogue_tls =
        GrpcTlsConfig::from_pem(&[server_pki.ca_pem], Some(&rogue_id)).expect("rogue config");
    let rogue = GrpcConnector::with_tls(rogue_tls);
    assert!(rogue.dial_grpc(&url, Duration::from_secs(2)).await.is_err());
    assert!(rogue.connect_grpc(&url, RuntimeType::Vllm).await.is_err());
}

#[tokio::test]
async fn grpcs_rejects_untrusted_server_ca_and_wrong_san_and_honors_sni_override() {
    let server_pki = TestPki::new("sni-server-ca");
    let other_pki = TestPki::new("other-ca");
    let (cert, key) = server_pki.issue_server(&[], &["engine.internal"]);
    let server = spawn_tls_engine(&cert, &key, None).await;
    let url = format!("grpcs://{}", server.addr);

    let wrong_ca = GrpcTlsConfig::from_pem(&[other_pki.ca_pem], None)
        .expect("wrong ca")
        .with_sni_hostname("engine.internal")
        .expect("sni");
    assert!(GrpcConnector::with_tls(wrong_ca)
        .dial_grpc(&url, Duration::from_secs(2))
        .await
        .is_err());

    let no_sni =
        GrpcTlsConfig::from_pem(std::slice::from_ref(&server_pki.ca_pem), None).expect("no sni");
    assert!(GrpcConnector::with_tls(no_sni)
        .dial_grpc(&url, Duration::from_secs(2))
        .await
        .is_err());

    let with_sni = GrpcTlsConfig::from_pem(&[server_pki.ca_pem], None)
        .expect("with ca")
        .with_sni_hostname("engine.internal")
        .expect("sni");
    let conn = GrpcConnector::with_tls(with_sni)
        .connect_grpc(&url, RuntimeType::Vllm)
        .await
        .expect("connect with sni override");
    assert!(conn.health_check().await.expect("health with sni"));
    assert!(server
        .seen_sni
        .lock()
        .expect("sni")
        .iter()
        .any(|s| s.as_deref() == Some("engine.internal")));
}

#[tokio::test]
async fn grpcs_from_client_config_connects_loopback() {
    let pki = TestPki::new("prebuilt-ca");
    let (cert, key) = pki.issue_server(&[IpAddr::V4(Ipv4Addr::LOCALHOST)], &[]);
    let server = spawn_tls_engine(&cert, &key, None).await;
    let url = format!("grpcs://{}", server.addr);

    let mut roots = RootCertStore::empty();
    for c in CertificateDer::pem_slice_iter(&pki.ca_pem) {
        roots.add(c.expect("ca")).expect("add ca");
    }
    let client_cfg = ClientConfig::builder_with_provider(Arc::new(ring::default_provider()))
        .with_protocol_versions(&[&TLS13, &TLS12])
        .expect("versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    let tls = GrpcTlsConfig::from_client_config(client_cfg);
    let conn = GrpcConnector::with_tls(tls)
        .connect_grpc(&url, RuntimeType::Vllm)
        .await
        .expect("prebuilt client_config connects");
    assert!(conn.health_check().await.expect("health"));
}

#[tokio::test]
async fn grpcs_rejects_non_h2_alpn_and_stalled_handshake_times_out() {
    let pki = TestPki::new("alpn-ca");
    let (cert, key) = pki.issue_server(&[IpAddr::V4(Ipv4Addr::LOCALHOST)], &[]);
    let tls = GrpcTlsConfig::from_pem(&[pki.ca_pem], None).expect("tls");

    let no_alpn = build_server_acceptor(&cert, &key, None, vec![]);
    let no_alpn_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let no_alpn_addr = no_alpn_listener.local_addr().expect("addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test no-ALPN server lives for the duration of the test"
    )]
    tokio::spawn(async move {
        if let Ok((stream, _)) = no_alpn_listener.accept().await {
            let _held = no_alpn.accept(stream).await;
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    });
    let err = GrpcConnector::with_tls(tls.clone())
        .dial_grpc(&format!("grpcs://{no_alpn_addr}"), Duration::from_secs(2))
        .await
        .expect_err("server with no ALPN rejected");
    assert!(err.contains("ALPN h2"), "{err}");

    let acceptor = build_server_acceptor(&cert, &key, None, vec![b"http/1.1".to_vec()]);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let alpn_addr = listener.local_addr().expect("addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test ALPN server lives for the duration of the test"
    )]
    tokio::spawn(async move {
        if let Ok((stream, _)) = listener.accept().await {
            let _ = acceptor.accept(stream).await;
        }
    });
    let err = GrpcConnector::with_tls(tls.clone())
        .dial_grpc(&format!("grpcs://{alpn_addr}"), Duration::from_secs(2))
        .await
        .expect_err("http/1.1 ALPN rejected");
    assert!(err.contains("TLS"), "{err}");

    let stall = TcpListener::bind("127.0.0.1:0").await.expect("bind stall");
    let stall_addr = stall.local_addr().expect("stall addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test stalling server holds socket open without responding"
    )]
    tokio::spawn(async move {
        if let Ok((_held, _)) = stall.accept().await {
            tokio::time::sleep(Duration::from_secs(10)).await;
        }
    });
    let err = GrpcConnector::with_tls(tls)
        .dial_grpc(&format!("grpcs://{stall_addr}"), Duration::from_millis(150))
        .await
        .expect_err("stalled TLS handshake times out");
    assert!(err.contains("no connection"), "{err}");
}

#[tokio::test]
async fn grpcs_redials_over_tls_after_connection_drop() {
    let pki = TestPki::new("redial-ca");
    let (cert, key) = pki.issue_server(&[IpAddr::V4(Ipv4Addr::LOCALHOST)], &[]);
    let acceptor = build_server_acceptor(&cert, &key, None, vec![b"h2".to_vec()]);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let accepts = Arc::new(AtomicUsize::new(0));
    let accepts_task = Arc::clone(&accepts);

    #[expect(
        clippy::disallowed_methods,
        reason = "test TLS h2 peer serves one call per connection to exercise redial"
    )]
    tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((tcp, _)) = listener.accept().await else {
                return;
            };
            let Ok(tls) = acceptor.accept(tcp).await else {
                continue;
            };
            accepts_task.fetch_add(1, Ordering::SeqCst);
            let Ok(mut conn) = h2::server::handshake(tls).await else {
                continue;
            };
            if let Some(Ok((_req, mut respond))) = conn.accept().await {
                let mut res = http::Response::new(());
                res.headers_mut().insert(
                    "content-type",
                    http::HeaderValue::from_static("application/grpc"),
                );
                if let Ok(mut stream) = respond.send_response(res, false) {
                    let _ = stream.send_data(bytes::Bytes::from_static(&[0; 5]), false);
                    let mut trailers = http::HeaderMap::new();
                    trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                    let _ = stream.send_trailers(trailers);
                }
            }
            conn.graceful_shutdown();
            let _ = conn.accept().await;
        }
    });

    let tls = GrpcTlsConfig::from_pem(&[pki.ca_pem], None).expect("tls");
    let url = format!("grpcs://{addr}");
    let ch = connect_channel_with_tls(
        &url,
        Duration::from_secs(5),
        &EngineDial::default(),
        Some(tls),
    )
    .await
    .expect("initial tls channel");
    let client = VllmEngineClient::from_channel(ch, Arc::new(NoopTraceInjector));
    let _ = client.health_check().await.expect("first call over tls");
    tokio::time::sleep(Duration::from_millis(50)).await;
    let _ = client
        .health_check()
        .await
        .expect("second call after tls redial");
    assert_eq!(accepts.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn tls_connector_dials_plaintext_grpc_and_plain_connector_refuses_grpcs() {
    let pki = TestPki::new("mixed-ca");
    let (cert, key) = pki.issue_server(&[IpAddr::V4(Ipv4Addr::LOCALHOST)], &[]);
    let tls_server = spawn_tls_engine(&cert, &key, None).await;
    let grpcs_url = format!("grpcs://{}", tls_server.addr);

    assert!(GrpcConnector
        .dial_grpc(&grpcs_url, Duration::from_secs(2))
        .await
        .is_err());
    assert!(GrpcConnector
        .connect_grpc(&grpcs_url, RuntimeType::Vllm)
        .await
        .is_err());

    let plain_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind plain");
    let plain_addr = plain_listener.local_addr().expect("plain addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test plaintext gRPC server lives for the duration of the test"
    )]
    tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(VllmEngineServer::new(StubEngine::default()))
            .serve_with_incoming(TcpListenerStream::new(plain_listener))
            .await;
    });
    let grpc_url = format!("grpc://{plain_addr}");
    let tls = GrpcTlsConfig::from_pem(&[pki.ca_pem], None).expect("tls");
    let connector = GrpcConnector::with_tls(tls);
    connector
        .dial_grpc(&grpc_url, Duration::from_secs(5))
        .await
        .expect("tls connector dials plain grpc://");
    let conn = connector
        .connect_grpc(&grpc_url, RuntimeType::Vllm)
        .await
        .expect("tls connector connects plain grpc://");
    assert!(conn.health_check().await.expect("plain health"));
}

#[tokio::test]
async fn grpcs_redial_hostname_mismatch_omits_peer_and_san_from_client_message() {
    let pki = TestPki::new("redial-san-ca");
    let (good_cert, good_key) = pki.issue_server(&[], &["expected-engine.internal"]);
    let (bad_cert, bad_key) = pki.issue_server(&[], &["secret-other-san.internal"]);
    let first_acceptor = build_server_acceptor(&good_cert, &good_key, None, vec![b"h2".to_vec()]);
    let second_acceptor = build_server_acceptor(&bad_cert, &bad_key, None, vec![b"h2".to_vec()]);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    #[expect(
        clippy::disallowed_methods,
        reason = "test TLS peer swaps to mismatched SAN cert on second connection"
    )]
    tokio::spawn(async move {
        if let Ok((tcp, _)) = listener.accept().await {
            if let Ok(tls) = first_acceptor.accept(tcp).await {
                if let Ok(mut conn) = h2::server::handshake(tls).await {
                    if let Some(Ok((_req, mut respond))) = conn.accept().await {
                        let mut res = http::Response::new(());
                        res.headers_mut().insert(
                            "content-type",
                            http::HeaderValue::from_static("application/grpc"),
                        );
                        if let Ok(mut stream) = respond.send_response(res, false) {
                            let _ = stream.send_data(bytes::Bytes::from_static(&[0; 5]), false);
                            let mut trailers = http::HeaderMap::new();
                            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                            let _ = stream.send_trailers(trailers);
                        }
                    }
                    conn.graceful_shutdown();
                    let _ = conn.accept().await;
                }
            }
        }
        if let Ok((tcp, _)) = listener.accept().await {
            let _ = second_acceptor.accept(tcp).await;
        }
    });

    let tls = GrpcTlsConfig::from_pem(&[pki.ca_pem], None)
        .expect("tls")
        .with_sni_hostname("expected-engine.internal")
        .expect("sni");
    let url = format!("grpcs://{addr}");
    let ch = connect_channel_with_tls(
        &url,
        DEFAULT_CONNECT_TIMEOUT,
        &EngineDial::default(),
        Some(tls),
    )
    .await
    .expect("initial tls channel");
    let client = VllmEngineClient::from_channel(ch, Arc::new(NoopTraceInjector));
    let _ = client.health_check().await.expect("first call over tls");
    tokio::time::sleep(Duration::from_millis(50)).await;
    let status = client
        .health_check()
        .await
        .expect_err("redial fails on SAN mismatch");
    assert!(
        status.message().contains("TLS:")
            && status.message().contains("expected-engine.internal")
            && status.message().contains("secret-other-san.internal"),
        "internal status keeps expected and mismatched SAN details: {status:?}"
    );
    let client_msg = dial_failure_without_peer(&status).expect("dial failure without peer");
    assert_eq!(client_msg, "TLS handshake failed");
    for forbidden in [
        "127.0.0.1",
        &addr.port().to_string(),
        "expected-engine.internal",
        "secret-other-san.internal",
    ] {
        assert!(
            !client_msg.contains(forbidden),
            "peer-free message leaked {forbidden:?}: {client_msg:?}"
        );
    }
}

async fn wait_for_h2_ping<R: AsyncRead + Unpin>(reader: &mut R) -> bool {
    let mut preface = [0u8; 24];
    if reader.read_exact(&mut preface).await.is_err()
        || &preface != b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"
    {
        return false;
    }
    loop {
        let mut header = [0u8; 9];
        if reader.read_exact(&mut header).await.is_err() {
            return false;
        }
        let len = u32::from_be_bytes([0, header[0], header[1], header[2]]) as usize;
        let mut payload = vec![0u8; len];
        if reader.read_exact(&mut payload).await.is_err() {
            return false;
        }
        if header[3] == 0x6 && header[4] & 0x1 == 0 {
            return true;
        }
    }
}

#[expect(
    clippy::panic,
    reason = "integration test helper fails fast on unexpected dial or peer exit"
)]
async fn advance_once_ping_seen<F>(
    dial: &mut F,
    ping_seen: oneshot::Receiver<()>,
    connect_timeout: Duration,
) -> F::Output
where
    F: std::future::Future + Unpin,
    F::Output: std::fmt::Debug,
{
    tokio::select! {
        biased;
        ready = tokio::time::timeout(connect_timeout, ping_seen) => {
            if ready
                .expect("peer timed out waiting for HTTP/2 ping")
                .is_err()
            {
                let output = tokio::time::timeout(connect_timeout, &mut *dial).await;
                panic!("peer failed before reading the client's PING; dial: {output:?}");
            }
            tokio::time::pause();
            tokio::time::advance(connect_timeout + Duration::from_secs(1)).await;
            let output = tokio::time::timeout(Duration::from_secs(1), dial)
                .await
                .expect("HTTP/2 ping timeout did not fire after advancing clock");
            tokio::time::resume();
            output
        }
        output = &mut *dial => panic!("dial finished before peer received HTTP/2 ping: {output:?}"),
    }
}

#[tokio::test]
async fn grpcs_http2_ping_timeout_reports_timed_out_without_peer() {
    let pki = TestPki::new("ping-timeout-ca");
    let (cert, key) = pki.issue_server(&[IpAddr::V4(Ipv4Addr::LOCALHOST)], &[]);
    let acceptor = build_server_acceptor(&cert, &key, None, vec![b"h2".to_vec()]);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (conn1_closed_tx, conn1_closed_rx) = oneshot::channel();
    let (redial_ping_tx, redial_ping_rx) = oneshot::channel();
    let (initial_ping_tx, initial_ping_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel::<()>();

    #[expect(
        clippy::disallowed_methods,
        reason = "test TLS peer stalls after ALPN h2 handshake to trigger HTTP/2 ping timeout"
    )]
    tokio::spawn(async move {
        if let Ok((tcp, _)) = listener.accept().await {
            if let Ok(tls) = acceptor.accept(tcp).await {
                if let Ok(mut conn) = h2::server::handshake(tls).await {
                    if let Some(Ok((_req, mut respond))) = conn.accept().await {
                        let mut res = http::Response::new(());
                        res.headers_mut().insert(
                            "content-type",
                            http::HeaderValue::from_static("application/grpc"),
                        );
                        if let Ok(mut stream) = respond.send_response(res, false) {
                            let _ = stream.send_data(bytes::Bytes::from_static(&[0; 5]), false);
                            let mut trailers = http::HeaderMap::new();
                            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                            let _ = stream.send_trailers(trailers);
                        }
                    }
                    conn.graceful_shutdown();
                    let _ = conn.accept().await;
                }
            }
        }
        let _ = conn1_closed_tx.send(());

        // Hold connections 2 (redial) and 3 (initial dial) silent after reading each client PING.
        let mut held = Vec::new();
        for ping_tx in [redial_ping_tx, initial_ping_tx] {
            if let Ok((tcp, _)) = listener.accept().await {
                if let Ok(mut tls) = acceptor.accept(tcp).await {
                    if wait_for_h2_ping(&mut tls).await {
                        let _ = ping_tx.send(());
                    }
                    held.push(tls);
                }
            }
        }
        let _ = release_rx.await;
        drop(held);
    });

    let tls = GrpcTlsConfig::from_pem(&[pki.ca_pem], None).expect("tls");
    let url = format!("grpcs://{addr}");
    let ping_timeout = Duration::from_secs(5);
    assert!(
        ping_timeout + Duration::from_secs(2) < DEFAULT_CONNECT_TIMEOUT,
        "ping_timeout + 2s must stay below DEFAULT_CONNECT_TIMEOUT so hardcoded defaults fail"
    );
    let ch = connect_channel_with_tls(
        &url,
        ping_timeout,
        &EngineDial::default(),
        Some(tls.clone()),
    )
    .await
    .expect("initial tls channel");
    let client = VllmEngineClient::from_channel(ch, Arc::new(NoopTraceInjector));
    let _ = client.health_check().await.expect("first call over tls");
    tokio::time::timeout(DEFAULT_CONNECT_TIMEOUT, conn1_closed_rx)
        .await
        .expect("server timed out closing connection 1")
        .expect("server dropped before closing connection 1");

    let mut redial = std::pin::pin!(async {
        let first = client
            .health_check()
            .await
            .expect_err("conn 1 closed or redial timed out");
        if dial_failure_without_peer(&first).is_some() {
            first
        } else {
            assert!(
                is_transport_failure(&first),
                "expected transport failure before redial: {first:?}"
            );
            client
                .health_check()
                .await
                .expect_err("redial fails on HTTP/2 ping timeout")
        }
    });
    let status = advance_once_ping_seen(&mut redial, redial_ping_rx, ping_timeout).await;
    let client_msg = dial_failure_without_peer(&status).expect("dial failure without peer");
    assert_eq!(client_msg, "HTTP/2 ping timed out");
    assert!(!client_msg.contains("127.0.0.1"));
    assert!(!client_msg.contains(&addr.port().to_string()));
    let has_timed_out = std::iter::successors(std::error::Error::source(&status), |e| e.source())
        .any(|e| {
            e.downcast_ref::<std::io::Error>()
                .is_some_and(|io| io.kind() == std::io::ErrorKind::TimedOut)
        });
    assert!(has_timed_out, "expected TimedOut source on {status:?}");

    let mut initial_dial = std::pin::pin!(async {
        connect_channel_with_tls(&url, ping_timeout, &EngineDial::default(), Some(tls))
            .await
            .map(drop)
    });
    let initial_err = advance_once_ping_seen(&mut initial_dial, initial_ping_rx, ping_timeout)
        .await
        .expect_err("initial dial fails on HTTP/2 ping timeout");
    assert_eq!(
        initial_err
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind),
        Some(std::io::ErrorKind::TimedOut),
        "expected TimedOut io::Error, got {initial_err:?}"
    );
    assert!(
        initial_err.to_string().contains("HTTP/2 ping timed out"),
        "expected HTTP/2 ping timeout detail, got {initial_err}"
    );
    let _ = release_tx.send(());
}

#[tokio::test]
async fn replacing_grpcs_worker_with_rotated_tls_connector_does_not_reuse_old_credentials() {
    let server_pki = TestPki::new("replace-server-ca");
    let client_pki = TestPki::new("replace-client-ca");
    let (cert, key) = server_pki.issue_server(&[IpAddr::V4(Ipv4Addr::LOCALHOST)], &[]);
    let server = spawn_tls_engine(&cert, &key, Some(&client_pki.ca_pem)).await;
    let url = format!("grpcs://{}", server.addr);

    let id_v1 = client_pki.issue_client_identity("gateway-v1");
    let id_v2 = client_pki.issue_client_identity("gateway-v2");
    let der_v1 = CertificateDer::from_pem_slice(&id_v1)
        .expect("v1 cert")
        .as_ref()
        .to_vec();
    let der_v2 = CertificateDer::from_pem_slice(&id_v2)
        .expect("v2 cert")
        .as_ref()
        .to_vec();
    assert_ne!(der_v1, der_v2);

    let conn_v1: Arc<dyn EngineConnector> = Arc::new(GrpcConnector::with_tls(
        GrpcTlsConfig::from_pem(std::slice::from_ref(&server_pki.ca_pem), Some(&id_v1))
            .expect("v1 tls"),
    ));
    let conn_v2: Arc<dyn EngineConnector> = Arc::new(GrpcConnector::with_tls(
        GrpcTlsConfig::from_pem(&[server_pki.ca_pem], Some(&id_v2)).expect("v2 tls"),
    ));

    let w1: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new(&url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .engine_connector(Arc::clone(&conn_v1))
            .build(),
    );
    let c1 = w1
        .engine_connection()
        .await
        .expect("w1 connect")
        .expect("w1 conn");
    assert!(c1.health_check().await.expect("w1 health"));

    let w2: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new(&url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .engine_connector(Arc::clone(&conn_v2))
            .build(),
    );
    assert!(w2.inherit_shared_state_from(w1.as_ref()));
    let c2 = w2
        .engine_connection()
        .await
        .expect("w2 connect")
        .expect("w2 conn");
    assert!(c2.health_check().await.expect("w2 health"));

    let seen = server.seen_client_certs.lock().expect("certs").clone();
    assert_eq!(seen.len(), 2, "rotated connector must dial fresh");
    assert_eq!(seen[0].as_deref(), Some(der_v1.as_slice()));
    assert_eq!(seen[1].as_deref(), Some(der_v2.as_slice()));

    let w3: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new(&url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .engine_connector(Arc::clone(&conn_v2))
            .build(),
    );
    assert!(w3.inherit_shared_state_from(w2.as_ref()));
    let c3 = w3
        .engine_connection()
        .await
        .expect("w3 connect")
        .expect("w3 conn");
    assert!(Arc::ptr_eq(&c2, &c3), "same Arc connector adopts cache");
    assert_eq!(server.seen_client_certs.lock().expect("certs").len(), 2);
}

#[tokio::test]
async fn connect_with_tls_logs_connected_peer() {
    use tracing::subscriber::NoSubscriber;

    struct Capture(Arc<Mutex<Vec<String>>>);
    impl tracing::Subscriber for Capture {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            struct Msg(String);
            impl tracing::field::Visit for Msg {
                fn record_debug(&mut self, field: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                    if field.name() == "message" {
                        self.0 = format!("{v:?}");
                    }
                }
            }
            let mut m = Msg(String::new());
            event.record(&mut m);
            self.0.lock().expect("logs").push(m.0);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    let pki = TestPki::new("log-ca");
    let (cert, key) = pki.issue_server(&[IpAddr::V4(Ipv4Addr::LOCALHOST)], &[]);
    let server = spawn_tls_engine(&cert, &key, None).await;
    let url = format!("grpcs://{}", server.addr);
    let tls = GrpcTlsConfig::from_pem(&[pki.ca_pem], None).expect("tls");

    let logs = Arc::new(Mutex::new(Vec::new()));
    let _guard = tracing::subscriber::set_default(Capture(Arc::clone(&logs)));
    // A second live dispatcher stops a parallel test's thread (no subscriber) from
    // caching this callsite's interest as `never` before `Capture` sees the event.
    let _second = tracing::Dispatch::new(NoSubscriber::default());
    let _conn = connect_with_tls(&url, RuntimeType::Vllm, &EngineDial::default(), Some(tls))
        .await
        .expect("connect_with_tls");
    let expected = format!("gRPC server at {}", server.addr);
    let captured = logs.lock().expect("logs").clone();
    assert!(
        captured.iter().any(|line| line.contains(&expected)),
        "expected debug log containing {expected:?}, got {captured:?}"
    );
}
