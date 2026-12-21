use openssl::{
    asn1::Asn1Time,
    bn::BigNum,
    hash::MessageDigest,
    pkey::{PKey, Private},
    rsa::Rsa,
    x509::{
        extension::{BasicConstraints, ExtendedKeyUsage, KeyUsage, SubjectAlternativeName},
        X509Builder, X509NameBuilder, X509,
    },
};
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{
        self,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
};
use smg_worker::connection::{client_factory::install_crypto_provider, engine::EngineConnection};
use tokio::{net::TcpListener, sync::mpsc, task::JoinSet};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{
    transport::{server::TcpIncoming, Certificate, Identity, Server, ServerTlsConfig},
    Request, Response, Status,
};

use super::*;
use crate::routers::grpc::backend_client::get_backend_client;

fn mint_ca(cn: &str) -> (X509, PKey<Private>, Vec<u8>) {
    let key = PKey::from_rsa(Rsa::generate(2048).expect("ca key")).expect("pkey");
    let mut name = X509NameBuilder::new().expect("name");
    name.append_entry_by_text("CN", cn).expect("cn");
    let name = name.build();
    let mut builder = X509Builder::new().expect("x509");
    builder.set_version(2).expect("v3");
    let serial = BigNum::from_u32(1)
        .expect("bn")
        .to_asn1_integer()
        .expect("asn1");
    builder.set_serial_number(&serial).expect("serial");
    builder.set_subject_name(&name).expect("subject");
    builder.set_issuer_name(&name).expect("issuer");
    builder.set_pubkey(&key).expect("pubkey");
    builder
        .set_not_before(&Asn1Time::days_from_now(0).expect("now"))
        .expect("not_before");
    builder
        .set_not_after(&Asn1Time::days_from_now(7).expect("later"))
        .expect("not_after");
    builder
        .append_extension(BasicConstraints::new().critical().ca().build().expect("bc"))
        .expect("bc ext");
    builder
        .append_extension(
            KeyUsage::new()
                .critical()
                .key_cert_sign()
                .crl_sign()
                .build()
                .expect("ku"),
        )
        .expect("ku ext");
    builder.sign(&key, MessageDigest::sha256()).expect("sign");
    let cert = builder.build();
    let pem = cert.to_pem().expect("ca pem");
    (cert, key, pem)
}

fn issue_cert(ca: &X509, ca_key: &PKey<Private>, cn: &str, server: bool) -> (Vec<u8>, Vec<u8>) {
    let key = PKey::from_rsa(Rsa::generate(2048).expect("leaf key")).expect("pkey");
    let mut name = X509NameBuilder::new().expect("name");
    name.append_entry_by_text("CN", cn).expect("cn");
    let name = name.build();
    let mut builder = X509Builder::new().expect("x509");
    builder.set_version(2).expect("v3");
    let serial = BigNum::from_u32(if server { 2 } else { 3 })
        .expect("bn")
        .to_asn1_integer()
        .expect("asn1");
    builder.set_serial_number(&serial).expect("serial");
    builder.set_subject_name(&name).expect("subject");
    builder.set_issuer_name(ca.subject_name()).expect("issuer");
    builder.set_pubkey(&key).expect("pubkey");
    builder
        .set_not_before(&Asn1Time::days_from_now(0).expect("now"))
        .expect("not_before");
    builder
        .set_not_after(&Asn1Time::days_from_now(7).expect("later"))
        .expect("not_after");
    builder
        .append_extension(BasicConstraints::new().build().expect("bc"))
        .expect("bc ext");
    builder
        .append_extension(
            KeyUsage::new()
                .critical()
                .digital_signature()
                .key_encipherment()
                .build()
                .expect("ku"),
        )
        .expect("ku ext");
    let mut eku = ExtendedKeyUsage::new();
    if server {
        eku.server_auth();
    } else {
        eku.client_auth();
    }
    builder
        .append_extension(eku.build().expect("eku"))
        .expect("eku ext");
    if server {
        let mut san = SubjectAlternativeName::new();
        san.ip("127.0.0.1");
        let ext = san
            .build(&builder.x509v3_context(Some(ca), None))
            .expect("san");
        builder.append_extension(ext).expect("san ext");
    }
    builder.sign(ca_key, MessageDigest::sha256()).expect("sign");
    let cert_pem = builder.build().to_pem().expect("cert pem");
    let key_pem = key.private_key_to_pem_pkcs8().expect("key pem");
    (cert_pem, key_pem)
}

#[derive(Clone)]
struct FollowedGrpcsStub {
    health_calls: Arc<AtomicUsize>,
}

#[tonic::async_trait]
impl VllmEngine for FollowedGrpcsStub {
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
        _: Request<vllm_proto::HealthCheckRequest>,
    ) -> Result<Response<vllm_proto::HealthCheckResponse>, Status> {
        self.health_calls.fetch_add(1, Ordering::Relaxed);
        Ok(Response::new(vllm_proto::HealthCheckResponse {
            healthy: true,
            message: "followed-grpcs-ok".to_owned(),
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
        let (_tx, rx) = mpsc::channel(1);
        Ok(Response::new(ReceiverStream::new(rx)))
    }
}

async fn start_tls_vllm(
    ca: &X509,
    ca_key: &PKey<Private>,
    ca_pem: &[u8],
    require_client_cert: bool,
) -> (String, Arc<AtomicUsize>, JoinSet<()>) {
    install_crypto_provider();
    let (cert_pem, key_pem) = issue_cert(ca, ca_key, "engine", true);
    let mut tls = ServerTlsConfig::new().identity(Identity::from_pem(cert_pem, key_pem));
    if require_client_cert {
        tls = tls.client_ca_root(Certificate::from_pem(ca_pem));
    }
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("local addr");
    let health_calls = Arc::new(AtomicUsize::new(0));
    let stub = FollowedGrpcsStub {
        health_calls: Arc::clone(&health_calls),
    };
    let mut task = JoinSet::new();
    task.spawn(async move {
        let mut server = Server::builder().tls_config(tls).expect("server TLS");
        let _ = server
            .add_service(VllmEngineServer::new(stub))
            .serve_with_incoming(TcpIncoming::from(listener))
            .await;
    });
    (format!("grpcs://{addr}"), health_calls, task)
}

fn grpc_row(url: &str) -> WorkerFacts {
    WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::GRPC,
        engine_kind: "vllm".to_owned(),
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    }
}

async fn start_following_gateway(
    settings: RouterConfig,
    address: SocketAddr,
    expected_urls: &[&str],
) -> Arc<AppContext> {
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(address.to_string()),
        ..settings
    };
    let app = AppContext::from_config(config, 60, None, None)
        .await
        .expect("the gateway starts");
    let app = Arc::new(app);
    until("the followed grpcs:// workers", || {
        expected_urls.iter().all(|url| {
            app.worker_registry
                .get_by_url(url)
                .is_some_and(|worker| worker.is_healthy())
        })
    })
    .await;
    until("the session with the controller", || link(&app).stands()).await;
    app
}

#[tokio::test]
async fn a_followed_grpcs_worker_dials_over_tls_with_the_gateways_ca_and_sends_no_client_cert() {
    let (ca1, ca1_key, ca1_pem) = mint_ca("trusted-followed-ca");
    let (_ca2, _ca2_key, ca2_pem) = mint_ca("other-followed-ca");
    let (client_cert, client_key) = issue_cert(&ca1, &ca1_key, "gateway-client", false);
    let mut client_id = client_cert;
    client_id.extend_from_slice(&client_key);

    let (tls_url, tls_calls, _tls_engine) = start_tls_vllm(&ca1, &ca1_key, &ca1_pem, false).await;
    let (mtls_url, mtls_calls, _mtls_engine) = start_tls_vllm(&ca1, &ca1_key, &ca1_pem, true).await;

    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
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

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        for url in [&tls_url, &mtls_url] {
            let id = holder
                .upsert(&store, grpc_row(url), Registrant::Control)
                .expect("row written")
                .id();
            let rev = holder.read_row(id).expect("row stands").revision;
            holder.connect_row(&store, id, rev);
        }

        let base_port = RouterConfig::default().port;
        let expected = [tls_url.as_str(), mtls_url.as_str()];

        // 1. Trusted CA + client_identity: server-TLS succeeds, mTLS fails (no client cert sent).
        let trusted = start_following_gateway(
            RouterConfig {
                ca_certificates: vec![ca1_pem.clone()],
                client_identity: Some(client_id),
                port: base_port,
                ..RouterConfig::default()
            },
            address,
            &expected,
        )
        .await;
        let tls_worker = trusted
            .worker_registry
            .get_by_url(&tls_url)
            .expect("tls worker");
        let client = get_backend_client(tls_worker.as_ref())
            .await
            .expect("followed grpcs:// worker must connect over TLS")
            .expect("backend client");
        assert!(
            EngineConnection::health_check(client.as_ref())
                .await
                .expect("health_check over TLS"),
            "health check returned unhealthy"
        );
        assert!(tls_calls.load(Ordering::Relaxed) >= 1);

        let mtls_worker = trusted
            .worker_registry
            .get_by_url(&mtls_url)
            .expect("mtls worker");
        assert!(
            get_backend_client(mtls_worker.as_ref()).await.is_err(),
            "followed grpcs:// worker must not receive the gateway's client certificate"
        );
        assert_eq!(mtls_calls.load(Ordering::Relaxed), 0);

        // 2. Wrong CA: server-TLS handshake fails.
        let wrong_ca = start_following_gateway(
            RouterConfig {
                ca_certificates: vec![ca2_pem],
                port: base_port + 1,
                ..RouterConfig::default()
            },
            address,
            &expected,
        )
        .await;
        let tls_worker = wrong_ca
            .worker_registry
            .get_by_url(&tls_url)
            .expect("tls worker");
        assert!(
            get_backend_client(tls_worker.as_ref()).await.is_err(),
            "untrusted CA must be rejected"
        );

        // 3. No CA: grpcs:// fails closed.
        let no_ca = start_following_gateway(
            RouterConfig {
                port: base_port + 2,
                ..RouterConfig::default()
            },
            address,
            &expected,
        )
        .await;
        let tls_worker = no_ca
            .worker_registry
            .get_by_url(&tls_url)
            .expect("tls worker");
        assert!(
            get_backend_client(tls_worker.as_ref()).await.is_err(),
            "grpcs:// without CA must be rejected"
        );

        stop.send(()).expect("controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateways);
    served.expect("controller stops clean");
}
