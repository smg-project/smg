//! Each test starts the vLLM servicer over the mock engine with a test CA's certificates, and
//! dials it as the gateway does, through the gateway's own channel.

use std::{
    collections::BTreeSet,
    net::{IpAddr, Ipv4Addr},
    time::Instant,
};

use engine_zmq_client::{
    mock_engine::{
        connect_to_frontend, default_ready_response, EngineInbound, MockEngineInput,
        MockEngineOutput, MOCK_DEADLINE,
    },
    protocol::{
        handshake::EngineCoreReadyResponse,
        vllm::output::{
            EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
        },
    },
    EngineId,
};
use rcgen::{
    BasicConstraints, CertificateParams, DnType,
    ExtendedKeyUsagePurpose::{self, ClientAuth, ServerAuth},
    IsCa, Issuer, KeyPair, SanType,
};
use rustls::{
    client::danger::HandshakeSignatureValid,
    pki_types::{ServerName, UnixTime},
    server::danger::{ClientCertVerified, ClientCertVerifier},
    ClientConfig, DigitallySignedStruct, DistinguishedName, HandshakeKind, SignatureScheme,
    SupportedProtocolVersion,
};
use smg_grpc_client::{
    connect_channel, connect_channel_with_tls, h2, vllm_proto as vllm,
    vllm_proto::vllm_engine_client::VllmEngineClient, Channel, GrpcTlsConfig,
};
use smg_worker::worker::EngineDial;
use tokio::io::AsyncReadExt;
use tokio_rustls::TlsConnector;

use super::*;
use crate::{
    testing::{handshake_address, servicer_config, Bounded},
    ServicerConfig, VllmModelInfo, VllmServicerConfig, VllmServicerServer,
};

struct Pki {
    ca_pem: Vec<u8>,
    issuer: Issuer<'static, KeyPair>,
}

impl Pki {
    fn new() -> Self {
        let mut params = CertificateParams::default();
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params
            .distinguished_name
            .push(DnType::CommonName, "test-ca");
        let key = KeyPair::generate().expect("a CA key");
        let ca = params.self_signed(&key).expect("a CA certificate");
        Self {
            ca_pem: ca.pem().into_bytes(),
            issuer: Issuer::new(params, key),
        }
    }

    /// One PEM buffer, the certificate then its key, for the listener on 127.0.0.1 or a client.
    fn identity(&self, usage: ExtendedKeyUsagePurpose) -> Vec<u8> {
        let mut params = CertificateParams::default();
        params.extended_key_usages = vec![usage];
        params
            .subject_alt_names
            .push(SanType::IpAddress(IpAddr::V4(Ipv4Addr::LOCALHOST)));
        let key = KeyPair::generate().expect("a key");
        let cert = params.signed_by(&key, &self.issuer).expect("a certificate");
        [cert.pem(), key.serialize_pem()].concat().into_bytes()
    }
}

fn server_tls(pki: &Pki, client_cas: Option<&[Vec<u8>]>) -> ServicerTlsConfig {
    ServicerTlsConfig::from_pem(&pki.identity(ServerAuth), client_cas).expect("the listener's TLS")
}

fn client_tls(server: &Pki, identity: Option<&[u8]>) -> GrpcTlsConfig {
    GrpcTlsConfig::from_pem(std::slice::from_ref(&server.ca_pem), identity).expect("a client's TLS")
}

struct Bed {
    server: VllmServicerServer,
    engine_in: MockEngineInput,
    engine_out: MockEngineOutput,
    _dir: tempfile::TempDir,
}

impl Bed {
    async fn start(tls: ServicerTlsConfig) -> Self {
        let dir = tempfile::tempdir().expect("a directory");
        let handshake = handshake_address(dir.path());
        let config = VllmServicerConfig {
            parallel_config: Default::default(),
            servicer: ServicerConfig {
                tls: Some(tls),
                ..servicer_config(dir.path(), &handshake)
            },
            model: VllmModelInfo {
                model_path: "org/model".to_string(),
                served_model_name: "served".to_string(),
                tokenizer_path: "org/model".to_string(),
                is_generation: true,
                max_context_length: 4096,
                vocab_size: 1024,
                data_parallel_size: 1,
                ..Default::default()
            },
            media_processor: None,
        };
        let server = VllmServicerServer::start(config).expect("the servicer starts");
        let ready = EngineCoreReadyResponse {
            vllm_version: "0.33.0".to_string(),
            ..default_ready_response()
        };
        let engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready)
            .await
            .expect("the mock engine handshakes");
        async {
            while !server.engine_ready() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
        .bounded()
        .await;
        let (engine_in, engine_out) = engine.split();
        Self {
            server,
            engine_in,
            engine_out,
            _dir: dir,
        }
    }

    async fn dial(&self, tls: GrpcTlsConfig, limit: Duration) -> Result<Channel, String> {
        let endpoint = format!("grpcs://{}", self.server.address());
        connect_channel_with_tls(&endpoint, limit, &EngineDial::default(), Some(tls))
            .await
            .map_err(|error| error.to_string())
    }

    /// One call through the gateway's channel, dialled under `tls`.
    async fn served(&self, tls: GrpcTlsConfig) -> Result<(), String> {
        let channel = self.dial(tls, Duration::from_secs(10)).await?;
        health_check(channel).await
    }

    async fn tcp(&self) -> TcpStream {
        TcpStream::connect(self.server.address())
            .await
            .expect("a TCP connection")
    }

    async fn raw_tls(&self, client: &TlsConnector) -> tokio_rustls::client::TlsStream<TcpStream> {
        let name = ServerName::try_from("127.0.0.1").expect("a server name");
        client
            .connect(name, self.tcp().await)
            .await
            .expect("the handshake passes")
    }
}

fn chain_and_key(pem: &[u8]) -> (Vec<CertificateDer<'static>>, PrivateKeyDer<'static>) {
    let chain = CertificateDer::pem_slice_iter(pem)
        .collect::<Result<_, _>>()
        .expect("a certificate chain");
    (chain, PrivateKeyDer::from_pem_slice(pem).expect("a key"))
}

const BOTH: &[&SupportedProtocolVersion] = &[&TLS13, &TLS12];

/// A TLS client below the gateway's channel, which offers the ALPN protocols of `alpn`.
fn raw_client(
    pki: &Pki,
    versions: &[&'static SupportedProtocolVersion],
    alpn: &[&[u8]],
    identity: Option<&[u8]>,
) -> TlsConnector {
    let mut roots = RootCertStore::empty();
    for cert in CertificateDer::pem_slice_iter(&pki.ca_pem) {
        roots.add(cert.expect("a CA certificate")).expect("a root");
    }
    let builder = ClientConfig::builder_with_provider(Arc::new(ring::default_provider()))
        .with_protocol_versions(versions)
        .expect("TLS versions")
        .with_root_certificates(roots);
    let mut config = match identity.map(chain_and_key) {
        Some((chain, key)) => builder
            .with_client_auth_cert(chain, key)
            .expect("a client's identity"),
        None => builder.with_no_client_auth(),
    };
    config.alpn_protocols = alpn.iter().map(|protocol| protocol.to_vec()).collect();
    TlsConnector::from(Arc::new(config))
}

async fn health_check(channel: Channel) -> Result<(), String> {
    VllmEngineClient::new(channel)
        .health_check(vllm::HealthCheckRequest::default())
        .bounded()
        .await
        .map(drop)
        .map_err(|status| status.to_string())
}

fn generate_request(id: &str) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        request_id: id.to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            },
        )),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(8),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    }
}

fn step(id: &str, tokens: Vec<u32>, finish: Option<EngineCoreFinishReason>) -> EngineCoreOutputs {
    EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: id.into(),
            new_token_ids: tokens,
            finish_reason: finish,
            ..Default::default()
        }],
        finished_requests: finish.map(|_| BTreeSet::from([id.to_string()])),
        ..Default::default()
    })
}

/// Whether the listener closed the connection without sending it a byte.
async fn turned_away(stream: &mut (impl AsyncReadExt + Unpin)) -> bool {
    let mut byte = [0_u8; 1];
    let read = timeout(Duration::from_secs(10), stream.read(&mut byte)).await;
    !matches!(read, Ok(Ok(1)) | Err(_))
}

#[tokio::test]
async fn a_tls_servicer_serves_a_streamed_call_over_grpcs() {
    let pki = Pki::new();
    let mut bed = Bed::start(server_tls(&pki, None)).await;
    let channel = bed
        .dial(client_tls(&pki, None), Duration::from_secs(10))
        .await
        .expect("the dial passes");
    let mut client = VllmEngineClient::new(channel);

    let mut stream = client
        .generate(generate_request("r1"))
        .await
        .expect("the call is accepted")
        .into_inner();
    match bed.engine_in.recv().bounded().await.expect("inbound") {
        EngineInbound::Add(request) => assert_eq!(request.request_id, "r1"),
        other => panic!("expected the request, got {other:?}"),
    }
    for (tokens, finish) in [
        (vec![10], None),
        (vec![11], Some(EngineCoreFinishReason::Length)),
    ] {
        bed.engine_out
            .send_outputs(&step("r1", tokens.clone(), finish))
            .await
            .expect("a step");
        let chunk = stream.message().bounded().await.expect("a chunk");
        match chunk.and_then(|chunk| chunk.response) {
            Some(vllm::generate_response::Response::Chunk(chunk)) => {
                assert_eq!(chunk.token_ids, tokens);
            }
            other => panic!("expected a chunk, got {other:?}"),
        }
    }
    while stream.message().bounded().await.expect("the end").is_some() {}
}

#[tokio::test]
async fn a_plain_text_client_is_refused_by_a_tls_listener() {
    let pki = Pki::new();
    let bed = Bed::start(server_tls(&pki, None)).await;
    let plain = format!("grpc://{}", bed.server.address());
    if let Ok(channel) = connect_channel(&plain).await {
        let answer = health_check(channel).await;
        assert!(answer.is_err(), "a plain-text call was served");
    }
}

#[tokio::test]
async fn with_client_cas_a_trusted_client_is_served_and_others_are_refused() {
    let (pki, clients, rogue) = (Pki::new(), Pki::new(), Pki::new());
    let bed = Bed::start(server_tls(
        &pki,
        Some(std::slice::from_ref(&clients.ca_pem)),
    ))
    .await;

    let trusted = clients.identity(ClientAuth);
    bed.served(client_tls(&pki, Some(&trusted)))
        .await
        .expect("a client of the trusted CA is served");
    for (case, identity) in [
        ("no certificate", None),
        ("another CA", Some(rogue.identity(ClientAuth))),
    ] {
        let answer = bed.served(client_tls(&pki, identity.as_deref())).await;
        assert!(answer.is_err(), "a client with {case} was served");
    }
}

#[tokio::test]
async fn with_client_cas_no_session_is_resumed() {
    let (pki, clients) = (Pki::new(), Pki::new());
    let bed = Bed::start(server_tls(
        &pki,
        Some(std::slice::from_ref(&clients.ca_pem)),
    ))
    .await;
    let identity = clients.identity(ClientAuth);
    for version in [&TLS13, &TLS12] {
        let client = raw_client(&pki, &[version], &[ALPN_H2], Some(&identity));
        for _ in 0..2 {
            let mut stream = bed.raw_tls(&client).await;
            // A session ticket would come before the listener's first HTTP/2 frame, read here.
            let mut byte = [0_u8; 1];
            let read = stream.read_exact(&mut byte).bounded().await;
            read.expect("the listener's first frame");
            let kind = stream.get_ref().1.handshake_kind();
            assert_ne!(kind, Some(HandshakeKind::Resumed), "{version:?}");
        }
    }
}

#[tokio::test]
async fn a_connection_that_never_handshakes_is_dropped_at_the_timeout() {
    let pki = Pki::new();
    let limit = Duration::from_millis(400);
    let mut tls = server_tls(&pki, None);
    tls.handshake_timeout = limit;
    let bed = Bed::start(tls).await;

    let opened = Instant::now();
    let mut silent = bed.tcp().await;
    assert!(
        turned_away(&mut silent).await,
        "a silent connection was kept"
    );
    let held = opened.elapsed();
    // The upper bound is half the listener's default timeout.
    assert!(
        limit <= held && held < HANDSHAKE_TIMEOUT / 2,
        "dropped after {held:?}"
    );
}

#[tokio::test]
async fn at_the_bound_the_oldest_unfinished_handshake_gives_way() {
    let pki = Pki::new();
    let mut tls = server_tls(&pki, None);
    // No stalled handshake ends by itself within this test.
    tls.handshake_timeout = MOCK_DEADLINE * 2;
    tls.max_handshakes = 2;
    let bed = Bed::start(tls).await;

    let (mut oldest, mut younger) = (bed.tcp().await, bed.tcp().await);
    // One connection exactly, which finds the bound reached and is served all the same.
    let client = raw_client(&pki, BOTH, &[ALPN_H2], None);
    let mut newest = bed.raw_tls(&client).bounded().await;
    let mut byte = [0_u8; 1];
    let served = newest.read_exact(&mut byte).bounded().await;
    served.expect("the listener's first HTTP/2 frame");
    assert!(
        turned_away(&mut oldest).await,
        "the oldest stalled handshake was kept"
    );
    let kept = timeout(Duration::from_millis(300), younger.read(&mut byte)).await;
    assert!(kept.is_err(), "the younger stalled handshake was dropped");
}

#[tokio::test]
async fn a_client_that_agrees_on_no_h2_is_dropped() {
    let pki = Pki::new();
    let bed = Bed::start(server_tls(&pki, None)).await;
    let mut no_alpn = bed.raw_tls(&raw_client(&pki, BOTH, &[], None)).await;
    assert!(
        turned_away(&mut no_alpn).await,
        "a client without h2 was kept"
    );
}

#[tokio::test]
async fn a_keep_alive_ping_is_answered_over_tls() {
    let pki = Pki::new();
    let bed = Bed::start(server_tls(&pki, None)).await;
    let stream = bed.raw_tls(&raw_client(&pki, BOTH, &[ALPN_H2], None)).await;
    let (_requests, mut connection) = h2::client::handshake(stream)
        .await
        .expect("the HTTP/2 preface");
    let mut pings = connection.ping_pong().expect("the connection's pings");
    for _ in 0..3 {
        tokio::select! {
            ended = &mut connection => panic!("the connection ended under a ping: {ended:?}"),
            pong = pings.ping(h2::Ping::opaque()).bounded() => {
                pong.expect("the listener answers the ping");
            }
        }
    }
}

#[tokio::test]
async fn a_stop_closes_an_idle_tls_connection_at_the_drain_grace() {
    let pki = Pki::new();
    let bed = Bed::start(server_tls(&pki, None)).await;
    let _idle = bed
        .dial(client_tls(&pki, None), Duration::from_secs(10))
        .await
        .expect("the dial passes");
    // The stop blocks this thread, so the client answers no GOAWAY: only the grace ends it.
    bed.server
        .stop(Duration::from_secs(2))
        .expect("a clean stop");
}

#[test]
fn from_pem_refuses_what_it_cannot_serve_with() {
    let pki = Pki::new();
    let identity = String::from_utf8(pki.identity(ServerAuth)).expect("PEM text");
    let ca = String::from_utf8(pki.ca_pem.clone()).expect("PEM text");
    let (cert, key) = identity.split_at(identity.find("-----BEGIN PRIVATE").expect("a key"));
    let held = "tls: identity must hold cert(s) and one private key";
    let malformed = "tls: malformed identity PEM";
    // The parser alone skips the second block of a glued or an indented pair, and says nothing.
    let glued = |pem: &str| format!("{}{pem}", pem.trim_end());
    let indented = |pem: &str| format!("{pem} {pem}");
    let identities = [
        ("no certificate", key.to_string(), held),
        ("no key", cert.to_string(), held),
        ("two keys", format!("{identity}{key}"), held),
        ("a glued certificate", glued(cert) + "\n" + key, malformed),
        ("an indented certificate", indented(cert) + key, malformed),
        // The parser's own error would quote the key's first line for the first of these two.
        (
            "a key block that lost a line break",
            identity.replacen("KEY-----\n", "KEY-----", 1),
            malformed,
        ),
        (
            "a key that is not base64",
            identity.replacen("KEY-----\n", "KEY-----\n!", 1),
            malformed,
        ),
    ];
    let bundles = [
        ("no bundle", vec![], "tls: client auth needs a CA bundle"),
        (
            "a bundle with no certificate",
            vec!["no certificate".to_string()],
            "tls: client CA bundle #0 has no certificates",
        ),
        (
            "a glued CA",
            vec![ca.clone(), glued(&ca)],
            "tls: client CA bundle #1: mismatched PEM END",
        ),
        (
            "an indented CA",
            vec![indented(&ca)],
            "tls: client CA bundle #0: indented PEM boundary",
        ),
    ];
    let refusal = |identity: &str, client_cas: Option<&[Vec<u8>]>| match ServicerTlsConfig::from_pem(
        identity.as_bytes(),
        client_cas,
    ) {
        Err(ServicerError::InvalidConfig(reason)) => Some(reason),
        Err(other) => panic!("another kind of error: {other:?}"),
        Ok(_) => None,
    };
    let mut wrong = Vec::new();
    for (case, pem, expected) in identities {
        let answer = refusal(&pem, None);
        if answer.as_deref() != Some(expected) {
            wrong.push((case, answer));
        }
    }
    for (case, bundle, expected) in bundles {
        let bundle: Vec<_> = bundle.into_iter().map(String::into_bytes).collect();
        let answer = refusal(&identity, Some(&bundle));
        if answer.as_deref() != Some(expected) {
            wrong.push((case, answer));
        }
    }
    assert!(wrong.is_empty(), "refused otherwise, or taken: {wrong:#?}");
}

/// Admits the one certificate it holds: a rule that no list of CAs expresses.
#[derive(Debug)]
struct Pinned {
    cert: CertificateDer<'static>,
    provider: Arc<CryptoProvider>,
}

impl ClientCertVerifier for Pinned {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _now: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        if end_entity.as_ref() == self.cert.as_ref() {
            Ok(ClientCertVerified::assertion())
        } else {
            Err(rustls::Error::General("not the pinned certificate".into()))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        let algorithms = &self.provider.signature_verification_algorithms;
        rustls::crypto::verify_tls12_signature(message, cert, dss, algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        let algorithms = &self.provider.signature_verification_algorithms;
        rustls::crypto::verify_tls13_signature(message, cert, dss, algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

#[tokio::test]
async fn a_callers_own_verifier_decides_who_connects() {
    let pki = Pki::new();
    let (admitted, other) = (pki.identity(ClientAuth), pki.identity(ClientAuth));
    let provider = Arc::new(ring::default_provider());
    let pinned = Pinned {
        cert: CertificateDer::from_pem_slice(&admitted).expect("the client's certificate"),
        provider: Arc::clone(&provider),
    };
    let (chain, key) = chain_and_key(&pki.identity(ServerAuth));
    // No ALPN here: the servicer's own setting adds `h2`, which the gateway's channel requires.
    let config = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&TLS13, &TLS12])
        .expect("TLS versions")
        .with_client_cert_verifier(Arc::new(pinned))
        .with_single_cert(chain, key)
        .expect("a server config");
    let bed = Bed::start(ServicerTlsConfig::from_server_config(config)).await;

    bed.served(client_tls(&pki, Some(&admitted)))
        .await
        .expect("the client the verifier admits is served");
    let answer = bed.served(client_tls(&pki, Some(&other))).await;
    assert!(answer.is_err(), "a client the verifier refuses was served");
}
