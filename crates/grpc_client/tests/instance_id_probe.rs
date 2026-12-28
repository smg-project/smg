#![expect(
    clippy::expect_used,
    reason = "integration test helpers panic on setup failure"
)]

use std::{
    convert::Infallible,
    future::Future,
    io,
    net::{IpAddr, Ipv4Addr},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use rcgen::{
    BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair,
    SanType,
};
use rustls::{
    crypto::ring,
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
    version::{TLS12, TLS13},
    ServerConfig,
};
use smg_grpc_client::{
    connect_channel, connect_channel_with_tls, GrpcTlsConfig, DEFAULT_CONNECT_TIMEOUT,
    INSTANCE_ID_METADATA_KEY,
};
use smg_worker::worker::EngineDial;
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use tokio_rustls::{server::TlsStream, TlsAcceptor};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::{
    body::Body,
    codegen::{
        http::{Request as HttpRequest, Response as HttpResponse},
        Service,
    },
    server::NamedService,
    transport::{server::Connected, Server},
};

struct TlsConn(TlsStream<TcpStream>);

impl Connected for TlsConn {
    type ConnectInfo = ();

    fn connect_info(&self) -> Self::ConnectInfo {}
}

impl AsyncRead for TlsConn {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}

impl AsyncWrite for TlsConn {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

#[derive(Clone)]
struct MockHealth {
    instance_id: Option<String>,
}

impl NamedService for MockHealth {
    const NAME: &'static str = "grpc.health.v1.Health";
}

impl Service<HttpRequest<Body>> for MockHealth {
    type Response = HttpResponse<Body>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _: HttpRequest<Body>) -> Self::Future {
        let id = self.instance_id.clone();
        Box::pin(async move {
            let mut builder = HttpResponse::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .header("grpc-status", "0");
            if let Some(id) = id {
                builder = builder.header(INSTANCE_ID_METADATA_KEY, id);
            }
            Ok(builder.body(Body::empty()).expect("health response"))
        })
    }
}

#[tokio::test]
async fn probe_instance_id_works_over_plaintext_grpcs_tls_and_older_idless_servicer() {
    // 1. Plaintext servicer with smg-instance-id.
    let plain_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let plain_addr = plain_listener.local_addr().expect("addr");
    #[expect(clippy::disallowed_methods, reason = "test plaintext health server")]
    let plain_srv = tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(MockHealth {
                instance_id: Some("plain-inst".to_owned()),
            })
            .serve_with_incoming(TcpListenerStream::new(plain_listener))
            .await;
    });
    let plain_ch = connect_channel(&format!("grpc://{plain_addr}"))
        .await
        .expect("connect plaintext");
    assert_eq!(plain_ch.peer_addr(), Some(plain_addr));
    assert_eq!(
        plain_ch
            .probe_instance_id()
            .await
            .expect("probe plaintext")
            .as_deref(),
        Some("plain-inst")
    );
    plain_srv.abort();

    // 2. Older servicer emitting no smg-instance-id (mixed deployment).
    let old_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let old_addr = old_listener.local_addr().expect("addr");
    #[expect(clippy::disallowed_methods, reason = "test legacy health server")]
    let old_srv = tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(MockHealth { instance_id: None })
            .serve_with_incoming(TcpListenerStream::new(old_listener))
            .await;
    });
    let old_ch = connect_channel(&format!("grpc://{old_addr}"))
        .await
        .expect("connect legacy");
    assert_eq!(old_ch.peer_addr(), Some(old_addr));
    assert_eq!(
        old_ch.probe_instance_id().await.expect("probe legacy"),
        None
    );
    old_srv.abort();

    // 3. grpcs:// TLS servicer with smg-instance-id.
    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca_params
        .distinguished_name
        .push(DnType::CommonName, "test-ca");
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_cert = ca_params.self_signed(&ca_key).expect("ca cert");
    let issuer = Issuer::new(ca_params, ca_key);

    let mut srv_params = CertificateParams::new(vec!["localhost".to_owned()]).expect("params");
    srv_params
        .subject_alt_names
        .push(SanType::IpAddress(IpAddr::V4(Ipv4Addr::LOCALHOST)));
    srv_params
        .extended_key_usages
        .push(ExtendedKeyUsagePurpose::ServerAuth);
    let srv_key = KeyPair::generate().expect("srv key");
    let srv_cert = srv_params.signed_by(&srv_key, &issuer).expect("srv cert");

    let cert_der = CertificateDer::pem_slice_iter(srv_cert.pem().as_bytes())
        .collect::<Result<Vec<_>, _>>()
        .expect("cert der");
    let key_der = PrivateKeyDer::from_pem_slice(srv_key.serialize_pem().as_bytes()).expect("key");
    let mut srv_cfg = ServerConfig::builder_with_provider(Arc::new(ring::default_provider()))
        .with_protocol_versions(&[&TLS13, &TLS12])
        .expect("versions")
        .with_no_client_auth()
        .with_single_cert(cert_der, key_der)
        .expect("server cert");
    srv_cfg.alpn_protocols = vec![b"h2".to_vec()];
    let acceptor = TlsAcceptor::from(Arc::new(srv_cfg));

    let tls_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let tls_addr = tls_listener.local_addr().expect("addr");
    let (tx, rx) = mpsc::channel::<io::Result<TlsConn>>(8);
    #[expect(clippy::disallowed_methods, reason = "test tls health server")]
    let tls_srv = tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(MockHealth {
                instance_id: Some("tls-inst".to_owned()),
            })
            .serve_with_incoming(ReceiverStream::new(rx))
            .await;
    });
    #[expect(clippy::disallowed_methods, reason = "test tls accept loop")]
    let tls_accept = tokio::spawn(async move {
        while let Ok((stream, _)) = tls_listener.accept().await {
            let acceptor = acceptor.clone();
            let tx = tx.clone();
            #[expect(clippy::disallowed_methods, reason = "test tls handshake")]
            tokio::spawn(async move {
                if let Ok(tls_stream) = acceptor.accept(stream).await {
                    let _ = tx.send(Ok(TlsConn(tls_stream))).await;
                }
            });
        }
    });

    let tls = GrpcTlsConfig::from_pem(&[ca_cert.pem().into_bytes()], None)
        .expect("tls cfg")
        .with_sni_hostname("localhost")
        .expect("sni");
    let tls_ch = connect_channel_with_tls(
        &format!("grpcs://{tls_addr}"),
        DEFAULT_CONNECT_TIMEOUT,
        &EngineDial::default(),
        Some(tls),
    )
    .await
    .expect("connect grpcs");
    assert_eq!(tls_ch.peer_addr(), Some(tls_addr));
    assert_eq!(
        tls_ch
            .probe_instance_id()
            .await
            .expect("probe grpcs")
            .as_deref(),
        Some("tls-inst")
    );
    tls_accept.abort();
    tls_srv.abort();
}
