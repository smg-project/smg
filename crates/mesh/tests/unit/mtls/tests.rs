use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use rustls::crypto::ring;
use tokio::{io::AsyncReadExt, time::Instant};
use tokio_stream::StreamExt;
use tonic::{
    service::Routes,
    transport::{ClientTlsConfig, Endpoint, Server},
};

use super::{tls_server_name, MTLSConfig, MTLSManager};
use crate::{tests::mtls_certs::MtlsTestCerts, transport::limits::TLS_HANDSHAKE_TIMEOUT};

#[test]
fn an_ipv6_peer_url_names_the_server_by_its_address() {
    let endpoint = Endpoint::from_static("https://[fd00::1]:39527");
    let host = endpoint.uri().host().unwrap();
    assert_eq!(host, "[fd00::1]", "the URL host keeps the brackets");

    let name = tls_server_name(host);

    assert_eq!(name, "fd00::1");
    assert_eq!(
        name.parse::<IpAddr>().unwrap(),
        IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 1))
    );
}

#[test]
fn an_ipv4_peer_url_names_the_server_by_its_address() {
    let endpoint = Endpoint::from_static("https://10.0.0.7:39527");

    let name = tls_server_name(endpoint.uri().host().unwrap());

    assert_eq!(name, "10.0.0.7");
    assert_eq!(
        name.parse::<IpAddr>().unwrap(),
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 7))
    );
}

#[test]
fn a_dns_peer_url_names_the_server_by_its_name() {
    let endpoint = Endpoint::from_static("https://mesh-1.mesh.svc:39527");

    assert_eq!(
        tls_server_name(endpoint.uri().host().unwrap()),
        "mesh-1.mesh.svc"
    );
}

#[test]
fn the_tls_stack_takes_the_unbracketed_name_only() {
    let bracketed = Endpoint::from_static("https://[::1]:1")
        .tls_config(ClientTlsConfig::new().domain_name("[::1]"));
    assert!(bracketed.is_err(), "a bracketed literal is no server name");

    let unbracketed = Endpoint::from_static("https://[::1]:1")
        .tls_config(ClientTlsConfig::new().domain_name(tls_server_name("[::1]")));
    assert!(unbracketed.is_ok(), "{:?}", unbracketed.err());
}

/// The material is read once: a manager that served a configuration
/// keeps serving it after its files are gone, so the dials of a member
/// (a probe a second) never read the disk again.
#[tokio::test]
async fn the_material_is_read_once_and_serves_after_its_files_are_gone() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, bytes: &str| {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    };
    let manager = MTLSManager::new(MTLSConfig {
        ca_cert_path: file("ca.pem", "ca"),
        server_cert_path: file("cert.pem", "cert"),
        server_key_path: file("key.pem", "key"),
        require_client_cert: true,
    });
    assert!(manager.client_tls_config("peer").await.is_ok());

    drop(dir);

    assert!(
        manager.client_tls_config("peer").await.is_ok(),
        "the client configuration comes from the material read at first"
    );
    assert!(
        manager.server_tls_config().await.is_ok(),
        "the server configuration comes from the same material"
    );
}

/// The listener's TLS gives a handshake [`TLS_HANDSHAKE_TIMEOUT`] to finish:
/// a connection that sends nothing is closed once the bound has passed.
#[tokio::test(start_paused = true)]
async fn a_handshake_that_does_not_finish_is_closed_past_the_bound() {
    let _ = ring::default_provider().install_default();
    let certs = MtlsTestCerts::generate();
    let manager = MTLSManager::new(MTLSConfig {
        ca_cert_path: certs.ca_cert_path.clone(),
        server_cert_path: certs.node_cert_path.clone(),
        server_key_path: certs.node_key_path.clone(),
        require_client_cert: true,
    });
    let tls = manager.server_tls_config().await.unwrap();
    // The connection the listener takes, from a peer that writes nothing; the
    // incoming stream stays open behind it, so the server keeps serving.
    let (mut peer, accepted) = tokio::io::duplex(1024);
    let incoming =
        tokio_stream::once(Ok::<_, std::io::Error>(accepted)).chain(tokio_stream::pending());
    let server = Server::builder()
        .tls_config(tls)
        .unwrap()
        .add_routes(Routes::default())
        .serve_with_incoming(incoming);
    #[expect(
        clippy::disallowed_methods,
        reason = "the listener serves for the duration of the case"
    )]
    tokio::spawn(server);

    let start = Instant::now();
    let read = tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT * 2, peer.read(&mut [0; 1])).await;

    assert!(
        matches!(read, Ok(Ok(0))),
        "the listener closes the connection: {read:?}"
    );
    assert!(
        start.elapsed() >= TLS_HANDSHAKE_TIMEOUT,
        "not before the bound"
    );
}
