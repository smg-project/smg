use std::{
    fs,
    net::SocketAddr,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{routing::get, Router};
use axum_server::tls_rustls::RustlsConfig;
use rustls::{
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
    server::WebPkiClientVerifier,
    RootCertStore, ServerConfig,
};
use smg_test_harness::test_certs::TestCertificates;
use smg_worker::{
    connection::http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
    identity::basic::{BasicWorker, Worker},
    worker::HttpPoolConfig,
};
use tokio::time;

use super::*;
use crate::{
    config::RouterConfigBuilder, routers::grpc::backend_client::BasicWorkerBuilder,
    server::install_crypto_provider,
};

/// Spawn a loopback HTTPS server requiring mTLS client certificates signed by
/// `certs`'s CA and serving `certs`'s server certificate.
async fn spawn_mtls_server(
    certs: &TestCertificates,
    body: &'static str,
) -> (String, axum_server::Handle<SocketAddr>) {
    install_crypto_provider();

    let ca_certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(&certs.ca_cert_path)
        .expect("read CA cert")
        .map(|r| r.expect("valid CA cert DER"))
        .collect();
    let mut roots = RootCertStore::empty();
    for ca in ca_certs {
        roots.add(ca).expect("add CA root");
    }
    let verifier = WebPkiClientVerifier::builder(Arc::new(roots))
        .build()
        .expect("client verifier");

    let server_certs: Vec<CertificateDer<'static>> =
        CertificateDer::pem_file_iter(&certs.server_cert_path)
            .expect("read server cert")
            .map(|r| r.expect("valid server cert DER"))
            .collect();
    let server_key = PrivateKeyDer::from_pem_file(&certs.server_key_path).expect("read server key");

    let mut tls_config = ServerConfig::builder()
        .with_client_cert_verifier(verifier)
        .with_single_cert(server_certs, server_key)
        .expect("server TLS config");
    tls_config.alpn_protocols = vec![b"http/1.1".to_vec()];
    let rustls_config = RustlsConfig::from_config(Arc::new(tls_config));

    let std_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr: SocketAddr = std_listener.local_addr().expect("local addr");
    std_listener.set_nonblocking(true).expect("nonblocking");

    let handle = axum_server::Handle::new();
    let server_handle = handle.clone();
    let app = Router::new().route("/ping", get(move || async move { body }));
    let server = axum_server::from_tcp_rustls(std_listener, rustls_config)
        .expect("build rustls server")
        .handle(server_handle);
    #[expect(
        clippy::disallowed_methods,
        reason = "test server runs until explicitly shut down via axum_server::Handle"
    )]
    tokio::spawn(async move {
        let _ = server.serve(app.into_make_service()).await;
    });

    // Wait briefly until the listener has entered its accept loop.
    let deadline = Instant::now() + Duration::from_secs(5);
    while handle.listening().await.is_none() {
        assert!(Instant::now() < deadline, "mTLS test server did not bind");
        time::sleep(Duration::from_millis(10)).await;
    }

    (format!("https://localhost:{}/ping", addr.port()), handle)
}

/// Spawn a loopback HTTPS server without client authentication, serving
/// `certs`'s server certificate.
async fn spawn_tls_server(
    certs: &TestCertificates,
    body: &'static str,
) -> (String, axum_server::Handle<SocketAddr>) {
    install_crypto_provider();

    let server_certs: Vec<CertificateDer<'static>> =
        CertificateDer::pem_file_iter(&certs.server_cert_path)
            .expect("read server cert")
            .map(|r| r.expect("valid server cert DER"))
            .collect();
    let server_key = PrivateKeyDer::from_pem_file(&certs.server_key_path).expect("read server key");

    let mut tls_config = ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(server_certs, server_key)
        .expect("server TLS config");
    tls_config.alpn_protocols = vec![b"http/1.1".to_vec()];
    let rustls_config = RustlsConfig::from_config(Arc::new(tls_config));

    let std_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr: SocketAddr = std_listener.local_addr().expect("local addr");
    std_listener.set_nonblocking(true).expect("nonblocking");

    let handle = axum_server::Handle::new();
    let server_handle = handle.clone();
    let app = Router::new().route("/ping", get(move || async move { body }));
    let server = axum_server::from_tcp_rustls(std_listener, rustls_config)
        .expect("build rustls server")
        .handle(server_handle);
    #[expect(
        clippy::disallowed_methods,
        reason = "test server runs until explicitly shut down via axum_server::Handle"
    )]
    tokio::spawn(async move {
        let _ = server.serve(app.into_make_service()).await;
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    while handle.listening().await.is_none() {
        assert!(Instant::now() < deadline, "TLS test server did not bind");
        time::sleep(Duration::from_millis(10)).await;
    }

    (format!("https://localhost:{}/ping", addr.port()), handle)
}

/// Atomically replace `target` via staged file + rename.
fn atomic_write(target: &Path, bytes: &[u8]) {
    let staged = target.with_extension("staged");
    fs::write(&staged, bytes).expect("write staged file");
    fs::rename(&staged, target).expect("rename staged file");
}

async fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        time::sleep(Duration::from_millis(50)).await;
    }
}

#[test]
fn worker_tls_files_populated_from_router_config_builder() {
    let certs = TestCertificates::generate().expect("generate test certs");
    let config = RouterConfigBuilder::default()
        .maybe_client_cert_and_key(
            Some(certs.client_cert_path.to_str().expect("utf8 cert path")),
            Some(certs.client_key_path.to_str().expect("utf8 key path")),
        )
        .add_ca_certificates(vec![certs
            .ca_cert_path
            .to_str()
            .expect("utf8 ca path")
            .to_string()])
        .build()
        .expect("build RouterConfig with worker TLS files");

    let files = WorkerTlsFiles::from_router_config(&config);
    assert!(files.any());
    assert_eq!(files.count(), 3);
    assert_eq!(
        files.client_cert.as_deref(),
        Some(certs.client_cert_path.as_path())
    );
    assert_eq!(
        files.client_key.as_deref(),
        Some(certs.client_key_path.as_path())
    );
    assert_eq!(files.ca_certs, vec![certs.ca_cert_path.clone()]);
    assert_eq!(
        files.names(),
        vec!["client-cert-path", "client-key-path", "ca-cert-paths"]
    );
}

#[test]
fn reloader_is_none_when_no_worker_tls_files_configured() {
    let cache = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 30,
        pool_idle_timeout_secs: 3,
    }));
    assert!(WorkerTlsReloader::new(WorkerTlsFiles::default(), cache).is_none());
}

#[test]
fn reloader_fails_closed_on_missing_or_invalid_files() {
    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let dir = tempfile::tempdir().expect("tempdir");

    let cert_path = dir.path().join("tls.crt");
    let key_path = dir.path().join("tls.key");
    let ca_path = dir.path().join("ca.crt");

    let cert1 = fs::read(&certs1.client_cert_path).expect("cert1");
    let key1 = fs::read(&certs1.client_key_path).expect("key1");
    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    fs::write(&cert_path, &cert1).expect("write cert1");
    fs::write(&key_path, &key1).expect("write key1");
    fs::write(&ca_path, &ca1).expect("write ca1");

    let cache = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: Some(combine_client_identity_pem(cert1.clone(), &key1)),
        ca_certificates: vec![ca1.clone()],
        upstream_http2: false,
        request_timeout_secs: 30,
        pool_idle_timeout_secs: 3,
    }));
    let reloader = WorkerTlsReloader::new(
        WorkerTlsFiles {
            client_cert: Some(cert_path.clone()),
            client_key: Some(key_path.clone()),
            ca_certs: vec![ca_path.clone()],
        },
        Arc::clone(&cache),
    )
    .expect("reloader");

    // Identical files on disk: Ok(false), no generation bump.
    assert!(!reloader.reload().expect("unchanged"));
    assert_eq!(cache.tls_generation(), 0);

    // Invalid PEM on disk: Err, previous generation stands.
    fs::write(&cert_path, b"corrupted pem").expect("write corrupt cert");
    assert!(reloader.reload().is_err());
    assert_eq!(cache.tls_generation(), 0);

    // Mismatched cert2 + key1: Err, previous generation stands.
    let cert2 = fs::read(&certs2.client_cert_path).expect("cert2");
    fs::write(&cert_path, &cert2).expect("write cert2");
    assert!(reloader.reload().is_err());
    assert_eq!(cache.tls_generation(), 0);

    // Missing CA file: Err, previous generation stands.
    fs::write(&cert_path, &cert1).expect("restore cert1");
    fs::remove_file(&ca_path).expect("remove ca");
    assert!(reloader.reload().is_err());
    assert_eq!(cache.tls_generation(), 0);
}

#[tokio::test]
async fn auto_reload_rotates_live_worker_mtls_and_survives_invalid_pem() {
    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");

    let (url1, handle1) = spawn_mtls_server(&certs1, "ca-1").await;
    let (url2, handle2) = spawn_mtls_server(&certs2, "ca-2").await;

    let dir = tempfile::tempdir().expect("tempdir");
    let cert_path = dir.path().join("tls.crt");
    let key_path = dir.path().join("tls.key");
    let ca_path = dir.path().join("ca.crt");

    let cert1 = fs::read(&certs1.client_cert_path).expect("cert1");
    let key1 = fs::read(&certs1.client_key_path).expect("key1");
    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    fs::write(&cert_path, &cert1).expect("write cert1");
    fs::write(&key_path, &key1).expect("write key1");
    fs::write(&ca_path, &ca1).expect("write ca1");

    let cache = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: Some(combine_client_identity_pem(cert1, &key1)),
        ca_certificates: vec![ca1],
        upstream_http2: false,
        request_timeout_secs: 10,
        pool_idle_timeout_secs: 3,
    }));

    let slot = Arc::new(cache.slot(&HttpPoolConfig::default(), false).expect("slot"));
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&url1)
            .http_client_slot(Arc::clone(&slot))
            .build(),
    );
    let carried: BasicWorker = BasicWorkerBuilder::carrying(&worker).build();

    let reloader = Arc::new(
        WorkerTlsReloader::new(
            WorkerTlsFiles {
                client_cert: Some(cert_path.clone()),
                client_key: Some(key_path.clone()),
                ca_certs: vec![ca_path.clone()],
            },
            Arc::clone(&cache),
        )
        .expect("reloader"),
    );
    let watch_task = start_worker_tls_auto_reload(Arc::clone(&reloader)).expect("start watch");

    // Before rotation: server1 succeeds with mTLS, server2 fails TLS handshake.
    let initial_client = worker.http_client();
    let old_probe = Arc::downgrade(&initial_client);
    let resp1 = initial_client.get(&url1).send().await.expect("server1 ok");
    assert_eq!(resp1.text().await.expect("body1"), "ca-1");
    assert!(
        worker.http_client().get(&url2).send().await.is_err(),
        "server2 must reject ca-1 client"
    );

    // Corrupt cert file on disk: watcher attempts reload, fails closed, last good config stands.
    atomic_write(&cert_path, b"-----BEGIN CERTIFICATE-----\ntruncated\n");
    time::sleep(Duration::from_millis(500)).await;
    assert_eq!(cache.tls_generation(), 0);
    let still_ok = worker
        .http_client()
        .get(&url1)
        .send()
        .await
        .expect("server1 still ok after invalid PEM");
    assert_eq!(still_ok.text().await.expect("body"), "ca-1");

    // Write mismatched cert2 with key1: still fails closed.
    let cert2 = fs::read(&certs2.client_cert_path).expect("cert2");
    let key2 = fs::read(&certs2.client_key_path).expect("key2");
    let ca2 = fs::read(&certs2.ca_cert_path).expect("ca2");
    atomic_write(&cert_path, &cert2);
    time::sleep(Duration::from_millis(500)).await;
    assert_eq!(cache.tls_generation(), 0);
    assert!(worker.http_client().get(&url1).send().await.is_ok());

    // Complete rotation to ca-2 cert, key, and CA: retry until the complete
    // rotation (key + CA) has settled and server2 accepts the rotated client.
    atomic_write(&key_path, &key2);
    atomic_write(&ca_path, &ca2);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(resp) = worker.http_client().get(&url2).send().await {
            if let Ok(text) = resp.text().await {
                if text == "ca-2" {
                    break;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for live worker mTLS rotation to server2"
        );
        time::sleep(Duration::from_millis(50)).await;
    }
    assert!(cache.tls_generation() >= 1);

    // Carried worker also talks mTLS to server2.
    let resp2_carried = carried
        .http_client()
        .get(&url2)
        .send()
        .await
        .expect("carried worker connects to server2 after rotation");
    assert_eq!(resp2_carried.text().await.expect("body2 carried"), "ca-2");

    assert!(
        worker.http_client().get(&url1).send().await.is_err(),
        "server1 must reject rotated ca-2 client"
    );

    // Once our local reference drops, the old pool's Arc is released cleanly.
    drop(initial_client);
    assert!(
        old_probe.upgrade().is_none(),
        "old reqwest::Client should drain after all workers refresh"
    );

    watch_task.abort();
    handle1.shutdown();
    handle2.shutdown();
}

#[cfg(unix)]
#[tokio::test]
async fn auto_reload_handles_kubernetes_dot_data_symlink_swap() {
    use std::os::unix::fs::symlink;

    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let (url1, handle1) = spawn_mtls_server(&certs1, "k8s-v1").await;
    let (url2, handle2) = spawn_mtls_server(&certs2, "k8s-v2").await;

    let mount = tempfile::tempdir().expect("secret mount dir");
    let v1 = mount.path().join("..2026_01_01_00_00_00");
    let v2 = mount.path().join("..2026_01_01_00_01_00");
    fs::create_dir(&v1).expect("v1 dir");
    fs::create_dir(&v2).expect("v2 dir");

    let cert1 = fs::read(&certs1.client_cert_path).expect("cert1");
    let key1 = fs::read(&certs1.client_key_path).expect("key1");
    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    fs::write(v1.join("tls.crt"), &cert1).expect("v1 cert");
    fs::write(v1.join("tls.key"), &key1).expect("v1 key");
    fs::write(v1.join("ca.crt"), &ca1).expect("v1 ca");

    fs::write(
        v2.join("tls.crt"),
        fs::read(&certs2.client_cert_path).expect("cert2"),
    )
    .expect("v2 cert");
    fs::write(
        v2.join("tls.key"),
        fs::read(&certs2.client_key_path).expect("key2"),
    )
    .expect("v2 key");
    fs::write(
        v2.join("ca.crt"),
        fs::read(&certs2.ca_cert_path).expect("ca2"),
    )
    .expect("v2 ca");

    // Kubelet Secret layout: ..data -> ..v1, tls.{crt,key}, ca.crt -> ..data/...
    symlink(&v1, mount.path().join("..data")).expect("..data -> v1");
    symlink("..data/tls.crt", mount.path().join("tls.crt")).expect("tls.crt symlink");
    symlink("..data/tls.key", mount.path().join("tls.key")).expect("tls.key symlink");
    symlink("..data/ca.crt", mount.path().join("ca.crt")).expect("ca.crt symlink");

    let cache = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: Some(combine_client_identity_pem(cert1, &key1)),
        ca_certificates: vec![ca1],
        upstream_http2: false,
        request_timeout_secs: 10,
        pool_idle_timeout_secs: 3,
    }));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");

    let reloader = Arc::new(
        WorkerTlsReloader::new(
            WorkerTlsFiles {
                client_cert: Some(mount.path().join("tls.crt")),
                client_key: Some(mount.path().join("tls.key")),
                ca_certs: vec![mount.path().join("ca.crt")],
            },
            Arc::clone(&cache),
        )
        .expect("reloader"),
    );
    let watch_task = start_worker_tls_auto_reload(Arc::clone(&reloader)).expect("start watch");

    let r1 = slot.client().get(&url1).send().await.expect("v1 ok");
    assert_eq!(r1.text().await.expect("body"), "k8s-v1");

    // Atomic kubelet swap: ..data_tmp -> ..v2, rename over ..data.
    let tmp_link = mount.path().join("..data_tmp");
    symlink(&v2, &tmp_link).expect("..data_tmp -> v2");
    fs::rename(&tmp_link, mount.path().join("..data")).expect("swap ..data");

    wait_until("kubelet ..data symlink swap reload", || {
        cache.tls_generation() >= 1
    })
    .await;

    let r2 = slot
        .client()
        .get(&url2)
        .send()
        .await
        .expect("v2 ok after ..data swap");
    assert_eq!(r2.text().await.expect("body"), "k8s-v2");

    watch_task.abort();
    handle1.shutdown();
    handle2.shutdown();
}

#[test]
fn auto_reload_refuses_unwatchable_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing_dir = dir.path().join("does-not-exist");
    let cache = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 10,
        pool_idle_timeout_secs: 3,
    }));
    let reloader = Arc::new(
        WorkerTlsReloader::new(
            WorkerTlsFiles {
                client_cert: None,
                client_key: None,
                ca_certs: vec![missing_dir.join("ca.crt")],
            },
            cache,
        )
        .expect("reloader"),
    );
    let err =
        start_worker_tls_auto_reload(reloader).expect_err("missing directory must refuse startup");
    assert!(
        err.to_string().contains("--secrets-auto-reload"),
        "error should name --secrets-auto-reload: {err}"
    );
}

#[tokio::test]
async fn reloader_refreshes_followed_worker_cache_ca_without_client_identity() {
    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let (tls_url2, tls_handle2) = spawn_tls_server(&certs2, "followed-ca-2").await;
    let (mtls_url2, mtls_handle2) = spawn_mtls_server(&certs2, "mtls-ca-2").await;

    let dir = tempfile::tempdir().expect("tempdir");
    let cert_path = dir.path().join("tls.crt");
    let key_path = dir.path().join("tls.key");
    let ca_path = dir.path().join("ca.crt");

    let cert1 = fs::read(&certs1.client_cert_path).expect("cert1");
    let key1 = fs::read(&certs1.client_key_path).expect("key1");
    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    fs::write(&cert_path, &cert1).expect("write cert1");
    fs::write(&key_path, &key1).expect("write key1");
    fs::write(&ca_path, &ca1).expect("write ca1");

    let primary = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: Some(combine_client_identity_pem(cert1, &key1)),
        ca_certificates: vec![ca1.clone()],
        upstream_http2: false,
        request_timeout_secs: 10,
        pool_idle_timeout_secs: 3,
    }));
    let followed = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: vec![ca1],
        upstream_http2: false,
        request_timeout_secs: 10,
        pool_idle_timeout_secs: 3,
    }));
    let followed_slot = followed
        .slot(&HttpPoolConfig::default(), false)
        .expect("followed slot");
    let primary_slot = primary
        .slot(&HttpPoolConfig::default(), false)
        .expect("primary slot");

    let reloader = WorkerTlsReloader::new(
        WorkerTlsFiles {
            client_cert: Some(cert_path.clone()),
            client_key: Some(key_path.clone()),
            ca_certs: vec![ca_path.clone()],
        },
        Arc::clone(&primary),
    )
    .expect("reloader")
    .with_followed_cache(Some(Arc::clone(&followed)));

    // Before rotation, followed client rejects certs2 server.
    assert!(followed_slot.client().get(&tls_url2).send().await.is_err());

    // Rotate files to certs2 and reload.
    fs::write(&cert_path, fs::read(&certs2.client_cert_path).expect("c2")).expect("write c2");
    fs::write(&key_path, fs::read(&certs2.client_key_path).expect("k2")).expect("write k2");
    fs::write(&ca_path, fs::read(&certs2.ca_cert_path).expect("ca2")).expect("write ca2");
    assert!(reloader.reload().expect("reload"));
    assert_eq!(primary.tls_generation(), 1);
    assert_eq!(followed.tls_generation(), 1);

    // Primary slot succeeds on mTLS server2.
    let resp = primary_slot
        .client()
        .get(&mtls_url2)
        .send()
        .await
        .expect("primary reaches mTLS server2");
    assert_eq!(resp.text().await.expect("body"), "mtls-ca-2");

    // Followed slot trusts rotated CA2 on server-auth TLS, and presents NO client cert
    // (so mTLS server2 rejects it).
    let resp = followed_slot
        .client()
        .get(&tls_url2)
        .send()
        .await
        .expect("followed reaches server-auth TLS server2");
    assert_eq!(resp.text().await.expect("body"), "followed-ca-2");
    assert!(
        followed_slot.client().get(&mtls_url2).send().await.is_err(),
        "followed worker cache must never present the gateway client cert"
    );

    tls_handle2.shutdown();
    mtls_handle2.shutdown();
}

#[tokio::test]
async fn reloader_preserves_in_memory_identity_when_only_ca_paths_configured() {
    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let (mtls_url1, handle1) = spawn_mtls_server(&certs1, "mixed-ok").await;

    let dir = tempfile::tempdir().expect("tempdir");
    let ca_path = dir.path().join("ca.crt");
    let ca2 = fs::read(&certs2.ca_cert_path).expect("ca2");
    fs::write(&ca_path, &ca2).expect("write ca2 initially");

    let cert1 = fs::read(&certs1.client_cert_path).expect("cert1");
    let key1 = fs::read(&certs1.client_key_path).expect("key1");
    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    let in_memory_id = combine_client_identity_pem(cert1, &key1);

    // Start with in-memory client_identity (certs1) and file-backed CA (initially ca2).
    let cache = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: Some(in_memory_id.clone()),
        ca_certificates: vec![ca2.clone()],
        upstream_http2: false,
        request_timeout_secs: 10,
        pool_idle_timeout_secs: 3,
    }));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
    let reloader = WorkerTlsReloader::new(
        WorkerTlsFiles {
            client_cert: None,
            client_key: None,
            ca_certs: vec![ca_path.clone()],
        },
        Arc::clone(&cache),
    )
    .expect("reloader")
    .with_programmatic_tls(Some(in_memory_id), Vec::new());

    // Before CA rotation: server1 fails (CA2 does not verify server1).
    assert!(slot.client().get(&mtls_url1).send().await.is_err());

    // Rotate CA file to ca1: reloader must preserve in-memory client_identity (certs1)
    // so mTLS to server1 succeeds!
    fs::write(&ca_path, &ca1).expect("write ca1");
    assert!(reloader.reload().expect("reload ca1"));
    let resp = slot
        .client()
        .get(&mtls_url1)
        .send()
        .await
        .expect("mixed in-memory identity + rotated CA file succeeds mTLS");
    assert_eq!(resp.text().await.expect("body"), "mixed-ok");

    handle1.shutdown();
}

#[cfg(unix)]
#[tokio::test]
async fn auto_reload_watches_symlink_target_in_different_directory() {
    use std::os::unix::fs::symlink;

    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let (url1, handle1) = spawn_mtls_server(&certs1, "sym-v1").await;
    let (url2, handle2) = spawn_mtls_server(&certs2, "sym-v2").await;

    let link_dir = tempfile::tempdir().expect("link dir");
    let target_dir = tempfile::tempdir().expect("target dir");

    let target_cert = target_dir.path().join("real.crt");
    let target_key = target_dir.path().join("real.key");
    let target_ca = target_dir.path().join("real-ca.crt");

    let cert1 = fs::read(&certs1.client_cert_path).expect("cert1");
    let key1 = fs::read(&certs1.client_key_path).expect("key1");
    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    fs::write(&target_cert, &cert1).expect("target cert1");
    fs::write(&target_key, &key1).expect("target key1");
    fs::write(&target_ca, &ca1).expect("target ca1");

    let link_cert = link_dir.path().join("tls.crt");
    let link_key = link_dir.path().join("tls.key");
    let link_ca = link_dir.path().join("ca.crt");
    symlink(&target_cert, &link_cert).expect("symlink cert");
    symlink(&target_key, &link_key).expect("symlink key");
    symlink(&target_ca, &link_ca).expect("symlink ca");

    let cache = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: Some(combine_client_identity_pem(cert1, &key1)),
        ca_certificates: vec![ca1],
        upstream_http2: false,
        request_timeout_secs: 10,
        pool_idle_timeout_secs: 3,
    }));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");

    let reloader = Arc::new(
        WorkerTlsReloader::new(
            WorkerTlsFiles {
                client_cert: Some(link_cert),
                client_key: Some(link_key),
                ca_certs: vec![link_ca],
            },
            Arc::clone(&cache),
        )
        .expect("reloader"),
    );
    let watch_task = start_worker_tls_auto_reload(Arc::clone(&reloader)).expect("start watch");

    let r1 = slot.client().get(&url1).send().await.expect("v1 ok");
    assert_eq!(r1.text().await.expect("body"), "sym-v1");

    // Update target files directly in target_dir (link_dir itself is untouched).
    atomic_write(
        &target_cert,
        &fs::read(&certs2.client_cert_path).expect("cert2"),
    );
    atomic_write(
        &target_key,
        &fs::read(&certs2.client_key_path).expect("key2"),
    );
    atomic_write(&target_ca, &fs::read(&certs2.ca_cert_path).expect("ca2"));

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(resp) = slot.client().get(&url2).send().await {
            if let Ok(text) = resp.text().await {
                if text == "sym-v2" {
                    break;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for symlink-target directory update reload"
        );
        time::sleep(Duration::from_millis(50)).await;
    }

    watch_task.abort();
    handle1.shutdown();
    handle2.shutdown();
}

#[tokio::test]
async fn app_context_builder_custom_client_is_preserved_on_current_client() {
    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let (url1, handle1) = spawn_tls_server(&certs1, "custom-ca-1").await;
    let (url2, handle2) = spawn_tls_server(&certs2, "config-ca-2").await;

    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    let ca2 = fs::read(&certs2.ca_cert_path).expect("ca2");

    // Embedding caller supplies a custom reqwest::Client trusting certs1 while
    // leaving RouterConfig.ca_certificates empty.
    #[expect(
        clippy::disallowed_methods,
        reason = "test constructs an embedding caller's custom TLS client"
    )]
    let custom_client = reqwest::Client::builder()
        .use_rustls_tls()
        .add_root_certificate(reqwest::Certificate::from_pem(&ca1).expect("ca1 cert"))
        .build()
        .expect("custom client");

    let custom_ctx =
        crate::app_context::AppContextBuilder::from_config(RouterConfig::default(), 10, None, None)
            .await
            .expect("builder")
            .client(custom_client)
            .build()
            .expect("app context with custom client");

    let resp = custom_ctx
        .current_client()
        .get(&url1)
        .send()
        .await
        .expect("custom client's private CA must be preserved on current_client()");
    assert_eq!(resp.text().await.expect("body"), "custom-ca-1");

    // By contrast, a config-built AppContext (without `.client(...)`) follows
    // worker_client_cache.reload_tls(...) on current_client().
    let config = RouterConfig {
        ca_certificates: vec![ca1],
        ..RouterConfig::default()
    };
    let config_ctx = crate::app_context::AppContextBuilder::from_config(config, 10, None, None)
        .await
        .expect("config builder")
        .build()
        .expect("config app context");

    assert!(config_ctx.current_client().get(&url2).send().await.is_err());
    assert!(config_ctx
        .worker_client_cache
        .reload_tls(None, vec![ca2])
        .expect("reload to ca2"));
    let resp2 = config_ctx
        .current_client()
        .get(&url2)
        .send()
        .await
        .expect("config-built current_client() picks up reloaded CA");
    assert_eq!(resp2.text().await.expect("body2"), "config-ca-2");

    handle1.shutdown();
    handle2.shutdown();
}

#[cfg(unix)]
#[tokio::test]
async fn auto_reload_recovers_after_symlink_target_is_unlinked_and_recreated() {
    use std::os::unix::fs::symlink;

    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let (url1, handle1) = spawn_tls_server(&certs1, "recreate-v1").await;
    let (url2, handle2) = spawn_tls_server(&certs2, "recreate-v2").await;

    let link_dir = tempfile::tempdir().expect("link dir");
    let target_dir = tempfile::tempdir().expect("target dir");

    let target_ca = target_dir.path().join("real-ca.crt");
    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    fs::write(&target_ca, &ca1).expect("target ca1");

    let link_ca = link_dir.path().join("ca.crt");
    symlink(&target_ca, &link_ca).expect("symlink ca");

    // CA-only configuration so recreating `target_ca` is the sole filesystem
    // event that can wake the watcher after `target_ca` is unlinked.
    let cache = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: vec![ca1],
        upstream_http2: false,
        request_timeout_secs: 10,
        pool_idle_timeout_secs: 3,
    }));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");

    let reloader = Arc::new(
        WorkerTlsReloader::new(
            WorkerTlsFiles {
                client_cert: None,
                client_key: None,
                ca_certs: vec![link_ca],
            },
            Arc::clone(&cache),
        )
        .expect("reloader"),
    );
    let watch_task = start_worker_tls_auto_reload(Arc::clone(&reloader)).expect("start watch");

    let r1 = slot.client().get(&url1).send().await.expect("v1 ok");
    assert_eq!(r1.text().await.expect("body1"), "recreate-v1");

    // Unlink the only symlink target beyond the 200ms debounce so a failed
    // reload runs while `canonicalize` fails; `target_dir` watch must NOT be
    // dropped.
    fs::remove_file(&target_ca).expect("unlink target ca");
    time::sleep(Duration::from_millis(450)).await;
    assert_eq!(cache.tls_generation(), 0);
    assert!(slot.client().get(&url1).send().await.is_ok());

    // Recreate ONLY `target_ca` with certs2 without touching `link_dir`.
    fs::write(&target_ca, fs::read(&certs2.ca_cert_path).expect("ca2")).expect("recreate ca2");

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(resp) = slot.client().get(&url2).send().await {
            if let Ok(text) = resp.text().await {
                if text == "recreate-v2" {
                    break;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for reload after unlinked symlink target was recreated"
        );
        time::sleep(Duration::from_millis(50)).await;
    }

    watch_task.abort();
    handle1.shutdown();
    handle2.shutdown();
}

#[tokio::test]
async fn reloader_keeps_programmatic_ca_while_rotating_and_retiring_file_ca() {
    let certs_prog = TestCertificates::generate().expect("certs_prog");
    let certs_file1 = TestCertificates::generate().expect("certs_file1");
    let certs_file2 = TestCertificates::generate().expect("certs_file2");

    let (url_prog, handle_prog) = spawn_tls_server(&certs_prog, "prog-ca").await;
    let (url_file1, handle_file1) = spawn_tls_server(&certs_file1, "file-ca-1").await;
    let (url_file2, handle_file2) = spawn_tls_server(&certs_file2, "file-ca-2").await;

    let ca_prog = fs::read(&certs_prog.ca_cert_path).expect("ca_prog");
    let ca_file1 = fs::read(&certs_file1.ca_cert_path).expect("ca_file1");
    let ca_file2 = fs::read(&certs_file2.ca_cert_path).expect("ca_file2");

    let dir = tempfile::tempdir().expect("tempdir");
    let ca_path = dir.path().join("file-ca.crt");
    fs::write(&ca_path, &ca_file1).expect("write initial file ca");

    // Mixed config: file-backed CA path + in-memory programmatic root added by
    // the embedding caller.
    let mut config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![ca_path.to_str().expect("utf8").to_string()])
        .build()
        .expect("build mixed RouterConfig");
    config.ca_certificates.insert(0, ca_prog);

    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
    let reloader = WorkerTlsReloader::from_router_config(&config, Arc::clone(&cache), None)
        .expect("valid CA source digests")
        .expect("reloader");

    // Before rotation: programmatic CA and file CA 1 both succeed; file CA 2 fails.
    assert_eq!(
        slot.client()
            .get(&url_prog)
            .send()
            .await
            .expect("prog ok")
            .text()
            .await
            .expect("body"),
        "prog-ca"
    );
    assert_eq!(
        slot.client()
            .get(&url_file1)
            .send()
            .await
            .expect("file1 ok")
            .text()
            .await
            .expect("body"),
        "file-ca-1"
    );
    assert!(slot.client().get(&url_file2).send().await.is_err());

    // Rotate file-backed CA from file1 -> file2.
    fs::write(&ca_path, &ca_file2).expect("write rotated file ca");
    assert!(reloader.reload().expect("reload mixed CAs"));

    // Programmatic CA stays trusted, file CA 2 is now trusted, and retired
    // file CA 1 is no longer trusted.
    assert_eq!(
        slot.client()
            .get(&url_prog)
            .send()
            .await
            .expect("programmatic CA survives file rotation")
            .text()
            .await
            .expect("body"),
        "prog-ca"
    );
    assert_eq!(
        slot.client()
            .get(&url_file2)
            .send()
            .await
            .expect("rotated file CA 2 active")
            .text()
            .await
            .expect("body"),
        "file-ca-2"
    );
    assert!(
        slot.client().get(&url_file1).send().await.is_err(),
        "retired file CA 1 must not be retained after rotation"
    );

    handle_prog.shutdown();
    handle_file1.shutdown();
    handle_file2.shutdown();
}

#[cfg(unix)]
#[test]
fn consistent_snapshot_retries_mid_read_symlink_swap_and_fails_closed() {
    use std::os::unix::fs::symlink;

    let mount = tempfile::tempdir().expect("mount dir");
    let make_gen = |name: &str, a: &[u8], b: &[u8]| {
        let dir = mount.path().join(name);
        fs::create_dir(&dir).expect("create gen dir");
        fs::write(dir.join("ca1.crt"), a).expect("write ca1");
        fs::write(dir.join("ca2.crt"), b).expect("write ca2");
        dir
    };
    let swap_data = |target: &Path| {
        let tmp = mount.path().join("..data_tmp");
        let _ = fs::remove_file(&tmp);
        symlink(target, &tmp).expect("create ..data_tmp");
        fs::rename(&tmp, mount.path().join("..data")).expect("swap ..data");
    };

    let v1 = make_gen("..v1", b"v1-a", b"v1-b");
    let v2 = make_gen("..v2", b"v2-a", b"v2-b");
    symlink(&v1, mount.path().join("..data")).expect("..data -> v1");
    symlink("..data/ca1.crt", mount.path().join("ca1.crt")).expect("ca1 link");
    symlink("..data/ca2.crt", mount.path().join("ca2.crt")).expect("ca2 link");

    let files = WorkerTlsFiles {
        client_cert: None,
        client_key: None,
        ca_certs: vec![mount.path().join("ca1.crt"), mount.path().join("ca2.crt")],
    };

    // Single concurrent swap during attempt 0 retries and returns consistent v2.
    let snapshot = read_tls_snapshot_with(&files, |attempt| {
        if attempt == 0 {
            swap_data(&v2);
        }
    })
    .expect("retries to consistent v2 snapshot");
    assert_eq!(
        snapshot.ca_certs,
        vec![b"v2-a".to_vec(), b"v2-b".to_vec()],
        "snapshot must never mix v1 and v2"
    );

    // Continuous concurrent swaps on every attempt fail closed.
    let err = read_tls_snapshot_with(&files, |attempt| {
        let next = make_gen(&format!("..v{}", attempt + 3), b"next-a", b"next-b");
        swap_data(&next);
    })
    .expect_err("persistent concurrent swaps must fail closed");
    assert!(err.contains("changed concurrently"), "{err}");
}

#[tokio::test]
async fn reloader_keeps_prepended_programmatic_ca_even_when_ca_file_rotates_before_reloader_construction(
) {
    let certs_prog = TestCertificates::generate().expect("certs_prog");
    let certs_file1 = TestCertificates::generate().expect("certs_file1");
    let certs_file2 = TestCertificates::generate().expect("certs_file2");

    let (url_prog, handle_prog) = spawn_tls_server(&certs_prog, "prog-startup").await;
    let (url_file1, handle_file1) = spawn_tls_server(&certs_file1, "file-startup-1").await;
    let (url_file2, handle_file2) = spawn_tls_server(&certs_file2, "file-startup-2").await;

    let ca_prog = fs::read(&certs_prog.ca_cert_path).expect("ca_prog");
    let ca_file1 = fs::read(&certs_file1.ca_cert_path).expect("ca_file1");
    let ca_file2 = fs::read(&certs_file2.ca_cert_path).expect("ca_file2");

    let dir = tempfile::tempdir().expect("tempdir");
    let ca_path = dir.path().join("file-ca.crt");
    fs::write(&ca_path, &ca_file1).expect("write initial file ca");

    let mut config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![ca_path.to_str().expect("utf8").to_string()])
        .build()
        .expect("build mixed RouterConfig");
    // Prepend programmatic root at index 0, shifting the file-loaded CA out of
    // its original index.
    config.ca_certificates.insert(0, ca_prog);

    // Rotate the CA file on disk BEFORE constructing the reloader so on-disk
    // content no longer matches the file-loaded CA inside `config`.
    fs::write(&ca_path, &ca_file2).expect("rotate file ca before reloader construction");

    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
    let reloader = WorkerTlsReloader::from_router_config(&config, Arc::clone(&cache), None)
        .expect("valid CA source digests")
        .expect("reloader");

    // Before reload: programmatic CA and initial file CA 1 succeed; file CA 2 fails.
    assert_eq!(
        slot.client()
            .get(&url_prog)
            .send()
            .await
            .expect("prog ok")
            .text()
            .await
            .expect("body"),
        "prog-startup"
    );
    assert_eq!(
        slot.client()
            .get(&url_file1)
            .send()
            .await
            .expect("file1 ok")
            .text()
            .await
            .expect("body"),
        "file-startup-1"
    );
    assert!(slot.client().get(&url_file2).send().await.is_err());

    assert!(reloader.reload().expect("reload after startup rotation"));

    // Programmatic CA stays trusted, rotated file CA 2 is active, and retired
    // file CA 1 is removed even though the file rotated before reloader creation.
    assert_eq!(
        slot.client()
            .get(&url_prog)
            .send()
            .await
            .expect("programmatic CA must not be stripped by index")
            .text()
            .await
            .expect("body"),
        "prog-startup"
    );
    assert_eq!(
        slot.client()
            .get(&url_file2)
            .send()
            .await
            .expect("rotated file CA 2 active")
            .text()
            .await
            .expect("body"),
        "file-startup-2"
    );
    assert!(
        slot.client().get(&url_file1).send().await.is_err(),
        "retired file CA 1 must not stay trusted after reload"
    );

    handle_prog.shutdown();
    handle_file1.shutdown();
    handle_file2.shutdown();
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn followed_rl_control_client_rotates_ca_without_presenting_client_cert() {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use openai_protocol::worker::ConnectionMode;
    use tower::ServiceExt;

    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let (tls1_url, tls1_handle) = spawn_tls_server(&certs1, "rl-tls-1").await;
    let (tls2_url, tls2_handle) = spawn_tls_server(&certs2, "rl-tls-2").await;
    let (mtls2_url, mtls2_handle) = spawn_mtls_server(&certs2, "rl-mtls-2").await;

    let tls1_origin = tls1_url.strip_suffix("/ping").expect("tls1 origin");
    let tls2_origin = tls2_url.strip_suffix("/ping").expect("tls2 origin");
    let mtls2_origin = mtls2_url.strip_suffix("/ping").expect("mtls2 origin");

    let dir = tempfile::tempdir().expect("tempdir");
    let cert_path = dir.path().join("client.crt");
    let key_path = dir.path().join("client.key");
    let ca_path = dir.path().join("ca.crt");
    fs::write(&cert_path, fs::read(&certs1.client_cert_path).expect("c1")).expect("write c1");
    fs::write(&key_path, fs::read(&certs1.client_key_path).expect("k1")).expect("write k1");
    fs::write(&ca_path, fs::read(&certs1.ca_cert_path).expect("ca1")).expect("write ca1");

    let mut config = RouterConfigBuilder::default()
        .maybe_client_cert_and_key(
            Some(cert_path.to_str().expect("utf8")),
            Some(key_path.to_str().expect("utf8")),
        )
        .add_ca_certificates(vec![ca_path.to_str().expect("utf8").to_string()])
        .disable_tokenizer_autoload(true)
        .build()
        .expect("build follower RouterConfig");
    config.grand_central = true;
    config.grand_central_address = Some("127.0.0.1:1".to_string());
    config.rl = smg_rl::RlConfig {
        enabled: true,
        ..Default::default()
    };

    let ctx = crate::app_context::AppContext::from_config(config.clone(), 5, None, None)
        .await
        .expect("build follower AppContext");
    let followed_cache = ctx
        .followed_worker_client_cache()
        .expect("follower cache present");
    let rl_state = ctx.rl.clone().expect("RL state enabled");

    let tls1_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:41001")
            .connection_mode(ConnectionMode::Grpc)
            .label(crate::rl_adapter::CONTROL_URL_LABEL, tls1_origin)
            .build(),
    );
    let tls2_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:41002")
            .connection_mode(ConnectionMode::Grpc)
            .label(crate::rl_adapter::CONTROL_URL_LABEL, tls2_origin)
            .build(),
    );
    let mtls2_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:41003")
            .connection_mode(ConnectionMode::Grpc)
            .label(crate::rl_adapter::CONTROL_URL_LABEL, mtls2_origin)
            .build(),
    );
    let tls1_id = ctx
        .worker_registry
        .register(tls1_worker)
        .expect("register tls1 worker");
    let tls2_id = ctx
        .worker_registry
        .register(tls2_worker)
        .expect("register tls2 worker");
    let mtls2_id = ctx
        .worker_registry
        .register(mtls2_worker)
        .expect("register mtls2 worker");

    let rl_app = smg_rl::router::<()>(rl_state);
    let call_rl = |app: Router, id: &str| {
        let uri = format!("/workers/{id}/engine/ping");
        async move {
            app.oneshot(
                Request::builder()
                    .uri(uri)
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("router response")
        }
    };

    // Before rotation: RL control reaches TLS1 (CA1), rejects TLS2 (CA2).
    assert_eq!(
        call_rl(rl_app.clone(), tls1_id.as_str()).await.status(),
        StatusCode::OK
    );
    assert_eq!(
        call_rl(rl_app.clone(), tls2_id.as_str()).await.status(),
        StatusCode::BAD_GATEWAY
    );

    // Rotate client cert, client key, and CA on disk to certs2.
    atomic_write(&cert_path, &fs::read(&certs2.client_cert_path).expect("c2"));
    atomic_write(&key_path, &fs::read(&certs2.client_key_path).expect("k2"));
    atomic_write(&ca_path, &fs::read(&certs2.ca_cert_path).expect("ca2"));

    let reloader = WorkerTlsReloader::from_router_config(
        &config,
        Arc::clone(&ctx.worker_client_cache),
        Some(followed_cache),
    )
    .expect("valid CA source digests")
    .expect("reloader");
    assert!(reloader.reload().expect("reload primary and follower CAs"));

    // Primary gateway cache rotated to certs2 (mTLS succeeds with new client cert).
    let primary_resp = ctx
        .current_client()
        .get(&mtls2_url)
        .send()
        .await
        .expect("primary cache presents rotated client cert");
    assert_eq!(primary_resp.text().await.expect("body"), "rl-mtls-2");

    // Followed RL control call picks up rotated CA2 over server-only TLS...
    assert_eq!(
        call_rl(rl_app.clone(), tls2_id.as_str()).await.status(),
        StatusCode::OK,
        "followed RL control client must trust rotated CA2"
    );
    // ...drops retired CA1...
    assert_eq!(
        call_rl(rl_app.clone(), tls1_id.as_str()).await.status(),
        StatusCode::BAD_GATEWAY,
        "followed RL control client must retire old CA1"
    );
    // ...and MUST NOT present the rotated gateway client certificate to an mTLS
    // endpoint.
    assert_eq!(
        call_rl(rl_app, mtls2_id.as_str()).await.status(),
        StatusCode::BAD_GATEWAY,
        "followed RL control client must not present gateway client certificate after rotation"
    );

    if let Some(follower) = &ctx.worker_follower {
        follower.stop().await;
    }
    tls1_handle.shutdown();
    tls2_handle.shutdown();
    mtls2_handle.shutdown();
}

#[cfg(unix)]
#[tokio::test]
async fn auto_reload_watches_intermediate_directory_symlink_retarget() {
    use std::os::unix::fs::symlink;

    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let certs3 = TestCertificates::generate().expect("certs3");
    let (url1, handle1) = spawn_tls_server(&certs1, "mid-sym-v1").await;
    let (url2, handle2) = spawn_tls_server(&certs2, "mid-sym-v2").await;
    let (url3, handle3) = spawn_tls_server(&certs3, "mid-sym-v3").await;

    let cfg_dir = tempfile::tempdir().expect("cfg dir");
    let store_dir = tempfile::tempdir().expect("store dir");
    let v1_dir = store_dir.path().join("v1");
    let v2_dir = store_dir.path().join("v2");
    fs::create_dir(&v1_dir).expect("create v1");
    fs::create_dir(&v2_dir).expect("create v2");

    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    let ca2 = fs::read(&certs2.ca_cert_path).expect("ca2");
    let ca3 = fs::read(&certs3.ca_cert_path).expect("ca3");
    fs::write(v1_dir.join("ca.crt"), &ca1).expect("write v1 ca");
    fs::write(v2_dir.join("ca.crt"), &ca2).expect("write v2 ca");

    // Two-level symlink chain:
    //   cfg/ca.crt -> store/current/ca.crt
    //   store/current -> v1
    // Atomically retargeting `store/current -> v2` modifies neither `cfg/` nor
    // `store/v1/`; only watching the intermediate symlink's parent (`store/`)
    // detects the rotation.
    let current_link = store_dir.path().join("current");
    symlink(&v1_dir, &current_link).expect("current -> v1");
    let cfg_ca = cfg_dir.path().join("ca.crt");
    symlink(current_link.join("ca.crt"), &cfg_ca).expect("cfg/ca.crt -> store/current/ca.crt");

    // Start the cache without CA1 so the initial startup catch-up reload is
    // directly observable (`tls_generation()` advances 0 -> 1); waiting for it
    // to finish before renaming `current` ensures only the intermediate
    // symlink watch can trigger the v2 reload.
    let cache = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 10,
        pool_idle_timeout_secs: 3,
    }));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");

    let reloader = Arc::new(
        WorkerTlsReloader::new(
            WorkerTlsFiles {
                client_cert: None,
                client_key: None,
                ca_certs: vec![cfg_ca],
            },
            Arc::clone(&cache),
        )
        .expect("reloader"),
    );
    let watch_task = start_worker_tls_auto_reload(Arc::clone(&reloader)).expect("start watch");

    // Wait for the startup catch-up reload to install v1 and settle.
    let startup_deadline = Instant::now() + Duration::from_secs(10);
    while cache.tls_generation() < 1 {
        assert!(
            Instant::now() < startup_deadline,
            "timed out waiting for startup catch-up reload of v1"
        );
        time::sleep(Duration::from_millis(25)).await;
    }
    let r1 = slot.client().get(&url1).send().await.expect("v1 ok");
    assert_eq!(r1.text().await.expect("body1"), "mid-sym-v1");
    time::sleep(Duration::from_millis(300)).await;
    assert_eq!(cache.tls_generation(), 1);

    // Atomically retarget the intermediate `store/current` symlink to `v2`.
    let current_tmp = store_dir.path().join("current.tmp");
    symlink(&v2_dir, &current_tmp).expect("current.tmp -> v2");
    fs::rename(&current_tmp, &current_link).expect("swap current -> v2");

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(resp) = slot.client().get(&url2).send().await {
            if let Ok(text) = resp.text().await {
                if text == "mid-sym-v2" {
                    break;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for reload after intermediate directory symlink retarget"
        );
        time::sleep(Duration::from_millis(50)).await;
    }

    // Verify post-reload watch updates follow into `v2`: updating `v2/ca.crt`
    // in place must also trigger a reload without touching `cfg/` or `store/`.
    atomic_write(&v2_dir.join("ca.crt"), &ca3);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(resp) = slot.client().get(&url3).send().await {
            if let Ok(text) = resp.text().await {
                if text == "mid-sym-v3" {
                    break;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for reload after in-place update inside retargeted v2 directory"
        );
        time::sleep(Duration::from_millis(50)).await;
    }

    watch_task.abort();
    handle1.shutdown();
    handle2.shutdown();
    handle3.shutdown();
}

#[tokio::test]
async fn reloader_retires_post_build_appended_ca_file_alongside_builder_loaded_ca() {
    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let certs3 = TestCertificates::generate().expect("certs3");

    let (url1, handle1) = spawn_tls_server(&certs1, "builder-ca-1").await;
    let (url2, handle2) = spawn_tls_server(&certs2, "appended-ca-2").await;
    let (url3, handle3) = spawn_tls_server(&certs3, "rotated-ca-3").await;

    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    let ca2 = fs::read(&certs2.ca_cert_path).expect("ca2");
    let ca3 = fs::read(&certs3.ca_cert_path).expect("ca3");

    let dir = tempfile::tempdir().expect("tempdir");
    let ca1_path = dir.path().join("ca1.crt");
    let ca2_path = dir.path().join("ca2.crt");
    fs::write(&ca1_path, &ca1).expect("write ca1");
    fs::write(&ca2_path, &ca2).expect("write ca2");

    // Build with ca1_path via RouterConfigBuilder, then append a second
    // file-backed CA source + PEM after `build()`.
    let mut config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![ca1_path.to_str().expect("utf8").to_string()])
        .build()
        .expect("build RouterConfig");
    config
        .worker_tls_source_paths
        .as_deref_mut()
        .expect("source paths")
        .ca_certs
        .push(crate::config::WorkerTlsCaSource::new(
            ca2_path.to_str().expect("utf8"),
            &ca2,
        ));
    config.ca_certificates.push(ca2);

    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
    let reloader = WorkerTlsReloader::from_router_config(&config, Arc::clone(&cache), None)
        .expect("valid CA source digests")
        .expect("reloader");

    assert_eq!(
        slot.client()
            .get(&url1)
            .send()
            .await
            .expect("ca1 ok")
            .text()
            .await
            .expect("body"),
        "builder-ca-1"
    );
    assert_eq!(
        slot.client()
            .get(&url2)
            .send()
            .await
            .expect("ca2 ok")
            .text()
            .await
            .expect("body"),
        "appended-ca-2"
    );

    // Rotate the post-build appended file ca2 -> ca3; ca2 must be retired.
    fs::write(&ca2_path, &ca3).expect("rotate ca2 -> ca3");
    assert!(reloader
        .reload()
        .expect("reload after rotating appended ca"));

    assert_eq!(
        slot.client()
            .get(&url1)
            .send()
            .await
            .expect("ca1 still active")
            .text()
            .await
            .expect("body"),
        "builder-ca-1"
    );
    assert_eq!(
        slot.client()
            .get(&url3)
            .send()
            .await
            .expect("rotated ca3 active")
            .text()
            .await
            .expect("body"),
        "rotated-ca-3"
    );
    assert!(
        slot.client().get(&url2).send().await.is_err(),
        "retired post-build appended CA 2 must not remain trusted after rotation"
    );

    handle1.shutdown();
    handle2.shutdown();
    handle3.shutdown();
}

#[cfg(unix)]
#[tokio::test]
async fn reloader_retires_builder_ca_even_when_source_path_is_rewritten_before_rotation() {
    use std::os::unix::fs::symlink;

    let certs_prog = TestCertificates::generate().expect("certs_prog");
    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");

    let (url_prog, handle_prog) = spawn_tls_server(&certs_prog, "prog-keep").await;
    let (url1, handle1) = spawn_tls_server(&certs1, "builder-old").await;
    let (url2, handle2) = spawn_tls_server(&certs2, "builder-new").await;

    let ca_prog = fs::read(&certs_prog.ca_cert_path).expect("ca_prog");
    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    let ca2 = fs::read(&certs2.ca_cert_path).expect("ca2");

    let dir = tempfile::tempdir().expect("tempdir");
    let ca_path = dir.path().join("ca.crt");
    let alias_path = dir.path().join("alias.crt");
    fs::write(&ca_path, &ca1).expect("write ca1");
    symlink(&ca_path, &alias_path).expect("symlink alias.crt -> ca.crt");
    assert_ne!(
        alias_path, ca_path,
        "symlink alias must compare unequal as a Path to verify path rewrites do not affect digest matching"
    );

    // Build with `ca_path`, prepend a programmatic root, rewrite
    // `ca_certs[0].path` to the distinct symlink alias `alias_path` (keeping
    // its recorded digest), then rotate `ca_path` on disk BEFORE constructing
    // the reloader.
    let mut config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![ca_path.to_str().expect("utf8").to_string()])
        .build()
        .expect("build RouterConfig");
    config.ca_certificates.insert(0, ca_prog);
    config
        .worker_tls_source_paths
        .as_deref_mut()
        .expect("source paths")
        .ca_certs[0]
        .path = alias_path.to_str().expect("utf8").to_string();

    fs::write(&ca_path, &ca2).expect("rotate ca1 -> ca2 before reloader construction");

    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
    let reloader = WorkerTlsReloader::from_router_config(&config, Arc::clone(&cache), None)
        .expect("valid CA source digests")
        .expect("reloader");

    assert!(reloader
        .reload()
        .expect("reload after path rewrite + rotation"));

    assert_eq!(
        slot.client()
            .get(&url_prog)
            .send()
            .await
            .expect("programmatic CA kept")
            .text()
            .await
            .expect("body"),
        "prog-keep"
    );
    assert_eq!(
        slot.client()
            .get(&url2)
            .send()
            .await
            .expect("rotated CA 2 active")
            .text()
            .await
            .expect("body"),
        "builder-new"
    );
    assert!(
        slot.client().get(&url1).send().await.is_err(),
        "retired builder-loaded CA 1 must not remain trusted when path string changed"
    );

    handle_prog.shutdown();
    handle1.shutdown();
    handle2.shutdown();
}

#[tokio::test]
async fn reloader_retires_replaced_ca_path_and_pem_after_build() {
    let certs_a = TestCertificates::generate().expect("certs_a");
    let certs_b = TestCertificates::generate().expect("certs_b");
    let certs_c = TestCertificates::generate().expect("certs_c");

    let (url_b, handle_b) = spawn_tls_server(&certs_b, "replaced-b").await;
    let (url_c, handle_c) = spawn_tls_server(&certs_c, "rotated-c").await;

    let ca_a = fs::read(&certs_a.ca_cert_path).expect("ca_a");
    let ca_b = fs::read(&certs_b.ca_cert_path).expect("ca_b");
    let ca_c = fs::read(&certs_c.ca_cert_path).expect("ca_c");

    let dir = tempfile::tempdir().expect("tempdir");
    let path_a = dir.path().join("ca-a.crt");
    let path_b = dir.path().join("ca-b.crt");
    fs::write(&path_a, &ca_a).expect("write a");
    fs::write(&path_b, &ca_b).expect("write b");

    // Build with file A, then replace BOTH `ca_certs` and `ca_certificates`
    // with file B before constructing the reloader.
    let mut config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![path_a.to_str().expect("utf8").to_string()])
        .build()
        .expect("build RouterConfig");
    config
        .worker_tls_source_paths
        .as_deref_mut()
        .expect("source paths")
        .ca_certs = vec![crate::config::WorkerTlsCaSource::new(
        path_b.to_str().expect("utf8"),
        &ca_b,
    )];
    config.ca_certificates = vec![ca_b];

    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
    let reloader = WorkerTlsReloader::from_router_config(&config, Arc::clone(&cache), None)
        .expect("valid CA source digests")
        .expect("reloader");

    // Rotate B -> C; B must NOT be retained as programmatic.
    fs::write(&path_b, &ca_c).expect("rotate b -> c");
    assert!(reloader.reload().expect("reload b -> c"));

    assert_eq!(
        slot.client()
            .get(&url_c)
            .send()
            .await
            .expect("rotated CA C active")
            .text()
            .await
            .expect("body"),
        "rotated-c"
    );
    assert!(
        slot.client().get(&url_b).send().await.is_err(),
        "retired replacement CA B must not remain trusted after rotation"
    );

    handle_b.shutdown();
    handle_c.shutdown();
}

#[cfg(unix)]
#[tokio::test]
async fn reloader_does_not_double_consume_builder_record_for_prepended_symlink_alias() {
    use std::os::unix::fs::symlink;

    let certs_a = TestCertificates::generate().expect("certs_a");
    let certs_b = TestCertificates::generate().expect("certs_b");

    let (url_a, handle_a) = spawn_tls_server(&certs_a, "alias-old-a").await;
    let (url_b, handle_b) = spawn_tls_server(&certs_b, "alias-new-b").await;

    let ca_a = fs::read(&certs_a.ca_cert_path).expect("ca_a");
    let ca_b = fs::read(&certs_b.ca_cert_path).expect("ca_b");

    let dir = tempfile::tempdir().expect("tempdir");
    let path_a = dir.path().join("ca-a.crt");
    let alias_a = dir.path().join("alias-a.crt");
    fs::write(&path_a, &ca_a).expect("write a");
    symlink(&path_a, &alias_a).expect("symlink alias-a.crt -> ca-a.crt");

    // Build with `path_a` (1 recorded digest), then prepend symlink alias + a
    // second copy of `ca_a` before constructing the reloader.
    let mut config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![path_a.to_str().expect("utf8").to_string()])
        .build()
        .expect("build RouterConfig");
    config
        .worker_tls_source_paths
        .as_deref_mut()
        .expect("source paths")
        .ca_certs
        .insert(
            0,
            crate::config::WorkerTlsCaSource::new(alias_a.to_str().expect("utf8"), &ca_a),
        );
    config.ca_certificates.insert(0, ca_a);

    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
    let reloader = WorkerTlsReloader::from_router_config(&config, Arc::clone(&cache), None)
        .expect("valid CA source digests")
        .expect("reloader");

    // Rotate `path_a` from A -> B; BOTH copies of A must be retired.
    fs::write(&path_a, &ca_b).expect("rotate a -> b");
    assert!(reloader.reload().expect("reload a -> b"));

    assert_eq!(
        slot.client()
            .get(&url_b)
            .send()
            .await
            .expect("rotated CA B active")
            .text()
            .await
            .expect("body"),
        "alias-new-b"
    );
    assert!(
        slot.client().get(&url_a).send().await.is_err(),
        "retired CA A must not stay trusted via duplicate alias consumption"
    );

    handle_a.shutdown();
    handle_b.shutdown();
}

#[tokio::test]
async fn reloader_preserves_independent_copy_of_root_when_builder_ca_file_is_renamed() {
    let certs_a = TestCertificates::generate().expect("certs_a");
    let certs_b = TestCertificates::generate().expect("certs_b");

    let (url_a, handle_a) = spawn_tls_server(&certs_a, "renamed-prog-a").await;
    let (url_b, handle_b) = spawn_tls_server(&certs_b, "renamed-file-b").await;

    let ca_a = fs::read(&certs_a.ca_cert_path).expect("ca_a");
    let ca_b = fs::read(&certs_b.ca_cert_path).expect("ca_b");

    let dir = tempfile::tempdir().expect("tempdir");
    let orig_path = dir.path().join("orig-ca.crt");
    let renamed_path = dir.path().join("renamed-ca.crt");
    fs::write(&orig_path, &ca_a).expect("write orig ca");

    // Build with `orig_path` (loads `ca_a`), also attach an independent
    // programmatic copy of `ca_a`, then rename the file on disk and update the
    // source path before constructing the reloader.
    let mut config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![orig_path.to_str().expect("utf8").to_string()])
        .build()
        .expect("build RouterConfig");
    config.ca_certificates.push(ca_a);
    fs::rename(&orig_path, &renamed_path).expect("rename ca file");
    config
        .worker_tls_source_paths
        .as_deref_mut()
        .expect("source paths")
        .ca_certs[0]
        .path = renamed_path.to_str().expect("utf8").to_string();

    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
    let reloader = WorkerTlsReloader::from_router_config(&config, Arc::clone(&cache), None)
        .expect("valid CA source digests")
        .expect("reloader");

    // Rotate the renamed file from A -> B; the independent programmatic copy
    // of A must remain trusted alongside B.
    fs::write(&renamed_path, &ca_b).expect("rotate renamed ca -> b");
    assert!(reloader.reload().expect("reload after rename + rotation"));

    assert_eq!(
        slot.client()
            .get(&url_a)
            .send()
            .await
            .expect("independent programmatic copy of CA A must survive rename + rotation")
            .text()
            .await
            .expect("body"),
        "renamed-prog-a"
    );
    assert_eq!(
        slot.client()
            .get(&url_b)
            .send()
            .await
            .expect("rotated file CA B active")
            .text()
            .await
            .expect("body"),
        "renamed-file-b"
    );

    handle_a.shutdown();
    handle_b.shutdown();
}

#[tokio::test]
async fn reloader_retires_shared_root_when_renamed_builder_file_and_appended_file_both_rotate() {
    let certs_a = TestCertificates::generate().expect("certs_a");
    let certs_c = TestCertificates::generate().expect("certs_c");
    let certs_d = TestCertificates::generate().expect("certs_d");

    let (url_a, handle_a) = spawn_tls_server(&certs_a, "shared-old-a").await;
    let (url_c, handle_c) = spawn_tls_server(&certs_c, "rotated-c").await;
    let (url_d, handle_d) = spawn_tls_server(&certs_d, "rotated-d").await;

    let ca_a = fs::read(&certs_a.ca_cert_path).expect("ca_a");
    let ca_c = fs::read(&certs_c.ca_cert_path).expect("ca_c");
    let ca_d = fs::read(&certs_d.ca_cert_path).expect("ca_d");

    let dir = tempfile::tempdir().expect("tempdir");
    let file1 = dir.path().join("ca1.crt");
    let file1_renamed = dir.path().join("ca1-renamed.crt");
    let file2 = dir.path().join("ca2.crt");
    fs::write(&file1, &ca_a).expect("write file1");
    fs::write(&file2, &ca_a).expect("write file2 with same root A");

    // Build with file1 (root A), rename file1 -> file1_renamed, append file2
    // (also initially root A) + its PEM, then rotate file1_renamed -> C BEFORE
    // constructing the reloader.
    let mut config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![file1.to_str().expect("utf8").to_string()])
        .build()
        .expect("build RouterConfig");
    fs::rename(&file1, &file1_renamed).expect("rename file1");
    {
        let sources = config
            .worker_tls_source_paths
            .as_deref_mut()
            .expect("source paths");
        sources.ca_certs[0].path = file1_renamed.to_str().expect("utf8").to_string();
        sources.ca_certs.push(crate::config::WorkerTlsCaSource::new(
            file2.to_str().expect("utf8"),
            &ca_a,
        ));
    }
    config.ca_certificates.push(ca_a);

    fs::write(&file1_renamed, &ca_c).expect("rotate file1_renamed -> C before reloader");

    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
    let reloader = WorkerTlsReloader::from_router_config(&config, Arc::clone(&cache), None)
        .expect("valid CA source digests")
        .expect("reloader");

    // Now rotate file2 -> D; BOTH files have moved off root A, so root A MUST
    // be retired and no longer trusted.
    fs::write(&file2, &ca_d).expect("rotate file2 -> D");
    assert!(reloader.reload().expect("reload after both files rotated"));

    assert_eq!(
        slot.client()
            .get(&url_c)
            .send()
            .await
            .expect("rotated CA C active")
            .text()
            .await
            .expect("body"),
        "rotated-c"
    );
    assert_eq!(
        slot.client()
            .get(&url_d)
            .send()
            .await
            .expect("rotated CA D active")
            .text()
            .await
            .expect("body"),
        "rotated-d"
    );
    assert!(
        slot.client().get(&url_a).send().await.is_err(),
        "retired shared root A must not remain trusted after both files rotated"
    );

    handle_a.shutdown();
    handle_c.shutdown();
    handle_d.shutdown();
}

#[tokio::test]
async fn reloader_retires_post_build_appended_ca_rotated_before_reloader_construction() {
    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let certs3 = TestCertificates::generate().expect("certs3");

    let (url1, handle1) = spawn_tls_server(&certs1, "builder-ca-1").await;
    let (url2, handle2) = spawn_tls_server(&certs2, "appended-old-2").await;
    let (url3, handle3) = spawn_tls_server(&certs3, "appended-new-3").await;

    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    let ca2 = fs::read(&certs2.ca_cert_path).expect("ca2");
    let ca3 = fs::read(&certs3.ca_cert_path).expect("ca3");

    let dir = tempfile::tempdir().expect("tempdir");
    let ca1_path = dir.path().join("ca1.crt");
    let ca2_path = dir.path().join("ca2.crt");
    fs::write(&ca1_path, &ca1).expect("write ca1");
    fs::write(&ca2_path, &ca2).expect("write ca2");

    // Register a post-build file-backed CA with its loaded digest, then rotate
    // that file on disk BEFORE constructing the reloader.
    let mut config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![ca1_path.to_str().expect("utf8").to_string()])
        .build()
        .expect("build RouterConfig");
    config
        .worker_tls_source_paths
        .as_deref_mut()
        .expect("source paths")
        .ca_certs
        .push(crate::config::WorkerTlsCaSource::new(
            ca2_path.to_str().expect("utf8"),
            &ca2,
        ));
    config.ca_certificates.push(ca2);

    fs::write(&ca2_path, &ca3).expect("rotate appended ca2 -> ca3 before reloader construction");

    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
    let reloader = WorkerTlsReloader::from_router_config(&config, Arc::clone(&cache), None)
        .expect("valid CA source digests")
        .expect("reloader");

    assert!(reloader
        .reload()
        .expect("reload after pre-reloader rotation of appended ca"));

    assert_eq!(
        slot.client()
            .get(&url1)
            .send()
            .await
            .expect("builder ca1 still active")
            .text()
            .await
            .expect("body"),
        "builder-ca-1"
    );
    assert_eq!(
        slot.client()
            .get(&url3)
            .send()
            .await
            .expect("rotated appended ca3 active")
            .text()
            .await
            .expect("body"),
        "appended-new-3"
    );
    assert!(
        slot.client().get(&url2).send().await.is_err(),
        "post-build appended CA 2 rotated before reloader construction must not stay trusted"
    );

    handle1.shutdown();
    handle2.shutdown();
    handle3.shutdown();
}

#[test]
fn reloader_rejects_unmatched_ca_source_digest_naming_source_path() {
    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");

    let ca1 = fs::read(&certs1.ca_cert_path).expect("ca1");
    let ca2 = fs::read(&certs2.ca_cert_path).expect("ca2");

    let dir = tempfile::tempdir().expect("tempdir");
    let ca_path = dir.path().join("refreshed-ca.crt");
    let ca_path_str = ca_path.to_str().expect("utf8").to_string();
    fs::write(&ca_path, &ca1).expect("write ca1");

    // Build with ca_path (records digest of ca1), then simulate a caller
    // refreshing `config.ca_certificates[0]` from the rotated file without
    // updating `WorkerTlsCaSource::loaded_digest`.
    let mut config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![ca_path_str.clone()])
        .build()
        .expect("build RouterConfig");
    fs::write(&ca_path, &ca2).expect("rotate ca file to ca2");
    config.ca_certificates[0] = fs::read(&ca_path).expect("re-read rotated ca2");

    let validate_err = WorkerTlsReloader::validate_router_config(&config)
        .expect_err("unmatched CA source digest must fail early config validation");
    assert!(
        validate_err.contains(&ca_path_str),
        "validation error must name the mismatched CA source path ({ca_path_str}), got: {validate_err}"
    );

    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let err = WorkerTlsReloader::from_router_config(&config, cache, None)
        .err()
        .expect("unmatched CA source digest must fail reloader setup");
    assert!(
        err.contains(&ca_path_str),
        "error must name the mismatched CA source path ({ca_path_str}), got: {err}"
    );
}
