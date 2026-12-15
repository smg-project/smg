//! `--grand-central-ca-cert-path` requires TLS to the controller with a certificate valid for
//! the address's host under the configured root. Without the flag the gateway dials in clear.
//!
//! Before dialing, reject unreadable root files, undecodable PEM blocks and files with no
//! usable certificate. The root store skips decoded blocks that are not certificates, so a
//! valid root alongside one still works. Errors must name the flag and path without file contents.
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{
    future::Future,
    net::{Ipv4Addr, SocketAddr},
    path::Path,
    sync::{Arc, Once},
    time::Duration,
};

use rustls::crypto::ring::default_provider;
use smg::{app_context::AppContext, config::RouterConfig};
use smg_grand_central::{
    engine::Role,
    service::controller::{Config, Controller, Listener, Scope, State, Tls},
    store::{HealthPolicy, Registrant, WorkerFacts},
};
use tokio::sync::oneshot;

use crate::common::test_certs::TestCertificates;

/// Only the controller knows this worker initially. Its URL is never dialed here.
const WORKER: &str = "http://127.0.0.1:9";

/// Allow for a busy host when waiting for the worker list.
const WITHIN: Duration = Duration::from_secs(20);

/// Start gateways that should receive no list first. Once a peer gets the same controller's
/// list, allow a follower retry before checking the other registries.
const SETTLE: Duration = Duration::from_secs(1);

/// A PEM block that decodes and is no certificate: three zero bytes.
const NO_CERTIFICATE: &str = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n";

/// The controller binds its certificate before gateway startup would install the provider.
fn tls_provider() {
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        let _ = default_provider().install_default();
    });
}

/// Apply `tls` to all gRPC listeners to match the service's `--tls-cert`.
fn controller_config(tls: Option<&Tls>) -> Config {
    let loopback = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let listener =
        |name: &str, scope| Listener::of(name.to_owned(), loopback, vec![scope], tls.cloned());
    let mut config = Config::of(
        "test-controller".to_owned(),
        vec![
            listener("gateway", Scope::Gateway),
            listener("control", Scope::Control),
            listener("replication", Scope::Replication),
        ],
        loopback,
    );
    config.shutdown_settle = Duration::ZERO;
    config.shutdown_grace = Duration::from_secs(5);
    config.decide_shards = 1;
    config
}

/// As in the service, the listener accepts the stated gateway name without a client certificate.
/// The controller serves one ready worker until `gateways` completes.
#[expect(
    clippy::expect_used,
    reason = "test helper: the controller of a case binds, serves and stops"
)]
async fn served<Cases>(tls: Option<&Tls>, gateways: impl FnOnce(SocketAddr) -> Cases)
where
    Cases: Future<Output = ()>,
{
    tls_provider();
    let mut controller = Controller::bind(controller_config(tls))
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let serving = controller.serve(async {
        let _ = stopped.await;
    });
    let cases = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let stated = WorkerFacts {
            key: WORKER.to_owned(),
            engine: WORKER.to_owned(),
            incarnation: 1,
            role: Role::Single,
            models: vec!["sample-model".to_owned()],
            dp_size: 1,
            health: HealthPolicy {
                probes: false,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        };
        let id = holder
            .upsert(&store, stated, Registrant::Control)
            .expect("the controller's store takes the row")
            .id();
        let revision = holder.read_row(id).expect("the row stands").revision;
        holder.connect_row(&store, id, revision);
        gateways(address).await;
        stop.send(()).expect("the controller still serves");
    };
    let (serving, ()) = tokio::join!(serving, cases);
    serving.expect("the controller stops clean");
}

async fn gateway(address: SocketAddr, root: Option<&Path>) -> Result<Arc<AppContext>, String> {
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(address.to_string()),
        grand_central_ca_cert_path: root.map(|path| path.display().to_string()),
        ..RouterConfig::default()
    };
    let started = AppContext::from_config(config, 60, None, None).await;
    started.map(Arc::new)
}

async fn takes_the_list(gateway: &AppContext) -> bool {
    let held = async {
        loop {
            let workers = gateway.worker_registry.get_all();
            if matches!(workers.as_slice(), [worker] if worker.url() == WORKER) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::time::timeout(WITHIN, held).await.is_ok()
}

#[tokio::test]
async fn a_gateway_under_the_controllers_root_takes_its_list_over_tls() {
    let certs = TestCertificates::generate().expect("the controller's certificates");
    let other = TestCertificates::generate().expect("another authority");
    let tls = Tls::of(
        certs.server_cert_path.clone(),
        certs.server_key_path.clone(),
        None,
    );
    served(Some(&tls), |address| async move {
        let wrong = gateway(address, Some(&other.ca_cert_path)).await;
        let wrong = wrong.expect("a gateway under another root starts");
        let plain = gateway(address, None).await;
        let plain = plain.expect("a gateway under no root starts");
        let right = gateway(address, Some(&certs.ca_cert_path)).await;
        let right = right.expect("a gateway under the controller's root starts");

        assert!(
            takes_the_list(&right).await,
            "the list under the controller's root"
        );
        tokio::time::sleep(SETTLE).await;
        assert!(
            wrong.worker_registry.get_all().is_empty(),
            "another authority's root proves no certificate of this controller"
        );
        assert!(
            plain.worker_registry.get_all().is_empty(),
            "a plain dial reaches no listener that serves TLS"
        );
    })
    .await;
}

#[tokio::test]
async fn a_gateway_with_a_root_never_dials_in_clear() {
    let certs = TestCertificates::generate().expect("a root");
    served(None, |address| async move {
        let rooted = gateway(address, Some(&certs.ca_cert_path)).await;
        let rooted = rooted.expect("a gateway under a root starts");
        let plain = gateway(address, None).await;
        let plain = plain.expect("a gateway under no root starts");

        assert!(
            takes_the_list(&plain).await,
            "the list over the plain dial, as before the flag"
        );
        tokio::time::sleep(SETTLE).await;
        assert!(
            rooted.worker_registry.get_all().is_empty(),
            "a gateway with a root took a list in clear"
        );
    })
    .await;
}

#[tokio::test]
async fn a_root_that_proves_nothing_refuses_the_start() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, 1));

    let missing = dir.path().join("no-such-root.pem");
    let refused = gateway(address, Some(&missing)).await.err();
    let refused = refused.expect("a start under a file nobody can read");
    assert!(
        refused.contains("--grand-central-ca-cert-path") && refused.contains("no-such-root.pem"),
        "{refused}"
    );

    let wordy = dir.path().join("not-a-certificate.pem");
    std::fs::write(&wordy, "words that are no certificate\n").expect("the file is written");
    let refused = gateway(address, Some(&wordy)).await.err();
    let refused = refused.expect("a start under a file with no certificate");
    assert!(
        refused.contains("--grand-central-ca-cert-path")
            && refused.contains("not-a-certificate.pem")
            && refused.contains("holds no certificate"),
        "{refused}"
    );
    assert!(!refused.contains("words that are"), "{refused}");
}

#[tokio::test]
async fn a_root_whose_one_block_is_no_certificate_refuses_the_start() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, 1));
    let hollow = dir.path().join("a-block-of-no-certificate.pem");
    std::fs::write(&hollow, NO_CERTIFICATE).expect("the file is written");

    let refused = gateway(address, Some(&hollow)).await.err();
    let refused = refused.expect("a start under a block that is no certificate");
    assert!(
        refused.contains("--grand-central-ca-cert-path")
            && refused.contains("a-block-of-no-certificate.pem")
            && refused.contains("holds no certificate"),
        "{refused}"
    );
    assert!(!refused.contains("BEGIN CERTIFICATE"), "{refused}");
}

/// Each dial reads the whole file, so a valid root cannot rescue a truncated block.
#[tokio::test]
async fn a_root_with_a_block_cut_short_refuses_the_start() {
    let certs = TestCertificates::generate().expect("an authority");
    let dir = tempfile::tempdir().expect("a temp dir");
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, 1));
    let root = std::fs::read_to_string(&certs.ca_cert_path).expect("the root is read");
    let cut: Vec<&str> = root.lines().take(4).collect();
    let bundle = dir.path().join("a-block-cut-short.pem");
    let text = format!("{root}\n{}\n", cut.join("\n"));
    std::fs::write(&bundle, text).expect("the file is written");

    let refused = gateway(address, Some(&bundle)).await.err();
    let refused = refused.expect("a start under a block that is cut short");
    assert!(
        refused.contains("--grand-central-ca-cert-path")
            && refused.contains("a-block-cut-short.pem")
            && refused.contains("holds a block that does not decode"),
        "{refused}"
    );
    assert!(!refused.contains("BEGIN CERTIFICATE"), "{refused}");
}

#[tokio::test]
async fn a_root_beside_a_block_of_no_certificate_takes_the_list() {
    let certs = TestCertificates::generate().expect("the controller's certificates");
    let tls = Tls::of(
        certs.server_cert_path.clone(),
        certs.server_key_path.clone(),
        None,
    );
    let dir = tempfile::tempdir().expect("a temp dir");
    let root = std::fs::read_to_string(&certs.ca_cert_path).expect("the root is read");
    let bundle = dir.path().join("a-root-and-a-block.pem");
    std::fs::write(&bundle, format!("{root}\n{NO_CERTIFICATE}")).expect("the file is written");
    served(Some(&tls), |address| async move {
        let rooted = gateway(address, Some(&bundle)).await;
        let rooted = rooted.expect("a gateway under a root beside such a block starts");
        assert!(
            takes_the_list(&rooted).await,
            "the list under the root that the dial takes of the file"
        );
    })
    .await;
}
