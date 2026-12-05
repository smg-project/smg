//! TLS on a gateway's dial to its Grand Central controller
//! (`--grand-central-ca-cert-path`), end to end: a controller is served on
//! loopback and gateways are started under its address.
//!
//! - Under the root that signed the controller's certificate a gateway
//!   takes the controller's worker list over TLS.
//! - Under another authority's root it takes none, and under no root it
//!   takes none from a controller that serves TLS.
//! - With a root the dial is never plain: a controller that serves in clear
//!   gives such a gateway no list.
//! - With no root the dial is plain, as it always was: a controller that
//!   serves in clear gives the list.
//! - A root nobody can read, a file that holds no certificate and a file
//!   with a block that does not decode refuse the gateway's start, in words
//!   that name the flag and the path and nothing of the file.
//! - A block that is no certificate beside a root is passed over, as the
//!   dial passes over it: the gateway takes the list under that root.
//!
//! The cases stand on the two targets that build the follower.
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

/// The URL of the one worker each controller here is told. Nobody dials it:
/// a gateway that holds it took the controller's list.
const WORKER: &str = "http://127.0.0.1:9";

/// How long a gateway may take to hold the list: far more than a busy
/// machine needs.
const WITHIN: Duration = Duration::from_secs(20);

/// How long a gateway that must take no list is given to take one, behind
/// the instant another gateway of the same controller held it. The gateway
/// was started ahead of that one, and its follower dials again inside this
/// time.
const SETTLE: Duration = Duration::from_secs(1);

/// A PEM block that decodes and is no certificate: three zero bytes.
const NO_CERTIFICATE: &str = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n";

/// Installs the process's TLS provider once. A controller binds its
/// certificate ahead of any gateway's start here, and in a running gateway
/// the start is what installs the provider.
fn tls_provider() {
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        let _ = default_provider().install_default();
    });
}

/// A controller's configuration on loopback ports the system picks, every
/// gRPC listener under `tls` as the stock service's `--tls-cert` puts them,
/// with short shutdown bounds.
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

/// Serves a controller whose every gRPC listener is under `tls`, tells it
/// the one ready worker, and runs `gateways` against its gateway listener.
/// The listener takes a gateway's name as told, as the stock service does
/// for a gateway that presents no certificate. The controller stops when
/// `gateways` ends.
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
        // The worker is the controller's alone, made ready there as a
        // registration makes one.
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

/// A gateway's start under the controller at `address`, with `root` as the
/// root of its dial (`grand_central_ca_cert_path`), or the start's refusal.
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

/// Whether `gateway` holds the controller's one worker inside [`WITHIN`].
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

/// Under the root that signed the controller's certificate a gateway takes
/// the controller's list: the dial is TLS, that root proves the
/// certificate, and the certificate names the address's host. Two more
/// gateways dial the same controller from before that one: one under
/// another authority's root, and one under no root, whose dial is plain.
/// Neither holds a worker once the first holds the list and a second more
/// has passed.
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

/// With a root the dial is never plain. A controller that serves in clear
/// gives its list to a gateway that names no root, as it always did. It
/// gives none to a gateway that names one: that gateway speaks TLS or
/// nothing, so nothing of it crosses in clear.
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

/// A root nobody can read refuses the gateway's start, and so does a file
/// that holds no certificate: a start that went on would dial with no proof
/// it could check. Each refusal names the flag and the path, and nothing of
/// the file. Nobody serves the address: the start refuses ahead of a dial.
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

/// A file whose one block decodes and is no certificate refuses the start.
/// The dial's root store passes over such a block, so a start that went on
/// would trust nobody and hold no worker. The refusal names the flag and
/// the path, and nothing of the file.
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

/// A file with a block cut short refuses the start, behind a root that
/// reads: the dial reads the whole file at each dial, and fails on a block
/// that does not decode. The file is an authority's root, and then the
/// first four lines of it again with no end.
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

/// A root beside a block that decodes and is no certificate takes the list.
/// The dial's root store passes over the block and trusts the root, so the
/// start refuses nothing of such a file.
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
