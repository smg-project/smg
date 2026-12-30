#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{
    future::Future,
    net::{Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    sync::{Arc, Once},
    time::Duration,
};

use openssl::{
    asn1::Asn1Time,
    bn::{BigNum, MsbOption},
    hash::MessageDigest,
    pkey::PKey,
    rsa::Rsa,
    x509::{
        extension::{BasicConstraints, ExtendedKeyUsage, KeyUsage, SubjectAlternativeName},
        X509Builder, X509NameBuilder, X509,
    },
};
use rustls::crypto::ring::default_provider;
use smg::{app_context::AppContext, config::RouterConfig};
use smg_grand_central::{
    engine::Role,
    service::{
        controller::{Config, Controller, Listener, Scope, State, Tls, PRINCIPAL_ENTRY},
        proto::{
            grand_central_client::GrandCentralClient, snapshot_request::Slice, SnapshotRequest,
        },
    },
    store::{HealthPolicy, Registrant, WorkerFacts},
};
use tokio::sync::oneshot;
use tonic::{
    metadata::AsciiMetadataValue,
    transport::{Certificate, Channel, ClientTlsConfig, Identity},
    Request,
};

use crate::common::test_certs::TestCertificates;

/// Only the controller knows this worker initially. Its URL is never dialed here.
const WORKER: &str = "http://127.0.0.1:9";

const WITHIN: Duration = Duration::from_secs(20);

/// One follower retry after a gateway took the list; those that must take none start first.
const SETTLE: Duration = Duration::from_secs(1);

const NO_CERTIFICATE: &str = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n";

/// The controller binds its certificate before gateway startup would install the provider.
fn tls_provider() {
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        let _ = default_provider().install_default();
    });
}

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
    if tls.is_none_or(|t| t.client_ca.is_none()) {
        controller
            .identity_as_told("gateway")
            .expect("a listener of the configuration");
    }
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

#[expect(
    clippy::expect_used,
    reason = "test helper: mints a client certificate"
)]
fn issue_client_cert(
    ca: &TestCertificates,
    file_prefix: &str,
    cn: Option<&str>,
    dns: Option<&str>,
    uri: Option<&str>,
) -> (PathBuf, PathBuf) {
    let ca_cert = X509::from_pem(&std::fs::read(&ca.ca_cert_path).expect("ca cert")).expect("x509");
    let ca_key =
        PKey::private_key_from_pem(&std::fs::read(&ca.ca_key_path).expect("ca key")).expect("key");
    let key = PKey::from_rsa(Rsa::generate(2048).expect("rsa")).expect("pkey");
    let mut name = X509NameBuilder::new().expect("name");
    if let Some(cn) = cn {
        name.append_entry_by_text("CN", cn).expect("cn");
    }
    let name = name.build();
    let mut builder = X509Builder::new().expect("builder");
    builder.set_version(2).expect("v3");
    let mut bn = BigNum::new().expect("bn");
    bn.rand(128, MsbOption::MAYBE_ZERO, false).expect("rand");
    let serial = bn.to_asn1_integer().expect("serial");
    builder.set_serial_number(&serial).expect("set serial");
    builder.set_subject_name(&name).expect("subject");
    builder
        .set_issuer_name(ca_cert.subject_name())
        .expect("issuer");
    builder.set_pubkey(&key).expect("pubkey");
    builder
        .set_not_before(&Asn1Time::days_from_now(0).expect("now"))
        .expect("nb");
    builder
        .set_not_after(&Asn1Time::days_from_now(7).expect("later"))
        .expect("na");
    builder
        .append_extension(BasicConstraints::new().build().expect("bc"))
        .expect("ext bc");
    builder
        .append_extension(
            KeyUsage::new()
                .critical()
                .digital_signature()
                .build()
                .expect("ku"),
        )
        .expect("ext ku");
    builder
        .append_extension(ExtendedKeyUsage::new().client_auth().build().expect("eku"))
        .expect("ext eku");
    if dns.is_some() || uri.is_some() {
        let mut san = SubjectAlternativeName::new();
        if let Some(dns) = dns {
            san.dns(dns);
        }
        if let Some(uri) = uri {
            san.uri(uri);
        }
        let ext = san
            .build(&builder.x509v3_context(Some(&ca_cert), None))
            .expect("san");
        builder.append_extension(ext).expect("ext san");
    }
    builder
        .sign(&ca_key, MessageDigest::sha256())
        .expect("sign");
    let cert_path = ca.temp_dir.path().join(format!("{file_prefix}.pem"));
    let key_path = ca.temp_dir.path().join(format!("{file_prefix}.key"));
    std::fs::write(&cert_path, builder.build().to_pem().expect("pem")).expect("write cert");
    std::fs::write(&key_path, key.private_key_to_pem_pkcs8().expect("key pem")).expect("write key");
    (cert_path, key_path)
}

async fn gateway_mtls(
    address: SocketAddr,
    root: Option<&Path>,
    cert: Option<&Path>,
    key: Option<&Path>,
) -> Result<Arc<AppContext>, String> {
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(address.to_string()),
        grand_central_ca_cert_path: root.map(|path| path.display().to_string()),
        grand_central_client_cert_path: cert.map(|path| path.display().to_string()),
        grand_central_client_key_path: key.map(|path| path.display().to_string()),
        ..RouterConfig::default()
    };
    AppContext::from_config(config, 60, None, None)
        .await
        .map(Arc::new)
}

#[tokio::test]
async fn a_gateway_with_a_client_certificate_takes_the_list_over_mtls_and_refuses_the_rest() {
    tls_provider();
    let certs = TestCertificates::generate().expect("controller CA");
    let other = TestCertificates::generate().expect("stranger CA");
    let spiffe = "spiffe://cluster.local/ns/smg/sa/gateway-a";
    let (uri_cert, uri_key) = issue_client_cert(&certs, "gw-uri", None, None, Some(spiffe));
    let (dns_cert, dns_key) = issue_client_cert(
        &certs,
        "gw-dns",
        Some("ignored-cn"),
        Some("gateway-b"),
        None,
    );
    let (stranger_cert, stranger_key) =
        issue_client_cert(&other, "stranger", None, Some("stranger"), None);
    let (ctl_cert, ctl_key) = issue_client_cert(&certs, "operator", None, Some("operator-1"), None);

    let tls = Tls::of(
        certs.server_cert_path.clone(),
        certs.server_key_path.clone(),
        Some(certs.ca_cert_path.clone()),
    );
    let controller = Controller::bind(controller_config(Some(&tls)))
        .await
        .expect("controller binds with mTLS");
    let gateway_addr = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway listener");
    let control_addr = controller
        .addresses()
        .of(Scope::Control)
        .expect("control listener");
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
            .expect("worker registered")
            .id();
        let revision = holder.read_row(id).expect("row").revision;
        holder.connect_row(&store, id, revision);

        let no_cert = gateway_mtls(gateway_addr, Some(&certs.ca_cert_path), None, None)
            .await
            .expect("gateway without client cert starts");
        let stranger = gateway_mtls(
            gateway_addr,
            Some(&certs.ca_cert_path),
            Some(&stranger_cert),
            Some(&stranger_key),
        )
        .await
        .expect("gateway with stranger cert starts");
        let uri_gw = gateway_mtls(
            gateway_addr,
            Some(&certs.ca_cert_path),
            Some(&uri_cert),
            Some(&uri_key),
        )
        .await
        .expect("gateway with URI SAN cert starts");
        let dns_gw = gateway_mtls(
            gateway_addr,
            Some(&certs.ca_cert_path),
            Some(&dns_cert),
            Some(&dns_key),
        )
        .await
        .expect("gateway with DNS SAN cert starts");

        assert!(takes_the_list(&uri_gw).await, "URI SAN gateway takes list");
        assert!(takes_the_list(&dns_gw).await, "DNS SAN gateway takes list");

        let ca_pem = std::fs::read(&certs.ca_cert_path).expect("ca");
        let ctl_tls = ClientTlsConfig::new()
            .ca_certificate(Certificate::from_pem(ca_pem))
            .domain_name("localhost")
            .identity(Identity::from_pem(
                std::fs::read(&ctl_cert).expect("ctl cert"),
                std::fs::read(&ctl_key).expect("ctl key"),
            ));
        let channel = Channel::from_shared(format!("https://{control_addr}"))
            .expect("uri")
            .tls_config(ctl_tls)
            .expect("tls")
            .connect()
            .await
            .expect("control connects over mTLS");
        let mut client = GrandCentralClient::new(channel);
        let mut ask = SnapshotRequest::default();
        ask.slices = vec![Slice::Gateways.into()];
        let mut req = Request::new(ask);
        req.metadata_mut()
            .insert(PRINCIPAL_ENTRY, AsciiMetadataValue::from_static("spoofed"));
        let snapshot = client
            .get_snapshot(req)
            .await
            .expect("GetSnapshot over control mTLS")
            .into_inner();
        let mut subjects: Vec<&str> = snapshot
            .gateways
            .iter()
            .map(|g| g.gateway_id.as_str())
            .collect();
        subjects.sort_unstable();
        assert_eq!(subjects, vec!["gateway-b", spiffe]);

        tokio::time::sleep(SETTLE).await;
        assert!(
            no_cert.worker_registry.get_all().is_empty(),
            "gateway without client cert cannot authenticate"
        );
        assert!(
            stranger.worker_registry.get_all().is_empty(),
            "gateway with untrusted client cert cannot authenticate"
        );
        stop.send(()).expect("stop controller");
    };
    let (serving, ()) = tokio::join!(serving, cases);
    serving.expect("controller stops clean");
}

#[tokio::test]
async fn an_unusable_client_identity_refuses_gateway_startup() {
    let certs = TestCertificates::generate().expect("certs");
    let (good_cert, good_key) = issue_client_cert(&certs, "good", None, Some("gw-1"), None);
    let (_, other_key) = issue_client_cert(&certs, "other", None, Some("gw-2"), None);
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, 1));

    let Err(refused) = gateway_mtls(address, None, Some(&good_cert), Some(&good_key)).await else {
        panic!("mTLS without CA root refused");
    };
    assert!(
        refused.contains("--grand-central-ca-cert-path"),
        "{refused}"
    );

    let Err(refused) =
        gateway_mtls(address, Some(&certs.ca_cert_path), Some(&good_cert), None).await
    else {
        panic!("cert without key refused");
    };
    assert!(
        refused.contains("--grand-central-client-key-path"),
        "{refused}"
    );

    let Err(refused) =
        gateway_mtls(address, Some(&certs.ca_cert_path), None, Some(&good_key)).await
    else {
        panic!("key without cert refused");
    };
    assert!(
        refused.contains("--grand-central-client-cert-path"),
        "{refused}"
    );

    let Err(refused) = gateway_mtls(
        address,
        Some(&certs.ca_cert_path),
        Some(&good_cert),
        Some(&other_key),
    )
    .await
    else {
        panic!("mismatched key refused");
    };
    assert!(
        refused.contains("--grand-central-client-key-path") && refused.contains("does not match"),
        "{refused}"
    );

    let Err(refused) = gateway_mtls(
        address,
        Some(&certs.ca_cert_path),
        Some(&certs.client_cert_path),
        Some(&certs.client_key_path),
    )
    .await
    else {
        panic!("cert with space in CN and no SAN refused");
    };
    assert!(
        refused.contains("--grand-central-client-cert-path")
            && refused.contains("principal subject"),
        "{refused}"
    );
}

#[tokio::test]
async fn an_mtls_gateway_refuses_a_server_only_tls_controller_with_identity_as_told() {
    let certs = TestCertificates::generate().expect("controller CA");
    let (client_cert, client_key) =
        issue_client_cert(&certs, "gw-mtls", None, Some("gw-mtls"), None);
    let tls = Tls::of(
        certs.server_cert_path.clone(),
        certs.server_key_path.clone(),
        None,
    );
    served(Some(&tls), |address| async move {
        let mtls_gw = gateway_mtls(
            address,
            Some(&certs.ca_cert_path),
            Some(&client_cert),
            Some(&client_key),
        )
        .await
        .expect("mTLS-configured gateway starts");
        let server_tls_gw = gateway(address, Some(&certs.ca_cert_path))
            .await
            .expect("server-TLS-only gateway starts");

        assert!(
            takes_the_list(&server_tls_gw).await,
            "server-TLS-only gateway takes the list from an identity-as-told listener"
        );
        tokio::time::sleep(SETTLE).await;
        assert!(
            mtls_gw.worker_registry.get_all().is_empty(),
            "mTLS-configured gateway must not accept an as-told session from a server-only TLS listener"
        );
    })
    .await;
}
