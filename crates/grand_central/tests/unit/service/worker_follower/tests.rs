#![cfg(feature = "controller")]

use std::{
    fmt,
    future::Future,
    net::{Ipv4Addr, SocketAddr},
    pin::Pin,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc as blocking, Arc,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{extract::Request as HttpRequest, Router};
use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, Issuer, KeyPair};
use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    registry::WorkerRegistry,
};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot, watch},
    task::JoinSet,
    time,
};
use tonic::{
    service::Routes,
    transport::{server::TcpIncoming, Certificate, Channel, Identity, Server, ServerTlsConfig},
    Request, Status,
};

use super::{
    endpoint_failed, named_leader, next_delay, opens_at_once, part_of, replaced, run,
    short_dial_timeout, spawned, with_sources, Addresses, Cells, ClientIdentity, DialError, Error,
    LinkKeeper, PemFile, Tls, WatchPositionLost, WorkerFollowerSettings, FAILED_COOLDOWN,
    FIRST_RETRY, MAX_FAILED, MULTI_DIAL_WAIT, QUICK_RETRY, REDIRECTS,
};
use crate::{
    document::{
        operator::{
            test_support::{with_line, LEAST_LOAD, RANDOM},
            Format,
        },
        spec::AppliedSpec,
    },
    engine::view::WorkerId,
    service::{
        client::{DecisionUnavailable, ANSWER_WAIT},
        controller::{
            config::tests::valid, tls::install_crypto_provider, workers::worker_wire, Controller,
            Scope, State, PRINCIPAL_ENTRY,
        },
        proto::{
            self, gateway_veto, grand_central_client::GrandCentralClient, worker_event::Event,
        },
        protocol::{gateway_id, SESSION_REPLACED},
    },
    stages::StageRegistry,
    store::{MemoryStore, Position, Reachability, WorkerFacts, WorkerStatus},
    tests::logs::{subscribe, CapturedLogs},
    worker_host::{tests::stand, Members, Objects},
};

const WAIT: Duration = Duration::from_secs(5);

mod reads_pushes;
mod redials;
mod under_controller;

fn settings(address: SocketAddr) -> WorkerFollowerSettings {
    WorkerFollowerSettings::of(address.to_string(), None, "test-gateway".to_owned())
}

struct Calls {
    settled: AtomicUsize,
    missed: AtomicUsize,
    objects: Arc<Objects<Members>>,
}

/// The owner only observes. The keeper must populate the holder before the callback.
fn owner(
    store: &Arc<MemoryStore>,
) -> (
    Arc<Objects<Members>>,
    impl Fn() + Send + Sync + 'static,
    Arc<Calls>,
) {
    let registry = Arc::new(WorkerRegistry::new());
    let objects = Arc::new(Objects::<Members>::new(registry));
    let calls = Arc::new(Calls {
        settled: AtomicUsize::default(),
        missed: AtomicUsize::default(),
        objects: Arc::clone(&objects),
    });
    let call = {
        let (calls, store, objects) = (Arc::clone(&calls), Arc::clone(store), Arc::clone(&objects));
        move || {
            let members = store.members();
            let stand = members.iter().all(|id| objects.object(*id).is_some());
            let found = if stand && objects.len() == members.len() {
                &calls.settled
            } else {
                &calls.missed
            };
            found.fetch_add(1, Relaxed);
        }
    };
    (objects, call, calls)
}

fn keeping(settings: WorkerFollowerSettings, store: &Arc<MemoryStore>) -> (LinkKeeper, Arc<Calls>) {
    let (objects, call, calls) = owner(store);
    let keeper = LinkKeeper::start(settings, Arc::clone(store), objects, call);
    (keeper, calls)
}

fn operator<T>(body: T) -> Request<T> {
    let mut request = Request::new(body);
    request
        .metadata_mut()
        .insert(PRINCIPAL_ENTRY, "test-operator".parse().unwrap());
    request
}

async fn register(control: &mut GrandCentralClient<Channel>, port: u16) -> proto::WorkerRow {
    let event = control
        .register_worker(operator(proto::RegisterWorkerRequest {
            spec: Some(proto::WorkerSpec {
                url: format!("http://127.0.0.1:{port}"),
                wire: proto::WireMode::Http.into(),
                role: proto::Role::Single.into(),
                models: vec!["model".to_owned()],
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    let Some(Event::Registered(row)) = event.event else {
        panic!("registration answered {event:?}");
    };
    row
}

fn rows(objects: &Objects<Members>, store: &MemoryStore) -> Vec<(WorkerId, String, WorkerStatus)> {
    let (_, rows) = objects.all_rows(store);
    let mut rows: Vec<_> = rows
        .into_iter()
        .map(|row| (row.id, row.facts.key, row.status))
        .collect();
    rows.sort_unstable_by_key(|(id, _, _)| id.0);
    rows
}

async fn until(what: &str, mut reached: impl FnMut() -> bool) {
    time::timeout(WAIT, async {
        while !reached() {
            time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

struct Serving {
    address: SocketAddr,
    control: GrandCentralClient<Channel>,
    store: Arc<MemoryStore>,
    workers: Arc<Objects<Members>>,
    stop: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}

impl Serving {
    async fn start() -> Self {
        Self::running(None).await
    }

    async fn running(spec: Option<&std::path::Path>) -> Self {
        time::timeout(WAIT, async {
            let mut controller = Controller::bind(valid()).await.unwrap();
            controller.identity_as_told("gateway").unwrap();
            controller.identity_as_told("control").unwrap();
            if let Some(file) = spec {
                controller.spec_file(file).await.unwrap();
            }
            let address = controller.addresses().of(Scope::Gateway).unwrap();
            let control = controller.addresses().of(Scope::Control).unwrap();
            let (store, workers) = (controller.store(), controller.workers());
            let mut readiness = controller.readiness();
            let (stop, stopped) = oneshot::channel();
            #[expect(
                clippy::disallowed_methods,
                reason = "the fixture stops and joins the controller"
            )]
            let task = tokio::spawn(async move {
                controller
                    .serve(async {
                        let _ = stopped.await;
                    })
                    .await
                    .unwrap();
            });
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            let control = GrandCentralClient::connect(format!("http://{control}"))
                .await
                .unwrap();
            Self {
                address,
                control,
                store,
                workers,
                stop,
                task,
            }
        })
        .await
        .expect("controller starts within five seconds")
    }

    async fn stop(self) {
        self.stop.send(()).unwrap();
        time::timeout(WAIT, self.task).await.unwrap().unwrap();
    }
}

#[test]
fn a_named_leader_is_followed_at_once_twice_and_then_waited_for() {
    let named = |leader: &str| DialError::from(Error::NotLeader(leader.to_owned()));
    for followed in 0..REDIRECTS {
        assert_eq!(named_leader(&named("b:30100"), followed), Some("b:30100"));
    }
    assert_eq!(named_leader(&named("b:30100"), REDIRECTS), None);
    assert_eq!(
        named_leader(&named(""), 0),
        None,
        "a replica that names none"
    );
    assert_eq!(named_leader(&DialError::from(Error::NoCredit), 0), None);
}

/// The controller also uses `ABORTED` for other ends, so the replacement message must match.
#[test]
fn a_replaced_session_is_told_by_the_controllers_code_and_its_words() {
    let ended = |status: Status| DialError::from(Error::Status(Box::new(status)));
    assert!(replaced(&ended(Status::aborted(SESSION_REPLACED))));
    let kept = Error::Status(Box::new(Status::aborted(SESSION_REPLACED)));
    assert!(replaced(&DialError::Session(Arc::new(kept))), "as kept");
    assert!(!replaced(&ended(Status::aborted("the term ended"))));
    assert!(!replaced(&ended(Status::unavailable(SESSION_REPLACED))));
    assert!(!replaced(&DialError::from(Error::LinkEnded)));
}

#[test]
fn the_retry_wait_doubles_from_a_quarter_second_to_five_seconds() {
    let mut delay = FIRST_RETRY;
    for millis in [250, 500, 1000, 2000, 4000, 5000, 5000] {
        assert_eq!(delay, Duration::from_millis(millis));
        delay = next_delay(delay);
    }
}

#[test]
fn a_controllers_word_to_start_again_is_followed_at_once_one_time() {
    let word = Some(WatchPositionLost::Required);
    assert!(opens_at_once(false, word, false), "the controller's word");
    assert!(!opens_at_once(false, word, true), "a second in a row");
    assert!(!opens_at_once(false, None, false), "an end with no word");
    for lost in [WatchPositionLost::Order, WatchPositionLost::Apart] {
        assert!(!opens_at_once(false, Some(lost), false), "{lost:?}");
    }
    assert!(
        opens_at_once(true, None, true),
        "a stream that brought a place"
    );
}

#[tokio::test]
async fn a_file_that_cannot_be_read_is_reported_under_its_setting() {
    let missing = tempfile::tempdir().unwrap().path().join("ca.pem");
    let path = missing.to_str().unwrap().to_owned();
    let settings = WorkerFollowerSettings {
        tls: Some(Tls {
            ca_cert: PemFile {
                setting: "--tls-ca-cert",
                path: path.clone(),
            },
            identity: None,
        }),
        ..settings(SocketAddr::from((Ipv4Addr::LOCALHOST, 1)))
    };
    let Err(error) = settings.endpoint(&settings.address).await else {
        panic!("the dial read a file that is not there");
    };
    let line = with_sources(&error);
    let reason = std::fs::read(&missing).unwrap_err();
    assert_eq!(line, format!("reading --tls-ca-cert {path:?}: {reason}"));
}

struct Authority {
    issuer: Issuer<'static, KeyPair>,
    pem: String,
}

impl Authority {
    fn mint(name: &str) -> Self {
        let key = KeyPair::generate().unwrap();
        let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params.distinguished_name.push(DnType::CommonName, name);
        let pem = params.self_signed(&key).unwrap().pem();
        Self {
            issuer: Issuer::new(params, key),
            pem,
        }
    }

    fn issue(&self, name: &str) -> (String, String) {
        self.issue_to("127.0.0.1", name)
    }

    fn issue_to(&self, host: &str, name: &str) -> (String, String) {
        let key = KeyPair::generate().unwrap();
        let mut params = CertificateParams::new(vec![host.to_owned()]).unwrap();
        params.distinguished_name.push(DnType::CommonName, name);
        let cert = params.signed_by(&key, &self.issuer).unwrap();
        (cert.pem(), key.serialize_pem())
    }
}

#[tokio::test]
async fn a_keeper_authenticates_with_the_configured_tls_files() {
    time::timeout(WAIT, async {
        install_crypto_provider();
        let paths = tempfile::tempdir().unwrap();
        let file = |setting, name, pem: &str| {
            let path = paths.path().join(name);
            std::fs::write(&path, pem).unwrap();
            PemFile {
                setting,
                path: path.to_str().unwrap().to_owned(),
            }
        };
        let authority = Authority::mint("controller-ca");
        let (server, server_key) = authority.issue("controller");
        let (client, client_key) = authority.issue("test-gateway");
        let tls = ServerTlsConfig::new()
            .identity(Identity::from_pem(server, server_key))
            .client_ca_root(Certificate::from_pem(&authority.pem));
        let mut leader = Leading::under(Some(tls), |_| grpc([snapshot(1, true)], "")).await;
        let settings = WorkerFollowerSettings {
            tls: Some(Tls {
                ca_cert: file("--tls-ca-cert", "ca.pem", &authority.pem),
                identity: Some(ClientIdentity {
                    cert: file("--tls-cert", "gateway.pem", &client),
                    key: file("--tls-key", "gateway-key.pem", &client_key),
                }),
            }),
            ..settings(leader.address)
        };
        let (keeper, _) = keeping(settings, &Arc::new(MemoryStore::new()));
        until("the first snapshot over mutual TLS", || {
            keeper.has_first_snapshot()
        })
        .await;
        let _session = leader.session().await;
        let link = keeper.link();
        assert!(link.stands(), "the session ended: {:?}", link.ended());
        keeper.stop().await;
    })
    .await
    .expect("the keeper takes a snapshot over mutual TLS within five seconds");
}

const NO_CERTIFICATE: &str = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n";

fn root_at(path: &std::path::Path) -> PemFile {
    PemFile::of("--root-file", path.to_str().unwrap().to_owned())
}

fn root_files(dir: &std::path::Path, root: &str) -> Vec<(std::path::PathBuf, Option<String>)> {
    let missing = dir.join("missing.pem");
    let reason = std::fs::read(&missing).unwrap_err();
    let cut: Vec<&str> = root.lines().take(4).collect();
    let cut = format!("{root}\n{}\n", cut.join("\n"));
    let none = " holds no certificate";
    let written = [
        ("words.pem", "words that are no certificate\n", Some(none)),
        ("hollow.pem", NO_CERTIFICATE, Some(none)),
        ("cut.pem", &cut, Some(" holds a block that does not decode")),
        ("root.pem", root, None),
        ("beside.pem", &format!("{root}\n{NO_CERTIFICATE}"), None),
    ];
    let mut files = vec![(missing, Some(format!(": {reason}")))];
    for (name, text, fault) in written {
        let path = dir.join(name);
        std::fs::write(&path, text).unwrap();
        files.push((path, fault.map(str::to_owned)));
    }
    files
}

#[test]
fn the_check_of_a_root_file_refuses_in_words_of_its_setting_and_its_path() {
    let dir = tempfile::tempdir().unwrap();
    let root = Authority::mint("controller-ca").pem;
    for (path, fault) in root_files(dir.path(), &root) {
        let shown = path.to_str().unwrap();
        let said = fault.map_or(Ok(()), |fault| Err(format!("--root-file {shown:?}{fault}")));
        let checked = root_at(&path).check_as_root();
        assert_eq!(checked.map_err(|refused| refused.to_string()), said);
    }
}

async fn leading_as(authority: &Authority, host: &str) -> Leading {
    let (cert, key) = authority.issue_to(host, "controller");
    let tls = ServerTlsConfig::new().identity(Identity::from_pem(cert, key));
    Leading::under(Some(tls), |_| quiet()).await
}

async fn dial(address: SocketAddr, root: &std::path::Path) -> (bool, Result<(), String>) {
    let settings = WorkerFollowerSettings {
        tls: Some(Tls::of(root_at(root), None)),
        ..settings(address)
    };
    match settings.endpoint(&settings.address).await {
        Err(error) => (false, Err(with_sources(&error))),
        Ok(endpoint) => {
            let reached = endpoint.connect().await;
            (
                true,
                reached.map(drop).map_err(|error| with_sources(&error)),
            )
        }
    }
}

#[tokio::test]
async fn the_check_passes_the_root_files_a_dial_reaches_its_controller_under() {
    time::timeout(WAIT, async {
        install_crypto_provider();
        let authority = Authority::mint("controller-ca");
        let leader = leading_as(&authority, "127.0.0.1").await;
        let dir = tempfile::tempdir().unwrap();
        for (path, fault) in root_files(dir.path(), &authority.pem) {
            let checked = root_at(&path).check_as_root().is_ok();
            let (built, reached) = dial(leader.address, &path).await;
            assert_eq!(checked, reached.is_ok(), "{path:?}: {reached:?}");
            let empty = fault.as_deref() == Some(" holds no certificate");
            assert_eq!(built, checked || empty, "{path:?}: {reached:?}");
        }
    })
    .await
    .expect("six dials end within five seconds");
}

#[tokio::test]
async fn a_dial_reaches_no_controller_whose_certificate_lacks_the_dialed_host() {
    time::timeout(WAIT, async {
        install_crypto_provider();
        let authority = Authority::mint("controller-ca");
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("root.pem");
        std::fs::write(&root, &authority.pem).unwrap();

        let named = leading_as(&authority, "127.0.0.1").await;
        let (_, reached) = dial(named.address, &root).await;
        assert_eq!(reached, Ok(()), "a certificate that names the dialed host");

        let other = leading_as(&authority, "controller.example").await;
        let (built, reached) = dial(other.address, &root).await;
        let line = reached.expect_err("a certificate that names another host alone");
        assert!(built && line.contains("certificate"), "{line}");
    })
    .await
    .expect("two dials end within five seconds");
}

#[test]
fn client_identity_check_validates_files_key_match_and_subject() {
    let authority = Authority::mint("controller-ca");
    let (cert_pem, key_pem) = authority.issue("gw-check");
    let (_, other_key_pem) = authority.issue("gw-other");
    let (bad_subject_pem, bad_subject_key_pem) = authority.issue("has space");
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, text: &str| {
        let path = dir.path().join(name);
        std::fs::write(&path, text).unwrap();
        path.to_str().unwrap().to_owned()
    };
    let cert = write("cert.pem", &cert_pem);
    let key = write("key.pem", &key_pem);
    let other_key = write("other.key", &other_key_pem);
    let bad_subj_cert = write("space.pem", &bad_subject_pem);
    let bad_subj_key = write("space.key", &bad_subject_key_pem);
    let hollow = write("hollow.pem", NO_CERTIFICATE);
    let empty = write("empty.pem", "not pem\n");
    let two_keys = write("two.key", &format!("{key_pem}\n{other_key_pem}"));
    let id = |c: &str, k: &str| {
        ClientIdentity::of(
            PemFile::of("--client-cert", c.to_owned()),
            PemFile::of("--client-key", k.to_owned()),
        )
    };

    assert_eq!(id(&cert, &key).check().unwrap(), "gw-check");

    let err = id(&dir.path().join("missing.pem").display().to_string(), &key)
        .check()
        .unwrap_err()
        .to_string();
    assert!(err.contains("--client-cert"), "{err}");

    let err = id(&empty, &key).check().unwrap_err().to_string();
    assert!(
        err.contains("--client-cert") && err.contains("holds no certificate"),
        "{err}"
    );
    assert!(!err.contains("not pem"), "{err}");

    let err = id(&hollow, &key).check().unwrap_err().to_string();
    assert!(
        err.contains("--client-cert") && err.contains("holds no valid certificate"),
        "{err}"
    );

    let err = id(&bad_subj_cert, &bad_subj_key)
        .check()
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("--client-cert") && err.contains("holds no single valid principal subject"),
        "{err}"
    );

    let err = id(&cert, &empty).check().unwrap_err().to_string();
    assert!(
        err.contains("--client-key") && err.contains("holds no private key"),
        "{err}"
    );
    assert!(!err.contains("not pem"), "{err}");

    let err = id(&cert, &two_keys).check().unwrap_err().to_string();
    assert!(
        err.contains("--client-key") && err.contains("more than one private key"),
        "{err}"
    );

    let err = id(&cert, &other_key).check().unwrap_err().to_string();
    assert!(
        err.contains("--client-key") && err.contains("does not match the client certificate"),
        "{err}"
    );
}

#[test]
fn client_identity_check_rejects_malformed_intermediate_and_accepts_valid_chain() {
    let authority = Authority::mint("controller-ca");
    let (cert_pem, key_pem) = authority.issue("gw-check");
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, text: &str| {
        let path = dir.path().join(name);
        std::fs::write(&path, text).unwrap();
        path.to_str().unwrap().to_owned()
    };
    let key = write("key.pem", &key_pem);
    let valid_chain = write("valid-chain.pem", &format!("{cert_pem}\n{}", authority.pem));
    let bad_chain = write("bad-chain.pem", &format!("{cert_pem}\n{NO_CERTIFICATE}"));
    let id = |c: &str| {
        ClientIdentity::of(
            PemFile::of("--client-cert", c.to_owned()),
            PemFile::of("--client-key", key.clone()),
        )
    };

    assert_eq!(id(&valid_chain).check().unwrap(), "gw-check");

    let err = id(&bad_chain).check().unwrap_err().to_string();
    assert!(
        err.contains("--client-cert") && err.contains("invalid intermediate certificate"),
        "{err}"
    );
}

fn grpc<T: prost::Message>(
    messages: impl IntoIterator<Item = T>,
    status: &'static str,
) -> axum::response::Response {
    use std::convert::Infallible;

    use axum::body::Body;
    use http_body::Frame;
    use http_body_util::StreamBody;
    use tokio_stream::StreamExt as _;

    let data = Ok::<_, Infallible>(Frame::data(framed(messages)));
    let body = if status.is_empty() {
        Body::new(StreamBody::new(
            tokio_stream::once(data).chain(tokio_stream::pending()),
        ))
    } else {
        Body::new(StreamBody::new(tokio_stream::iter([
            data,
            Ok(ending(status)),
        ])))
    };
    axum::response::Response::builder()
        .header("content-type", "application/grpc")
        .body(body)
        .unwrap()
}

fn framed<T: prost::Message>(messages: impl IntoIterator<Item = T>) -> axum::body::Bytes {
    let mut bytes = Vec::new();
    for message in messages {
        bytes.push(0);
        bytes.extend_from_slice(&u32::try_from(message.encoded_len()).unwrap().to_be_bytes());
        message.encode(&mut bytes).unwrap();
    }
    bytes.into()
}

fn ending(status: &'static str) -> http_body::Frame<axum::body::Bytes> {
    let mut trailers = http::HeaderMap::new();
    trailers.insert("grpc-status", http::HeaderValue::from_static(status));
    http_body::Frame::trailers(trailers)
}

fn snapshot(seq: u64, last: bool) -> proto::WorkerEvent {
    proto::WorkerEvent {
        seq,
        term: 1,
        event: Some(Event::Snapshot(proto::WorkerSnapshot {
            last,
            ..Default::default()
        })),
        ..Default::default()
    }
}

/// The count includes the gateway receiving the welcome.
const WELCOMED_AMONG: u32 = 3;

/// The principal must echo the gateway name in `settings`.
fn welcome() -> proto::ControllerFrame {
    welcome_as(proto::principal::Method::AsTold)
}

fn welcome_as(method: proto::principal::Method) -> proto::ControllerFrame {
    let welcome = proto::Welcome {
        principal: Some(proto::Principal {
            subject: "test-gateway".to_owned(),
            method: method.into(),
            ..Default::default()
        }),
        ..Default::default()
    };
    proto::ControllerFrame {
        term: 1,
        frame: Some(proto::controller_frame::Frame::Welcome(welcome)),
        gateways: Some(WELCOMED_AMONG),
        ..Default::default()
    }
}

const ANYONES: &str = "grpc://10.0.0.1:8000";
const OWN: &str = "grpc://10.0.0.2:8000";
const THEIRS: &str = "grpc://10.0.0.3:8000";

fn rows_by_reach() -> proto::WorkerEvent {
    let told = MemoryStore::new();
    let reached = [
        (ANYONES, Reachability::Any),
        (OWN, Reachability::Gateway(gateway_id("test-gateway"))),
        (THEIRS, Reachability::Gateway(gateway_id("another-gateway"))),
    ];
    for (key, reachable_from) in reached {
        told.upsert(WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            models: vec!["model".to_owned()],
            dp_size: 1,
            reachable_from,
            ..WorkerFacts::default()
        });
    }
    let cut = told.checkpoint();
    let page = proto::WorkerSnapshot {
        workers: cut.rows.iter().map(worker_wire::row).collect(),
        last: true,
    };
    worker_wire::event(Event::Snapshot(page), 7, cut.epoch, 1)
}

#[tokio::test]
async fn a_keeper_holds_no_object_for_a_row_that_names_another_gateway() {
    let mut leader = Leading::start(|turn| match turn {
        0 => grpc([rows_by_reach()], ""),
        _ => quiet(),
    })
    .await;
    let store = Arc::new(MemoryStore::new());
    let (keeper, calls) = keeping(settings(leader.address), &store);
    until("the first snapshot", || keeper.has_first_snapshot()).await;
    let registry = calls.objects.registry();
    let stands = |url: &str| registry.get_by_url(url).is_some();
    assert!(stands(ANYONES), "a row every gateway reaches");
    assert!(stands(OWN), "a row that names the keeper's gateway");
    assert!(!stands(THEIRS), "a row that names another gateway");
    let copied = rows(&calls.objects, &store);
    assert_eq!(copied.len(), 3, "the copy holds each row: {copied:?}");
    let _session = leader.session().await;
    keeper.stop().await;
    assert_eq!(calls.missed.load(Relaxed), 0, "each call found each row");
}

#[tokio::test]
async fn a_keepers_link_is_there_ahead_of_a_session_and_leaves_an_ask_to_its_host() {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket
        .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
        .unwrap();
    let store = Arc::new(MemoryStore::new());
    let (keeper, calls) = keeping(settings(socket.local_addr().unwrap()), &store);
    let link = keeper.link().clone();
    let progress = keeper.first_snapshot.clone();
    time::sleep(Duration::from_millis(300)).await;
    assert!(!keeper.has_first_snapshot());
    assert!(rows(&calls.objects, &store).is_empty());
    assert!(!link.stands());
    assert!(link.ended().is_none(), "a dial that fails writes no cause");
    assert_eq!(*link.welcome(), proto::Welcome::default());
    let asked = link.ask(ask(), WAIT).await;
    assert!(
        matches!(asked, Err(DecisionUnavailable::Ended)),
        "an ask with no session answered {asked:?}"
    );
    let called = calls.settled.load(Relaxed) + calls.missed.load(Relaxed);
    assert_eq!(called, 0, "no call at all");
    time::timeout(Duration::from_secs(1), keeper.stop())
        .await
        .unwrap();
    assert!(progress.has_changed().is_err(), "the task is gone");
}

fn ask() -> proto::DecideRequest {
    proto::DecideRequest {
        request_id: b"asked".to_vec(),
        facts: Some(proto::RequestFacts {
            model: "model".to_owned(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[tokio::test]
async fn the_hello_settings_follow_the_readers_engine_after_a_spec_ack() {
    let file = reads_pushes::spec_file(RANDOM);
    let mut controller = Serving::running(Some(file.path())).await;
    let engine = reads_pushes::engine_under(LEAST_LOAD);
    let dial = settings(controller.address);
    let endpoint = dial.endpoint(&dial.address).await.expect("a valid address");
    let (mut keeper, _) = keeping(dial.clone(), &Arc::default());
    keeper.read_pushes(
        engine,
        StageRegistry::builtin(),
        Vec::new(),
        move |_, spec| engine.apply(spec),
    );
    reads_pushes::answers(&mut controller, "the accepted push", |acks| {
        acks == [reads_pushes::taken()]
    })
    .await;
    let link = keeper.link().clone();
    keeper.stop().await;
    let logs = CapturedLogs::start();
    link.redial(endpoint.clone(), &dial.gateway_id)
        .await
        .expect("a reconnect after the acknowledgement");
    assert!(!logs.text().contains("settings differ"));
    for (number, document) in [(3, LEAST_LOAD), (4, RANDOM)] {
        let read = Format::Yaml
            .read(&with_line(document, number))
            .expect("a spec");
        let spec = AppliedSpec::validate(&read).expect("the spec validates");
        engine.apply(spec).expect("the number rises");
        link.redial(endpoint.clone(), &dial.gateway_id)
            .await
            .expect("the controller welcomes the gateway");
        let text = logs.text();
        assert_eq!(text.matches("settings differ").count(), 1, "{text}");
    }
    drop(link);
    controller.stop().await;
}

#[tokio::test]
async fn the_first_hello_compares_the_gateways_breaker_and_not_its_start_spec() {
    let file = reads_pushes::spec_file(RANDOM);
    let controller = Serving::running(Some(file.path())).await;
    let stock = CircuitBreakerConfig::default();
    let mut changed = stock.clone();
    changed.failure_threshold += 1;
    for (document, breaker, warnings) in [
        (RANDOM, stock.clone(), 0),
        (LEAST_LOAD, stock, 0),
        (RANDOM, changed, 1),
    ] {
        let logs = CapturedLogs::start();
        let engine = reads_pushes::engine_under(document);
        let dial = settings(controller.address).with_engine(engine);
        let objects =
            Objects::<Members>::new(Arc::new(WorkerRegistry::new())).with_circuit_breaker(breaker);
        let mut keeper = LinkKeeper::start(dial, Arc::default(), Arc::new(objects), || {});
        time::timeout(WAIT, keeper.first_snapshot.wait_for(|seen| *seen))
            .await
            .expect("the gateway follows despite a difference")
            .expect("the watch stands");
        let text = logs.text();
        assert_eq!(text.matches("settings differ").count(), warnings, "{text}");
        keeper.stop().await;
    }
    controller.stop().await;
}

/// The keeper must call the owner before reporting the first snapshot.
#[tokio::test]
async fn a_keeper_follows_the_fleet_on_the_one_session_its_link_asks_over() {
    let mut controller = Serving::start().await;
    let first = time::timeout(WAIT, register(&mut controller.control, 31011))
        .await
        .unwrap();
    let store = Arc::new(MemoryStore::new());
    let (keeper, calls) = keeping(settings(controller.address), &store);
    let link = keeper.link().clone();
    until("the first snapshot", || keeper.has_first_snapshot()).await;
    assert!(calls.settled.load(Relaxed) > 0);
    assert!(store.holds(WorkerId(first.id)));
    assert!(link.stands());

    // A second hello under the gateway's name would end the link's session.
    let second = time::timeout(WAIT, register(&mut controller.control, 31012))
        .await
        .unwrap();
    until("the second worker's row", || {
        store.holds(WorkerId(second.id))
    })
    .await;
    assert!(link.stands(), "the session ended: {:?}", link.ended());
    let asked = time::timeout(WAIT, link.ask(ask(), WAIT)).await.unwrap();
    assert!(
        matches!(asked, Ok(_) | Err(DecisionUnavailable::Busy(_))),
        "the controller answered the ask {asked:?}"
    );
    let expected = rows(&calls.objects, &store);
    assert_eq!(expected.len(), 2);

    controller.stop().await;
    until("the session's end", || !link.stands()).await;
    assert!(keeper.has_first_snapshot());
    assert_eq!(rows(&calls.objects, &store), expected);
    time::timeout(Duration::from_secs(1), keeper.stop())
        .await
        .unwrap();
    assert_eq!(calls.missed.load(Relaxed), 0, "each call found them");
}

/// With breaker reporting enabled, the return to Ready puts the open breaker on trial.
/// The controller must see the lift before the veto expires.
#[tokio::test]
async fn a_keeper_lifts_its_links_breaker_veto_behind_a_status_its_watch_lays() {
    const HALF_MINUTE: Duration = Duration::from_secs(30);
    let mut controller = Serving::start().await;
    let told = time::timeout(WAIT, register(&mut controller.control, 31014))
        .await
        .unwrap();
    let row = WorkerId(told.id);
    let (theirs, table) = (&controller.workers, &controller.store);
    stand(theirs, table, row, WorkerStatus::Ready);
    let store = Arc::new(MemoryStore::new());
    let (keeper, calls) = keeping(settings(controller.address), &store);
    let link = keeper.link().clone();
    link.say_breaker_vetoes();
    let ready = || {
        let object = calls.objects.object_of(row);
        object.filter(|object| object.is_healthy())
    };
    until("the worker told ready", || ready().is_some()).await;

    let refused = ready().expect("the row's object");
    for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
        refused.record_circuit_breaker_outcome(false);
    }
    assert_eq!(refused.circuit_breaker_state(), CircuitState::Open);
    let said = Instant::now();
    let veto = link.veto(row, gateway_veto::Kind::Breaker, HALF_MINUTE);
    veto.expect("a veto");
    let counted = || table.vetoing(Instant::now()).get(&row).copied();
    until("the veto at the controller", || counted() == Some(1)).await;

    stand(theirs, table, row, WorkerStatus::NotReady);
    stand(theirs, table, row, WorkerStatus::Ready);
    until("the keeper's lift", || {
        !link.breaker_vetoes().contains(&row)
    })
    .await;
    until("the lift at the controller", || counted().is_none()).await;
    assert!(said.elapsed() < HALF_MINUTE, "inside the veto's length");
    assert_eq!(refused.circuit_breaker_state(), CircuitState::HalfOpen);

    keeper.stop().await;
    controller.stop().await;
}

#[tokio::test]
async fn a_request_in_flight_returns_to_a_controller_started_anew_by_its_workers_key() {
    let file = reads_pushes::spec_file(RANDOM);
    let mut first = Serving::running(Some(file.path())).await;
    let told = time::timeout(WAIT, register(&mut first.control, 31016))
        .await
        .unwrap();
    let row = WorkerId(told.id);
    stand(&first.workers, &first.store, row, WorkerStatus::Ready);
    let store = Arc::new(MemoryStore::new());
    let (keeper, _calls) = keeping(settings(first.address), &store);
    let link = keeper.link().clone();
    until("the first snapshot", || keeper.has_first_snapshot()).await;

    let mut request = ask();
    request.facts.as_mut().expect("its facts").budget_micros = 5_000_000;
    let asked = time::timeout(WAIT, link.ask(request, WAIT)).await.unwrap();
    let (decision, _) = asked.expect("the controller places the request");
    let [held] = decision.leases.as_slice() else {
        panic!("a single's pick under one lease: {decision:?}");
    };
    link.queue_frame(proto::gateway_frame::Frame::Dispatched(proto::Dispatched {
        lease_id: held.id,
        target_index: held.target_index,
        side: held.side,
        since_decision_micros: 0,
    }));
    let booked = |workers: &Objects<Members>, row: WorkerId| {
        let object = workers.object_of(row);
        object.map_or(0, |object| object.load())
    };
    until("the dispatch at the controller", || {
        booked(&first.workers, row) == 1
    })
    .await;

    first.stop().await;
    until("the session's end", || !link.stands()).await;

    let mut second = Serving::running(Some(file.path())).await;
    let again = time::timeout(WAIT, register(&mut second.control, 31016))
        .await
        .unwrap();
    let anew = WorkerId(again.id);
    assert_ne!(anew, row, "the new run numbers the worker anew");
    let endpoint = Channel::from_shared(format!("http://{}", second.address)).unwrap();
    let dialed = time::timeout(WAIT, link.redial(endpoint, "test-gateway")).await;
    dialed.unwrap().expect("the new run welcomes the link");
    assert_eq!(link.welcome().leases_restored, 1);
    assert_eq!(
        booked(&second.workers, anew),
        1,
        "the lease books the worker of its key"
    );

    keeper.stop().await;
    second.stop().await;
}

type Frames =
    mpsc::UnboundedSender<Result<http_body::Frame<axum::body::Bytes>, std::convert::Infallible>>;

fn held<T: prost::Message>(
    messages: impl IntoIterator<Item = T>,
) -> (Frames, axum::response::Response) {
    let (frames, body) = mpsc::unbounded_channel();
    frames
        .send(Ok(http_body::Frame::data(framed(messages))))
        .unwrap();
    let frames_sent = tokio_stream::wrappers::UnboundedReceiverStream::new(body);
    let body = http_body_util::StreamBody::new(frames_sent);
    let response = axum::response::Response::builder()
        .header("content-type", "application/grpc")
        .body(axum::body::Body::new(body))
        .unwrap();
    (frames, response)
}

fn leads() -> proto::LeaderInfo {
    proto::LeaderInfo {
        term: 1,
        ..Default::default()
    }
}

fn not_leader(leader: SocketAddr) -> proto::ControllerFrame {
    proto::ControllerFrame {
        term: 1,
        frame: Some(proto::controller_frame::Frame::NotLeader(
            proto::NotLeader {
                leader_address: leader.to_string(),
                ..Default::default()
            },
        )),
        ..Default::default()
    }
}

type Served = JoinSet<Result<(), tonic::transport::Error>>;

struct Leading {
    address: SocketAddr,
    sessions: mpsc::UnboundedReceiver<Frames>,
    watches: mpsc::UnboundedReceiver<(u64, u64, usize)>,
    _served: Served,
}

impl Leading {
    async fn start(watch: fn(usize) -> axum::response::Response) -> Self {
        Self::under(None, watch).await
    }

    async fn under(
        tls: Option<ServerTlsConfig>,
        watch: fn(usize) -> axum::response::Response,
    ) -> Self {
        use axum::body::to_bytes;
        use prost::Message as _;

        let socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let address = socket.local_addr().unwrap();
        let (opened, sessions) = mpsc::unbounded_channel();
        let (asked, watches) = mpsc::unbounded_channel();
        let hellos = Arc::new(AtomicUsize::new(0));
        let turns = Arc::new(AtomicUsize::new(0));
        let method = if tls.is_some() {
            proto::principal::Method::Mtls
        } else {
            proto::principal::Method::AsTold
        };
        let routes = Router::new().fallback(move |request: HttpRequest| {
            let (opened, asked) = (opened.clone(), asked.clone());
            let (hellos, turns) = (hellos.clone(), turns.clone());
            async move {
                let path = request.uri().path();
                if path.ends_with("/Leader") {
                    return grpc([leads()], "0");
                }
                if path.ends_with("/Session") {
                    hellos.fetch_add(1, Relaxed);
                    let (frames, response) = held([welcome_as(method)]);
                    opened.send(frames).unwrap();
                    return response;
                }
                if path.ends_with("/Decide") {
                    return grpc::<proto::DecideAnswer>([], "");
                }
                assert!(path.ends_with("/WatchWorkers"));
                let body = to_bytes(request.into_body(), 4096).await.unwrap();
                let watch_request = proto::WatchWorkersRequest::decode(&body[5..]).unwrap();
                let (seq, term) = (watch_request.resume_seq, watch_request.resume_term);
                asked.send((seq, term, hellos.load(Relaxed))).unwrap();
                watch(turns.fetch_add(1, Relaxed))
            }
        });
        let mut server = Server::builder();
        if let Some(tls) = tls {
            server = server.tls_config(tls).unwrap();
        }
        let mut served = JoinSet::new();
        served.spawn(
            server
                .add_routes(Routes::from(routes))
                // Match the server default so small frames need not wait for the prior frame's ACK.
                .serve_with_incoming(TcpIncoming::from(socket).with_nodelay(Some(true))),
        );
        Self {
            address,
            sessions,
            watches,
            _served: served,
        }
    }

    async fn watch(&mut self) -> (u64, u64, usize) {
        time::timeout(WAIT, self.watches.recv())
            .await
            .expect("a watch opens in time")
            .expect("the replica serves")
    }

    async fn session(&mut self) -> Frames {
        time::timeout(WAIT, self.sessions.recv())
            .await
            .expect("a session opens in time")
            .expect("the replica serves")
    }
}

fn quiet() -> axum::response::Response {
    grpc::<proto::WorkerEvent>([], "")
}

#[tokio::test]
async fn a_keeper_redials_its_link_in_place_and_resumes_the_watch() {
    let mut leader = Leading::start(|turn| match turn {
        0 => grpc([snapshot(7, true)], ""),
        _ => quiet(),
    })
    .await;
    let seed = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let seed_address = seed.local_addr().unwrap();
    let seeds = Arc::new(AtomicUsize::new(0));
    let leader_address = leader.address;
    let seed_routes = Router::new().fallback({
        let seeds = seeds.clone();
        move |request: HttpRequest| {
            let seeds = seeds.clone();
            async move {
                if request.uri().path().ends_with("/Leader") {
                    return grpc([leads()], "0");
                }
                assert!(request.uri().path().ends_with("/Session"));
                seeds.fetch_add(1, Relaxed);
                grpc([not_leader(leader_address)], "0")
            }
        }
    });
    let mut served = Served::new();
    served.spawn(
        Server::builder()
            .add_routes(Routes::from(seed_routes))
            .serve_with_incoming(TcpIncoming::from(seed)),
    );

    let (keeper, _) = keeping(settings(seed_address), &Arc::new(MemoryStore::new()));
    let link = keeper.link().clone();
    assert_eq!(leader.watch().await, (0, 0, 1), "a snapshot is asked");
    until("the first snapshot", || keeper.has_first_snapshot()).await;
    assert!(link.stands());
    assert_eq!(seeds.load(Relaxed), 1);

    let first = leader.session().await;
    first
        .send(Ok(http_body::Frame::data(framed([not_leader(
            leader_address,
        )]))))
        .unwrap();
    assert_eq!(
        leader.watch().await,
        (7, 1, 2),
        "the tail, on the next session"
    );
    assert_eq!(seeds.load(Relaxed), 1);

    let second = leader.session().await;
    let ended = time::Instant::now();
    second.send(Ok(ending("0"))).unwrap();
    assert_eq!(
        leader.watch().await,
        (7, 1, 3),
        "the tail, on the third session"
    );
    assert!(ended.elapsed() >= FIRST_RETRY);
    assert_eq!(seeds.load(Relaxed), 2);
    until("the owner's link stands again", || link.stands()).await;
    assert!(link.ended().is_none());
    keeper.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_watch_its_controller_tells_to_start_again_opens_again_at_once_one_time() {
    let mut leader = Leading::start(|turn| match turn {
        0..=2 => grpc::<proto::WorkerEvent>([], "0"),
        3..=5 => grpc([worker_wire::start_again(Position::default())], "0"),
        _ => quiet(),
    })
    .await;
    let started = time::Instant::now();
    let (keeper, _) = keeping(settings(leader.address), &Arc::new(MemoryStore::new()));
    for _ in 0..4 {
        assert_eq!(leader.watch().await, (0, 0, 1), "a snapshot is asked");
    }
    let waits = FIRST_RETRY * 7;
    assert_eq!(started.elapsed(), waits, "250 ms, 500 ms and a second");
    assert_eq!(leader.watch().await, (0, 0, 1), "a snapshot is asked");
    assert_eq!(started.elapsed(), waits, "no wait behind the word");
    assert_eq!(leader.watch().await, (0, 0, 1), "a snapshot is asked");
    let again = started.elapsed() - waits;
    assert_eq!(again, FIRST_RETRY * 8, "two seconds behind the second");
    assert_eq!(leader.watch().await, (0, 0, 1), "a snapshot is asked");
    let third = started.elapsed() - waits - again;
    assert_eq!(third, FIRST_RETRY * 16, "four seconds behind the third");
    keeper.stop().await;
}

#[tokio::test]
async fn a_failed_watch_opens_again_on_the_session_that_stands() {
    let mut leader = Leading::start(|turn| match turn {
        0 => grpc([snapshot(7, true)], "14"),
        1 => grpc::<proto::WorkerEvent>([], "7"),
        _ => quiet(),
    })
    .await;
    let (keeper, _) = keeping(settings(leader.address), &Arc::new(MemoryStore::new()));
    let link = keeper.link().clone();
    let opened = time::Instant::now();
    assert_eq!(leader.watch().await, (0, 0, 1));
    assert_eq!(
        leader.watch().await,
        (7, 1, 1),
        "the tail, on the same session"
    );
    assert_eq!(
        leader.watch().await,
        (7, 1, 1),
        "and again behind a longer wait"
    );
    assert!(opened.elapsed() >= FIRST_RETRY * 3, "250 ms, then 500 ms");
    assert!(keeper.has_first_snapshot());
    assert!(link.stands(), "the session ended: {:?}", link.ended());
    let _session = leader.session().await;
    assert!(leader.sessions.try_recv().is_err(), "one hello alone");
    keeper.stop().await;
}

#[tokio::test]
async fn a_watch_that_ends_opens_again_from_the_place_it_reached() {
    let logs = CapturedLogs::start();

    time::timeout(WAIT, async {
        let mut leader = Leading::start(|turn| match turn {
            0 => grpc([snapshot(1, false)], "0"),
            1 => grpc([snapshot(2, true)], "0"),
            2 => grpc(
                [proto::WorkerEvent {
                    event: Some(Event::SnapshotRequired(proto::SnapshotRequired::default())),
                    ..Default::default()
                }],
                "",
            ),
            _ => quiet(),
        })
        .await;
        let seed = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let seed_address = seed.local_addr().unwrap();
        let seeds = Arc::new(AtomicUsize::new(0));
        let leader_address = leader.address;
        let seed_routes = Router::new().fallback({
            let seeds = seeds.clone();
            move |request: HttpRequest| {
                let seeds = seeds.clone();
                async move {
                    if request.uri().path().ends_with("/Leader") {
                        return grpc([leads()], "0");
                    }
                    assert!(request.uri().path().ends_with("/Session"));
                    let mut word = not_leader(leader_address);
                    if seeds.fetch_add(1, Relaxed) == 0 {
                        if let Some(proto::controller_frame::Frame::NotLeader(told)) =
                            &mut word.frame
                        {
                            told.leader_address.clear();
                        }
                    }
                    grpc([word], "0")
                }
            }
        });
        let mut served = Served::new();
        served.spawn(
            Server::builder()
                .add_routes(Routes::from(seed_routes))
                .serve_with_incoming(TcpIncoming::from(seed)),
        );

        let started = time::Instant::now();
        let (keeper, _) = keeping(settings(seed_address), &Arc::new(MemoryStore::new()));
        assert_eq!(leader.watch().await, (0, 0, 1), "a snapshot is asked");
        assert!(
            started.elapsed() >= FIRST_RETRY,
            "the replica that named no leader was waited for"
        );
        assert_eq!(seeds.load(Relaxed), 2);
        assert_eq!(leader.watch().await, (0, 0, 1), "no place: the start again");
        assert!(
            started.elapsed() >= FIRST_RETRY * 3,
            "250 ms, then 500 ms behind the stream that reached no place"
        );
        assert_eq!(leader.watch().await, (2, 1, 1), "the tail of its place");
        assert!(keeper.has_first_snapshot());
        assert_eq!(leader.watch().await, (0, 0, 1), "a lost place: the start");
        let link = keeper.link();
        assert!(link.stands(), "the session ended: {:?}", link.ended());
        let _session = leader.session().await;
        assert!(leader.sessions.try_recv().is_err(), "one hello alone");
        keeper.stop().await;
    })
    .await
    .expect("the watch opens again within five seconds");

    let text = logs.text();
    assert!(text.contains("Lost the controller's worker watch position"));
    let retries: Vec<_> = text
        .lines()
        .filter(|line| line.contains("Retrying the controller's worker watch"))
        .collect();
    assert!(
        retries.len() == 1
            && retries[0].contains("delay=250ms")
            && !retries[0].contains("address=\"\""),
        "unexpected retries: {retries:?}"
    );
}

#[tokio::test]
async fn two_keepers_under_one_name_say_so_in_their_retry_warning() {
    let logs = CapturedLogs::start();
    let said = || {
        let text = logs.text();
        let named = text
            .lines()
            .filter(|line| line.contains("another gateway states this gateway's name"));
        named.map(str::to_owned).collect::<Vec<_>>()
    };

    let serving = Serving::start().await;
    let (first, _) = keeping(settings(serving.address), &Arc::new(MemoryStore::new()));
    until("the first keeper's snapshot", || first.has_first_snapshot()).await;
    assert!(said().is_empty(), "one keeper under its name");
    let (second, _) = keeping(settings(serving.address), &Arc::new(MemoryStore::new()));
    until("a replaced keeper's warning", || !said().is_empty()).await;
    let line = said().remove(0);
    let standing = "Retrying the controller's worker watch: another gateway";
    assert!(line.contains(standing), "{line}");
    assert!(line.contains("gateway_id=test-gateway"), "{line}");
    assert!(line.contains(SESSION_REPLACED), "{line}");
    first.stop().await;
    second.stop().await;
    serving.stop().await;
}

#[tokio::test]
async fn an_mtls_keeper_omits_as_told_header_and_refuses_non_mtls_welcome() {
    use std::sync::atomic::AtomicBool;

    install_crypto_provider();
    let dir = tempfile::tempdir().unwrap();
    let write = |setting, name, pem: &str| {
        let path = dir.path().join(name);
        std::fs::write(&path, pem).unwrap();
        PemFile::of(setting, path.to_str().unwrap().to_owned())
    };
    let authority = Authority::mint("controller-ca");
    let (server, server_key) = authority.issue("controller");
    let (client, client_key) = authority.issue("test-gateway");
    let tls = ServerTlsConfig::new().identity(Identity::from_pem(server, server_key));

    let saw_as_told = Arc::new(AtomicBool::new(false));
    let turn = Arc::new(AtomicUsize::new(0));
    let socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let address = socket.local_addr().unwrap();
    let routes = Router::new().fallback({
        let (saw_as_told, turn) = (Arc::clone(&saw_as_told), Arc::clone(&turn));
        move |request: HttpRequest| {
            let (saw_as_told, turn) = (Arc::clone(&saw_as_told), Arc::clone(&turn));
            async move {
                if request.headers().contains_key(PRINCIPAL_ENTRY) {
                    saw_as_told.store(true, Relaxed);
                }
                let path = request.uri().path();
                if path.ends_with("/Leader") {
                    return grpc([leads()], "0");
                }
                if path.ends_with("/Decide") {
                    return grpc::<proto::DecideAnswer>([], "");
                }
                assert!(path.ends_with("/Session"));
                let principal = match turn.fetch_add(1, Relaxed) {
                    0 => None,
                    1 => Some((proto::principal::Method::AsTold, "test-gateway")),
                    2 => Some((proto::principal::Method::Mtls, "other-gateway")),
                    _ => Some((proto::principal::Method::Mtls, "test-gateway")),
                }
                .map(|(method, subject)| proto::Principal {
                    subject: subject.to_owned(),
                    method: method.into(),
                    ..Default::default()
                });
                let frame = proto::ControllerFrame {
                    term: 1,
                    frame: Some(proto::controller_frame::Frame::Welcome(proto::Welcome {
                        principal,
                        ..Default::default()
                    })),
                    ..Default::default()
                };
                grpc([frame], "")
            }
        }
    });
    let mut served = Served::new();
    served.spawn(
        Server::builder()
            .tls_config(tls)
            .unwrap()
            .add_routes(Routes::from(routes))
            .serve_with_incoming(TcpIncoming::from(socket).with_nodelay(Some(true))),
    );

    let dial = WorkerFollowerSettings {
        tls: Some(Tls::of(
            write("--tls-ca-cert", "ca.pem", &authority.pem),
            Some(ClientIdentity::of(
                write("--tls-cert", "client.pem", &client),
                write("--tls-key", "client.key", &client_key),
            )),
        )),
        ..settings(address)
    };
    let link = super::Link::idle();
    let err = dial
        .redial(&link, &dial.address, ANSWER_WAIT)
        .await
        .expect_err("welcome with no principal must be refused on an mTLS-configured link");
    assert!(
        matches!(
            &err,
            DialError::Client(Error::InvalidPrincipal(why)) if why.contains("missing principal")
        ),
        "missing principal must report InvalidPrincipal: {err}"
    );
    assert!(
        !link.stands(),
        "link must not activate after welcome with no principal"
    );

    let err = dial
        .redial(&link, &dial.address, ANSWER_WAIT)
        .await
        .expect_err("AsTold welcome must be refused on an mTLS-configured link");
    assert!(
        matches!(
            &err,
            DialError::Client(Error::InvalidPrincipal(why))
                if why.contains("METHOD_MTLS") && why.contains("METHOD_AS_TOLD")
        ),
        "wrong method must name METHOD_MTLS and METHOD_AS_TOLD: {err}"
    );
    assert!(
        !link.stands(),
        "link must not activate after AsTold welcome"
    );

    let err = dial
        .redial(&link, &dial.address, ANSWER_WAIT)
        .await
        .expect_err("mismatched mTLS subject must be refused");
    assert!(
        matches!(
            &err,
            DialError::Client(Error::InvalidPrincipal(why))
                if why.contains("test-gateway") && why.contains("other-gateway")
        ),
        "mismatched subject must name expected and actual subject: {err}"
    );
    assert!(
        !link.stands(),
        "link must not activate after mismatched mTLS subject"
    );

    dial.redial(&link, &dial.address, ANSWER_WAIT)
        .await
        .expect("matching Method::Mtls welcome succeeds");
    time::sleep(Duration::from_millis(20)).await;
    assert!(link.stands(), "link activates on matching mTLS welcome");
    assert!(
        !saw_as_told.load(Relaxed),
        "mTLS-configured link must not send x-smg-principal"
    );
}

#[tokio::test]
async fn an_mtls_replaced_session_warning_names_the_certificate_subject() {
    use crate::service::controller::Tls as ControllerTls;

    install_crypto_provider();
    let dir = tempfile::tempdir().unwrap();
    let write_path = |name: &str, pem: &str| {
        let path = dir.path().join(name);
        std::fs::write(&path, pem).unwrap();
        path
    };
    let authority = Authority::mint("controller-ca");
    let (server, server_key) = authority.issue("controller");
    let (client, client_key) = authority.issue("test-gateway");
    let ca_path = write_path("ca.pem", &authority.pem);
    let server_cert = write_path("server.pem", &server);
    let server_key = write_path("server.key", &server_key);
    let client_cert = write_path("client.pem", &client);
    let client_key = write_path("client.key", &client_key);

    let mut config = valid();
    for listener in &mut config.listeners {
        if listener.name == "gateway" {
            listener.tls = Some(ControllerTls::of(
                server_cert.clone(),
                server_key.clone(),
                Some(ca_path.clone()),
            ));
        }
    }
    let controller = Controller::bind(config).await.unwrap();
    let address = controller.addresses().of(Scope::Gateway).unwrap();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test stops and joins the controller"
    )]
    let task = tokio::spawn(async move {
        controller
            .serve(async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));

    let logs = CapturedLogs::start();
    let said = || {
        let text = logs.text();
        text.lines()
            .filter(|line| line.contains("another gateway states this gateway's name"))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    let dial = || WorkerFollowerSettings {
        tls: Some(Tls::of(
            PemFile::of("--tls-ca-cert", ca_path.display().to_string()),
            Some(ClientIdentity::of(
                PemFile::of("--tls-cert", client_cert.display().to_string()),
                PemFile::of("--tls-key", client_key.display().to_string()),
            )),
        )),
        ..settings(address)
    };
    let (first, _) = keeping(dial(), &Arc::new(MemoryStore::new()));
    until("first mTLS keeper snapshot", || first.has_first_snapshot()).await;
    let (second, _) = keeping(dial(), &Arc::new(MemoryStore::new()));
    until("replaced mTLS keeper warning", || !said().is_empty()).await;
    let line = said().remove(0);
    assert!(line.contains("certificate subject"), "{line}");
    assert!(!line.contains("host name and its listen port"), "{line}");

    first.stop().await;
    second.stop().await;
    stop.send(()).unwrap();
    time::timeout(WAIT, task).await.unwrap().unwrap();
}

#[test]
fn endpoint_failed_separates_unreachable_errors_from_clean_and_reachable_answers() {
    let status = |status: Status| DialError::from(Error::Status(Box::new(status)));
    let session = |status: Status| DialError::Session(Arc::new(Error::Status(Box::new(status))));
    assert!(endpoint_failed(&DialError::from(Error::NoAnswer {
        what: "the dial",
        wait: ANSWER_WAIT,
    })));
    assert!(endpoint_failed(&DialError::from(Error::NoAnswer {
        what: "the Leader ask",
        wait: ANSWER_WAIT,
    })));
    assert!(!endpoint_failed(&DialError::from(Error::NoAnswer {
        what: "the session's welcome",
        wait: ANSWER_WAIT,
    })));
    assert!(!endpoint_failed(&DialError::from(Error::NoAnswer {
        what: "the decide stream's open",
        wait: ANSWER_WAIT,
    })));
    for code in [
        Status::unavailable("gone"),
        Status::unknown("broken pipe"),
        Status::deadline_exceeded("timeout"),
        Status::internal("h2 reset"),
        Status::cancelled("dropped"),
    ] {
        assert!(endpoint_failed(&status(code.clone())), "{code:?}");
        assert!(
            !endpoint_failed(&session(code)),
            "session end after welcome must not mark endpoint failed"
        );
    }
    assert!(!endpoint_failed(&status(Status::ok("clean"))));
    assert!(!endpoint_failed(&session(Status::ok("clean"))));
    assert!(!endpoint_failed(&status(Status::aborted(SESSION_REPLACED))));
    assert!(!endpoint_failed(&status(Status::failed_precondition(
        "not leading"
    ))));
    assert!(!endpoint_failed(&DialError::from(Error::NotLeader(
        "b:30100".to_owned()
    ))));
    assert!(!endpoint_failed(&DialError::from(Error::BelowFloor {
        term: 1,
        floor: 2,
    })));
    assert!(!endpoint_failed(&DialError::File {
        setting: "--tls-ca-cert",
        path: "ca.pem".to_owned(),
        source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
    }));
}

#[test]
fn addresses_skip_recently_failed_peers_bound_entries_and_recover_when_all_fail() {
    let t0 = time::Instant::now();
    let mut ring = Addresses::of("a:1,b:2,c:3");
    assert_eq!(ring.next(t0), Some(("a:1", MULTI_DIAL_WAIT)));
    ring.record_failure("a:1", t0, false);
    assert!(ring.is_failed("a:1", t0 + Duration::from_secs(1)));
    assert!(!ring.is_failed("a:1", t0 + FAILED_COOLDOWN));
    assert_eq!(
        ring.next(t0 + Duration::from_millis(250)),
        Some(("b:2", MULTI_DIAL_WAIT))
    );
    assert_eq!(
        ring.next(t0 + Duration::from_millis(500)),
        Some(("c:3", MULTI_DIAL_WAIT))
    );
    assert_eq!(
        ring.next(t0 + Duration::from_millis(750)),
        Some(("b:2", MULTI_DIAL_WAIT)),
        "a:1 skipped while in cooldown"
    );
    ring.record_failure("b:2", t0 + Duration::from_millis(750), false);
    assert_eq!(
        ring.next(t0 + Duration::from_millis(900)),
        Some(("c:3", ANSWER_WAIT)),
        "last non-failed peer with no healthy alternate keeps ANSWER_WAIT"
    );
    ring.record_failure("c:3", t0 + Duration::from_secs(1), false);
    assert_eq!(
        ring.next(t0 + Duration::from_millis(1_250)),
        Some(("a:1", ANSWER_WAIT)),
        "falls back to normal rotation with ANSWER_WAIT when all configured peers failed"
    );
    ring.clear_failure("b:2");
    assert_eq!(
        ring.next(t0 + Duration::from_millis(1_500)),
        Some(("b:2", ANSWER_WAIT))
    );
    ring.clear_failures();
    assert!(!ring.is_failed("a:1", t0 + Duration::from_millis(1_500)));

    for i in 0..(MAX_FAILED + 4) {
        ring.record_failure(
            &format!("peer-{i}:1"),
            t0 + Duration::from_millis(i as u64),
            false,
        );
    }
    assert!(ring.failed.len() <= MAX_FAILED);
    assert!(!ring.is_failed("peer-0:1", t0 + Duration::from_millis(100)));
    assert!(ring.is_failed(
        &format!("peer-{}:1", MAX_FAILED + 3),
        t0 + Duration::from_millis(100)
    ));

    let mut same = Addresses::of("a:1,a:1");
    assert_eq!(same.next(t0), Some(("a:1", ANSWER_WAIT)));
    let mut eq_v6 = Addresses::of("[2001:0db8::1]:30100,[2001:db8::1]:30100");
    assert_eq!(eq_v6.next(t0), Some(("[2001:0db8::1]:30100", ANSWER_WAIT)));
    let mut distinct = Addresses::of("a:1,b:2");
    assert_eq!(distinct.next(t0), Some(("a:1", MULTI_DIAL_WAIT)));
}

#[tokio::test(start_paused = true)]
async fn multi_endpoint_redial_bounds_connect_time_while_single_keeps_answer_wait() {
    install_crypto_provider();
    let dir = tempfile::tempdir().unwrap();
    let ca_path = dir.path().join("ca.pem");
    let authority = Authority::mint("controller-ca");
    std::fs::write(&ca_path, &authority.pem).unwrap();
    let tls = Tls::of(
        PemFile::of("--tls-ca-cert", ca_path.display().to_string()),
        None,
    );
    let silent = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let hung = silent.local_addr().unwrap();
    let peer = SocketAddr::from((Ipv4Addr::LOCALHOST, hung.port().wrapping_add(1).max(1)));

    let single = WorkerFollowerSettings::of(hung.to_string(), Some(tls.clone()), "gw".to_owned());
    let (single_addr, single_wait) = Addresses::of(&single.address)
        .next(time::Instant::now())
        .unwrap();
    let single_err = single
        .redial(&super::Link::idle(), single_addr, single_wait)
        .await;
    assert!(
        matches!(
            single_err,
            Err(DialError::Client(Error::NoAnswer {
                what: "the dial",
                wait,
            })) if wait == ANSWER_WAIT
        ),
        "single-endpoint dial keeps ANSWER_WAIT: {single_err:?}"
    );

    let multi = WorkerFollowerSettings::of(format!("{hung},{peer}"), Some(tls), "gw".to_owned());
    let (multi_addr, multi_wait) = Addresses::of(&multi.address)
        .next(time::Instant::now())
        .unwrap();
    let multi_err = multi
        .redial(&super::Link::idle(), multi_addr, multi_wait)
        .await;
    assert!(
        matches!(
            multi_err,
            Err(DialError::Client(Error::NoAnswer {
                what: "the dial",
                wait,
            })) if wait == MULTI_DIAL_WAIT
        ),
        "multi-endpoint dial bounds connect timeout to MULTI_DIAL_WAIT: {multi_err:?}"
    );
}

#[test]
fn addresses_normalize_equivalent_ipv6_and_case_spellings() {
    let t0 = time::Instant::now();
    let mut ring = Addresses::of("[2001:0db8::1]:30100,127.0.0.1:30101");
    ring.record_failure("[2001:0db8::1]:30100", t0, false);
    assert!(
        ring.is_failed("[2001:db8::1]:30100", t0 + Duration::from_secs(1)),
        "canonical IPv6 redirect matches non-canonical configured spelling"
    );
    assert!(
        ring.is_failed("[2001:0DB8:0:0::1]:030100", t0 + Duration::from_secs(1)),
        "uppercase IPv6 hex and leading-zero port match the same key"
    );
    ring.clear_failure("[2001:db8::1]:30100");
    assert!(!ring.is_failed("[2001:0db8::1]:30100", t0 + Duration::from_secs(1)));

    ring.record_failure("[2001:db8::1]:30100", t0, false);
    assert_eq!(
        ring.next(t0 + Duration::from_millis(250)),
        Some(("127.0.0.1:30101", ANSWER_WAIT)),
        "recording failure under canonical IPv6 skips non-canonical configured entry"
    );

    ring.record_failure("GC-A.Internal:30100", t0, false);
    assert!(ring.is_failed("gc-a.internal:30100", t0 + Duration::from_secs(1)));
    assert!(ring.is_failed("gc-a.internal:030100", t0 + Duration::from_secs(1)));
}

#[test]
fn addresses_upgrade_short_dial_timeout_peer_to_answer_wait_until_cleared() {
    assert!(short_dial_timeout(&DialError::from(Error::NoAnswer {
        what: "the dial",
        wait: MULTI_DIAL_WAIT,
    })));
    assert!(!short_dial_timeout(&DialError::from(Error::NoAnswer {
        what: "the dial",
        wait: ANSWER_WAIT,
    })));
    assert!(!short_dial_timeout(&DialError::from(Error::NoAnswer {
        what: "the Leader ask",
        wait: MULTI_DIAL_WAIT,
    })));
    assert!(!short_dial_timeout(&DialError::from(Error::Status(
        Box::new(Status::unavailable("gone"))
    ))));

    let t0 = time::Instant::now();
    let mut ring = Addresses::of("a:1,b:2");
    assert_eq!(ring.next(t0), Some(("a:1", MULTI_DIAL_WAIT)));
    ring.record_failure("a:1", t0, true);
    assert_eq!(
        ring.next(t0 + Duration::from_secs(1)),
        Some(("b:2", ANSWER_WAIT)),
        "a:1 is skipped during cooldown"
    );
    let t1 = t0 + FAILED_COOLDOWN;
    assert_eq!(
        ring.next(t1),
        Some(("a:1", ANSWER_WAIT)),
        "next rotation pick after short-dial timeout gets ANSWER_WAIT even with healthy peer"
    );
    ring.record_failure("a:1", t1, false);
    let t2 = t1 + FAILED_COOLDOWN;
    assert_eq!(
        ring.next(t2),
        Some(("b:2", MULTI_DIAL_WAIT)),
        "healthy peer keeps MULTI_DIAL_WAIT"
    );
    assert_eq!(
        ring.next(t2),
        Some(("a:1", MULTI_DIAL_WAIT)),
        "non-short failure resets slow flag back to MULTI_DIAL_WAIT"
    );

    let mut three = Addresses::of("a:1,b:2,c:3");
    assert_eq!(three.next(t0), Some(("a:1", MULTI_DIAL_WAIT)));
    three.record_failure("a:1", t0, true);
    assert_eq!(
        three.next(t0 + Duration::from_secs(1)),
        Some(("b:2", MULTI_DIAL_WAIT)),
        "healthy peer retains MULTI_DIAL_WAIT while slow peer cools and another peer is eligible"
    );
    assert_eq!(
        three.next(t0 + Duration::from_secs(1)),
        Some(("c:3", MULTI_DIAL_WAIT)),
        "third healthy peer retains MULTI_DIAL_WAIT while slow peer cools"
    );
    assert_eq!(
        three.next(t1),
        Some(("a:1", ANSWER_WAIT)),
        "slow peer keeps ANSWER_WAIT after cooldown while healthy peers remain"
    );
    assert_eq!(
        three.next(t1),
        Some(("b:2", MULTI_DIAL_WAIT)),
        "healthy peer unaffected while slow peer remains marked slow"
    );
    assert_eq!(
        three.next(t1),
        Some(("c:3", MULTI_DIAL_WAIT)),
        "third healthy peer unaffected while slow peer remains marked slow"
    );

    ring.record_failure("a:1", t2, true);
    ring.clear_failure("a:1");
    assert_eq!(ring.next(t2), Some(("b:2", MULTI_DIAL_WAIT)));
    assert_eq!(
        ring.next(t2),
        Some(("a:1", MULTI_DIAL_WAIT)),
        "clear_failure resets slow flag"
    );

    ring.record_failure("a:1", t2, true);
    ring.clear_failures();
    assert_eq!(ring.next(t2), Some(("b:2", MULTI_DIAL_WAIT)));
    assert_eq!(
        ring.next(t2),
        Some(("a:1", MULTI_DIAL_WAIT)),
        "clear_failures resets slow flag"
    );

    let mut v6 = Addresses::of("[2001:0db8::1]:30100,127.0.0.1:30101");
    assert_eq!(v6.next(t0), Some(("[2001:0db8::1]:30100", MULTI_DIAL_WAIT)));
    v6.record_failure("[2001:0db8::1]:30100", t0, true);
    assert_eq!(
        v6.next(t0 + Duration::from_secs(1)),
        Some(("127.0.0.1:30101", ANSWER_WAIT))
    );
    assert_eq!(
        v6.next(t1),
        Some(("[2001:0db8::1]:30100", ANSWER_WAIT)),
        "IPv6 peer keeps ANSWER_WAIT after cooldown"
    );
    v6.clear_failure("[2001:db8::1]:30100");
    assert_eq!(v6.next(t1), Some(("127.0.0.1:30101", MULTI_DIAL_WAIT)));
    assert_eq!(
        v6.next(t1),
        Some(("[2001:0db8::1]:30100", MULTI_DIAL_WAIT)),
        "canonical IPv6 clear resets non-canonical configured peer"
    );
}

#[tokio::test]
async fn redirect_dial_on_multi_endpoint_list_keeps_answer_wait() {
    install_crypto_provider();
    let dir = tempfile::tempdir().unwrap();
    let ca_path = dir.path().join("ca.pem");
    let authority = Authority::mint("controller-ca");
    std::fs::write(&ca_path, &authority.pem).unwrap();
    let (server, server_key) = authority.issue("controller");
    let server_tls = ServerTlsConfig::new().identity(Identity::from_pem(server, server_key));

    let silent = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let hung = silent.local_addr().unwrap();
    let standby_socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let standby = standby_socket.local_addr().unwrap();
    let routes = Router::new().fallback(move |request: HttpRequest| async move {
        if request.uri().path().ends_with("/Leader") {
            return grpc([leads()], "0");
        }
        assert!(request.uri().path().ends_with("/Session"));
        grpc([not_leader(hung)], "9")
    });
    let mut served = Served::new();
    served.spawn(
        Server::builder()
            .tls_config(server_tls)
            .unwrap()
            .add_routes(Routes::from(routes))
            .serve_with_incoming(TcpIncoming::from(standby_socket).with_nodelay(Some(true))),
    );

    let tls = Tls::of(
        PemFile::of("--tls-ca-cert", ca_path.display().to_string()),
        None,
    );
    let logs = CapturedLogs::start();
    let dial = WorkerFollowerSettings::of(format!("{standby},{hung}"), Some(tls), "gw".to_owned());
    let (keeper, _) = keeping(dial, &Arc::new(MemoryStore::new()));

    let _held = time::timeout(WAIT, silent.accept()).await.unwrap().unwrap();
    time::pause();
    let expected = format!("no answer within {ANSWER_WAIT:?}: the dial");
    let mut found = None;
    for _ in 0..20 {
        time::advance(Duration::from_millis(500)).await;
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
        if let Some(line) = logs
            .text()
            .lines()
            .find(|line| line.contains(&hung.to_string()) && line.contains("no answer within"))
        {
            found = Some(line.to_owned());
            break;
        }
    }
    keeper.stop().await;
    let line = found.expect("redirect dial timed out and logged retry warning");
    assert!(
        line.contains(&expected),
        "redirect dial must keep ANSWER_WAIT ({ANSWER_WAIT:?}): {line}"
    );
}

#[tokio::test]
async fn rotation_without_healthy_alternate_keeps_answer_wait() {
    install_crypto_provider();
    let dir = tempfile::tempdir().unwrap();
    let ca_path = dir.path().join("ca.pem");
    let authority = Authority::mint("controller-ca");
    std::fs::write(&ca_path, &authority.pem).unwrap();
    let tls = Tls::of(
        PemFile::of("--tls-ca-cert", ca_path.display().to_string()),
        None,
    );
    let hung = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let dead = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let hung_addr = hung.local_addr().unwrap();
    let dead_addr = dead.local_addr().unwrap();

    let logs = CapturedLogs::start();
    let dial = WorkerFollowerSettings::of(
        format!("{hung_addr},{dead_addr}"),
        Some(tls),
        "gw".to_owned(),
    );
    let (keeper, _) = keeping(dial, &Arc::new(MemoryStore::new()));

    let timeout_lines = || {
        logs.text()
            .lines()
            .filter(|line| line.contains("no answer within"))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };

    let _first = time::timeout(WAIT, hung.accept()).await.unwrap().unwrap();
    time::pause();
    for _ in 0..20 {
        if !timeout_lines().is_empty() {
            break;
        }
        time::advance(Duration::from_millis(500)).await;
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
    }
    time::resume();

    let closed = time::timeout(WAIT, dead.accept()).await.unwrap().unwrap();
    drop(closed);

    let _fallback = time::timeout(WAIT, hung.accept()).await.unwrap().unwrap();
    time::pause();
    for _ in 0..20 {
        if timeout_lines().len() >= 2 {
            break;
        }
        time::advance(Duration::from_millis(500)).await;
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
    }
    keeper.stop().await;

    let lines = timeout_lines();
    assert!(lines.len() >= 2, "expected two dial timeouts: {lines:?}");
    assert!(
        lines[0].contains(&hung_addr.to_string())
            && lines[0].contains(&format!("no answer within {MULTI_DIAL_WAIT:?}: the dial")),
        "first rotation pick with healthy alternate uses MULTI_DIAL_WAIT: {}",
        lines[0]
    );
    assert!(
        lines[1].contains(&hung_addr.to_string())
            && lines[1].contains(&format!("no answer within {ANSWER_WAIT:?}: the dial")),
        "all-in-cooldown fallback keeps ANSWER_WAIT: {}",
        lines[1]
    );
}

#[derive(Debug)]
struct RetryEvent {
    at: time::Instant,
    address: String,
    error: String,
    skipped: Option<String>,
}

#[derive(Clone)]
struct RetryHearing {
    delay: Arc<AtomicU64>,
    retries: mpsc::UnboundedSender<RetryEvent>,
}

impl tracing::Subscriber for RetryHearing {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() == tracing::Level::WARN && metadata.target().ends_with("worker_follower")
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        #[derive(Default)]
        struct Fields {
            address: String,
            error: String,
            delay: Option<String>,
            skipped: Option<String>,
        }

        impl tracing::field::Visit for Fields {
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                match field.name() {
                    "address" => self.address = value.to_owned(),
                    "skipped" => self.skipped = Some(value.to_owned()),
                    _ => {}
                }
            }

            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
                match field.name() {
                    "error" => self.error = format!("{value:?}"),
                    "delay" => self.delay = Some(format!("{value:?}")),
                    _ => {}
                }
            }
        }

        let mut fields = Fields::default();
        event.record(&mut fields);
        if let Some(delay) = fields.delay {
            self.delay.store(spoken_nanos(&delay) + 1, Relaxed);
            let _ = self.retries.send(RetryEvent {
                at: time::Instant::now(),
                address: fields.address,
                error: fields.error,
                skipped: fields.skipped,
            });
        }
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

fn spoken_nanos(wait: &str) -> u64 {
    let unit = wait.trim_start_matches(|digit: char| digit.is_ascii_digit() || digit == '.');
    let nanos: u64 = match unit {
        "s" => 1_000_000_000,
        "ms" => 1_000_000,
        "µs" => 1_000,
        "ns" => 1,
        _ => panic!("unexpected delay unit: {wait}"),
    };
    let number = &wait[..wait.len() - unit.len()];
    let (whole, part) = number.split_once('.').unwrap_or((number, ""));
    let whole: u64 = whole.parse().expect("whole delay value");
    let (mut read, mut place) = (whole * nanos, nanos);
    for digit in part.bytes() {
        place /= 10;
        read += u64::from(digit - b'0') * place;
    }
    read
}

struct ClockHold {
    _held: blocking::Sender<()>,
}

impl ClockHold {
    fn start() -> Self {
        let (held, let_go) = blocking::channel::<()>();
        drop(tokio::task::spawn_blocking(move || {
            let_go.recv_timeout(Duration::from_secs(60))
        }));
        Self { _held: held }
    }
}

struct ClockHeld<F> {
    run: Pin<Box<F>>,
    delay: Arc<AtomicU64>,
    waits_until: Option<time::Instant>,
    hold: Option<ClockHold>,
}

impl<F: Future<Output = ()>> Future for ClockHeld<F> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<()> {
        let held = &mut *self;
        held.delay.swap(0, Relaxed);
        let turn = held.run.as_mut().poll(context);
        let now = time::Instant::now();
        if let Some(nanos) = held.delay.swap(0, Relaxed).checked_sub(1) {
            held.waits_until = Some(now + Duration::from_nanos(nanos));
        }
        let waits = held.waits_until.is_some_and(|until| now < until);
        if turn.is_ready() || waits {
            held.hold = None;
        } else if held.hold.is_none() {
            held.hold = Some(ClockHold::start());
        }
        turn
    }
}

async fn advance_to_retry(retries: &mut mpsc::UnboundedReceiver<RetryEvent>) -> RetryEvent {
    for _ in 0..20 {
        if let Ok(event) = retries.try_recv() {
            return event;
        }
        time::advance(Duration::from_millis(500)).await;
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
    }
    panic!("dial did not time out within 10s of virtual time");
}

#[tokio::test(start_paused = true)]
async fn two_entry_slow_leader_recovery_after_short_dial_timeout_uses_answer_wait() {
    const LONG: Duration = Duration::from_secs(600);

    install_crypto_provider();
    let dir = tempfile::tempdir().unwrap();
    let ca_path = dir.path().join("ca.pem");
    let authority = Authority::mint("controller-ca");
    std::fs::write(&ca_path, &authority.pem).unwrap();
    let (server, server_key) = authority.issue("controller");
    let server_tls = ServerTlsConfig::new().identity(Identity::from_pem(server, server_key));

    let hung = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let hung_addr = hung.local_addr().unwrap();
    let standby_socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let standby_addr = standby_socket.local_addr().unwrap();
    let standby_hits = Arc::new(AtomicUsize::new(0));
    let routes = Router::new().fallback({
        let standby_hits = Arc::clone(&standby_hits);
        move |request: HttpRequest| {
            let standby_hits = Arc::clone(&standby_hits);
            async move {
                if request.uri().path().ends_with("/Leader") {
                    return grpc([leads()], "0");
                }
                assert!(request.uri().path().ends_with("/Session"));
                standby_hits.fetch_add(1, Relaxed);
                grpc([not_leader(hung_addr)], "9")
            }
        }
    });
    let mut served = Served::new();
    served.spawn(
        Server::builder()
            .tls_config(server_tls)
            .unwrap()
            .add_routes(Routes::from(routes))
            .serve_with_incoming(TcpIncoming::from(standby_socket).with_nodelay(Some(true))),
    );

    let tls = Tls::of(
        PemFile::of("--tls-ca-cert", ca_path.display().to_string()),
        None,
    );
    let delay = Arc::new(AtomicU64::new(0));
    let (retry_tx, mut retries) = mpsc::unbounded_channel();
    let _heard = subscribe(RetryHearing {
        delay: Arc::clone(&delay),
        retries: retry_tx,
    });
    let dial = WorkerFollowerSettings::of(
        format!("{hung_addr},{standby_addr}"),
        Some(tls),
        "gw".to_owned(),
    );
    let store = Arc::new(MemoryStore::new());
    let (objects, call, _) = owner(&store);
    let link = super::Link::idle();
    let (progress, first_snapshot) = watch::channel(false);
    let kept_store = Arc::clone(&store);
    let started = time::Instant::now();
    let (task, stop) = spawned(ClockHeld {
        run: Box::pin(run(dial, link.clone(), store, objects, call, progress)),
        delay,
        waits_until: None,
        hold: None,
    });
    let keeper = LinkKeeper {
        link,
        store: kept_store,
        task,
        stop,
        first_snapshot,
        reader: None,
        cells: Cells::default(),
    };

    let _first = time::timeout(LONG, hung.accept()).await.unwrap().unwrap();
    let first_retry = advance_to_retry(&mut retries).await;
    assert_eq!(first_retry.address, hung_addr.to_string());
    assert!(
        first_retry
            .error
            .contains(&format!("no answer within {MULTI_DIAL_WAIT:?}: the dial")),
        "first rotation pick with healthy standby uses MULTI_DIAL_WAIT: {first_retry:?}"
    );
    assert_eq!(
        first_retry.at.duration_since(started),
        MULTI_DIAL_WAIT,
        "first dial times out at MULTI_DIAL_WAIT without real-time drift"
    );

    let mut skips = 0usize;
    let (second_at, _second) = loop {
        tokio::select! {
            biased;
            event = time::timeout(LONG, retries.recv()) => {
                let event = event.expect("retry event arrives").expect("subscriber lives");
                assert_eq!(event.address, standby_addr.to_string());
                assert_eq!(
                    event.skipped.as_deref(),
                    Some(hung_addr.to_string().as_str()),
                    "standby redirect to cooling hung leader must be skipped: {event:?}"
                );
                skips += 1;
            }
            accepted = time::timeout(LONG, hung.accept()) => {
                let stream = accepted
                    .expect("rotation dials hung leader again once cooldown lapses")
                    .unwrap();
                break (time::Instant::now(), stream);
            }
        }
    };
    while let Ok(event) = retries.try_recv() {
        assert_eq!(event.address, standby_addr.to_string());
        assert_eq!(
            event.skipped.as_deref(),
            Some(hung_addr.to_string().as_str()),
            "standby redirect to cooling hung leader must be skipped: {event:?}"
        );
        skips += 1;
    }
    assert_eq!(
        skips, 5,
        "standby skips every redirect throughout the 5s cooldown with deterministic virtual time"
    );
    assert_eq!(standby_hits.load(Relaxed), 5);
    assert_eq!(
        second_at.duration_since(first_retry.at),
        FIRST_RETRY * 3 + QUICK_RETRY * 4 + part_of("gw"),
        "rotation returns to hung leader on the first wake after cooldown expires"
    );

    let second_retry = advance_to_retry(&mut retries).await;
    keeper.stop().await;

    assert_eq!(second_retry.address, hung_addr.to_string());
    assert!(
        second_retry
            .error
            .contains(&format!("no answer within {ANSWER_WAIT:?}: the dial")),
        "next rotation pick after short-dial timeout uses ANSWER_WAIT even with healthy standby: {second_retry:?}"
    );
    assert_eq!(
        second_retry.at.duration_since(second_at),
        ANSWER_WAIT,
        "upgraded rotation dial waits full ANSWER_WAIT"
    );
}
