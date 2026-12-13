//! These cases follow a controller they start: a build that holds the
//! controller runs them.
#![cfg(feature = "controller")]

use std::{
    net::{Ipv4Addr, SocketAddr},
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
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
    sync::{mpsc, oneshot},
    task::JoinSet,
    time,
};
use tonic::{
    service::Routes,
    transport::{server::TcpIncoming, Certificate, Channel, Identity, Server, ServerTlsConfig},
    Request, Status,
};

use super::{
    named_leader, next_delay, opens_at_once, replaced, with_sources, ClientIdentity, DialError,
    Error, LinkKeeper, PemFile, Tls, WatchPositionLost, WorkerFollower, WorkerFollowerSettings,
    FIRST_RETRY, REDIRECTS,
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
        client::DecisionUnavailable,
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
    tests::logs::CapturedLogs,
    worker_host::{tests::stand, Members, Objects},
};

const WAIT: Duration = Duration::from_secs(5);

mod reads_pushes;
mod redials;
mod under_controller;

fn settings(address: SocketAddr) -> WorkerFollowerSettings {
    WorkerFollowerSettings::of(address.to_string(), None, "test-gateway".to_owned())
}

/// What a keeper's owner found at its calls: the calls that found
/// the worker objects standing, one object for each member the store
/// holds and no other, and the calls that did not. With the holder
/// that owner reads: it states the fleet the keeper laid.
struct Calls {
    settled: AtomicUsize,
    missed: AtomicUsize,
    objects: Arc<Objects<Members>>,
}

/// A holder of its own over `store`, the call of an owner that lays
/// nothing, and what that owner found at each call: a call that finds a
/// member without its object is a miss.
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

/// A keeper of `settings` over `store` and a holder of its own, and what
/// its owner found at each call.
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

/// The fleet `objects` states over `store`, which keeps no row its
/// holder wrote: each row's id, its key and the status the log told.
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

/// A controller that leads, served until it is stopped.
struct Serving {
    address: SocketAddr,
    control: GrandCentralClient<Channel>,
    /// The controller's own store and its holder of worker objects: a
    /// case's hand on a worker's health there.
    store: Arc<MemoryStore>,
    workers: Arc<Objects<Members>>,
    stop: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}

impl Serving {
    async fn start() -> Self {
        Self::running(None).await
    }

    /// [`Self::start`], with the controller running the policy document of
    /// the file at `spec`, where one is named: it pushes that document to
    /// each session.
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

/// A leader a replica names is dialed at once, and so is the leader that
/// one names. A third in a row waits: replicas that name each other
/// are not dialed in a loop.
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

/// The end of a session that a newer one under the gateway's name replaced
/// is the controller's `ABORTED` in the controller's own words, as a dial
/// answers it and as a link kept it. `ABORTED` in other words, those words
/// under another code and an end that is no status are other ends.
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

/// A stream that brought the watcher to no place is followed at once where
/// its controller ended it by its own word to start again, one time. A
/// second such stream in a row waits. So does one that lost its place
/// another way, and one that ended with no word.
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

/// A TLS file that cannot be read fails the dial under the name its user
/// set it by, with the system's reason behind it: the line the retry's
/// warning shows.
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

/// An authority, with the PEM of its certificate.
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

    /// A certificate for `127.0.0.1` and its key, as PEM.
    fn issue(&self, name: &str) -> (String, String) {
        self.issue_to("127.0.0.1", name)
    }

    /// A certificate that names `host` alone, and its key, as PEM.
    fn issue_to(&self, host: &str, name: &str) -> (String, String) {
        let key = KeyPair::generate().unwrap();
        let mut params = CertificateParams::new(vec![host.to_owned()]).unwrap();
        params.distinguished_name.push(DnType::CommonName, name);
        let cert = params.signed_by(&key, &self.issuer).unwrap();
        (cert.pem(), key.serialize_pem())
    }
}

/// A keeper dials under the TLS files of its settings: the controller's
/// authority, and the gateway's own certificate and key. Its session and
/// its watch stand over mutual TLS.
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

/// A block that decodes and is no certificate.
const NO_CERTIFICATE: &str = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n";

/// The file at `path` as the root of a dial, under the name a host set it
/// by.
fn root_at(path: &std::path::Path) -> PemFile {
    PemFile::of("--root-file", path.to_str().unwrap().to_owned())
}

/// The files a host may name as the root of its dial, under `dir`, where
/// `root` is an authority's certificate. Each stands with the words the
/// check says of it behind its setting and its path, and a file a dial can
/// use stands with none. They are a path nobody can read, a file of words,
/// a block that decodes and is no certificate, a block cut short behind the
/// root, the root, and the root beside a block that is no certificate. The
/// block cut short is the root's first four lines again, with no end.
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

/// The check of a root file refuses each file no dial can use in words of
/// the setting and the path, with the fault behind them: the system's
/// reason for a path nobody can read, no certificate, or a block that does
/// not decode. The words hold nothing of the file. It passes the root, and
/// the root beside a block that is no certificate.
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

/// A replica that leads under a certificate of `authority` that names
/// `host` alone. It asks no certificate of its caller.
async fn leading_as(authority: &Authority, host: &str) -> Leading {
    let (cert, key) = authority.issue_to(host, "controller");
    let tls = ServerTlsConfig::new().identity(Identity::from_pem(cert, key));
    Leading::under(Some(tls), |_| quiet()).await
}

/// A dial of `address` under `root` alone, as far as it gets: whether the
/// keeper's own endpoint builds over the file, and whether it reaches the
/// controller there, with the line of the failure where it does not.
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

/// The check passes the files under which a dial reaches its controller,
/// and no other. The controller serves under a certificate of the
/// authority whose root the files hold. A file with no certificate is the
/// check's alone to refuse: the dial's own endpoint builds over it with an
/// empty store, and proves no controller.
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

/// A dial holds its controller's certificate to the host of the address it
/// dials. Two controllers serve under certificates of one authority, and
/// both dials trust that authority's root. The dial reaches the controller
/// whose certificate names the address's host, and not the one whose
/// certificate names another host alone: its endpoint builds, and the dial
/// fails at the certificate.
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

/// `messages` as a gRPC body carries them: a flag, a length and the
/// message, each.
fn framed<T: prost::Message>(messages: impl IntoIterator<Item = T>) -> axum::body::Bytes {
    let mut bytes = Vec::new();
    for message in messages {
        bytes.push(0);
        bytes.extend_from_slice(&u32::try_from(message.encoded_len()).unwrap().to_be_bytes());
        message.encode(&mut bytes).unwrap();
    }
    bytes.into()
}

/// The trailers that end a gRPC response with `status`.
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

/// How many gateways the welcome of a leader played by hand states as
/// present with it, the welcomed one among them.
const WELCOMED_AMONG: u32 = 3;

/// A welcome that echoes the session's principal, as a controller's does:
/// the name a keeper of these cases states ([`settings`]). Its envelope
/// states [`WELCOMED_AMONG`] gateways.
fn welcome() -> proto::ControllerFrame {
    let welcome = proto::Welcome {
        principal: Some(proto::Principal {
            subject: "test-gateway".to_owned(),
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

/// A worker every gateway reaches, one the keeper's own gateway alone
/// reaches, and one another gateway alone reaches.
const ANYONES: &str = "grpc://10.0.0.1:8000";
const OWN: &str = "grpc://10.0.0.2:8000";
const THEIRS: &str = "grpc://10.0.0.3:8000";

/// A watch's snapshot of those three rows, whole in one page.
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

/// A keeper's watcher tells its holder the gateway its link's welcome
/// echoes, ahead of the watch. So the keeper's host holds no worker
/// object for a row that names another gateway. It holds one for a row
/// that names its own and for a row every gateway reaches, and its copy
/// holds all three.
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

/// A keeper's link is there ahead of any session: with no controller to
/// dial it states no welcome and no end, and leaves an ask to its host.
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

/// An ask of the model the fixtures register.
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

/// Under a served controller the keeper's link and its watch are one
/// session of the gateway's name. The watch's snapshot and a later change
/// reach the store while that session stands, and the controller answers
/// an ask on the link. The owner was called before the fleet was reported,
/// and found the fleet's worker objects standing: it lays none itself. A
/// stopped controller leaves the fleet as it was, and the keeper still
/// reports it.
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

/// A follower is a keeper under its older name. It takes the keeper's
/// arguments, follows a served controller's worker list into its store,
/// tells its first snapshot, and its stop returns. Its owner found the
/// fleet's worker objects standing at each call.
#[tokio::test]
async fn a_follower_is_a_keeper_under_its_older_name() {
    let mut controller = Serving::start().await;
    let first = time::timeout(WAIT, register(&mut controller.control, 31013))
        .await
        .unwrap();
    let store = Arc::new(MemoryStore::new());
    let (objects, call, calls) = owner(&store);
    let follower = WorkerFollower::start(
        settings(controller.address),
        Arc::clone(&store),
        objects,
        call,
    );
    until("the first snapshot", || follower.has_first_snapshot()).await;
    assert!(calls.settled.load(Relaxed) > 0);
    assert!(store.holds(WorkerId(first.id)));

    time::timeout(WAIT, follower.stop())
        .await
        .expect("the stop returns");
    assert_eq!(calls.missed.load(Relaxed), 0, "each call found them");
    controller.stop().await;
}

/// A keeper lifts its link's veto of the breaker's kind behind a status its
/// watch lays. A served controller tells a worker ready, and a keeper whose
/// host turned the saying on follows it. The breaker of the keeper's own
/// object opens, the link says a veto of half a minute, and the controller
/// counts it. The controller then tells the worker away and back. The lay
/// of the return puts the breaker on trial, and the keeper says the lift
/// behind it: the link holds the veto no more and the controller counts
/// none, inside the veto's length.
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

    // Five failures in a row open the breaker, by the worker crate's
    // default.
    let refused = ready().expect("the row's object");
    for _ in 0..5 {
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

/// A request in flight returns to a controller that starts anew. That run
/// numbers its workers anew, so the page of the request's lease names a
/// worker it lists under no id. The keeper told its link each worker's key
/// behind the lays of its watch, and the link's page states that key
/// beside the worker. The new run restores the lease on the worker it
/// registered under the key: its `Welcome` counts one lease restored, and
/// the lease books that worker there.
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

    // A request takes its lease on the worker, and its dispatch is said.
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

    // A controller starts anew, and registers the worker under its key.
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

/// The frames of a response the test keeps open: what it sends follows the
/// response's first messages, and trailers end the response.
type Frames =
    mpsc::UnboundedSender<Result<http_body::Frame<axum::body::Bytes>, std::convert::Infallible>>;

/// A response that starts with `messages` and stays open for its sender.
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

/// The session's word that its replica does not lead and `leader` does.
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

/// A replica that leads, played by hand for a keeper's link. It welcomes
/// each session and keeps it open for the test to end, opens each decide
/// stream and answers nothing on it, and answers each watch by its turn.
struct Leading {
    address: SocketAddr,
    /// Each session's frames, as it opens.
    sessions: mpsc::UnboundedReceiver<Frames>,
    /// Each watch's resume place, and the sessions opened by then.
    watches: mpsc::UnboundedReceiver<(u64, u64, usize)>,
    _served: Served,
}

impl Leading {
    /// Serves until it is dropped. `watch` answers the watch of each turn.
    async fn start(watch: fn(usize) -> axum::response::Response) -> Self {
        Self::under(None, watch).await
    }

    /// [`Self::start`], under `tls` where one is given.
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
                    let (frames, response) = held([welcome()]);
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
                // No delay, as a server that binds its own socket sets it:
                // a small frame the test sends is not held until the one
                // before is acknowledged.
                .serve_with_incoming(TcpIncoming::from(socket).with_nodelay(Some(true))),
        );
        Self {
            address,
            sessions,
            watches,
            _served: served,
        }
    }

    /// The next watch the replica was asked: its resume place and the
    /// sessions opened by then.
    async fn watch(&mut self) -> (u64, u64, usize) {
        time::timeout(WAIT, self.watches.recv())
            .await
            .expect("a watch opens in time")
            .expect("the replica serves")
    }

    /// The frames of the next session the replica welcomed.
    async fn session(&mut self) -> Frames {
        time::timeout(WAIT, self.sessions.recv())
            .await
            .expect("a session opens in time")
            .expect("the replica serves")
    }
}

/// A watch stream that tells nothing and stays open.
fn quiet() -> axum::response::Response {
    grpc::<proto::WorkerEvent>([], "")
}

/// A session's end is the keeper's to dial again, on the link its owner
/// holds. The leader a session's last frame names is dialed at once. A
/// clean end waits, then dials the configured replica, whose own word of
/// the leader is followed. Each next session's watch goes on after the
/// place the watcher held, and the owner's link stands again.
#[tokio::test]
async fn a_keeper_redials_its_link_in_place_and_resumes_the_watch() {
    let mut leader = Leading::start(|turn| match turn {
        0 => grpc([snapshot(7, true)], ""),
        _ => quiet(),
    })
    .await;
    // The configured replica does not lead: it names the leader at each hello.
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

    // The session ends by its replica's word of a leader: that leader is
    // dialed at once, with no hello at the configured replica.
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

    // A clean end names no leader: the keeper waits, then dials as its
    // settings say.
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

/// A watch that brought the watcher to no place opens again with no wait
/// where its controller ended it by its own word to start again, whatever
/// wait the streams before it left. A second such word in a row is
/// followed behind that wait, whole, and a third behind the wait that the
/// second left: the word is followed at once one time until a stream
/// brings a place.
///
/// The clock is paused: it moves by the keeper's own waits alone, so the
/// time between two opens is the wait the keeper took between them.
#[tokio::test(start_paused = true)]
async fn a_watch_its_controller_tells_to_start_again_opens_again_at_once_one_time() {
    let mut leader = Leading::start(|turn| match turn {
        // Three streams that end with no event: the wait stands at two
        // seconds behind them.
        0..=2 => grpc::<proto::WorkerEvent>([], "0"),
        // The controller's word, three times in a row.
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

/// A watch that fails while the session stands opens again on that
/// session, behind the wait, after the place the watcher holds. The link
/// is not dialed again for it: one hello stands for the gateway's name.
#[tokio::test]
async fn a_failed_watch_opens_again_on_the_session_that_stands() {
    let mut leader = Leading::start(|turn| match turn {
        // A snapshot, then the stream's own error.
        0 => grpc([snapshot(7, true)], "14"),
        // A watch the replica refuses.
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

/// A watch that ends with no error opens again on the session that stands,
/// from the place the watcher reached. A stream that brought it to no
/// place opens again behind the wait, from the start. One that did opens
/// again after its place. A place the controller holds no more is lost,
/// and the watch starts over. A replica that names no leader is waited for
/// and dialed again, and the retry's line names the address it dials.
#[tokio::test]
async fn a_watch_that_ends_opens_again_from_the_place_it_reached() {
    let logs = CapturedLogs::start();

    time::timeout(WAIT, async {
        let mut leader = Leading::start(|turn| match turn {
            // Half a snapshot, then the stream's clean end.
            0 => grpc([snapshot(1, false)], "0"),
            // A whole snapshot, then the stream's clean end.
            1 => grpc([snapshot(2, true)], "0"),
            // The place is gone: the controller asks for a snapshot.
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
        // The configured replica names no leader at its first hello, and
        // the leader at each later one.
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

/// Two keepers state one name to a served controller. Each hello takes the
/// place of the session before it, which the controller ends in its own
/// words, and the keeper whose session ended says in its retry's warning
/// that another gateway states its name: the standing line's words first,
/// then the cause, with the name. A keeper alone under its name says no
/// such line.
#[tokio::test]
async fn two_keepers_under_one_name_say_so_in_their_retry_warning() {
    let logs = CapturedLogs::start();
    // The warnings so far that name another gateway.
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
