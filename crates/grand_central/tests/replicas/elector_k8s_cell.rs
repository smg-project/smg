//! Three processes share one Kubernetes `Lease` on the parent's HTTP stand-in.
//! A candidate can take over after observing an unchanged record for a lease duration.
//! The resource version lets only one store the next term. The old fence must close
//! before the winner leads, and the former holder's late renewal must fail.
//!
//! In the delayed and refused release tests, a pause past the lease duration can
//! allow takeover before the controller handles its stop or retries a release.
//! The stored changes alone cannot distinguish losing the lease first from failing
//! to release it. If no release was stored, stop the successor alone so only its
//! own release can clear the holder.
#![expect(
    clippy::expect_used,
    reason = "the cell's helpers run inside the test and its child processes; a failure there is the test's failure"
)]

use std::{
    env, fs,
    io::Write,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use k8s_openapi::api::coordination::v1::Lease;
use kube::{core::Status, Client, Config};
use parking_lot::Mutex;
use smg_grand_central::service::elector::{
    ElectionSettings, Elector, KubernetesLease, TickOutcome, TERM_ANNOTATION,
};

const ROLE: &str = "SMG_ELECTOR_K8S_CELL_ROLE";
const URL: &str = "SMG_ELECTOR_K8S_CELL_URL";
const LOG: &str = "SMG_ELECTOR_K8S_CELL_LOG";
const TEST: &str = "three_processes_over_one_lease_object_hand_over_once_per_term";
const NAMESPACE: &str = "policy";
const NAME: &str = "controller";
const HOLDER: &str = "a@cell:1";
const CANDIDATES: [&str; 2] = ["b@cell:2", "c@cell:3"];
const TAKE: &str = "Acquired { term: 2 }";
/// Bound waits for election events while allowing late starts to shift those events.
const BROKEN: Duration = Duration::from_secs(10);

/// Keep the timing order and use whole seconds for the duration stored in the Lease.
fn settings() -> ElectionSettings {
    let mut settings = ElectionSettings::default();
    settings.duration = Duration::from_secs(1);
    settings.renew_period = Duration::from_millis(250);
    settings.renew_deadline = Duration::from_millis(500);
    settings
}

fn wall_micros() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| u64::try_from(since.as_micros()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn deadline_micros() -> u64 {
    u64::try_from(settings().renew_deadline.as_micros()).expect("a small number")
}

// The stand-in checks the resource version under the same lock as the write.

#[derive(Default)]
struct Store {
    object: Option<Lease>,
    version: u64,
    /// Every stored change of holder or term as `holder@term`, in order.
    changes: Vec<String>,
    /// Delay storage to model a release that outlasts listener shutdown.
    release_delay: Duration,
    release_refusals: u32,
    /// When each release arrived, refused or stored.
    releases: Vec<Instant>,
    reads_stall: bool,
}

type Shared = Arc<Mutex<Store>>;

fn failure(code: StatusCode, reason: &str) -> Response {
    let body = Status::failure(reason, reason).with_code(code.as_u16());
    (code, Json(body)).into_response()
}

fn store(store: &mut Store, mut object: Lease) -> Lease {
    store.version += 1;
    object.metadata.resource_version = Some(store.version.to_string());
    let holder = object
        .spec
        .as_ref()
        .and_then(|spec| spec.holder_identity.clone())
        .unwrap_or_default();
    let term = object
        .metadata
        .annotations
        .as_ref()
        .and_then(|annotations| annotations.get(TERM_ANNOTATION).cloned())
        .unwrap_or_default();
    let change = format!("{holder}@{term}");
    if store.changes.last() != Some(&change) {
        store.changes.push(change);
    }
    store.object = Some(object.clone());
    object
}

async fn get_lease(State(shared): State<Shared>) -> Response {
    let stalls = shared.lock().reads_stall;
    if stalls {
        // The client's own timeout ends the round trip.
        std::future::pending::<()>().await;
    }
    match &shared.lock().object {
        Some(object) => Json(object.clone()).into_response(),
        None => failure(StatusCode::NOT_FOUND, "NotFound"),
    }
}

async fn create_lease(State(shared): State<Shared>, Json(object): Json<Lease>) -> Response {
    let mut guard = shared.lock();
    if guard.object.is_some() {
        return failure(StatusCode::CONFLICT, "AlreadyExists");
    }
    let stored = store(&mut guard, object);
    (StatusCode::CREATED, Json(stored)).into_response()
}

async fn replace_lease(State(shared): State<Shared>, Json(object): Json<Lease>) -> Response {
    let releasing = object
        .spec
        .as_ref()
        .is_none_or(|spec| spec.holder_identity.is_none());
    let delay = if releasing {
        let mut guard = shared.lock();
        guard.releases.push(Instant::now());
        if guard.release_refusals > 0 {
            guard.release_refusals -= 1;
            return failure(StatusCode::SERVICE_UNAVAILABLE, "ServiceUnavailable");
        }
        guard.release_delay
    } else {
        Duration::ZERO
    };
    if !delay.is_zero() {
        tokio::time::sleep(delay).await;
    }
    let mut guard = shared.lock();
    let Some(current) = &guard.object else {
        return failure(StatusCode::NOT_FOUND, "NotFound");
    };
    if object.metadata.resource_version != current.metadata.resource_version {
        return failure(StatusCode::CONFLICT, "Conflict");
    }
    let stored = store(&mut guard, object);
    Json(stored).into_response()
}

/// Returns once the stand-in is listening.
fn serve(shared: Shared) -> SocketAddr {
    let (ready, listening) = mpsc::channel();
    thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime");
        runtime.block_on(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("a port");
            ready
                .send(listener.local_addr().expect("the address"))
                .expect("the parent waits for the address");
            let leases = format!("/apis/coordination.k8s.io/v1/namespaces/{NAMESPACE}/leases");
            let router = Router::new()
                .route(&leases, post(create_lease))
                .route(
                    &format!("{leases}/{NAME}"),
                    get(get_lease).put(replace_lease),
                )
                .with_state(shared);
            axum::serve(listener, router).await.expect("the stand-in");
        });
    });
    listening.recv().expect("the address")
}

// The children.

/// Drop the elector before the runtime its client blocks on.
struct Candidate {
    elector: Elector,
    _runtime: tokio::runtime::Runtime,
}

fn candidate(url: &str, identity: &str) -> Candidate {
    let runtime = tokio::runtime::Runtime::new().expect("a runtime");
    let client = runtime.block_on(async {
        Client::try_from(Config::new(url.parse().expect("the stand-in's url"))).expect("a client")
    });
    let backend = KubernetesLease::new(client, NAMESPACE, NAME, runtime.handle().clone());
    let elector = Elector::new(Box::new(backend), identity, settings()).expect("settings");
    Candidate {
        elector,
        _runtime: runtime,
    }
}

fn log(line: &str) {
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(env::var(LOG).expect("the child's log path"))
        .expect("the log");
    writeln!(file, "{line}").expect("a log line");
}

/// The tick's instant precedes the wall reading. A fence it opens closes between
/// `before` and `before` plus the renew deadline, in wall-clock microseconds.
fn step(candidate: &mut Candidate, identity: &str) -> TickOutcome {
    let now = Instant::now();
    let before = wall_micros();
    let tick = candidate.elector.tick(now).expect("a tick");
    log(&format!("{identity} {before} {} {tick:?}", wall_micros()));
    tick
}

/// Align both candidates to quarter seconds so their takes can race at the server.
fn sleep_to_grid() {
    let period = 250_000;
    let now = wall_micros();
    let next = (now / period + 1) * period;
    thread::sleep(Duration::from_micros(next - now));
}

fn candidate_log(logs: &Path, identity: &str) -> PathBuf {
    logs.join(format!("{identity}.log"))
}

/// A fixed sleep could end before a late candidate takes the lease. The holder
/// would renew the unchanged record instead of observing a loss.
fn stall_until_taken() {
    let own = env::var(LOG).expect("the child's log path");
    let logs = Path::new(&own).parent().expect("the logs' directory");
    let stalled = Instant::now();
    while !CANDIDATES.iter().any(|identity| {
        fs::read_to_string(candidate_log(logs, identity)).is_ok_and(|log| log.contains(TAKE))
    }) {
        assert!(
            stalled.elapsed() < BROKEN,
            "no candidate took the lease within {BROKEN:?} of the holder's last renewal"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn holder(url: &str) {
    let mut holder = candidate(url, HOLDER);
    step(&mut holder, HOLDER);
    for _ in 0..2 {
        thread::sleep(settings().renew_period);
        step(&mut holder, HOLDER);
    }
    stall_until_taken();
    step(&mut holder, HOLDER);
    let released = holder.elector.release().expect("the release");
    log(&format!("{HOLDER} release {released}"));
}

fn taker(url: &str, identity: &str) {
    let mut taker = candidate(url, identity);
    let start = Instant::now();
    while start.elapsed() < BROKEN {
        sleep_to_grid();
        match step(&mut taker, identity) {
            TickOutcome::Acquired { .. } => {
                for _ in 0..2 {
                    thread::sleep(settings().renew_period);
                    step(&mut taker, identity);
                }
                return;
            }
            TickOutcome::Following { term: 2, .. } => return,
            _ => {}
        }
    }
}

// The parent.

fn spawn(url: &str, role: &str, log: &Path) -> Child {
    Command::new(env::current_exe().expect("this binary"))
        .args([TEST, "--exact", "--nocapture", "--test-threads", "1"])
        .env(ROLE, role)
        .env(URL, url)
        .env(LOG, log)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("a child")
}

fn finished(output: &Output, identity: &str) {
    assert!(
        output.status.success(),
        "{identity}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The logged ticks of one child: (wall before, wall after, the tick's text).
fn ticks(log: &Path, identity: &str) -> Vec<(u64, u64, String)> {
    fs::read_to_string(log)
        .expect("the child's log")
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix(identity)?.strip_prefix(' ')?;
            let mut words = rest.splitn(3, ' ');
            let before = words.next()?.parse().ok()?;
            let after = words.next()?.parse().ok()?;
            Some((before, after, words.next()?.to_string()))
        })
        .collect()
}

#[test]
fn three_processes_over_one_lease_object_hand_over_once_per_term() {
    if let Ok(role) = env::var(ROLE) {
        let url = env::var(URL).expect("the stand-in's url");
        if role == "holder" {
            holder(&url);
        } else {
            taker(&url, &role);
        }
        return;
    }

    let shared = Shared::default();
    let url = format!("http://{}", serve(Arc::clone(&shared)));
    let logs = tempfile::tempdir().expect("a directory for the logs");
    let holder_log = logs.path().join("holder.log");
    let holder = spawn(&url, "holder", &holder_log);
    // Both candidates must first see a held record.
    let created = Instant::now();
    while shared.lock().object.is_none() {
        assert!(created.elapsed() < BROKEN, "no take within {BROKEN:?}");
        thread::sleep(Duration::from_millis(5));
    }
    let candidate_logs = CANDIDATES.map(|identity| candidate_log(logs.path(), identity));
    let candidates = [0, 1].map(|i| spawn(&url, CANDIDATES[i], &candidate_logs[i]));
    finished(
        &holder.wait_with_output().expect("the holder's exit"),
        HOLDER,
    );
    for (child, identity) in candidates.into_iter().zip(CANDIDATES) {
        finished(
            &child.wait_with_output().expect("a candidate's exit"),
            identity,
        );
    }

    let holder_ticks = ticks(&holder_log, HOLDER);
    assert!(
        holder_ticks[0].2.starts_with("Acquired { term: 1 }"),
        "{holder_ticks:?}"
    );
    let last_renewal = holder_ticks
        .iter()
        .filter(|(_, _, tick)| tick.starts_with("Renewed { term: 1 }"))
        .map(|(before, _, _)| *before)
        .max()
        .expect("two renewals");
    let lost = holder_ticks
        .iter()
        .find(|(_, _, tick)| tick.starts_with("Lost { term: 1"))
        .expect("the stalled holder wakes to a moved record");

    let mut takes = Vec::new();
    let mut follows = Vec::new();
    for (identity, log) in CANDIDATES.iter().zip(&candidate_logs) {
        for (before, _, tick) in ticks(log, identity) {
            if tick.starts_with(TAKE) {
                takes.push((*identity, before));
            } else if tick.starts_with("Following") && tick.contains("term: 2") {
                follows.push((*identity, before));
            }
        }
    }
    assert_eq!(takes.len(), 1, "one take at term 2: {takes:?}");
    assert_eq!(follows.len(), 1, "the other follows: {follows:?}");
    assert_ne!(takes[0].0, follows[0].0);
    let (winner, taken_before) = takes[0];
    assert!(
        taken_before > last_renewal + deadline_micros(),
        "the holder's fence closed by {} and the take ran after {taken_before}",
        last_renewal + deadline_micros()
    );
    assert!(
        lost.2.contains(&format!("holder: \"{winner}\"")),
        "the holder lost to the winner: {}",
        lost.2
    );
    assert_eq!(
        shared.lock().changes,
        vec![format!("{HOLDER}@1"), format!("{winner}@2")],
        "one holder per term, the loser's take never stored"
    );
}

#[test]
fn lease_transitions_count_acquisitions_even_when_terms_jump() {
    let shared = Shared::default();
    let url = format!("http://{}", serve(Arc::clone(&shared)));
    let check = |term: u64, transitions| {
        let stored = shared.lock();
        let object = stored.object.as_ref().expect("a Lease");
        let annotations = object.metadata.annotations.as_ref().expect("annotations");
        assert_eq!(annotations.get(TERM_ANNOTATION), Some(&term.to_string()));
        assert_eq!(
            object.spec.as_ref().expect("a spec").lease_transitions,
            Some(transitions),
            "term {term}"
        );
    };
    let mut replica = candidate(&url, HOLDER);
    let elector = &mut replica.elector;
    let mut now = Instant::now() + Duration::from_secs(60);
    assert!(!elector.step_down(Some(99_999), now).expect("initial floor"));
    for (term, floor, transitions) in [
        (100_000, 186_399, 0),
        (186_400, 186_401, 1),
        (186_402, 186_403, 2),
    ] {
        assert_eq!(
            elector.tick(now).expect("take"),
            TickOutcome::Acquired { term }
        );
        check(term, transitions);
        now += settings().renew_deadline;
        assert_eq!(
            elector.tick(now).expect("renew"),
            TickOutcome::Renewed { term }
        );
        check(term, transitions);
        assert!(elector.step_down(Some(floor), now).expect("release"));
        check(floor, transitions);
        now += settings().duration;
    }
}

// The binary over the stand-in.

#[cfg(feature = "controller")]
#[expect(
    dead_code,
    reason = "this binary starts replicas over the Lease object alone; the lease file's case reads the rest"
)]
#[path = "../common/replicas.rs"]
mod replicas;

/// As in a pod, the client configuration supplies the namespace. No flag names it.
#[cfg(feature = "controller")]
fn client_configuration(kubeconfig: &Path, url: &str) {
    fs::write(
        kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\ncurrent-context: stand-in\n\
             clusters:\n- name: stand-in\n  cluster:\n    server: {url}\n\
             contexts:\n- name: stand-in\n  context:\n    cluster: stand-in\n    user: stand-in\n    namespace: {NAMESPACE}\n\
             users:\n- name: stand-in\n  user: {{}}\n"
        ),
    )
    .expect("the client configuration");
}

#[cfg(feature = "controller")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_binary_leads_a_term_ahead_of_its_clock_at_once() {
    use replicas::{Lease as Place, Replica};
    use smg_grand_central::service::elector::TERM_CEILING;

    let shared = Shared::default();
    let mut released = Lease::default();
    released.metadata.name = Some(NAME.to_owned());
    released.metadata.namespace = Some(NAMESPACE.to_owned());
    let term = TERM_CEILING - 1;
    released.metadata.annotations =
        Some([(TERM_ANNOTATION.to_owned(), (term - 1).to_string())].into());
    store(&mut shared.lock(), released);
    let dir = tempfile::tempdir().expect("a temp dir");
    let kubeconfig = dir.path().join("kubeconfig");
    let url = format!("http://{}", serve(Arc::clone(&shared)));
    client_configuration(&kubeconfig, &url);
    let place = Place::Object {
        name: NAME,
        kubeconfig: &kubeconfig,
    };
    let mut replica = Replica::start("replica-a", place, settings(), 0).expect("a replica");
    assert!(
        replica.logs(|_| shared.lock().version >= 3).await,
        "expected a take and renewal after the release\n{}",
        replica.log()
    );
    let leader = replica.leader().await.expect("Leader answered");
    assert_eq!(leader.term, term);
    assert!(leader.is_leader, "{leader:?}");
    assert_eq!(replica.hello("gateway-a").await, Ok(term));
    replica.terminate().expect("SIGTERM");
    assert!(replica.exited().expect("the replica exits").success());
}

#[cfg(feature = "controller")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_future_gateway_floor_leaves_the_kubernetes_leader_serving() {
    use replicas::{Lease as Place, Record, Replica};

    let shared = Shared::default();
    let url = format!("http://{}", serve(Arc::clone(&shared)));
    let dir = tempfile::tempdir().expect("a temp dir");
    let kubeconfig = dir.path().join("kubeconfig");
    client_configuration(&kubeconfig, &url);
    let place = Place::Object {
        name: NAME,
        kubeconfig: &kubeconfig,
    };
    let start = |id| Replica::start(id, place, ElectionSettings::default(), 0).expect("a replica");
    let mut replicas = [start("replica-a"), start("replica-b")];
    let mut record = Record::default();
    let (leader, term) = record.agreed(&mut replicas).await.expect("one leader");
    let current = &replicas[leader];
    assert_eq!(
        current.hello_under("gateway-a", term + 65_536).await,
        Err("FailedPrecondition".to_owned())
    );
    // A renewal may already be in flight when the refusal arrives.
    let version = shared.lock().version;
    assert!(current.logs(|_| shared.lock().version >= version + 2).await);
    assert!(shared.lock().releases.is_empty());
    assert_eq!(current.hello_under("gateway-b", term).await, Ok(term));
    assert_eq!(record.agreed(&mut replicas).await, Ok((leader, term)));
    record.check().expect("one leader per term");
}

/// If it still holds the Lease, the leader awaits delayed release even after listeners close.
#[cfg(feature = "controller")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_binaries_elect_over_the_lease_object_and_hand_over_at_a_stop() {
    use replicas::{Lease as Place, Record, Replica, ROOM};

    let shared = Shared::default();
    let url = format!("http://{}", serve(Arc::clone(&shared)));
    let dir = tempfile::tempdir().expect("a temp dir");
    let kubeconfig = dir.path().join("kubeconfig");
    client_configuration(&kubeconfig, &url);
    let place = Place::Object {
        name: NAME,
        kubeconfig: &kubeconfig,
    };
    shared.lock().release_delay = settings().renew_deadline / 2;
    let start = |id: &str| Replica::start(id, place, settings(), 0).expect("the replica starts");
    let mut replicas = vec![start("replica-a"), start("replica-b")];
    let mut record = Record::default();

    let (leader, term) = record
        .agreed(&mut replicas)
        .await
        .expect("the replicas agree on a leader");
    let first = replicas[leader].identity();
    let holder = shared
        .lock()
        .object
        .as_ref()
        .and_then(|object| object.spec.as_ref())
        .and_then(|spec| spec.holder_identity.clone());
    assert_eq!(holder.as_deref(), Some(first.as_str()));

    let mut stopped = replicas.remove(leader);
    stopped.terminate().expect("SIGTERM");
    let within = settings().duration + settings().renew_period + ROOM;
    let successor = record
        .promoted(&mut replicas, term, within)
        .await
        .expect("the other replica takes the lease");
    assert!(stopped
        .exited()
        .expect("the stopped leader exits")
        .success());
    assert_eq!(successor.replica, replicas[0].id);

    let second = replicas[0].identity();
    let taken = format!("{second}@{}", successor.info.term);
    let changes = shared.lock().changes.clone();
    if changes.ends_with(&[format!("{first}@{term}"), format!("@{term}"), taken.clone()]) {
        // No refusal is planned. A host delay can put the reply past the client's deadline
        // even after storage. A retry that finds a new holder logs no successful release.
        assert!(
            stopped.logged("the lease is released") || stopped.logged("the release failed"),
            "a stored release the leader's log does not tell:\n{}",
            stopped.log()
        );
    } else {
        assert!(
            changes.ends_with(&[format!("{first}@{term}"), taken]),
            "the object's changes: {changes:?}"
        );
        assert!(
            !stopped.logged("the lease is released"),
            "the leader logged a release the stand-in never stored:\n{}",
            stopped.log()
        );
        let (alone, term) = record
            .agreed(&mut replicas)
            .await
            .expect("the replica left leads");
        let mut stopped = replicas.remove(alone);
        stopped.terminate().expect("SIGTERM");
        assert!(stopped
            .exited()
            .expect("the stopped leader exits")
            .success());
        let changes = shared.lock().changes.clone();
        assert!(
            stopped.logged("the lease is released")
                && changes.ends_with(&[format!("{second}@{term}"), format!("@{term}")]),
            "a leader stopped alone releases the object: {changes:?}\n{}",
            stopped.log()
        );
    }
    record.check().expect("the election's promise holds");
}

/// Only a witnessed delay of at least one renew period permits retrying a `Late` failure.
/// The final attempt stands regardless of delay.
#[cfg(feature = "controller")]
const TRIES: u32 = 3;

/// A missing success log for a stored release can mean the reply missed the leader's deadline.
#[cfg(feature = "controller")]
struct Late(String);

/// Unwind with `Late` without invoking the panic hook so the test can report the failure.
#[cfg(feature = "controller")]
macro_rules! bound {
    ($met:expr, $($said:tt)+) => {
        if !$met {
            let said = format!("{}:{}: {}", file!(), line!(), format_args!($($said)+));
            std::panic::resume_unwind(Box::new(Late(said)));
        }
    };
}

/// A host pause affecting the whole process also delays this thread and the stand-in.
#[cfg(feature = "controller")]
struct Witness {
    end: mpsc::Sender<()>,
    naps: thread::JoinHandle<Duration>,
}

#[cfg(feature = "controller")]
impl Witness {
    fn start() -> Self {
        let (end, ended) = mpsc::channel();
        // Cover thread startup and leave no gaps between naps.
        let mut began = Instant::now();
        let naps = thread::spawn(move || {
            let nap = Duration::from_millis(5);
            let mut longest = Duration::ZERO;
            loop {
                let over = ended.recv_timeout(nap) != Err(mpsc::RecvTimeoutError::Timeout);
                let woke = Instant::now();
                // Count the final nap too. The test may end before the witness wakes.
                longest = longest.max(woke.duration_since(began).saturating_sub(nap));
                if over {
                    return longest;
                }
                began = woke;
            }
        });
        Self { end, naps }
    }

    fn held(self) -> Duration {
        drop(self.end);
        self.naps.join().expect("the witness returns")
    }
}

#[cfg(feature = "controller")]
#[test]
fn a_refused_release_is_written_again_a_renew_period_later() {
    // The renew period the try runs at, read without a second timings line.
    let room = replicas::timings(settings(), &mut std::io::sink()).renew_period;
    for tried in 1..=TRIES {
        let witness = Witness::start();
        let mut record = replicas::Record::default();
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .expect("a runtime")
                .block_on(a_refused_release(&mut record));
        }));
        let held = witness.held();
        record.check().expect("the election's promise holds");
        let Err(failure) = failed else {
            return;
        };
        let late = match failure.downcast::<Late>() {
            Ok(late) => late,
            Err(failure) => std::panic::resume_unwind(failure),
        };
        assert!(held >= room && tried < TRIES, "{}", late.0);
        writeln!(
            std::io::stdout(),
            "a refused release: made again in this run: the host held the stand-in {held:?}: {}",
            late.0
        )
        .expect("stdout");
    }
}

/// Check the election after every attempt, including retries. `SMG_REPLICAS_TIMINGS_MS`
/// overrides `settings`. A timing row needs a stored release and a successor to time.
#[cfg(feature = "controller")]
async fn a_refused_release(record: &mut replicas::Record) {
    use replicas::{Lease as Place, Replica, ROOM};

    let mut out = std::io::stdout();
    let settings = replicas::timings(settings(), &mut out);
    let shared = Shared::default();
    let url = format!("http://{}", serve(Arc::clone(&shared)));
    let dir = tempfile::tempdir().expect("a temp dir");
    let kubeconfig = dir.path().join("kubeconfig");
    client_configuration(&kubeconfig, &url);
    let place = Place::Object {
        name: NAME,
        kubeconfig: &kubeconfig,
    };
    shared.lock().release_refusals = 1;
    let start = |id: &str| Replica::start(id, place, settings, 0).expect("the replica starts");
    let mut replicas = vec![start("replica-a"), start("replica-b")];
    // The first release starts after the signal. Its retry must wait a renew period
    // from that start. A pause can only delay it, so check this floor before any
    // failure that could trigger a retry.
    let floor = |earlier: usize, signalled: Instant| {
        let releases = shared.lock().releases[earlier..].to_vec();
        if let Some(second) = releases.get(1) {
            let again = second.duration_since(signalled);
            assert!(
                again >= settings.renew_period,
                "the second release came {again:?} after the signal"
            );
        }
    };
    let refused_then_stored = |stopped: &Replica, earlier: usize| {
        assert!(
            stopped.logged("the release failed"),
            "the stand-in refused the first release:\n{}",
            stopped.log()
        );
        let releases = shared.lock().releases[earlier..].len();
        assert_eq!(releases, 2, "one refused, one stored");
    };
    let (leader, term) = record
        .agreed(&mut replicas)
        .await
        .expect("the replicas agree on a leader");
    let first = replicas[leader].identity();

    let mut stopped = replicas.remove(leader);
    let signalled = Instant::now();
    stopped.terminate().expect("SIGTERM");
    let within = settings.duration + settings.renew_period + ROOM;
    let successor = record
        .promoted(&mut replicas, term, within)
        .await
        .expect("the other replica takes the lease");
    assert!(stopped
        .exited()
        .expect("the stopped leader exits")
        .success());
    let second = replicas[0].identity();
    let taken = format!("{second}@{}", successor.info.term);
    let changes = shared.lock().changes.clone();
    if changes.ends_with(&[format!("{first}@{term}"), format!("@{term}"), taken.clone()]) {
        floor(0, signalled);
        bound!(
            stopped.logged("the lease is released"),
            "a stored release the leader never logged:\n{}",
            stopped.log()
        );
        refused_then_stored(&stopped, 0);

        // The successor may answer as leader before logging the take.
        assert!(
            replicas[0]
                .logs(|successor| successor.logged("leading"))
                .await,
            "the successor logged no take:\n{}",
            replicas[0].log()
        );
        let stamp = |replica: &Replica, message: &str| {
            replica
                .logged_at_micros(message)
                .expect("the line is in the log")
        };
        let signal = stamp(&stopped, "SIGTERM received");
        writeln!(
            out,
            "REFUSED_RELEASE signal_to_release_ms={} signal_to_take_ms={}",
            stamp(&stopped, "the lease is released").saturating_sub(signal) / 1000,
            stamp(&replicas[0], "leading").saturating_sub(signal) / 1000
        )
        .expect("stdout");
    } else {
        assert!(
            changes.ends_with(&[format!("{first}@{term}"), taken]),
            "the object's changes: {changes:?}"
        );
        assert!(
            !stopped.logged("the lease is released"),
            "the leader logged a release the stand-in never stored:\n{}",
            stopped.log()
        );
        let (alone, term) = record
            .agreed(&mut replicas)
            .await
            .expect("the replica left leads");
        let mut stopped = replicas.remove(alone);
        let earlier = {
            let mut store = shared.lock();
            store.release_refusals = 1;
            store.releases.len()
        };
        let signalled = Instant::now();
        stopped.terminate().expect("SIGTERM");
        assert!(stopped
            .exited()
            .expect("the stopped leader exits")
            .success());
        let changes = shared.lock().changes.clone();
        assert!(
            stopped.logged("the lease is released")
                && changes.ends_with(&[format!("{second}@{term}"), format!("@{term}")]),
            "a leader stopped alone releases the object: {changes:?}\n{}",
            stopped.log()
        );
        floor(earlier, signalled);
        refused_then_stored(&stopped, earlier);
    }
}

/// Outlast the test's wait so a release deferred until after settling would miss it.
#[cfg(feature = "controller")]
const LONG_SETTLE_SECS: u64 = 2 * replicas::ROOM.as_secs();

/// After release, `Leader` must still answer with `is_leader` false during the settle window.
#[cfg(feature = "controller")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stopped_leader_releases_while_its_listeners_still_answer() {
    use replicas::{Lease as Place, Record, Replica, ROOM};

    let shared = Shared::default();
    let url = format!("http://{}", serve(Arc::clone(&shared)));
    let dir = tempfile::tempdir().expect("a temp dir");
    let kubeconfig = dir.path().join("kubeconfig");
    client_configuration(&kubeconfig, &url);
    let place = Place::Object {
        name: NAME,
        kubeconfig: &kubeconfig,
    };
    let mut lone = [
        Replica::start("replica-a", place, settings(), LONG_SETTLE_SECS)
            .expect("the replica starts"),
    ];
    let mut record = Record::default();
    record
        .agreed(&mut lone)
        .await
        .expect("the lone replica leads");

    lone[0].terminate().expect("SIGTERM");
    let signalled = Instant::now();
    let released = || {
        let last = shared.lock().changes.last().cloned();
        last.is_some_and(|change| change.starts_with('@'))
    };
    while !released() {
        assert!(
            signalled.elapsed() < ROOM,
            "no release was stored in {ROOM:?} of the signal:\n{}",
            lone[0].log()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let answer = loop {
        if let Some(answer) = record.sample(&mut lone).await.pop() {
            break answer;
        }
        assert!(
            signalled.elapsed() < ROOM,
            "the stopped leader answers through its settle window:\n{}",
            lone[0].log()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert!(
        !answer.info.is_leader,
        "the stopped leader answers as a replica that does not lead: {answer:?}"
    );
    record.check().expect("the election's promise holds");
}

/// The line a failed election step logs, once a streak.
#[cfg(feature = "controller")]
const FAILED_STEP: &str =
    "an election step failed; the fence closes at the renew deadline unless a later step lands";

/// The renew deadline limits the read timeout. Client defaults could stall election for minutes.
#[cfg(feature = "controller")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_look_the_lease_store_never_answers_fails_at_the_renew_deadline() {
    use replicas::{Lease as Place, Replica, ROOM};

    let shared = Shared::default();
    shared.lock().reads_stall = true;
    let url = format!("http://{}", serve(Arc::clone(&shared)));
    let dir = tempfile::tempdir().expect("a temp dir");
    let kubeconfig = dir.path().join("kubeconfig");
    client_configuration(&kubeconfig, &url);
    let place = Place::Object {
        name: NAME,
        kubeconfig: &kubeconfig,
    };
    let replica = Replica::start("replica-a", place, settings(), 0).expect("the replica starts");
    let within = settings().renew_deadline + ROOM;
    let started = Instant::now();
    while !replica.logged(FAILED_STEP) {
        assert!(
            started.elapsed() < within,
            "no look failed in {within:?}:\n{}",
            replica.log()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}
