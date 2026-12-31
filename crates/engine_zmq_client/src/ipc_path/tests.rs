use std::{
    fmt::{Debug, Write},
    mem,
    os::unix::{
        fs::{symlink, PermissionsExt},
        net::UnixStream,
    },
    pin::pin,
    process::Command,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Barrier, Mutex, RwLock,
    },
    thread,
    time::Duration,
};

use futures::FutureExt;
use tokio::task::yield_now;
use tracing::{
    field::{Field, Visit},
    span, Event, Metadata, Subscriber,
};
use zeromq::{PullSocket, RouterSocket};

use super::*;
use crate::{
    connect_handshake,
    mock_engine::{connect_to_frontend, default_ready_response, IpcNamespace, MockEngine},
    transport::ConnectedTransport,
    EngineCoreClient, EngineId,
};

/// Prevents a parallel `Command::new` `fork()` from briefly inheriting a `UnixListener` fd before
/// `execve()` closes `O_CLOEXEC` descriptors while a test immediately expects `ECONNREFUSED`.
static FORK_GATE: RwLock<()> = RwLock::new(());

struct RestoreMode(PathBuf);

impl Drop for RestoreMode {
    fn drop(&mut self) {
        let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o700));
    }
}

fn chmod(path: &Path, mode: u32) -> RestoreMode {
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    RestoreMode(path.to_path_buf())
}

fn uid_of(path: &Path) -> u32 {
    fs::symlink_metadata(path).unwrap().uid()
}

fn live_sides(near: &Path, range: std::ops::Range<usize>) -> Vec<UnixListener> {
    range
        .map(|d| UnixListener::bind(near.join(format!("{OWN_NAME}{d:x}"))).unwrap())
        .collect()
}

async fn poll_once<F: Future>(mut fut: std::pin::Pin<&mut F>) -> std::task::Poll<F::Output> {
    std::future::poll_fn(|cx| std::task::Poll::Ready(fut.as_mut().poll(cx))).await
}

async fn lock_refused_immediately(path: &Path) -> Error {
    let mut pauses = 0;
    let err = lock(path, || {
        pauses += 1;
        async {}
    })
    .await
    .err()
    .unwrap();
    assert_eq!(pauses, 0);
    err
}

fn rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

fn rand_seed() -> u64 {
    RandomState::new().hash_one(std::process::id())
}

fn deny_read(_: &Path) -> Result<Box<dyn Iterator<Item = Result<PathBuf>>>> {
    Err(ErrorKind::PermissionDenied.into())
}

fn dead_socket(path: &Path) {
    let _guard = FORK_GATE.read().unwrap();
    drop(UnixListener::bind(path).unwrap());
}

fn dead_pair(side: &Path, public: &Path) {
    let _guard = FORK_GATE.read().unwrap();
    let listener = UnixListener::bind(side).unwrap();
    fs::hard_link(side, public).unwrap();
    drop(listener);
}

fn dead_pairs_16(near: &Path) {
    for digit in 0..16_usize {
        dead_pair(
            &near.join(format!("{OWN_NAME}{digit:x}")),
            &near.join(format!("{digit:x}.sock")),
        );
    }
}

fn side_name(path: &Path) -> Result<PathBuf> {
    side_names(path, rand_seed())()
}

async fn wait_until(mut cond: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !cond() {
            thread::yield_now();
            yield_now().await;
        }
    })
    .await
    .expect("timed out waiting for condition");
}

impl IpcPath {
    fn side(&self) -> &Path {
        self.1.as_deref().expect("side still owned by IpcPath")
    }

    fn file(&self) -> FileId {
        self.2
    }
}

async fn listen(path: &Path) -> Result<Bound> {
    listen_beside(side_names(path, rand_seed()), path).await
}

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|file| file.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

fn visible_and_sides(dir: &Path) -> (Vec<String>, usize) {
    let mut visible = Vec::new();
    let mut sides = 0;
    for name in names(dir) {
        if name.starts_with(OWN_NAME) {
            sides += 1;
        } else {
            visible.push(name);
        }
    }
    (visible, sides)
}

fn longest_path(dir: &Path, name: &str) -> PathBuf {
    let filled = |fill: usize| dir.join("d".repeat(fill)).join(name);
    let fits = |path: &PathBuf| SocketAddr::from_pathname(path).is_ok();
    let path = (1..200).map(filled).take_while(fits).last().unwrap();
    fs::create_dir(path.parent().unwrap()).unwrap();
    path
}

fn leads_to(path: &Path, listener: &UnixListener) -> bool {
    listener.set_nonblocking(true).unwrap();
    let dialed = UnixStream::connect(path);
    dialed.is_ok() && listener.accept().is_ok()
}

fn answers(path: &Path) -> bool {
    UnixStream::connect(path).is_ok()
}

struct Log(Arc<Mutex<Vec<String>>>);

impl Subscriber for Log {
    fn register_callsite(&self, _: &'static Metadata<'static>) -> tracing::subscriber::Interest {
        tracing::subscriber::Interest::sometimes()
    }
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.target() == "engine_zmq_client::ipc_path"
    }
    fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }
    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut fields = Fields(event.metadata().level().to_string());
        event.record(&mut fields);
        self.0.lock().unwrap().push(fields.0);
    }
    fn enter(&self, _: &span::Id) {}
    fn exit(&self, _: &span::Id) {}
}

struct Fields(String);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        write!(self.0, " {}={value:?}", field.name()).unwrap();
    }
}

fn logged_val<T>(run: impl FnOnce() -> T) -> (T, Vec<String>) {
    // Keep one persistent Dispatch registered so tracing-core never takes its single-dispatcher
    // fast path (`has_just_one`) and caches `Interest::never()` from an unsubscribed worker thread.
    static PIN: std::sync::OnceLock<[tracing::Dispatch; 2]> = std::sync::OnceLock::new();
    PIN.get_or_init(|| std::array::from_fn(|_| tracing::Dispatch::new(Log(Arc::default()))));
    let lines = Arc::new(Mutex::new(Vec::new()));
    let val = tracing::subscriber::with_default(Log(Arc::clone(&lines)), run);
    let out = mem::take(&mut *lines.lock().unwrap());
    (val, out)
}

fn logged(run: impl FnOnce()) -> Vec<String> {
    logged_val(run).1
}

#[track_caller]
fn assert_one_warning(lines: &[String], of: &[&str]) {
    assert_eq!(lines.len(), 1, "{lines:?}");
    for part in ["WARN"].iter().chain(of) {
        assert!(lines[0].contains(part), "no {part:?} in {lines:?}");
    }
}

#[tokio::test]
async fn an_earlier_sockets_unlink_leaves_the_path_a_later_socket_bound() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (mut first, mut second) = (PullSocket::new(), PullSocket::new());

    let first_closing = attach(&mut first, &path).await.unwrap();
    fs::remove_file(&path).unwrap();
    let second_closing = attach(&mut second, &path).await.unwrap();
    drop(first);
    first_closing.await;
    assert!(answers(&path), "the later socket's path is gone");
    assert_eq!(visible_and_sides(dir.path()), (vec!["in.sock".into()], 1));

    drop(second);
    second_closing.await;
    assert!(names(dir.path()).is_empty());
}

#[tokio::test]
async fn a_path_lasts_until_the_last_part_of_its_socket_is_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let mut socket = RouterSocket::new();
    let mut closing = pin!(attach(&mut socket, &path).await.unwrap());
    let (send, recv) = socket.split();
    drop(recv);
    settle().await;
    assert!(closing.as_mut().now_or_never().is_none());
    assert!(answers(&path));
    drop(send);
    closing.await;
    assert!(names(dir.path()).is_empty());
}

#[test]
fn a_runtime_that_stops_takes_its_paths_along() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    {
        let _gate = FORK_GATE.read().unwrap();
        let runtime = rt();
        let mut socket = PullSocket::new();
        runtime.block_on(bind(&mut socket, &path)).unwrap();
        assert!(answers(&path));
        drop(runtime);
        assert!(
            !path.exists(),
            "public path must be removed on runtime drop"
        );
        let (visible, sides) = visible_and_sides(dir.path());
        assert!(visible.is_empty());
        assert!(sides <= 1, "at most one dead side may remain: {sides}");
        if sides == 1 {
            assert!(!answers(&dir.path().join(&names(dir.path())[0])));
        }
    }

    SWEEPS.lock().remove(dir.path());
    rt().block_on(async {
        let mut next = PullSocket::new();
        let closing = attach(&mut next, &path).await.unwrap();
        assert!(answers(&path));
        wait_until(|| visible_and_sides(dir.path()) == (vec!["in.sock".into()], 1)).await;
        drop(next);
        closing.await;
    });
    assert!(names(dir.path()).is_empty());
}

struct Connected {
    transport: ConnectedTransport,
    input: PathBuf,
    output: PathBuf,
    _engine: MockEngine,
    _ns: IpcNamespace,
}

async fn connected() -> Connected {
    let ns = IpcNamespace::new().unwrap();
    let [hs, inp, out] = [
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    ];
    let (transport, engine) = tokio::join!(
        connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10)),
        connect_to_frontend(
            &hs,
            EngineId::from_engine_index(0),
            default_ready_response()
        ),
    );
    let path = |a: &str| PathBuf::from(a.strip_prefix("ipc://").unwrap());
    let c = Connected {
        transport: transport.unwrap(),
        input: path(&inp),
        output: path(&out),
        _engine: engine.unwrap(),
        _ns: ns,
    };
    settle().await;
    assert!(!path(&hs).exists());
    c
}

async fn yield_n(n: usize) {
    for _ in 0..n {
        yield_now().await;
    }
}

async fn settle() {
    yield_n(100).await;
}

#[tokio::test]
async fn a_transports_path_stays_with_the_field_that_is_moved_out_of_it() {
    let c = connected().await;
    let ConnectedTransport {
        input_send,
        input_recv,
        output_socket,
        ..
    } = c.transport;
    let there = || [&c.input, &c.output].map(|p| answers(p));
    drop(input_send);
    settle().await;
    assert_eq!(there(), [true, true]);
    drop(input_recv);
    settle().await;
    assert_eq!(there(), [false, true]);
    drop(output_socket);
    settle().await;
    assert_eq!(there(), [false, false]);
    assert!(!c.input.exists() && !c.output.exists());
}

#[tokio::test]
async fn a_clients_paths_lead_to_its_sockets_until_it_is_dropped() {
    let connected = connected().await;
    let client = EngineCoreClient::new(connected.transport);
    settle().await;
    assert!(answers(&connected.input) && answers(&connected.output));
    drop(client);
    settle().await;
    assert!(!connected.input.exists() && !connected.output.exists());
}

#[tokio::test]
async fn a_path_and_its_side_name_share_one_socket_and_go_with_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (listener, held) = listen(&path).await.unwrap();
    assert_eq!(visible_and_sides(dir.path()), (vec!["in.sock".into()], 1));
    assert_eq!(fs::symlink_metadata(&path).unwrap().nlink(), 2);
    assert_eq!(file_at(&path).unwrap(), file_at(held.side()).unwrap());
    assert!(leads_to(&path, &listener));
    assert!(logged(|| drop(held)).is_empty());
    assert!(names(dir.path()).is_empty());
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn bound_ipc_sockets_carry_the_sticky_bit_for_tmpfiles() {
    assert_eq!(sticky_mode(0o755), 0o1755);
    assert_eq!(sticky_mode(0o1700), 0o1700);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (listener, held) = listen(&path).await.unwrap();
    assert_eq!(fs::symlink_metadata(&path).unwrap().mode() & 0o1000, 0o1000);
    assert_eq!(
        fs::symlink_metadata(held.side()).unwrap().mode() & 0o1000,
        0o1000
    );
    assert!(leads_to(&path, &listener));
}

#[tokio::test]
async fn a_path_that_exists_is_refused_and_left_as_it_was() {
    for kind in ["live", "stale", "file", "link to live", "dangling link"] {
        let dir = tempfile::tempdir().unwrap();
        let (path, target) = (dir.path().join(kind), dir.path().join("target"));
        if kind.contains("link") {
            symlink(&target, &path).unwrap();
        }
        let live = match kind {
            "live" => Some(UnixListener::bind(&path).unwrap()),
            "link to live" => Some(UnixListener::bind(&target).unwrap()),
            "stale" => {
                drop(UnixListener::bind(&path).unwrap());
                None
            }
            "file" => {
                fs::write(&path, b"kept").unwrap();
                None
            }
            _ => None,
        };
        let before = (names(dir.path()), file_at(&path).unwrap());

        let refused = listen(&path).await.err().expect(kind);
        assert_eq!(refused.kind(), ErrorKind::AddrInUse, "{kind}");
        let after = (names(dir.path()), file_at(&path).unwrap());
        assert_eq!(after, before, "{kind}");
        assert!(live.is_none_or(|live| leads_to(&path, &live)), "{kind}");
    }
}

async fn closing_beside(side: &Path, path: &Path) -> impl Future<Output = ()> {
    let (listener, mut held) = listen_beside(|| Ok(side.to_path_buf()), path)
        .await
        .unwrap();
    let mut listening = PullSocket::new();
    listening.bind_listener(listener).await.unwrap();
    held.1 = None;
    close(held, listening)
}

#[tokio::test]
async fn no_path_can_be_a_side_name_that_zeromq_still_unlinks() {
    let dir = tempfile::tempdir().unwrap();
    let [side, one, other, other_side] =
        [".smg-a", "one", "other", ".smg-b"].map(|name| dir.path().join(name));
    let closing = closing_beside(&side, &one).await;

    let refused = listen(&side).await.err().unwrap();
    assert_eq!(refused.kind(), ErrorKind::InvalidInput);
    assert!(refused.to_string().contains(OWN_NAME), "{refused}");
    assert_eq!(
        listen(Path::new("/")).await.err().unwrap().kind(),
        ErrorKind::InvalidInput
    );

    let (bound, taken) = listen_with(&[side.clone(), other_side.clone()], &other).await;
    assert_eq!(taken, 2);
    let (second, _other) = bound.unwrap();
    closing.await;
    assert!(leads_to(&other, &second));
    assert_eq!(names(dir.path()), [".smg-b", "other"]);
}

/// Keeps colliding sockets live past `MAX_WAITS` turns to prove neither bind nor close steals one.
#[tokio::test]
async fn a_live_collision_beyond_the_wait_bound_leaves_the_other_socket_and_never_publishes_it() {
    let dir = tempfile::tempdir().unwrap();
    let [side_a, side_b, side_c, one, other] =
        [".smg-a", ".smg-b", ".smg-c", "one", "other"].map(|name| dir.path().join(name));

    let unrelated = UnixListener::bind(&side_b).unwrap();
    unrelated.set_nonblocking(true).unwrap();
    let closing_one = closing_beside(&side_a, &one).await;

    let (bound, taken) =
        listen_with(&[side_a.clone(), side_b.clone(), side_c.clone()], &other).await;
    assert_eq!(taken, 3);
    let (second, mut held_two) = bound.unwrap();
    assert_eq!(
        unrelated.accept().unwrap_err().kind(),
        ErrorKind::WouldBlock,
        "probing live side_b must not wake or enqueue on accept()"
    );
    assert!(leads_to(&other, &second));
    assert!(leads_to(&side_b, &unrelated));
    yield_n(MAX_WAITS * 2).await;
    let mut listening_two = PullSocket::new();
    listening_two.bind_listener(second).await.unwrap();
    held_two.1 = None;
    closing_one.await;
    assert!(!one.exists() && !side_a.exists());
    assert!(answers(&other) && side_c.exists());
    assert!(leads_to(&side_b, &unrelated));

    close(held_two, listening_two).await;
    assert!(!other.exists() && !side_c.exists());
    assert!(leads_to(&side_b, &unrelated));
    assert_eq!(names(dir.path()), [".smg-b"]);
}

#[tokio::test]
async fn a_close_waits_for_zeromq_to_unlink_the_side_name() {
    let dir = tempfile::tempdir().unwrap();
    let [side, path] = [".smg-a", "in.sock"].map(|name| dir.path().join(name));
    closing_beside(&side, &path).await.await;
    assert!(names(dir.path()).is_empty());

    let later = UnixListener::bind(&side).unwrap();
    settle().await;
    assert!(leads_to(&side, &later), "zeromq unlinked after close");
}

async fn listen_with(sides: &[PathBuf], path: &Path) -> (Result<Bound>, usize) {
    let mut taken = 0;
    let side_name = || {
        taken += 1;
        Ok(sides[taken - 1].clone())
    };
    let bound = listen_beside(side_name, path).await;
    (bound, taken)
}

#[tokio::test]
async fn a_side_name_that_is_taken_is_passed_over_and_left_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let [live, file, free] = ["live", "file", "free"].map(|name| dir.path().join(name));
    let other = UnixListener::bind(&live).unwrap();
    fs::write(&file, b"kept").unwrap();

    let (bound, taken) = listen_with(&[live.clone(), file.clone(), free], &path).await;
    let (listener, _held) = bound.unwrap();
    assert_eq!(taken, 3);
    assert!(leads_to(&path, &listener));
    assert!(leads_to(&live, &other));
    assert_eq!(fs::read(&file).unwrap(), b"kept");
    assert_eq!(names(dir.path()), ["file", "free", "in.sock", "live"]);

    let (refused, taken) = listen_with(&vec![live; 99], &dir.path().join("out.sock")).await;
    assert_eq!(refused.err().unwrap().kind(), ErrorKind::AddrInUse);
    assert_eq!(taken, MAX_SIDE_ATTEMPTS);
    assert_eq!(names(dir.path()), ["file", "free", "in.sock", "live"]);
}

#[tokio::test]
async fn a_link_that_finds_a_name_gone_is_tried_again() {
    let dir = tempfile::tempdir().unwrap();
    let (real, away) = (dir.path().join("real"), dir.path().join("away"));
    fs::create_dir(&real).unwrap();
    symlink(&real, &away).unwrap();
    let path = away.join("in.sock");
    let mut taken = 0;
    let side_name = || {
        taken += 1;
        match taken {
            1 => fs::remove_file(&away)?,
            _ => symlink(&real, &away)?,
        }
        Ok(dir.path().join(format!("side-{taken}")))
    };
    let (listener, held) = listen_beside(side_name, &path).await.unwrap();
    assert!(leads_to(&path, &listener));
    drop(held);
    assert_eq!(taken, 2);
    assert_eq!(names(dir.path()), ["away", "real"]);
    assert!(names(&real).is_empty());
}

#[tokio::test]
async fn a_bind_that_no_other_side_name_would_help_is_not_tried_again() {
    let dir = tempfile::tempdir().unwrap();
    let [path, free, file, side] =
        ["in.sock", "free", "file", "side"].map(|name| dir.path().join(name));
    fs::write(&file, b"kept").unwrap();
    let live = UnixListener::bind(&path).unwrap();
    let under_file = file.join("name");
    let cases = [
        ("a taken path", &side, &path, ErrorKind::AddrInUse),
        (
            "a failed bind",
            &under_file,
            &free,
            ErrorKind::NotADirectory,
        ),
    ];
    for (case, side, path, kind) in cases {
        let (failed, taken) = listen_with(&vec![side.clone(); 99], path).await;
        assert_eq!(failed.err().expect(case).kind(), kind, "{case}");
        assert_eq!(taken, 1, "{case}");
        assert_eq!(names(dir.path()), ["file", "in.sock"], "{case}");
    }
    assert!(leads_to(&path, &live));
    let missing = dir.path().join("missing").join("in.sock");
    assert_eq!(
        listen(&missing).await.err().unwrap().kind(),
        ErrorKind::NotFound
    );
}

#[test]
fn a_side_name_that_cannot_be_cleaned_on_failed_bind_warns_and_returns_the_bind_error() {
    let dir = tempfile::tempdir().unwrap();
    let [path, side] = ["in.sock", "side"].map(|name| dir.path().join(name));
    let live = UnixListener::bind(&path).unwrap();
    let before = file_at(&path).unwrap();
    let denied = |_: &Path| Err(ErrorKind::PermissionDenied.into());

    let lines = logged(|| {
        let failed = listen_by(side.clone(), &path, denied);
        assert_eq!(failed.err().unwrap().kind(), ErrorKind::AlreadyExists);
    });
    assert_one_warning(&lines, &[side.to_str().unwrap(), "permission denied"]);
    assert_eq!(file_at(&path).unwrap(), before);
    assert!(leads_to(&path, &live));
    assert_eq!(names(dir.path()), ["in.sock", "side"]);
}

#[tokio::test]
async fn a_bind_that_does_not_get_the_paths_lock_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let [path, other] = ["in.sock", "out.sock"].map(|name| dir.path().join(name));
    let taken = lock(&path, || async {}).await.unwrap();
    let locked = [".smg-lock-in.sock"];
    assert_eq!(names(dir.path()), locked);
    let refused = listen(&path).await.err().unwrap();
    assert_eq!(refused.kind(), ErrorKind::WouldBlock);
    assert!(refused.to_string().contains(locked[0]), "{refused}");
    assert_eq!(names(dir.path()), locked);
    let (listener, _held) = listen(&other)
        .await
        .expect("the lock is the first path's alone");
    assert!(leads_to(&other, &listener));

    drop(taken);
    let (listener, _held) = listen(&path).await.unwrap();
    assert!(leads_to(&path, &listener));
}

#[tokio::test]
async fn a_bind_holds_the_paths_lock_until_the_path_leads_to_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let lock_path = lock_name(&path);
    let side_name = || {
        assert!(
            try_lock_once(&lock_path).unwrap().is_none(),
            "a removal can start now"
        );
        side_name(&path)
    };
    let _bound = listen_beside(side_name, &path).await.unwrap();
    assert!(try_lock_once(&lock_path).unwrap().is_some());
}

#[tokio::test]
async fn a_removal_that_does_not_get_the_paths_lock_leaves_the_path_and_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (listener, held) = listen(&path).await.unwrap();
    let taken = lock(&path, || async {}).await.unwrap();
    let lines = logged(|| drop(held));
    assert_one_warning(&lines, &[path.to_str().unwrap(), "no lock on"]);
    assert!(leads_to(&path, &listener));

    drop(taken);
    fs::remove_file(&path).unwrap();
    assert!(listen(&path).await.is_ok());
}

#[tokio::test]
async fn a_removal_looks_at_the_path_once_it_has_the_lock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (_listener, held) = listen(&path).await.unwrap();
    let mut taken = Some(lock(&path, || async {}).await.unwrap());
    let mut other = None;
    let removed = remove_at(&path, held.file(), || {
        fs::remove_file(&path).unwrap();
        other = Some(UnixListener::bind(&path).unwrap());
        taken = None;
        async {}
    })
    .await;
    assert!(removed.is_ok());
    assert!(leads_to(&path, &other.expect("the removal waited")));
}

#[tokio::test]
async fn a_lock_is_tried_100_times_and_the_last_one_counts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let mut taken = Some(lock(&path, || async {}).await.unwrap());
    let mut pauses = 0;
    assert!(lock(&path, || {
        pauses += 1;
        async {}
    })
    .await
    .is_err());
    assert_eq!(pauses, 100);

    let mut left = pauses - 1;
    let last = lock(&path, || {
        left -= 1;
        if left == 0 {
            taken = None;
        }
        async {}
    })
    .await;
    assert!(last.is_ok());
    assert_eq!(names(dir.path()), [".smg-lock-in.sock"]);
    drop(last);
    assert!(names(dir.path()).is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn contended_bind_and_close_yield_to_other_tasks_on_a_single_worker() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");

    // 1. Contended bind: first poll enters lock() directly and must return Pending instead of
    //    blocking the single worker thread with thread::sleep across MAX_WAITS.
    let holder = try_lock_once(&lock_name(&path)).unwrap().unwrap();
    let mut binding = pin!(listen(&path));
    assert!(poll_once(binding.as_mut()).await.is_pending());
    yield_n(3).await;
    drop(holder);
    let (listener, mut held) = binding.await.expect("bind completes once lock frees");
    assert!(leads_to(&path, &listener));

    // 2. Contended unlink_path (used by close()): same single-worker non-blocking proof.
    let holder = try_lock_once(&lock_name(&path)).unwrap().unwrap();
    {
        let mut unlinking = pin!(held.unlink_path());
        assert!(poll_once(unlinking.as_mut()).await.is_pending());
        yield_n(3).await;
        drop(holder);
        unlinking.await;
    }
    drop(held);
    assert!(names(dir.path()).is_empty());

    // 3. End-to-end attach + close under contention on the single worker.
    let holder = try_lock_once(&lock_name(&path)).unwrap().unwrap();
    let mut socket = PullSocket::new();
    let (attached, ()) = tokio::join!(attach(&mut socket, &path), async {
        yield_n(3).await;
        drop(holder);
    });
    let closing = attached.expect("attach completes after lock release");
    assert!(answers(&path));
    let holder = try_lock_once(&lock_name(&path)).unwrap().unwrap();
    drop(socket);
    tokio::join!(closing, async {
        yield_n(3).await;
        drop(holder);
    });
    assert!(names(dir.path()).is_empty());
}

#[tokio::test]
async fn a_dangling_symlink_at_the_lock_name_is_refused_without_creating_its_target() {
    let dir = tempfile::tempdir().unwrap();
    let [path, lock_path, target] =
        ["in.sock", ".smg-lock-in.sock", "missing-target"].map(|n| dir.path().join(n));
    symlink(&target, &lock_path).unwrap();

    let err = lock_refused_immediately(&path).await;
    #[cfg(target_os = "linux")]
    assert_eq!(err.raw_os_error(), Some(40), "{err}");
    assert_ne!(err.kind(), ErrorKind::WouldBlock, "{err}");
    assert!(!target.exists());
    assert!(fs::symlink_metadata(&lock_path)
        .unwrap()
        .file_type()
        .is_symlink());
    assert!(listen(&path).await.is_err());
    assert!(!target.exists());
    assert_eq!(names(dir.path()), [".smg-lock-in.sock"]);
}

#[tokio::test]
async fn a_live_symlink_at_the_lock_name_is_refused_without_following() {
    let dir = tempfile::tempdir().unwrap();
    let [path, target] = ["in.sock", "target"].map(|n| dir.path().join(n));
    fs::write(&target, LOCK_MAGIC).unwrap();
    symlink(&target, dir.path().join(".smg-lock-in.sock")).unwrap();

    let err = lock_refused_immediately(&path).await;
    #[cfg(target_os = "linux")]
    assert_eq!(err.raw_os_error(), Some(40), "{err}");
    assert_ne!(err.kind(), ErrorKind::WouldBlock, "{err}");
    assert_eq!(fs::read(&target).unwrap(), LOCK_MAGIC);
    assert_eq!(names(dir.path()), [".smg-lock-in.sock", "target"]);
}

#[tokio::test]
async fn a_preexisting_sentinel_file_at_the_lock_name_is_refused_and_kept() {
    for body in [
        b"sentinel-bytes".as_slice(),
        b"".as_slice(),
        b"smg-ipc-lock\nextra".as_slice(),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let [path, lock_path] = ["in.sock", ".smg-lock-in.sock"].map(|n| dir.path().join(n));
        fs::write(&lock_path, body).unwrap();
        let before = file_at(&lock_path).unwrap();

        assert_eq!(
            lock_refused_immediately(&path).await.kind(),
            ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&lock_path).unwrap(), body);
        assert_eq!(file_at(&lock_path).unwrap(), before);
        assert_eq!(
            listen(&path).await.err().unwrap().kind(),
            ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&lock_path).unwrap(), body);
        assert_eq!(file_at(&lock_path).unwrap(), before);
        assert_eq!(names(dir.path()), [".smg-lock-in.sock"]);
    }
}

#[tokio::test]
async fn a_stale_lock_file_with_our_magic_is_adopted_and_removed() {
    let dir = tempfile::tempdir().unwrap();
    let [path, lock_path] = ["in.sock", ".smg-lock-in.sock"].map(|n| dir.path().join(n));

    let created = lock(&path, || async {}).await.unwrap();
    assert_eq!(fs::read(&lock_path).unwrap(), LOCK_MAGIC);
    assert_eq!(
        fs::symlink_metadata(&lock_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    drop(created);
    assert!(names(dir.path()).is_empty());

    fs::write(&lock_path, LOCK_MAGIC).unwrap();
    let adopted = lock(&path, || async {}).await.unwrap();
    assert_eq!(names(dir.path()), [".smg-lock-in.sock"]);
    drop(adopted);
    assert!(names(dir.path()).is_empty());
}

#[tokio::test]
async fn a_non_regular_file_at_the_lock_name_is_refused_without_blocking() {
    let dir = tempfile::tempdir().unwrap();
    let [path, lock_path] = ["in.sock", ".smg-lock-in.sock"].map(|n| dir.path().join(n));
    let status = {
        let _guard = FORK_GATE.write().unwrap();
        Command::new("mkfifo").arg(&lock_path).status().unwrap()
    };
    assert!(status.success(), "mkfifo failed: {status}");
    assert_eq!(
        lock_refused_immediately(&path).await.kind(),
        ErrorKind::AlreadyExists
    );
    assert_eq!(names(dir.path()), [".smg-lock-in.sock"]);
}

#[test]
fn adopt_lock_retries_unlinked_or_replaced_and_propagates_metadata_errors() {
    let dir = tempfile::tempdir().unwrap();
    let lock_path = dir.path().join(".smg-lock-in.sock");
    fs::write(&lock_path, LOCK_MAGIC).unwrap();
    let unlinked_fd = lock_options().open(&lock_path).unwrap();
    fs::remove_file(&lock_path).unwrap();
    assert!(adopt_lock(&lock_path, unlinked_fd).unwrap().is_none());

    fs::write(&lock_path, LOCK_MAGIC).unwrap();
    let stale_fd = lock_options().open(&lock_path).unwrap();
    fs::remove_file(&lock_path).unwrap();
    fs::write(&lock_path, LOCK_MAGIC).unwrap();
    let replacement = file_at(&lock_path).unwrap();
    assert!(adopt_lock(&lock_path, stale_fd).unwrap().is_none());
    assert_eq!(file_at(&lock_path).unwrap(), replacement);

    let sub = dir.path().join("no-exec");
    fs::create_dir(&sub).unwrap();
    let sub_lock = sub.join(".smg-lock-in.sock");
    fs::write(&sub_lock, LOCK_MAGIC).unwrap();
    let fd = lock_options().open(&sub_lock).unwrap();
    let _restore = chmod(&sub, 0o000);
    if fs::symlink_metadata(&sub_lock).is_err() {
        let err = adopt_lock(&sub_lock, fd).err().expect("metadata error");
        assert_eq!(err.kind(), ErrorKind::PermissionDenied, "{err}");
        assert!(
            err.to_string().contains(sub_lock.to_str().unwrap()),
            "{err}"
        );
    }
}

#[test]
fn create_lock_handles_race_and_non_collision_errors() {
    let dir = tempfile::tempdir().unwrap();
    let lock_path = dir.path().join(".smg-lock-in.sock");
    fs::write(&lock_path, b"taken").unwrap();
    assert!(create_lock(&lock_path).unwrap().is_none());
    assert_eq!(names(dir.path()), [".smg-lock-in.sock"]);
    assert_eq!(fs::read(&lock_path).unwrap(), b"taken");

    let too_long = dir.path().join("x".repeat(300));
    assert!(create_lock(&too_long).is_err());
    assert_eq!(names(dir.path()), [".smg-lock-in.sock"]);
}

#[test]
fn threads_hold_a_paths_lock_one_at_a_time() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (held, taken) = (AtomicBool::new(false), AtomicUsize::new(0));
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                rt().block_on(async {
                    for _ in 0..500 {
                        if let Ok(_lock) = lock(&path, || async { thread::yield_now() }).await {
                            assert!(!held.swap(true, Ordering::Relaxed), "two hold it");
                            taken.fetch_add(1, Ordering::Relaxed);
                            held.store(false, Ordering::Relaxed);
                        }
                    }
                });
            });
        }
    });
    assert!(taken.into_inner() > 0);
    assert!(names(dir.path()).is_empty());
}

#[tokio::test]
async fn a_removal_that_fails_says_so() {
    let dir = tempfile::tempdir().unwrap();
    for case in ["Is a directory", "Permission denied"] {
        let near = dir.path().join(case);
        fs::create_dir(&near).unwrap();
        let path = near.join("in.sock");
        let (listener, held) = listen(&path).await.unwrap();
        let side = held.side().to_path_buf();
        let _restore = if case == "Is a directory" {
            fs::create_dir(near.join(".smg-lock-in.sock")).unwrap();
            None
        } else {
            let guard = chmod(&near, 0o555);
            if fs::write(near.join("file"), b"").is_ok() {
                continue;
            }
            Some(guard)
        };
        let lines = logged(|| drop(held));
        if case == "Is a directory" {
            assert_one_warning(&lines, &[path.to_str().unwrap(), case]);
        } else {
            assert_eq!(lines.len(), 2, "{lines:?}");
            assert!(lines[0].contains(path.to_str().unwrap()) && lines[0].contains(case));
            assert!(lines[1].contains(side.to_str().unwrap()) && lines[1].contains(case));
        }
        assert!(leads_to(&path, &listener), "{case}");
    }
    let named = dir.path().join("directory");
    fs::create_dir(&named).unwrap();
    let own = OwnFile(named.clone(), File::open(&named).unwrap());
    assert_one_warning(&logged(|| drop(own)), &[named.to_str().unwrap()]);
}

#[tokio::test]
async fn dropping_ipc_path_leaves_a_replaced_side_name_alone() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (_listener, held) = listen(&path).await.unwrap();
    let side = held.side().to_path_buf();
    fs::remove_file(&side).unwrap();
    let other = UnixListener::bind(&side).unwrap();
    assert!(logged(|| drop(held)).is_empty());
    assert!(leads_to(&side, &other));
}

#[tokio::test]
async fn a_removal_that_finds_the_path_or_its_directory_gone_is_silent() {
    let dir = tempfile::tempdir().unwrap();
    for gone in ["path", "directory"] {
        let near = dir.path().join(gone);
        fs::create_dir(&near).unwrap();
        let path = near.join("in.sock");
        let (_listener, held) = listen(&path).await.unwrap();
        fs::remove_file(&path).unwrap();
        if gone == "directory" {
            fs::remove_dir_all(&near).unwrap();
        }
        assert!(logged(|| drop(held)).is_empty(), "{gone}");
        assert_eq!(near.exists(), gone == "path");
    }
}

#[tokio::test]
async fn a_directory_that_is_locked_or_cannot_be_read_takes_a_bind_and_a_removal() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let other = File::open(dir.path()).unwrap();
    other.lock().unwrap();
    let restore = chmod(dir.path(), 0o333);
    let (listener, held) = listen(&path).await.unwrap();
    assert!(leads_to(&path, &listener));
    assert!(logged(|| drop(held)).is_empty());
    drop(restore);
    assert!(names(dir.path()).is_empty());
}

#[tokio::test]
async fn abandoned_side_sockets_after_16_crashes_in_a_1_hex_dir_are_reclaimed() {
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "h.sock");
    let near = path.parent().unwrap();
    for digit in 0..16 {
        dead_socket(&near.join(format!("{OWN_NAME}{digit:x}")));
    }
    assert_eq!(names(near).len(), 16);

    let (listener, held) = listen(&path).await.expect("all 16 dead sides reclaimed");
    assert!(leads_to(&path, &listener));
    assert_eq!(visible_and_sides(near), (vec!["h.sock".into()], 1));
    drop(held);
    assert!(names(near).is_empty());
}

#[tokio::test]
async fn abandoned_side_socket_in_normal_and_unreadable_dirs_is_reclaimed() {
    let dir = tempfile::tempdir().unwrap();
    let [stale, path] = [".smg-0123456789abcdef", "in.sock"].map(|n| dir.path().join(n));
    dead_socket(&stale);
    let (listener, held) = listen(&path).await.unwrap();
    assert!(leads_to(&path, &listener));
    wait_until(|| !stale.exists() && visible_and_sides(dir.path()) == (vec!["in.sock".into()], 1))
        .await;
    drop(held);

    let opaque = tempfile::tempdir().unwrap();
    let [side, target] = [".smg-a", "in.sock"].map(|n| opaque.path().join(n));
    dead_socket(&side);
    let restore = chmod(opaque.path(), 0o333);
    let (bound, taken) = listen_with(std::slice::from_ref(&side), &target).await;
    let (listener, held) = bound.expect("collided dead side reclaimed in 0333 dir");
    assert_eq!(taken, 1);
    assert!(leads_to(&target, &listener));
    drop((held, restore));
    assert!(names(opaque.path()).is_empty());
}

#[tokio::test]
async fn reclaim_side_enforces_exclusion_and_skips_live_linked_or_non_side_entries() {
    let dir = tempfile::tempdir().unwrap();
    let j = |n| dir.path().join(n);
    let live_nlink1 = j(".smg-a");
    let live_listener = UnixListener::bind(&live_nlink1).unwrap();
    live_listener.set_nonblocking(true).unwrap();

    let pub_live = j("live.sock");
    let (_l2, held_live) = listen_by(j(".smg-b"), &pub_live, |p| fs::remove_file(p)).unwrap();
    let (dead_nlink2, pub_dead) = (j(".smg-c"), j("dead.sock"));
    dead_pair(&dead_nlink2, &pub_dead);
    let (dead_smg_linked, smg_other) = (j(".smg-7"), j(".smg-other"));
    dead_pair(&dead_smg_linked, &smg_other);

    let (reg, dead_target, link) = (j(".smg-d"), j("target.sock"), j(".smg-e"));
    fs::write(&reg, b"keep").unwrap();
    dead_socket(&dead_target);
    symlink(&dead_target, &link).unwrap();

    let specials = [".smg-", ".smg-lock-x", ".smg-0123456789abcdef0"].map(j);
    for s in &specials {
        dead_socket(s);
    }

    let uid = uid_of(dir.path());
    let live_b = held_live.side().to_path_buf();
    for p in [
        &live_nlink1,
        &live_b,
        &dead_nlink2,
        &dead_smg_linked,
        &reg,
        &link,
    ]
    .into_iter()
    .chain(specials.iter())
    {
        assert!(!reclaim_dead_side(p, &[], uid).unwrap(), "{}", p.display());
        assert!(fs::symlink_metadata(p).is_ok(), "{}", p.display());
    }

    let (reg_a, reg_b, subdir) = (j("regular-a"), j("regular-b"), j("subdir"));
    fs::write(&reg_a, b"data").unwrap();
    fs::hard_link(&reg_a, &reg_b).unwrap();
    fs::create_dir(&subdir).unwrap();

    let [dead_nlink3, pub_dead_3a, pub_dead_3b] = [".smg-8", "dead3a.sock", "dead3b.sock"].map(j);
    {
        let _gate = FORK_GATE.read().unwrap();
        let l = UnixListener::bind(&dead_nlink3).unwrap();
        fs::hard_link(&dead_nlink3, &pub_dead_3a).unwrap();
        fs::hard_link(&dead_nlink3, &pub_dead_3b).unwrap();
        drop(l);
    }
    assert_eq!(fs::symlink_metadata(&dead_nlink3).unwrap().nlink(), 3);

    let pub_lock = try_lock_once(&lock_name(&pub_dead)).unwrap().unwrap();
    assert!(sweep_dir(dir.path(), None).0);
    assert!(dead_nlink2.exists() && pub_dead.exists());
    assert!(!dead_nlink3.exists() && !pub_dead_3a.exists() && !pub_dead_3b.exists());
    drop(pub_lock);
    assert!(sweep_dir(dir.path(), None).0);
    assert!(!dead_nlink2.exists() && !pub_dead.exists());
    for p in [
        &live_nlink1,
        &live_b,
        &pub_live,
        &dead_smg_linked,
        &smg_other,
        &reg,
        &reg_a,
        &reg_b,
        &subdir,
        &link,
        &dead_target,
    ]
    .into_iter()
    .chain(specials.iter())
    {
        assert!(fs::symlink_metadata(p).is_ok(), "{}", p.display());
    }
    assert_eq!(
        live_listener.accept().unwrap_err().kind(),
        ErrorKind::WouldBlock
    );

    let dead_f = j(".smg-f");
    dead_socket(&dead_f);
    let held_lock = try_lock_once(&lock_name(&dead_f)).unwrap().unwrap();
    assert!(!reclaim_dead_side(&dead_f, &[], uid).unwrap() && dead_f.exists());
    drop(held_lock);
    assert!(reclaim_dead_side(&dead_f, &[], uid).unwrap() && !dead_f.exists());
}

const UNCLEAN_EXIT_ENV: &str = "SMG_IPC_UNCLEAN_EXIT_HELPER_PATH";

fn spawn_unclean_exit(path: &Path) {
    let status = {
        let _guard = FORK_GATE.write().unwrap();
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ipc_path::tests::unclean_exit_child_helper",
                "--quiet",
            ])
            .env(UNCLEAN_EXIT_ENV, path)
            .status()
            .unwrap()
    };
    assert!(status.success(), "child helper failed: {status}");
}

#[test]
fn unclean_exit_child_helper() {
    let Ok(raw) = std::env::var(UNCLEAN_EXIT_ENV) else {
        return;
    };
    let bound = rt().block_on(listen(Path::new(&raw))).unwrap();
    mem::forget(bound);
    #[expect(clippy::disallowed_methods, reason = "simulates unclean exit")]
    std::process::exit(0);
}

#[tokio::test]
async fn restarting_after_a_process_exits_without_drop_reclaims_its_side_socket() {
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "h.sock");
    let near = path.parent().unwrap();
    spawn_unclean_exit(&path);
    assert_eq!(visible_and_sides(near), (vec!["h.sock".into()], 1));

    // Simulate restart sweep removing only the public endpoint, leaving the child's dead side.
    fs::remove_file(&path).unwrap();
    let old_sides = names(near);
    assert_eq!(old_sides.len(), 1);
    assert!(!answers(&near.join(&old_sides[0])));

    let (listener, held) = listen(&path).await.unwrap();
    assert!(leads_to(&path, &listener));
    assert!(leads_to(held.side(), &listener));
    wait_until(|| visible_and_sides(near) == (vec!["h.sock".into()], 1)).await;
    drop(held);
    assert!(names(near).is_empty());
}

#[tokio::test]
async fn cancelling_a_contended_close_still_removes_public_and_side_paths() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let mut socket = PullSocket::new();
    let closing = attach(&mut socket, &path).await.unwrap();
    wait_until(|| matches!(SWEEPS.lock().get(dir.path()), Some(Some(_)))).await;
    let entries = names(dir.path());
    let side_n = entries.iter().find(|n| is_side_name(n.as_ref()));
    let side = dir.path().join(side_n.expect("bound side name"));
    assert!(path.exists() && side.exists());
    let holder = try_lock_once(&lock_name(&path)).unwrap().unwrap();
    drop(socket);
    settle().await;
    {
        let mut closing = pin!(closing);
        let waited = tokio::time::timeout(Duration::from_millis(5), &mut closing).await;
        assert!(waited.is_err(), "contended close must suspend on lock");
        assert!(path.exists() && side.exists());
        drop(holder);
    }
    assert!(!path.exists(), "public path stranded after close cancel");
    // Forced reuse before settle() must not let zeromq's deferred remove_file delete a new side.
    match UnixListener::bind(&side) {
        Err(e) => assert_eq!(e.kind(), ErrorKind::AddrInUse, "{e}"),
        Ok(later) => {
            wait_until(|| !side.exists()).await;
            assert!(
                leads_to(&side, &later),
                "zeromq deferred remove_file deleted a reused side socket"
            );
            panic!("cancelled close freed side name before zeromq finished unlinking");
        }
    }
    wait_until(|| names(dir.path()).is_empty()).await;
    settle().await;
    assert!(names(dir.path()).is_empty());
    let later = UnixListener::bind(&side).unwrap();
    settle().await;
    assert!(leads_to(&side, &later), "zeromq unlinked after settle");
    drop(later);
    fs::remove_file(&side).unwrap();

    let (_listener, mut held) = listen(&path).await.unwrap();
    let side2 = held.side().to_path_buf();
    let holder = try_lock_once(&lock_name(&path)).unwrap().unwrap();
    {
        let mut unlinking = pin!(held.unlink_path());
        assert!(poll_once(unlinking.as_mut()).await.is_pending());
        drop(holder);
    }
    drop(held);
    assert!(!path.exists() && !side2.exists());
    assert!(names(dir.path()).is_empty());
}

#[tokio::test]
async fn different_pid_restart_reclaims_dead_socket_pairs_and_leaves_live_pairs_alone() {
    let dir = tempfile::tempdir().unwrap();
    let live_pub = dir.path().join("live.sock");
    let live_side = dir.path().join(".smg-ab");
    let (live_listener, _live_held) =
        listen_by(live_side.clone(), &live_pub, |p| fs::remove_file(p)).unwrap();
    live_listener.set_nonblocking(true).unwrap();

    // Unclean child exit leaves BOTH <pid1-public> and .smg-<hex> (nlink == 2).
    let old_pub = dir.path().join("servicer-1001-in.sock");
    spawn_unclean_exit(&old_pub);
    assert_eq!(fs::symlink_metadata(&old_pub).unwrap().nlink(), 2);
    assert!(!answers(&old_pub));

    // Bind a DIFFERENT basename without manually unlinking old_pub.
    let new_pub = dir.path().join("servicer-2002-in.sock");
    let (new_listener, new_held) = listen(&new_pub).await.unwrap();
    wait_until(|| {
        visible_and_sides(dir.path())
            == (vec!["live.sock".into(), "servicer-2002-in.sock".into()], 2)
    })
    .await;
    assert!(!old_pub.exists());
    assert!(leads_to(&new_pub, &new_listener));
    assert_eq!(
        live_listener.accept().unwrap_err().kind(),
        ErrorKind::WouldBlock,
        "sweeping must not wake accept() on live pairs"
    );
    assert!(leads_to(&live_pub, &live_listener));
    drop(new_held);
    drop(_live_held);
    assert!(names(dir.path()).is_empty());

    // 16 different-PID crashes (nlink == 2) in a 1-hex-digit dir -> new basename bind succeeds.
    let max_dir = tempfile::tempdir().unwrap();
    let fresh = longest_path(max_dir.path(), "n.sock");
    let near = fresh.parent().unwrap();
    dead_pairs_16(near);
    assert_eq!(visible_and_sides(near).0.len(), 16);
    assert_eq!(visible_and_sides(near).1, 16);
    let (listener, held) = listen(&fresh)
        .await
        .expect("16 dead nlink==2 pairs reclaimed on collision");
    assert!(leads_to(&fresh, &listener));
    assert_eq!(visible_and_sides(near), (vec!["n.sock".into()], 1));
    drop(held);
    assert!(names(near).is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn bind_offloads_and_coalesces_directory_sweeps_outside_public_lock() {
    let dir = tempfile::tempdir().unwrap();
    let dead_a = dir.path().join("dead-a.sock");
    let dead_a_side = dir.path().join(".smg-a1");
    dead_pair(&dead_a_side, &dead_a);

    // 1. Fast-path bind must NOT scan dir synchronously before or under .smg-lock-<path>.
    let w1 = dir.path().join("w1.sock");
    let mut gen = side_names(&w1, rand_seed());
    let (_l1, _h1) = listen_beside(
        || {
            assert!(dead_a.exists() && dead_a_side.exists());
            gen()
        },
        &w1,
    )
    .await
    .unwrap();
    wait_until(|| !dead_a.exists() && !dead_a_side.exists()).await;
    wait_until(|| matches!(SWEEPS.lock().get(dir.path()), Some(Some(_)))).await;

    // 2. Subsequent binds in the same dir during cooldown coalesce without rescanning.
    let dead_b = dir.path().join("dead-b.sock");
    let dead_b_side = dir.path().join(".smg-b2");
    dead_pair(&dead_b_side, &dead_b);
    let mut kept = Vec::new();
    for i in 2..=8 {
        kept.push(
            listen(&dir.path().join(format!("w{i}.sock")))
                .await
                .unwrap(),
        );
    }
    settle().await;
    assert!(dead_b.exists() && dead_b_side.exists());
    // AlreadyExists on an existing public path must NOT trigger a collision sweep.
    assert_eq!(
        listen(&w1).await.err().unwrap().kind(),
        ErrorKind::AddrInUse
    );
    assert!(dead_b.exists() && dead_b_side.exists());

    // 3. Expired cooldown entries are pruned and allow the next bind to sweep again.
    let stale_entry = dir.path().join("expired-dir");
    {
        let mut map = SWEEPS.lock();
        let past = map.get(dir.path()).copied().flatten().unwrap() - Duration::from_secs(10);
        map.insert(dir.path().to_path_buf(), Some(past));
        map.insert(stale_entry.clone(), Some(past));
    }
    let _w9 = listen(&dir.path().join("w9.sock")).await.unwrap();
    wait_until(|| !dead_b.exists() && !dead_b_side.exists()).await;
    wait_until(|| matches!(SWEEPS.lock().get(dir.path()), Some(Some(_)))).await;
    assert!(!SWEEPS.lock().contains_key(&stale_entry));
    drop(kept);

    // 4. Collision sweep runs off-thread without stalling concurrent single-worker tasks.
    let max_dir = tempfile::tempdir().unwrap();
    let fresh = longest_path(max_dir.path(), "n.sock");
    let near = fresh.parent().unwrap();
    dead_pairs_16(near);
    let (ticks, done) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    let (t, d) = (Arc::clone(&ticks), Arc::clone(&done));
    #[expect(clippy::disallowed_methods, reason = "test concurrent task")]
    let ticker = tokio::spawn(async move {
        while !d.load(Ordering::Relaxed) {
            t.fetch_add(1, Ordering::Relaxed);
            yield_now().await;
        }
    });
    let mut binding = pin!(listen(&fresh));
    assert!(poll_once(binding.as_mut()).await.is_pending());
    assert!(try_lock_once(&lock_name(&fresh)).unwrap().is_some());
    yield_now().await;
    assert!(ticks.load(Ordering::Relaxed) > 0);
    let (listener, held) = binding.await.expect("collision sweep succeeds");
    done.store(true, Ordering::Relaxed);
    ticker.await.unwrap();
    assert!(leads_to(&fresh, &listener));
    assert_eq!(visible_and_sides(near), (vec!["n.sock".into()], 1));
    drop(held);
}

#[test]
fn listen_by_keeps_listener_alive_until_error_path_unlink_completes() {
    let _gate = FORK_GATE.read().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let [path, side] = ["in.sock", ".smg-a"].map(|name| dir.path().join(name));
    let live = UnixListener::bind(&path).unwrap();
    let checked = AtomicBool::new(false);

    let uid = fs::symlink_metadata(dir.path()).unwrap().uid();
    let err = listen_by(side.clone(), &path, |p| {
        assert_eq!(p, side);
        assert!(fs::symlink_metadata(p).is_ok());
        assert!(dead_id(p, uid).unwrap().is_none());
        checked.store(true, Ordering::Relaxed);
        fs::remove_file(p)
    })
    .err()
    .expect("existing path must fail hard_link");

    assert_eq!(err.kind(), ErrorKind::AlreadyExists);
    assert!(checked.load(Ordering::Relaxed), "unlink callback must run");
    assert!(!side.exists());
    assert!(leads_to(&path, &live));
}

#[test]
fn sweep_slot_releases_directory_entry_on_panic_or_abnormal_drop() {
    let dir1 = tempfile::tempdir().unwrap();
    let dead1_pub = dir1.path().join("old.sock");
    let dead1_side = dir1.path().join(".smg-a1");
    dead_pair(&dead1_side, &dead1_pub);
    assert!(
        std::panic::catch_unwind(|| spawn_bg_sweep(dir1.path().to_path_buf())).is_err(),
        "spawn_blocking outside a Tokio runtime must panic"
    );
    assert!(
        !SWEEPS.lock().contains_key(dir1.path()),
        "SweepSlot drop must remove dir from SWEEPS when spawn_blocking fails"
    );

    let runtime = rt();
    runtime.block_on(async {
        let (_l, _h) = listen(&dir1.path().join("new.sock")).await.unwrap();
        wait_until(|| !dead1_pub.exists() && !dead1_side.exists()).await;
        wait_until(|| matches!(SWEEPS.lock().get(dir1.path()), Some(Some(_)))).await;
    });

    let dir2 = tempfile::tempdir().unwrap();
    let dead2 = dir2.path().join(".smg-b2");
    dead_socket(&dead2);
    SWEEPS.lock().insert(dir2.path().to_path_buf(), None);
    let slot = SweepSlot(Some(dir2.path().to_path_buf()));
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = slot;
            panic!("simulated sweep_dir panic");
        }))
        .is_err()
    );
    assert!(!SWEEPS.lock().contains_key(dir2.path()));
    runtime.block_on(async {
        spawn_bg_sweep(dir2.path().to_path_buf());
        wait_until(|| !dead2.exists()).await;
        wait_until(|| matches!(SWEEPS.lock().get(dir2.path()), Some(Some(_)))).await;
    });
}

#[tokio::test]
async fn unreadable_1_hex_dir_with_1_live_and_15_dead_sides_still_rebinds() {
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "h.sock");
    let near = path.parent().unwrap();
    let live_side = near.join(format!("{OWN_NAME}0"));
    let live = UnixListener::bind(&live_side).unwrap();
    live.set_nonblocking(true).unwrap();
    for digit in 1..16_usize {
        dead_socket(&near.join(format!("{OWN_NAME}{digit:x}")));
    }
    let (dead_one, uid) = (near.join(format!("{OWN_NAME}1")), uid_of(near));
    let (done, none_err) = sweep_dir_with(near, None, uid, deny_read);
    assert!(!done && none_err.unwrap().kind() == ErrorKind::PermissionDenied);
    assert!(matches!(
        sweep_dir_with(near, Some(&live_side), uid, deny_read),
        (false, None)
    ));
    assert!(matches!(
        sweep_dir_with(near, Some(&dead_one), uid, deny_read),
        (false, None)
    ));
    assert!(!dead_one.exists() && live_side.exists());
    dead_socket(&dead_one);

    let _restore = chmod(near, 0o333);
    if fs::read_dir(near).is_ok() {
        return;
    }
    let (real_done, real_err) = sweep_dir(near, None);
    assert!(!real_done && real_err.unwrap().kind() == ErrorKind::PermissionDenied);

    let (bound, taken) = listen_with(&[live_side.clone(), dead_one.clone()], &path).await;
    let (listener, held) = bound.expect("attempt 1 must reclaim dead side in 0o333 dir");
    assert!(taken == 2 && held.side() == dead_one && leads_to(&path, &listener));
    drop(held);
    dead_socket(&dead_one);

    for trial in 0..32 {
        let (listener, held) = listen(&path)
            .await
            .unwrap_or_else(|e| panic!("0o333 1-hex rebind failed on trial {trial}: {e}"));
        let used = held.side().to_path_buf();
        assert!(used != live_side && leads_to(&path, &listener));
        drop(held);
        dead_socket(&used);
    }
    assert_eq!(live.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
    assert!(leads_to(&live_side, &live));
    wait_until(|| matches!(SWEEPS.lock().get(near), Some(Some(_)))).await;
    drop((live, _restore));
    for digit in 0..16_usize {
        fs::remove_file(near.join(format!("{OWN_NAME}{digit:x}"))).unwrap();
    }
    assert!(names(near).is_empty());
}

#[tokio::test]
async fn small_1_hex_namespace_probes_without_replacement_across_15_live_collisions() {
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "h.sock");
    let near = path.parent().unwrap();

    for free in 0..16_usize {
        let live: Vec<_> = (0..16_usize)
            .filter(|&d| d != free)
            .map(|d| {
                let l = UnixListener::bind(near.join(format!("{OWN_NAME}{d:x}"))).unwrap();
                l.set_nonblocking(true).unwrap();
                l
            })
            .collect();
        let expected_side = near.join(format!("{OWN_NAME}{free:x}"));
        for trial in 0..2 {
            let (listener, held) = listen(&path)
                .await
                .unwrap_or_else(|e| panic!("free={free:x} trial={trial}: {e}"));
            assert_eq!(held.side(), expected_side);
            assert!(leads_to(&path, &listener));
        }
        for l in &live {
            assert_eq!(l.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
        }
        for d in (0..16_usize).filter(|&d| d != free) {
            fs::remove_file(near.join(format!("{OWN_NAME}{d:x}"))).unwrap();
        }
    }
    assert!(names(near).is_empty());
}

#[test]
fn sibling_paths_bound_at_once_lead_each_to_its_own_listener() {
    const SIBLINGS: usize = 4;
    let dir = tempfile::tempdir().unwrap();
    let longest = longest_path(dir.path(), "0.sock");
    let near = longest.parent().unwrap();
    for _ in 0..50 {
        let start = Barrier::new(SIBLINGS);
        let bound: Vec<_> = thread::scope(|scope| {
            let binds: Vec<_> = (0..SIBLINGS)
                .map(|rank| {
                    let (path, start) = (near.join(format!("{rank}.sock")), &start);
                    scope.spawn(move || {
                        let runtime = rt();
                        start.wait();
                        runtime.block_on(listen(&path)).map(|bound| (path, bound))
                    })
                })
                .collect();
            binds.into_iter().map(|bind| bind.join().unwrap()).collect()
        });
        for sibling in bound {
            let (path, (listener, _held)) = sibling.expect("no sibling is refused");
            assert!(leads_to(&path, &listener), "{}", path.display());
        }
        assert!(names(near).is_empty());
    }
}

#[test]
fn a_path_that_threads_bind_and_drop_in_turn_leads_to_the_one_that_has_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let bound = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                rt().block_on(async {
                    for _ in 0..200 {
                        match listen(&path).await {
                            Ok((listener, mut held)) => {
                                assert!(leads_to(&path, &listener));
                                bound.fetch_add(1, Ordering::Relaxed);
                                held.unlink_path().await;
                            }
                            Err(e) => assert!(
                                matches!(e.kind(), ErrorKind::AddrInUse | ErrorKind::WouldBlock),
                                "{e}"
                            ),
                        }
                    }
                });
            });
        }
    });
    assert!(bound.into_inner() > 0);
    assert_eq!(
        visible_and_sides(dir.path()).1,
        0,
        "{:?}",
        names(dir.path())
    );
}

#[tokio::test]
async fn a_path_another_socket_took_is_left_to_it() {
    for round in 0..50 {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("in.sock");
        let (listener, held) = listen(&path).await.unwrap();
        let listener = (round == 0).then_some(listener);
        fs::remove_file(&path).unwrap();
        fs::remove_file(held.side()).unwrap();
        let other = UnixListener::bind(&path).unwrap();
        assert!(logged(|| drop(held)).is_empty());
        drop(listener);
        assert!(leads_to(&path, &other), "round {round}");
        assert_eq!(names(dir.path()), ["in.sock"]);
    }
}

#[tokio::test]
async fn a_path_as_long_as_the_system_takes_is_bound() {
    let long = "a-name-longer-than-any-beside-it.sock";
    for name in ["h.sock", "in.sock", "engine-in.sock", long] {
        let dir = tempfile::tempdir().unwrap();
        let path = longest_path(dir.path(), name);
        let near = path.parent().unwrap();
        let side = side_name(&path).unwrap();
        let room = name.len().min(OWN_NAME.len() + 16);
        assert_eq!(side.file_name().unwrap().len(), room, "{name}");
        let (listener, held) = listen(&path).await.expect(name);
        assert!(leads_to(&path, &listener), "{name}");
        drop(held);
        assert!(names(near).is_empty());

        let over = near.join(format!("{name}+"));
        let refused = listen(&over).await.err().expect(name);
        let plain = UnixListener::bind(&over).unwrap_err();
        assert_eq!(refused.to_string(), plain.to_string(), "{name}");
        assert!(names(near).is_empty());
    }
}

#[tokio::test]
async fn a_path_with_no_room_for_a_side_name_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "hsock");
    let refused = listen(&path).await.err().unwrap();
    assert_eq!(refused.kind(), ErrorKind::InvalidInput);
    assert!(refused.to_string().contains("no room"), "{refused}");
    assert!(names(path.parent().unwrap()).is_empty());
}

#[test]
fn a_side_name_is_random_and_whole_beside_the_shortest_name() {
    let path = Path::new("/run/smg/h");
    let (one, other) = (side_name(path).unwrap(), side_name(path).unwrap());
    assert_ne!(one, other);
    assert_eq!(one.parent(), path.parent());
    let name = one.file_name().unwrap().to_str().unwrap();
    let digits = name.strip_prefix(OWN_NAME).unwrap();
    assert_eq!(digits.len(), 16);
    assert!(digits.chars().all(|digit| digit.is_ascii_hexdigit()));
}

#[tokio::test]
async fn sweep_skips_symlinked_or_foreign_owned_directories_and_sockets() {
    let root = tempfile::tempdir().unwrap();
    let [real, link] = ["real", "link"].map(|n| root.path().join(n));
    fs::create_dir(&real).unwrap();
    symlink(&real, &link).unwrap();

    let [dead_pub, dead_side, dead_solo] =
        ["dead.sock", ".smg-a1", ".smg-b2"].map(|n| real.join(n));
    dead_pair(&dead_side, &dead_pub);
    dead_socket(&dead_solo);

    let uid = uid_of(&real);
    let peer = tokio::net::UnixStream::pair()
        .unwrap()
        .0
        .peer_cred()
        .unwrap();
    assert_eq!(uid, peer.uid());
    let other = uid.wrapping_add(1);
    let no_read: DirRead = |_| panic!("must not read unverified directory");

    let link_solo = link.join(".smg-b2");
    assert!(matches!(
        sweep_dir_with(&link, Some(&link_solo), uid, no_read),
        (false, None)
    ));
    assert!(matches!(sweep_dir(&link, Some(&link_solo)), (false, None)));
    let (_l, held) = listen(&link.join("via-link.sock")).await.unwrap();
    settle().await;
    drop(held);
    assert!(dead_pub.exists() && dead_side.exists() && dead_solo.exists());

    assert!(matches!(
        sweep_dir_with(&real, Some(&dead_solo), other, no_read),
        (false, None)
    ));
    assert!(own_socket(&dead_solo, other).is_none() && own_socket(&dead_solo, uid).is_some());
    assert!(dead_id(&dead_solo, other).unwrap().is_none());
    assert!(dead_id(&dead_solo, uid).unwrap().is_some());
    assert!(!reclaim_dead_side(&dead_side, std::slice::from_ref(&dead_pub), other).unwrap());
    assert!(!reclaim_dead_side(&dead_solo, &[], other).unwrap());
    assert!(dead_pub.exists() && dead_side.exists() && dead_solo.exists());

    assert!(matches!(sweep_dir(&real, None), (true, None)));
    assert!(names(&real).is_empty());
}

#[tokio::test]
async fn sweep_logs_and_preserves_recovery_lock_and_unlink_failures() {
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "h.sock");
    let near = path.parent().unwrap();
    let mut live = live_sides(near, 0..15);
    let dead_f = near.join(format!("{OWN_NAME}f"));
    dead_socket(&dead_f);
    let bad_lock = lock_name(&dead_f);
    fs::write(&bad_lock, b"not-a-lock").unwrap();

    let (out, lines) = logged_val(|| sweep_dir(near, None));
    assert!(out.0);
    let err = out.1.expect("non-lock file error preserved by sweep_dir");
    assert_eq!(err.kind(), ErrorKind::AlreadyExists, "{err}");
    assert!(err.to_string().contains("not a lock file"), "{err}");
    assert_one_warning(&lines, &[bad_lock.to_str().unwrap(), "not a lock file"]);

    let bind_err = listen(&path).await.err().expect("all 16 slots blocked");
    assert_eq!(bind_err.kind(), ErrorKind::AlreadyExists, "{bind_err}");
    assert!(
        bind_err.to_string().contains("not a lock file"),
        "{bind_err}"
    );
    assert!(dead_f.exists() && fs::read(&bad_lock).unwrap() == b"not-a-lock");

    let uid = uid_of(near);
    let (done, fallback_err) = sweep_dir_with(near, Some(&dead_f), uid, deny_read);
    assert!(!done && fallback_err.unwrap().kind() == ErrorKind::AlreadyExists);

    drop(live.pop());
    fs::remove_file(near.join(format!("{OWN_NAME}e"))).unwrap();
    let (listener, held) = listen(&path).await.expect("free slot still binds");
    assert_eq!(held.side(), near.join(format!("{OWN_NAME}e")));
    assert!(leads_to(&path, &listener));
    drop((held, live));

    let dir2 = tempfile::tempdir().unwrap();
    let [dead_pub, dead_side] = ["dead.sock", ".smg-a1"].map(|n| dir2.path().join(n));
    dead_pair(&dead_side, &dead_pub);
    let bad_pub_lock = lock_name(&dead_pub);
    fs::write(&bad_pub_lock, b"sentinel").unwrap();
    let (out2, lines2) = logged_val(|| sweep_dir(dir2.path(), None));
    assert!(out2.0 && out2.1.unwrap().kind() == ErrorKind::AlreadyExists);
    assert_one_warning(
        &lines2,
        &[bad_pub_lock.to_str().unwrap(), "not a lock file"],
    );
    assert!(dead_side.exists() && dead_pub.exists());

    let ro = tempfile::tempdir().unwrap();
    let dead_ro = ro.path().join(".smg-a1");
    dead_socket(&dead_ro);
    fs::write(lock_name(&dead_ro), LOCK_MAGIC).unwrap();
    let _restore = chmod(ro.path(), 0o555);
    if fs::write(ro.path().join("probe"), b"").is_err() {
        let (res, lines3) = logged_val(|| reclaim_dead_side(&dead_ro, &[], uid));
        assert_eq!(res.unwrap_err().kind(), ErrorKind::PermissionDenied);
        assert!(lines3
            .iter()
            .any(|l| l.contains(dead_ro.to_str().unwrap()) && l.contains("Permission denied")));
    }
}

#[tokio::test]
async fn connect_handshake_enforces_startup_ceiling_across_all_ipc_binds() {
    let ceiling = Duration::from_millis(10);
    for (which, want_stage) in [
        ("input", "bind"),
        ("output", "bind"),
        ("handshake", "handshake bind"),
    ] {
        let ns = IpcNamespace::new().unwrap();
        let [hs, inp, out] = [
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        ];
        let target = match which {
            "input" => &inp,
            "output" => &out,
            _ => &hs,
        };
        let locked_path = Path::new(target.strip_prefix("ipc://").unwrap());
        let holder = try_lock_once(&lock_name(locked_path)).unwrap().unwrap();
        let budget = crate::StartupBudget {
            silence: Duration::from_secs(10),
            ceiling: Some(ceiling),
            liveness: None,
        };
        let err = connect_handshake(&hs, 1, &inp, &out, budget)
            .await
            .err()
            .unwrap();
        assert!(
            matches!(err, crate::Error::StartupCeiling { stage, ceiling: c } if stage == want_stage && c == ceiling),
            "{which}: expected StartupCeiling({want_stage}), got {err:?}"
        );
        drop(holder);
        let dir = locked_path.parent().unwrap();
        wait_until(|| names(dir).is_empty() && !matches!(SWEEPS.lock().get(dir), Some(None))).await;
    }
}

#[tokio::test]
async fn dead_socket_probe_errors_warn_and_preserve_cause_without_deleting() {
    let dir = tempfile::tempdir().unwrap();
    let fake = dir.path().join(".smg-f");
    for kind in [ErrorKind::InvalidInput, ErrorKind::PermissionDenied] {
        let (res, lines) = logged_val(|| probe_dead(&fake, Err(kind.into())));
        assert_eq!(res.unwrap_err().kind(), kind);
        assert_one_warning(&lines, &[fake.to_str().unwrap()]);
    }
    for live_res in [
        Ok(()),
        Err(ErrorKind::InvalidInput.into()),
        Err(ErrorKind::WouldBlock.into()),
        Err(ErrorKind::NotFound.into()),
        Err(Error::from_raw_os_error(UNIX_ABI.1[0].unwrap())),
        Err(Error::from_raw_os_error(UNIX_ABI.1[1].unwrap())),
    ] {
        let (res, lines) = logged_val(|| probe_dead(&fake, Ok(live_res)));
        assert!(!res.unwrap() && lines.is_empty(), "{lines:?}");
    }
    assert!(probe_dead(&fake, Ok(Err(ErrorKind::ConnectionRefused.into()))).unwrap());
    let (denied, lines) =
        logged_val(|| probe_dead(&fake, Ok(Err(ErrorKind::PermissionDenied.into()))));
    assert_eq!(denied.unwrap_err().kind(), ErrorKind::PermissionDenied);
    assert_one_warning(&lines, &[fake.to_str().unwrap()]);

    let uid = uid_of(dir.path());
    let [live_dg, live_st] = [".smg-1", ".smg-2"].map(|n| dir.path().join(n));
    let (_dg, _st) = (
        UnixDatagram::bind(&live_dg).unwrap(),
        UnixListener::bind(&live_st).unwrap(),
    );
    fs::write(lock_name(&live_st), b"sentinel").unwrap();
    assert!(logged(|| {
        assert!(dead_id(&live_dg, uid).unwrap().is_none());
        assert!(dead_id(&live_st, uid).unwrap().is_none());
        assert!(!reclaim_dead_side(&live_st, &[], uid).unwrap());
    })
    .is_empty());

    let path = longest_path(dir.path(), "h.sock");
    let near = path.parent().unwrap();
    let live = live_sides(near, 0..15);
    let dead_f = near.join(format!("{OWN_NAME}f"));
    dead_socket(&dead_f);
    let before = file_at(&dead_f).unwrap();
    let restore = chmod(&dead_f, 0o000);
    let probe = UnixDatagram::unbound().unwrap().connect(&dead_f).err();
    if probe.is_some_and(|e| e.kind() == ErrorKind::PermissionDenied) {
        let (out, lines) = logged_val(|| sweep_dir(near, None));
        assert!(out.0 && out.1.unwrap().kind() == ErrorKind::PermissionDenied);
        assert_one_warning(&lines, &[dead_f.to_str().unwrap()]);
        let bind_err = listen(&path).await.err().unwrap();
        assert_eq!(bind_err.kind(), ErrorKind::PermissionDenied, "{bind_err}");
        assert_eq!(file_at(&dead_f).unwrap(), before);
    }
    drop(restore);
    let (listener, held) = listen(&path).await.expect("reclaims after chmod 0700");
    assert!(leads_to(&path, &listener));
    drop((held, live));
}

#[tokio::test]
async fn unreadable_dir_and_entry_errors_preserve_cause_when_recovery_blocked() {
    let dir = tempfile::tempdir().unwrap();
    let uid = uid_of(dir.path());
    let [live_side, dead_side, dead_pub, dead_solo] =
        [".smg-a0", ".smg-a1", "old.sock", ".smg-b2"].map(|n| dir.path().join(n));
    let _live = UnixListener::bind(&live_side).unwrap();
    dead_pair(&dead_side, &dead_pub);
    dead_socket(&dead_solo);

    let (out, lines) = logged_val(|| sweep_dir_with(dir.path(), Some(&dead_side), uid, deny_read));
    assert!(!out.0 && out.1.unwrap().kind() == ErrorKind::PermissionDenied);
    assert_one_warning(&lines, &[dir.path().to_str().unwrap()]);
    assert!(dead_side.exists() && dead_pub.exists());
    let (lo, ll) = logged_val(|| sweep_dir_with(dir.path(), Some(&live_side), uid, deny_read));
    assert!(matches!(lo, (false, None)) && ll.is_empty());

    let mixed: DirRead = |d| {
        let it = [
            Err(ErrorKind::InvalidData.into()),
            Ok(d.join(".smg-b2")),
            Err(ErrorKind::PermissionDenied.into()),
        ];
        Ok(Box::new(it.into_iter()))
    };
    let (eo, el) = logged_val(|| sweep_dir_with(dir.path(), None, uid, mixed));
    assert!(eo.0 && eo.1.unwrap().kind() == ErrorKind::InvalidData && el.len() == 2);
    assert!(!dead_solo.exists());

    let max_dir = tempfile::tempdir().unwrap();
    let path = longest_path(max_dir.path(), "h.sock");
    let near = path.parent().unwrap();
    dead_pairs_16(near);
    let restore = chmod(near, 0o333);
    if fs::read_dir(near).is_err() {
        let err = listen(&path).await.err().unwrap();
        assert_eq!(err.kind(), ErrorKind::PermissionDenied, "{err}");
    }
    drop(restore);
    assert_eq!(visible_and_sides(near).1, 16);
    let (listener, held) = listen(&path).await.expect("reclaims after 0o700");
    assert!(leads_to(&path, &listener));
    drop(held);

    let live_dir = tempfile::tempdir().unwrap();
    let lpath = longest_path(live_dir.path(), "h.sock");
    let lnear = lpath.parent().unwrap();
    let _all_live = live_sides(lnear, 0..16);
    let _restore_live = chmod(lnear, 0o333);
    if fs::read_dir(lnear).is_err() {
        let err = listen(&lpath).await.err().unwrap();
        assert_eq!(err.kind(), ErrorKind::AddrInUse, "{err}");
    }
}

#[tokio::test]
async fn two_hex_digit_namespace_spreads_probes_past_an_occupied_16_name_group() {
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "in.sock");
    let near = path.parent().unwrap();
    assert_eq!(side_names(&path, 0)().unwrap(), near.join(".smg-00"));

    let live: Vec<_> = (0x30..=0x3f_usize)
        .map(|b| {
            let l = UnixListener::bind(near.join(format!("{OWN_NAME}{b:02x}"))).unwrap();
            l.set_nonblocking(true).unwrap();
            l
        })
        .collect();
    for seed in 0..=0xff_u64 {
        let (listener, held) = listen_beside(side_names(&path, seed), &path)
            .await
            .unwrap_or_else(|e| panic!("seed 0x{seed:02x} trapped in .smg-3*: {e}"));
        let name = held.side().file_name().unwrap().to_str().unwrap();
        assert!(!name.starts_with(".smg-3"), "seed 0x{seed:02x} used {name}");
        assert!(leads_to(&path, &listener));
    }
    for _ in 0..32 {
        let (listener, _held) = listen(&path).await.expect("random seed binds");
        assert!(leads_to(&path, &listener));
    }
    for l in &live {
        assert_eq!(l.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
    }
}
