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

type Bound = (UnixListener, IpcPath);

/// Prevents a parallel `Command::new` `fork()` from briefly inheriting a `UnixListener` fd before
/// `execve()` closes `O_CLOEXEC` descriptors while a test immediately expects `ECONNREFUSED`.
static FORK_GATE: RwLock<()> = RwLock::new(());

fn dead_socket(path: &Path) {
    let _guard = FORK_GATE.read().unwrap();
    drop(UnixListener::bind(path).unwrap());
}

impl IpcPath {
    fn side(&self) -> &Path {
        &self.1
    }

    fn file(&self) -> FileId {
        self.2
    }
}

async fn listen(path: &Path) -> Result<Bound> {
    listen_beside(|| side_name(path), path).await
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

fn logged(run: impl FnOnce()) -> Vec<String> {
    let lines = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(Log(Arc::clone(&lines)), run);
    let mut lines = lines.lock().unwrap();
    mem::take(&mut *lines)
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
    for _ in 0..100 {
        yield_now().await;
    }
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
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut socket = PullSocket::new();
    runtime.block_on(bind(&mut socket, &path)).unwrap();
    assert!(answers(&path));
    drop(runtime);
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
    let [handshake, input, output] = [
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    ];
    let (transport, engine) = tokio::join!(
        connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10)),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            default_ready_response()
        ),
    );
    let path = |address: &str| PathBuf::from(address.strip_prefix("ipc://").unwrap());
    let connected = Connected {
        transport: transport.unwrap(),
        input: path(&input),
        output: path(&output),
        _engine: engine.unwrap(),
        _ns: ns,
    };
    settle().await;
    assert!(!path(&handshake).exists());
    connected
}

async fn settle() {
    for _ in 0..100 {
        yield_now().await;
    }
}

#[tokio::test]
async fn a_transports_path_stays_with_the_field_that_is_moved_out_of_it() {
    let Connected {
        transport,
        input,
        output,
        _engine,
        _ns,
    } = connected().await;
    let ConnectedTransport {
        input_send,
        input_recv,
        output_socket,
        ..
    } = transport;
    let there = || [&input, &output].map(|path| answers(path));
    drop(input_send);
    settle().await;
    assert_eq!(there(), [true, true]);
    drop(input_recv);
    settle().await;
    assert_eq!(there(), [false, true]);
    drop(output_socket);
    settle().await;
    assert_eq!(there(), [false, false]);
    assert!(!input.exists() && !output.exists());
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
    let (listener, held) = listen_beside(|| Ok(side.to_path_buf()), path)
        .await
        .unwrap();
    let mut listening = PullSocket::new();
    listening.bind_listener(listener).await.unwrap();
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
    let (second, held_two) = bound.unwrap();
    assert_eq!(
        unrelated.accept().unwrap_err().kind(),
        ErrorKind::WouldBlock,
        "probing live side_b must not wake or enqueue on accept()"
    );
    assert!(leads_to(&other, &second));
    assert!(leads_to(&side_b, &unrelated));

    for _ in 0..MAX_WAITS * 2 {
        yield_now().await;
    }

    let mut listening_two = PullSocket::new();
    listening_two.bind_listener(second).await.unwrap();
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
    let first = std::future::poll_fn(|cx| std::task::Poll::Ready(binding.as_mut().poll(cx))).await;
    assert!(first.is_pending(), "contended listen must yield");
    let mut ticks = 0_usize;
    for _ in 0..3 {
        yield_now().await;
        ticks += 1;
    }
    assert_eq!(ticks, 3);
    drop(holder);
    let (listener, mut held) = binding.await.expect("bind completes once lock frees");
    assert!(leads_to(&path, &listener));

    // 2. Contended unlink_path (used by close()): same single-worker non-blocking proof.
    let holder = try_lock_once(&lock_name(&path)).unwrap().unwrap();
    {
        let mut unlinking = pin!(held.unlink_path());
        let first =
            std::future::poll_fn(|cx| std::task::Poll::Ready(unlinking.as_mut().poll(cx))).await;
        assert!(first.is_pending(), "contended unlink_path must yield");
        for _ in 0..3 {
            yield_now().await;
        }
        drop(holder);
        unlinking.await;
    }
    drop(held);
    assert!(names(dir.path()).is_empty());

    // 3. End-to-end attach + close under contention on the single worker.
    let holder = try_lock_once(&lock_name(&path)).unwrap().unwrap();
    let mut socket = PullSocket::new();
    let (attached, ()) = tokio::join!(attach(&mut socket, &path), async {
        for _ in 0..3 {
            yield_now().await;
        }
        drop(holder);
    });
    let closing = attached.expect("attach completes after lock release");
    assert!(answers(&path));
    let holder = try_lock_once(&lock_name(&path)).unwrap().unwrap();
    drop(socket);
    tokio::join!(closing, async {
        for _ in 0..3 {
            yield_now().await;
        }
        drop(holder);
    });
    assert!(names(dir.path()).is_empty());
}

#[tokio::test]
async fn a_dangling_symlink_at_the_lock_name_is_refused_without_creating_its_target() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let lock_path = dir.path().join(".smg-lock-in.sock");
    let target = dir.path().join("missing-target");
    symlink(&target, &lock_path).unwrap();

    let mut pauses = 0;
    let err = lock(&path, || {
        pauses += 1;
        async {}
    })
    .await
    .err()
    .unwrap();
    assert_eq!(pauses, 0);
    #[cfg(target_os = "linux")]
    assert_eq!(err.raw_os_error(), Some(40), "{err}");
    assert_ne!(err.kind(), ErrorKind::WouldBlock, "{err}");
    assert!(!target.exists(), "dangling symlink target was created");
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
    let path = dir.path().join("in.sock");
    let target = dir.path().join("target");
    fs::write(&target, LOCK_MAGIC).unwrap();
    symlink(&target, dir.path().join(".smg-lock-in.sock")).unwrap();

    let mut pauses = 0;
    let err = lock(&path, || {
        pauses += 1;
        async {}
    })
    .await
    .err()
    .unwrap();
    assert_eq!(pauses, 0);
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
        let path = dir.path().join("in.sock");
        let lock_path = dir.path().join(".smg-lock-in.sock");
        fs::write(&lock_path, body).unwrap();
        let before = file_at(&lock_path).unwrap();

        let mut pauses = 0;
        let err = lock(&path, || {
            pauses += 1;
            async {}
        })
        .await
        .err()
        .unwrap();
        assert_eq!(err.kind(), ErrorKind::AlreadyExists);
        assert_eq!(pauses, 0);
        assert_eq!(fs::read(&lock_path).unwrap(), body);
        assert_eq!(file_at(&lock_path).unwrap(), before);

        let bind_err = listen(&path).await.err().unwrap();
        assert_eq!(bind_err.kind(), ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&lock_path).unwrap(), body);
        assert_eq!(file_at(&lock_path).unwrap(), before);
        assert_eq!(names(dir.path()), [".smg-lock-in.sock"]);
    }
}

#[tokio::test]
async fn a_stale_lock_file_with_our_magic_is_adopted_and_removed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let lock_path = dir.path().join(".smg-lock-in.sock");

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
    let path = dir.path().join("in.sock");
    let lock_path = dir.path().join(".smg-lock-in.sock");
    let status = {
        let _guard = FORK_GATE.write().unwrap();
        Command::new("mkfifo").arg(&lock_path).status().unwrap()
    };
    assert!(status.success(), "mkfifo failed: {status}");

    let mut pauses = 0;
    let err = lock(&path, || {
        pauses += 1;
        async {}
    })
    .await
    .err()
    .unwrap();
    assert_eq!(err.kind(), ErrorKind::AlreadyExists);
    assert_eq!(pauses, 0);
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
    fs::set_permissions(&sub, fs::Permissions::from_mode(0o000)).unwrap();
    let probe = fs::symlink_metadata(&sub_lock);
    if probe.is_err() {
        let err = adopt_lock(&sub_lock, fd).err().expect("metadata error");
        assert_eq!(err.kind(), ErrorKind::PermissionDenied, "{err}");
        assert!(
            err.to_string().contains(sub_lock.to_str().unwrap()),
            "error must name lock path: {err}"
        );
    }
    fs::set_permissions(&sub, fs::Permissions::from_mode(0o700)).unwrap();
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
                let rt = tokio::runtime::Builder::new_current_thread()
                    .build()
                    .unwrap();
                rt.block_on(async {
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
        if case == "Is a directory" {
            fs::create_dir(near.join(".smg-lock-in.sock")).unwrap();
        } else {
            fs::set_permissions(&near, fs::Permissions::from_mode(0o555)).unwrap();
            if fs::write(near.join("file"), b"").is_ok() {
                continue;
            }
        }
        let lines = logged(|| drop(held));
        if case == "Is a directory" {
            assert_one_warning(&lines, &[path.to_str().unwrap(), case]);
        } else {
            assert_eq!(lines.len(), 2, "{lines:?}");
            assert!(lines[0].contains(path.to_str().unwrap()) && lines[0].contains(case));
            assert!(lines[1].contains(side.to_str().unwrap()) && lines[1].contains(case));
        }
        assert!(leads_to(&path, &listener), "{case}");
        fs::set_permissions(&near, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let named = dir.path().join("directory");
    fs::create_dir(&named).unwrap();
    let own = OwnFile(named.clone(), File::open(&named).unwrap());
    let lines = logged(|| drop(own));
    assert_one_warning(&lines, &[named.to_str().unwrap()]);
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
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o333)).unwrap();
    let (listener, held) = listen(&path).await.unwrap();
    assert!(leads_to(&path, &listener));
    assert!(logged(|| drop(held)).is_empty());
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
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
    let stale = dir.path().join(".smg-0123456789abcdef");
    dead_socket(&stale);
    let path = dir.path().join("in.sock");
    let (listener, held) = listen(&path).await.unwrap();
    assert!(leads_to(&path, &listener));
    assert!(!stale.exists(), "non-colliding dead side must be swept");
    assert_eq!(visible_and_sides(dir.path()), (vec!["in.sock".into()], 1));
    drop(held);

    let opaque = tempfile::tempdir().unwrap();
    let side = opaque.path().join(".smg-a");
    let target = opaque.path().join("in.sock");
    dead_socket(&side);
    fs::set_permissions(opaque.path(), fs::Permissions::from_mode(0o333)).unwrap();
    let (bound, taken) = listen_with(std::slice::from_ref(&side), &target).await;
    let (listener, held) = bound.expect("collided dead side reclaimed in 0333 dir");
    assert_eq!(taken, 1);
    assert!(leads_to(&target, &listener));
    drop(held);
    fs::set_permissions(opaque.path(), fs::Permissions::from_mode(0o700)).unwrap();
    assert!(names(opaque.path()).is_empty());
}

#[tokio::test]
async fn reclaim_side_enforces_exclusion_and_skips_live_linked_or_non_side_entries() {
    let dir = tempfile::tempdir().unwrap();
    let live_nlink1 = dir.path().join(".smg-a");
    let live_listener = UnixListener::bind(&live_nlink1).unwrap();
    live_listener.set_nonblocking(true).unwrap();

    let pub_live = dir.path().join("live.sock");
    let (_l2, held_live) = listen(&pub_live).await.unwrap();

    let dead_nlink2 = dir.path().join(".smg-c");
    let pub_dead = dir.path().join("dead.sock");
    {
        let _l = UnixListener::bind(&dead_nlink2).unwrap();
        fs::hard_link(&dead_nlink2, &pub_dead).unwrap();
    }

    let reg = dir.path().join(".smg-d");
    fs::write(&reg, b"keep").unwrap();
    let dead_target = dir.path().join("target.sock");
    dead_socket(&dead_target);
    let link = dir.path().join(".smg-e");
    symlink(&dead_target, &link).unwrap();

    let empty_hex = dir.path().join(".smg-");
    let non_hex = dir.path().join(".smg-lock-x");
    let too_long_hex = dir.path().join(".smg-0123456789abcdef0");
    for special in [&empty_hex, &non_hex, &too_long_hex] {
        dead_socket(special);
    }

    for protected in [
        &live_nlink1,
        &held_live.side().to_path_buf(),
        &dead_nlink2,
        &reg,
        &link,
        &empty_hex,
        &non_hex,
        &too_long_hex,
    ] {
        assert!(
            !reclaim_side(protected),
            "must skip {}",
            protected.display()
        );
        assert!(
            fs::symlink_metadata(protected).is_ok(),
            "removed {}",
            protected.display()
        );
    }
    assert_eq!(
        live_listener.accept().unwrap_err().kind(),
        ErrorKind::WouldBlock
    );

    let dead_f = dir.path().join(".smg-f");
    dead_socket(&dead_f);
    let held_lock = try_lock_once(&lock_name(&dead_f)).unwrap().unwrap();
    assert!(!reclaim_side(&dead_f), "must respect per-side lock");
    assert!(dead_f.exists());
    drop(held_lock);
    assert!(reclaim_side(&dead_f), "reclaims once lock is free");
    assert!(!dead_f.exists());
}

const UNCLEAN_EXIT_ENV: &str = "SMG_IPC_UNCLEAN_EXIT_HELPER_PATH";

#[test]
fn unclean_exit_child_helper() {
    let Ok(raw) = std::env::var(UNCLEAN_EXIT_ENV) else {
        return;
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let bound = rt.block_on(listen(Path::new(&raw))).unwrap();
    mem::forget(bound);
    #[expect(
        clippy::disallowed_methods,
        reason = "simulates unclean exit without Drop"
    )]
    std::process::exit(0);
}

#[tokio::test]
async fn restarting_after_a_process_exits_without_drop_reclaims_its_side_socket() {
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "h.sock");
    let near = path.parent().unwrap();
    let status = {
        let _guard = FORK_GATE.write().unwrap();
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ipc_path::tests::unclean_exit_child_helper",
                "--quiet",
            ])
            .env(UNCLEAN_EXIT_ENV, &path)
            .status()
            .unwrap()
    };
    assert!(status.success(), "child helper failed: {status}");
    assert_eq!(visible_and_sides(near), (vec!["h.sock".into()], 1));

    // Simulate restart sweep removing only the public endpoint, leaving the child's dead side.
    fs::remove_file(&path).unwrap();
    let old_sides = names(near);
    assert_eq!(old_sides.len(), 1);
    assert!(!answers(&near.join(&old_sides[0])));

    let (listener, held) = listen(&path).await.unwrap();
    assert!(leads_to(&path, &listener));
    assert!(leads_to(held.side(), &listener));
    assert_eq!(visible_and_sides(near), (vec!["h.sock".into()], 1));
    drop(held);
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
                        let rt = tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .build()
                            .unwrap();
                        start.wait();
                        rt.block_on(listen(&path)).map(|bound| (path, bound))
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
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                rt.block_on(async {
                    for _ in 0..200 {
                        match listen(&path).await {
                            Ok((listener, mut held)) => {
                                assert!(leads_to(&path, &listener));
                                bound.fetch_add(1, Ordering::Relaxed);
                                held.unlink_path().await;
                            }
                            Err(error) => assert!(
                                matches!(
                                    error.kind(),
                                    ErrorKind::AddrInUse | ErrorKind::WouldBlock
                                ),
                                "{error}"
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
        "no .smg-* files may stay: {:?}",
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
