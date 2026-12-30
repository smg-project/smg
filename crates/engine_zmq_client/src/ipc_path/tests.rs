use std::{
    fmt::{Debug, Write},
    os::unix::{
        fs::{symlink, PermissionsExt},
        net::UnixStream,
    },
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Barrier, Mutex,
    },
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

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|file| file.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// A path named `name` in a new directory below `dir`, as long as a socket's path can be.
fn longest_path(dir: &Path, name: &str) -> PathBuf {
    let filled = |fill: usize| dir.join("d".repeat(fill)).join(name);
    let fits = |path: &PathBuf| SocketAddr::from_pathname(path).is_ok();
    let path = (1..200).map(filled).take_while(fits).last().unwrap();
    fs::create_dir(path.parent().unwrap()).unwrap();
    path
}

/// Whether a dial of `path` reaches `listener`, and not another one.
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

/// The lines `run` writes to the log.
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

/// `first_closing` ends once zeromq has run the first socket's own unlink.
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
    assert_eq!(names(dir.path()), ["in.sock"]);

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

/// Dropped with its runtime, a socket has no task left that could close it.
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

/// Every task that can go on has gone on.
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

#[test]
fn a_path_is_the_only_name_of_its_socket_and_goes_with_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (listener, held) = listen(&path).unwrap();
    assert_eq!(names(dir.path()), ["in.sock"]);
    assert_eq!(fs::symlink_metadata(&path).unwrap().nlink(), 1);
    assert!(leads_to(&path, &listener));
    assert!(logged(|| drop(held)).is_empty());
    assert!(names(dir.path()).is_empty());
}

#[test]
fn a_path_that_exists_is_refused_and_left_as_it_was() {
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

        let refused = listen(&path).err().expect(kind);
        assert_eq!(refused.kind(), ErrorKind::AddrInUse, "{kind}");
        let after = (names(dir.path()), file_at(&path).unwrap());
        assert_eq!(after, before, "{kind}");
        assert!(live.is_none_or(|live| leads_to(&path, &live)), "{kind}");
    }
}

/// A closing socket whose side name is `side`.
async fn closing_beside(side: &Path, path: &Path) -> impl Future<Output = ()> {
    let (listener, held) = listen_beside(|| Ok(side.to_path_buf()), path).unwrap();
    let mut listening = PullSocket::new();
    listening.bind_listener(listener).await.unwrap();
    close(held, listening)
}

#[tokio::test]
async fn no_path_can_be_a_side_name_that_zeromq_still_unlinks() {
    let dir = tempfile::tempdir().unwrap();
    let [side, one, other] = [".smg-a", "one", "other"].map(|name| dir.path().join(name));
    let closing = closing_beside(&side, &one).await;

    let refused = listen(&side).err().unwrap();
    assert_eq!(refused.kind(), ErrorKind::InvalidInput);
    assert!(refused.to_string().contains(OWN_NAME), "{refused}");

    let (second, _other) = listen_beside(|| Ok(side.clone()), &other).unwrap();
    closing.await;
    assert!(leads_to(&other, &second));
    assert_eq!(names(dir.path()), ["other"]);
}

/// The other bind has bound the side name and not linked its path to it yet.
#[tokio::test(start_paused = true)]
async fn a_side_name_that_another_bind_has_is_left_to_it() {
    let dir = tempfile::tempdir().unwrap();
    let [side, path] = [".smg-a", "in.sock"].map(|name| dir.path().join(name));
    let mut closing = pin!(closing_beside(&side, &path).await);
    let other = UnixListener::bind(&side).unwrap();
    for _ in 0..MAX_WAITS / 2 {
        assert!(closing.as_mut().now_or_never().is_none());
        sleep(PAUSE).await;
    }
    assert!(leads_to(&side, &other));
    fs::remove_file(&side).unwrap();
    closing.await;
    assert!(names(dir.path()).is_empty());

    let abandoned = closing_beside(&side, &path).await;
    drop(UnixListener::bind(&side).unwrap());
    abandoned.await;
    assert!(names(dir.path()).is_empty(), "a file no bind takes away");
}

#[tokio::test]
async fn a_placeholder_is_removed_unless_another_file_has_its_name() {
    let dir = tempfile::tempdir().unwrap();
    let side = dir.path().join(".smg-a");
    let own = placeholder(side.clone()).await.expect("a free name");
    assert_eq!(names(dir.path()), [".smg-a"]);
    drop(own);
    assert!(names(dir.path()).is_empty());

    let own = placeholder(side.clone()).await;
    fs::remove_file(&side).unwrap();
    let other = UnixListener::bind(&side).unwrap();
    drop(own);
    assert!(leads_to(&side, &other));

    let nowhere = dir.path().join("missing").join(".smg-a");
    let made = placeholder(nowhere).now_or_never();
    assert!(made.expect("nothing to wait for").is_none());
}

/// Binds `path` with the side names `sides` in turn; also says how many of them it took.
fn listen_with(sides: &[PathBuf], path: &Path) -> (Result<Bound>, usize) {
    let mut taken = 0;
    let side_name = || {
        taken += 1;
        Ok(sides[taken - 1].clone())
    };
    let bound = listen_beside(side_name, path);
    (bound, taken)
}

#[test]
fn a_side_name_that_is_taken_is_passed_over_and_left_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let [live, file, free] = ["live", "file", "free"].map(|name| dir.path().join(name));
    let other = UnixListener::bind(&live).unwrap();
    fs::write(&file, b"kept").unwrap();

    let (bound, taken) = listen_with(&[live.clone(), file.clone(), free], &path);
    let (listener, _held) = bound.unwrap();
    assert_eq!(taken, 3);
    assert!(leads_to(&path, &listener));
    assert!(leads_to(&live, &other));
    assert_eq!(fs::read(&file).unwrap(), b"kept");
    assert_eq!(names(dir.path()), ["file", "in.sock", "live"]);

    let (refused, taken) = listen_with(&vec![live; 99], &dir.path().join("out.sock"));
    assert_eq!(refused.err().unwrap().kind(), ErrorKind::AddrInUse);
    assert_eq!(taken, MAX_SIDE_ATTEMPTS);
    assert_eq!(names(dir.path()), ["file", "in.sock", "live"]);
}

/// The path's directory is away for the first link, which then fails as the link of a side name
/// that a late unlink took does.
#[test]
fn a_link_that_finds_a_name_gone_is_tried_again() {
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
    let (listener, held) = listen_beside(side_name, &path).unwrap();
    assert!(leads_to(&path, &listener));
    drop(held);
    assert_eq!(taken, 2);
    assert_eq!(names(dir.path()), ["away", "real"]);
    assert!(names(&real).is_empty());
}

#[test]
fn a_bind_that_no_other_side_name_would_help_is_not_tried_again() {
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
        let (failed, taken) = listen_with(&vec![side.clone(); 99], path);
        assert_eq!(failed.err().expect(case).kind(), kind, "{case}");
        assert_eq!(taken, 1, "{case}");
        assert_eq!(names(dir.path()), ["file", "in.sock"], "{case}");
    }
    assert!(leads_to(&path, &live));

    let missing = dir.path().join("missing").join("in.sock");
    assert_eq!(listen(&missing).err().unwrap().kind(), ErrorKind::NotFound);
}

#[test]
fn a_side_name_that_cannot_be_removed_fails_the_bind_and_the_path_goes() {
    let dir = tempfile::tempdir().unwrap();
    let [path, side] = ["in.sock", "side"].map(|name| dir.path().join(name));
    let denied = || Err(ErrorKind::PermissionDenied.into());
    let all_but_the_side = |name: &Path| {
        if name == side {
            return denied();
        }
        fs::remove_file(name)
    };

    let lines = logged(|| {
        let failed = listen_by(side.clone(), &path, all_but_the_side);
        let error = failed.err().expect("the side name stays");
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
    });
    assert_eq!(names(dir.path()), ["side"], "the path was taken back");
    assert!(lines.is_empty(), "{lines:?}");

    fs::remove_file(&side).unwrap();
    let lines = logged(|| {
        let failed = listen_by(side.clone(), &path, |_| denied());
        assert_eq!(failed.err().unwrap().kind(), ErrorKind::PermissionDenied);
    });
    assert_one_warning(&lines, &[path.to_str().unwrap(), "permission denied"]);

    // The path is another socket's here, and the failed bind leaves it alone.
    fs::remove_file(&side).unwrap();
    let before = file_at(&path).unwrap();
    let failed = listen_by(side.clone(), &path, all_but_the_side);
    assert_eq!(failed.err().unwrap().kind(), ErrorKind::PermissionDenied);
    assert_eq!(file_at(&path).unwrap(), before);
}

#[test]
fn a_bind_that_does_not_get_the_paths_lock_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let [path, other] = ["in.sock", "out.sock"].map(|name| dir.path().join(name));
    let taken = lock(&path, || {}).unwrap();
    let locked = [".smg-lock-in.sock"];
    assert_eq!(names(dir.path()), locked);
    let refused = listen(&path).err().unwrap();
    assert_eq!(refused.kind(), ErrorKind::WouldBlock);
    assert!(refused.to_string().contains(locked[0]), "{refused}");
    assert_eq!(names(dir.path()), locked);
    let (listener, _held) = listen(&other).expect("the lock is the first path's alone");
    assert!(leads_to(&other, &listener));

    drop(taken);
    let (listener, _held) = listen(&path).unwrap();
    assert!(leads_to(&path, &listener));
}

#[test]
fn a_bind_holds_the_paths_lock_until_the_path_leads_to_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let side_name = || {
        assert!(lock(&path, || {}).is_err(), "a removal can start now");
        side_name(&path)
    };
    let _bound = listen_beside(side_name, &path).unwrap();
    assert!(lock(&path, || {}).is_ok());
}

#[test]
fn a_removal_that_does_not_get_the_paths_lock_leaves_the_path_and_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (listener, held) = listen(&path).unwrap();
    let taken = lock(&path, || {}).unwrap();
    let lines = logged(|| drop(held));
    assert_one_warning(&lines, &[path.to_str().unwrap(), "no lock on"]);
    assert!(leads_to(&path, &listener));

    drop(taken);
    fs::remove_file(&path).unwrap();
    assert!(listen(&path).is_ok());
}

/// The path changes hands while its removal waits, so a removal that looked before it had the lock
/// would take the new socket's file.
#[test]
fn a_removal_looks_at_the_path_once_it_has_the_lock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (_listener, held) = listen(&path).unwrap();
    let mut taken = Some(lock(&path, || {}).unwrap());
    let mut other = None;
    let removed = held.remove(|| {
        fs::remove_file(&path).unwrap();
        other = Some(UnixListener::bind(&path).unwrap());
        taken = None;
    });
    assert!(removed.is_ok());
    assert!(leads_to(&path, &other.expect("the removal waited")));
}

#[test]
fn a_lock_is_tried_100_times_and_the_last_one_counts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let mut taken = Some(lock(&path, || {}).unwrap());
    let mut pauses = 0;
    assert!(lock(&path, || pauses += 1).is_err());
    assert_eq!(pauses, 100);

    let mut left = pauses - 1;
    let last = lock(&path, || {
        left -= 1;
        if left == 0 {
            taken = None;
        }
    });
    assert!(last.is_ok());
    assert_eq!(names(dir.path()), [".smg-lock-in.sock"]);
    drop(last);
    assert!(names(dir.path()).is_empty());
}

/// A lock on a file that is not the one at the lock's name keeps nobody out.
#[test]
fn a_lock_on_another_file_than_the_one_at_its_name_is_not_taken() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let target = dir.path().join("target");
    fs::write(&target, b"").unwrap();
    symlink(&target, dir.path().join(".smg-lock-in.sock")).unwrap();
    assert!(lock(&path, || {}).is_err());
    assert_eq!(names(dir.path()), [".smg-lock-in.sock", "target"]);
}

#[test]
fn threads_hold_a_paths_lock_one_at_a_time() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (held, taken) = (AtomicBool::new(false), AtomicUsize::new(0));
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..500 {
                    if let Ok(_lock) = lock(&path, thread::yield_now) {
                        assert!(!held.swap(true, Ordering::Relaxed), "two hold it");
                        taken.fetch_add(1, Ordering::Relaxed);
                        held.store(false, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    assert!(taken.into_inner() > 0);
    assert!(names(dir.path()).is_empty());
}

#[test]
fn a_removal_that_fails_says_so() {
    let dir = tempfile::tempdir().unwrap();
    for case in ["Is a directory", "Permission denied"] {
        let near = dir.path().join(case);
        fs::create_dir(&near).unwrap();
        let path = near.join("in.sock");
        let (listener, held) = listen(&path).unwrap();
        if case == "Is a directory" {
            fs::create_dir(near.join(".smg-lock-in.sock")).unwrap();
        } else {
            fs::set_permissions(&near, fs::Permissions::from_mode(0o555)).unwrap();
            // No mode keeps root out.
            if fs::write(near.join("file"), b"").is_ok() {
                continue;
            }
        }
        let lines = logged(|| drop(held));
        assert_one_warning(&lines, &[path.to_str().unwrap(), case]);
        assert!(leads_to(&path, &listener), "{case}");
        fs::set_permissions(&near, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let named = dir.path().join("directory");
    fs::create_dir(&named).unwrap();
    let own = OwnFile {
        file: File::open(&named).unwrap(),
        path: named.clone(),
    };
    let lines = logged(|| drop(own));
    assert_one_warning(&lines, &[named.to_str().unwrap()]);
}

#[test]
fn a_removal_that_finds_the_path_or_its_directory_gone_is_silent() {
    let dir = tempfile::tempdir().unwrap();
    for gone in ["path", "directory"] {
        let near = dir.path().join(gone);
        fs::create_dir(&near).unwrap();
        let path = near.join("in.sock");
        let (_listener, held) = listen(&path).unwrap();
        fs::remove_file(&path).unwrap();
        if gone == "directory" {
            fs::remove_dir(&near).unwrap();
        }
        assert!(logged(|| drop(held)).is_empty(), "{gone}");
        assert_eq!(near.exists(), gone == "path");
    }
}

/// Other programs lock `/tmp`, and a directory of mode `0733` cannot be read by other users;
/// `0o333` leaves its owner what that leaves them.
#[test]
fn a_directory_that_is_locked_or_cannot_be_read_takes_a_bind_and_a_removal() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let other = File::open(dir.path()).unwrap();
    other.lock().unwrap();
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o333)).unwrap();
    let (listener, held) = listen(&path).unwrap();
    assert!(leads_to(&path, &listener));
    assert!(logged(|| drop(held)).is_empty());
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
    assert!(names(dir.path()).is_empty());
}

/// At the longest path a side name has one random digit, so the siblings' side names collide.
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
                        start.wait();
                        listen(&path).map(|bound| (path, bound))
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

/// A bind that loses the race is refused; one that wins it is never undone by another thread.
#[test]
fn a_path_that_threads_bind_and_drop_in_turn_leads_to_the_one_that_has_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let bound = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..200 {
                    match listen(&path) {
                        Ok((listener, _held)) => {
                            assert!(leads_to(&path, &listener));
                            bound.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(error) => assert!(
                            matches!(error.kind(), ErrorKind::AddrInUse | ErrorKind::WouldBlock),
                            "{error}"
                        ),
                    }
                }
            });
        }
    });
    assert!(bound.into_inner() > 0);
}

/// Once its listener is closed, only the pin keeps the first file's inode number from the second
/// one, and a file system that gives a number out again may give this one to another test's file.
#[test]
fn a_path_another_socket_took_is_left_to_it() {
    for round in 0..50 {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("in.sock");
        let (listener, held) = listen(&path).unwrap();
        let listener = (round == 0).then_some(listener);
        fs::remove_file(&path).unwrap();
        let other = UnixListener::bind(&path).unwrap();
        assert!(logged(|| drop(held)).is_empty());
        drop(listener);
        assert!(leads_to(&path, &other), "round {round}");
        assert_eq!(names(dir.path()), ["in.sock"]);
    }
}

#[test]
fn a_path_as_long_as_the_system_takes_is_bound() {
    let long = "a-name-longer-than-any-beside-it.sock";
    for name in ["h.sock", "in.sock", "engine-in.sock", long] {
        let dir = tempfile::tempdir().unwrap();
        let path = longest_path(dir.path(), name);
        let near = path.parent().unwrap();
        let side = side_name(&path).unwrap();
        let room = name.len().min(OWN_NAME.len() + 16);
        assert_eq!(side.file_name().unwrap().len(), room, "{name}");
        let (listener, held) = listen(&path).expect(name);
        assert!(leads_to(&path, &listener), "{name}");
        drop(held);
        assert!(names(near).is_empty());

        let over = near.join(format!("{name}+"));
        let refused = listen(&over).err().expect(name);
        let plain = UnixListener::bind(&over).unwrap_err();
        assert_eq!(refused.to_string(), plain.to_string(), "{name}");
        assert!(names(near).is_empty());
    }
}

#[test]
fn a_path_with_no_room_for_a_side_name_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "hsock");
    let refused = listen(&path).err().unwrap();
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
