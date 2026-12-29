use std::{
    os::unix::{
        fs::{symlink, PermissionsExt},
        net::UnixStream,
    },
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Barrier,
    },
    thread,
};

use zeromq::{prelude::Socket, PullSocket};

use super::*;
use crate::{
    mock_engine::{connect_to_frontend, default_ready_response, IpcNamespace},
    transport::{bind_socket, connect_handshake},
    EngineCoreClient, EngineId,
};

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|file| file.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// Whether a bind or a removal in `dir` would have to wait.
fn locked(dir: &Path) -> bool {
    let tried = File::open(dir).unwrap().try_lock();
    matches!(tried, Err(TryLockError::WouldBlock))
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

/// `close` returns once the socket's own unlink ran, which a drop leaves to a later time.
#[tokio::test]
async fn an_earlier_sockets_unlink_leaves_the_path_a_later_socket_bound() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let address = format!("ipc://{}", path.display());

    let (_, first, first_path) = bind_socket::<PullSocket>(&address).await.unwrap();
    fs::remove_file(&path).unwrap();
    let (_, second, second_path) = bind_socket::<PullSocket>(&address).await.unwrap();
    let _ = first.close().await;
    UnixStream::connect(&path).expect("the later socket answers after the earlier one's unlink");
    drop(first_path);
    UnixStream::connect(&path).expect("the later socket answers after the earlier path's drop");

    drop(second_path);
    assert!(
        names(dir.path()).is_empty(),
        "no file waits for zeromq's unlink"
    );
    let _ = second.close().await;
}

#[tokio::test]
async fn a_clients_paths_lead_to_its_sockets_until_it_is_dropped() {
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let (transport, engine) = tokio::join!(
        connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10)),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            default_ready_response()
        ),
    );
    let client = EngineCoreClient::new(transport.unwrap());
    let _engine = engine.unwrap();
    let path = |address: &str| PathBuf::from(address.strip_prefix("ipc://").unwrap());
    let data = [path(&input), path(&output)];
    assert!(!path(&handshake).exists());
    tokio::task::yield_now().await;
    for path in &data {
        UnixStream::connect(path).expect("a path of a live client");
    }

    drop(client);
    for _ in 0..100 {
        tokio::task::yield_now().await;
    }
    assert!(data.iter().all(|path| !path.exists()));
}

#[test]
fn a_path_is_the_only_name_of_its_socket_and_goes_with_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (listener, held) = listen(&path).unwrap();
    assert_eq!(names(dir.path()), ["in.sock"]);
    assert_eq!(fs::symlink_metadata(&path).unwrap().nlink(), 1);
    assert!(leads_to(&path, &listener));
    assert!(!locked(dir.path()), "a bound path holds up no other");
    drop(held);
    assert!(names(dir.path()).is_empty());
    assert!(!locked(dir.path()));
}

#[test]
fn a_path_that_exists_is_refused_and_left_as_it_was() {
    let kinds = [
        "live",
        "live.bind",
        "stale",
        "file",
        "link to live",
        "dangling link",
    ];
    for kind in kinds {
        let dir = tempfile::tempdir().unwrap();
        let (path, target) = (dir.path().join(kind), dir.path().join("target"));
        let live = match kind {
            "live" | "live.bind" => Some(UnixListener::bind(&path).unwrap()),
            "stale" => {
                drop(UnixListener::bind(&path).unwrap());
                None
            }
            "file" => {
                fs::write(&path, b"kept").unwrap();
                None
            }
            "link to live" => {
                symlink(&target, &path).unwrap();
                Some(UnixListener::bind(&target).unwrap())
            }
            _ => {
                symlink(&target, &path).unwrap();
                None
            }
        };
        let before = (names(dir.path()), file_at(&path).unwrap());

        let refused = listen(&path).err().expect(kind);
        assert_eq!(refused.kind(), ErrorKind::AddrInUse, "{kind}");
        let after = (names(dir.path()), file_at(&path).unwrap());
        assert_eq!(after, before, "{kind}");
        assert!(live.is_none_or(|live| leads_to(&path, &live)), "{kind}");
    }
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

    let sides = [live.clone(), file.clone(), path.clone(), free];
    let (bound, taken) = listen_with(&sides, &path);
    let (listener, _held) = bound.unwrap();
    assert_eq!(taken, 4);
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

    let never_a_file = dir.path().join("new").join("");
    let sides = vec![dir.path().join("side"); 99];
    let (failed, taken) = listen_with(&sides, &never_a_file);
    assert_eq!(failed.err().unwrap().kind(), ErrorKind::NotFound);
    assert_eq!(taken, MAX_SIDE_ATTEMPTS);
    assert_eq!(names(dir.path()), ["away", "real"]);
}

#[test]
fn a_bind_that_no_other_side_name_would_help_is_not_tried_again() {
    let dir = tempfile::tempdir().unwrap();
    let (path, file) = (dir.path().join("in.sock"), dir.path().join("file"));
    fs::write(&file, b"kept").unwrap();
    let live = UnixListener::bind(&path).unwrap();
    let (side, under_file) = (dir.path().join("side"), file.join("name"));
    let cases = [
        ("a taken path", &side, &path, ErrorKind::AddrInUse),
        (
            "a failed bind",
            &under_file,
            &path,
            ErrorKind::NotADirectory,
        ),
        (
            "a failed link",
            &side,
            &under_file,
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
fn a_bind_holds_the_locks_of_its_process_and_of_the_paths_own_directory() {
    let dir = tempfile::tempdir().unwrap();
    let side_name = || {
        assert!(locked(dir.path()), "no other process binds or removes now");
        assert!(IN_PROCESS.try_lock().is_err(), "nor does another thread");
        Ok(dir.path().join("side"))
    };
    let _bound = listen_beside(side_name, &dir.path().join("in.sock")).unwrap();

    // Every run of these tests shares this directory, so another one may hold its lock for a while.
    let relative = Path::new("in.sock");
    let lock = (0..100_000).find_map(|_| try_lock_parent(relative, |_| thread::yield_now()));
    let ino = |of: fs::Metadata| of.ino();
    assert_eq!(
        ino(lock.unwrap().metadata().unwrap()),
        ino(fs::metadata(".").unwrap())
    );
}

/// The path changes hands while its removal waits for the second lock, so a removal that looked
/// before it had both would take the new socket's file.
#[cfg(target_os = "linux")]
#[test]
fn a_removal_looks_at_the_path_once_it_has_both_locks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (_listener, held) = listen(&path).unwrap();
    let holder = format!(":{} 0 EOF", fs::metadata(dir.path()).unwrap().ino());
    let has_the_first = || {
        thread::yield_now();
        let locks = fs::read_to_string("/proc/locks").unwrap();
        locks.lines().any(|lock| lock.ends_with(&holder))
    };

    let guard = IN_PROCESS.lock().unwrap_or_else(PoisonError::into_inner);
    let removal = thread::spawn(move || drop(held));
    assert!((0..50_000).any(|_| removal.is_finished() || has_the_first()));
    assert!(!removal.is_finished(), "the removal did not wait");
    fs::remove_file(&path).unwrap();
    let other = UnixListener::bind(&path).unwrap();
    drop(guard);
    removal.join().unwrap();
    assert!(leads_to(&path, &other));
}

#[test]
fn a_locked_directory_is_tried_again_for_20_ms_at_most() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let other = File::open(dir.path()).unwrap();
    other.lock().unwrap();
    let mut pauses = Vec::new();
    assert!(try_lock_parent(&path, |pause| pauses.push(pause)).is_none());
    assert!(pauses[0].is_zero(), "the first try does not wait");
    let total = pauses.iter().sum::<Duration>().as_millis();
    assert!((15..20).contains(&total), "{total} ms");

    let mut taken = 0;
    let lock = try_lock_parent(&path, |_| {
        taken += 1;
        if taken == pauses.len() {
            other.unlock().unwrap();
        }
    });
    assert!(lock.is_some(), "the last try finds the lock free");
    assert!(locked(dir.path()));
}

/// One quick round is enough, because a busy machine can hold up any one of them.
#[test]
fn a_directory_another_program_keeps_locked_holds_up_no_bind_or_removal_for_long() {
    let dir = tempfile::tempdir().unwrap();
    let other = File::open(dir.path()).unwrap();
    other.lock().unwrap();
    let quick = thread::scope(|scope| {
        let quick = (0..5).any(|round| {
            let path = dir.path().join(format!("{round}.sock"));
            let (done, ended) = mpsc::channel();
            scope.spawn(move || {
                let (listener, held) = listen(&path).unwrap();
                assert!(leads_to(&path, &listener));
                drop(held);
                let _ = done.send(());
            });
            ended.recv_timeout(Duration::from_millis(100)).is_ok()
        });
        drop(other);
        quick
    });
    assert!(quick, "no bind and removal ended within 100 ms");
    assert!(names(dir.path()).is_empty());
}

/// `0o333` leaves the owner what `0o733` leaves other users: they may write and search, not read.
#[test]
fn a_directory_that_cannot_be_read_takes_a_bind_and_a_removal() {
    struct Reopened<'a>(&'a Path);
    impl Drop for Reopened<'_> {
        fn drop(&mut self) {
            fs::set_permissions(self.0, fs::Permissions::from_mode(0o700)).unwrap();
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let near = dir.path().join("near");
    fs::create_dir(&near).unwrap();
    let path = near.join("in.sock");
    let reopened = Reopened(&near);
    fs::set_permissions(&near, fs::Permissions::from_mode(0o333)).unwrap();
    let (listener, held) = listen(&path).unwrap();
    assert!(leads_to(&path, &listener));
    assert!(matches!(listen(&path), Err(error) if error.kind() == ErrorKind::AddrInUse));
    drop(held);
    assert!(!path.exists());
    drop(reopened);
    assert!(names(&near).is_empty());
}

#[test]
fn a_bind_that_panics_holds_up_no_later_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    thread::scope(|scope| {
        let bind = scope.spawn(|| listen_beside(|| panic!("under both locks"), &path));
        assert!(bind.join().is_err());
    });
    let (listener, _held) = listen(&path).unwrap();
    assert!(leads_to(&path, &listener));
}

/// At the longest path a side name has one random digit, so the siblings' side names collide.
#[test]
fn sibling_paths_bound_at_once_lead_each_to_its_own_listener() {
    const SIBLINGS: usize = 8;
    let dir = tempfile::tempdir().unwrap();
    let longest = longest_path(dir.path(), "hs");
    let stranger_path = dir.path().join("hs.bind");
    let stranger = UnixListener::bind(&stranger_path).unwrap();
    for near in [&stranger_path, &longest].repeat(50) {
        let (start, before) = (Barrier::new(SIBLINGS), names(near.parent().unwrap()));
        let bound: Vec<_> = thread::scope(|scope| {
            let binds: Vec<_> = (0..SIBLINGS)
                .map(|rank| {
                    let (path, start) = (near.with_file_name(format!("h{rank}")), &start);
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
        assert_eq!(names(near.parent().unwrap()), before);
        assert!(leads_to(&stranger_path, &stranger));
    }
}

/// Every bind finds the path taken or leads to its own socket, and no side name outlives a bind.
#[test]
fn threads_that_bind_and_drop_one_path_in_turn_never_lose_it() {
    const THREADS: usize = 8;
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "hs");
    let near = path.parent().unwrap();
    let (start, bound) = (Barrier::new(THREADS), AtomicUsize::new(0));
    thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                start.wait();
                for _ in 0..100 {
                    match listen(&path) {
                        Ok((listener, _held)) => {
                            assert!(leads_to(&path, &listener));
                            bound.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(error) => assert_eq!(error.kind(), ErrorKind::AddrInUse),
                    }
                    let _guard = lock_path(&path);
                    let left = names(near);
                    assert!(left.is_empty() || left == ["hs"], "{left:?}");
                }
            });
        }
    });
    assert!(bound.into_inner() > 0);
    assert!(names(near).is_empty());
}

/// With its listener closed, only the pin keeps the first file's inode number from the second one.
#[test]
fn a_path_another_socket_took_is_left_to_it() {
    for closed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("in.sock");
        let (listener, held) = listen(&path).unwrap();
        let listener = (!closed).then_some(listener);
        fs::remove_file(&path).unwrap();
        let other = UnixListener::bind(&path).unwrap();
        drop((held, listener));
        assert!(leads_to(&path, &other), "the first one closed: {closed}");
        assert_eq!(names(dir.path()), ["in.sock"]);
    }
}

#[test]
fn a_path_taken_over_while_the_old_socket_drops_it_stays() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.sock");
    let (mut listener, mut held) = listen(&path).unwrap();
    for _ in 0..200 {
        let (start, old) = (Barrier::new(2), (listener, held));
        (listener, held) = thread::scope(|scope| {
            scope.spawn(|| {
                start.wait();
                drop(old);
            });
            start.wait();
            let _ = fs::remove_file(&path);
            listen(&path).expect("the path is free")
        });
        assert!(leads_to(&path, &listener));
        assert_eq!(names(dir.path()), ["in.sock"]);
    }
    drop(held);
    assert!(names(dir.path()).is_empty());
}

#[test]
fn a_path_as_long_as_the_system_takes_is_bound() {
    let long = "a-name-longer-than-any-beside-it.sock";
    for name in ["hs", "hs.0", "in.sock", "engine-in.sock", long] {
        let dir = tempfile::tempdir().unwrap();
        let path = longest_path(dir.path(), name);
        let near = path.parent().unwrap();
        let side = name_beside(&path).unwrap();
        let room = name.len().min(17);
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
    let path = longest_path(dir.path(), "h");
    let refused = listen(&path).err().unwrap();
    assert_eq!(refused.kind(), ErrorKind::InvalidInput);
    assert!(refused.to_string().contains("two-character name"));
    assert!(names(path.parent().unwrap()).is_empty());
}

#[test]
fn a_side_name_is_random_and_whole_beside_the_shortest_name() {
    let path = Path::new("/run/smg/h");
    let (one, other) = (name_beside(path).unwrap(), name_beside(path).unwrap());
    assert_ne!(one, other);
    assert_eq!(one.parent(), path.parent());
    let name = one.file_name().unwrap().to_str().unwrap();
    let digits = name.strip_prefix('.').unwrap();
    assert_eq!(digits.len(), 16);
    assert!(digits.chars().all(|digit| digit.is_ascii_hexdigit()));
}
