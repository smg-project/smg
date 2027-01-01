use super::*;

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
        assert!(out.done && out.dir_err.is_none() && out.side_errs.len() == 1);
        assert!(
            out.side_errs[0].0 == dead_f
                && out.side_errs[0].1.kind() == ErrorKind::PermissionDenied
        );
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

    let (out, lines) =
        logged_val(|| sweep_dir_with(dir.path(), Some((&dead_side, true)), uid, deny_read));
    assert!(
        !out.done
            && out.dir_err.unwrap().kind() == ErrorKind::PermissionDenied
            && out.side_errs.is_empty()
    );
    assert_one_warning(&lines, &[dir.path().to_str().unwrap()]);
    assert!(dead_side.exists() && dead_pub.exists());
    let (q, ql) =
        logged_val(|| sweep_dir_with(dir.path(), Some((&dead_side, false)), uid, deny_read));
    assert!(
        !q.done
            && q.dir_err.unwrap().kind() == ErrorKind::PermissionDenied
            && q.side_errs.is_empty()
            && ql.is_empty()
    );
    let (lo, ll) =
        logged_val(|| sweep_dir_with(dir.path(), Some((&live_side, true)), uid, deny_read));
    assert!(sweep_empty(&lo) && ll.is_empty());

    let mixed: DirRead = |d| {
        let it = [
            Err(ErrorKind::InvalidData.into()),
            Ok(d.join(".smg-b2")),
            Err(ErrorKind::PermissionDenied.into()),
        ];
        Ok(Box::new(it.into_iter()))
    };
    let (eo, el) = logged_val(|| sweep_dir_with(dir.path(), None, uid, mixed));
    assert!(
        eo.done
            && eo.dir_err.unwrap().kind() == ErrorKind::InvalidData
            && eo.side_errs.is_empty()
            && el.len() == 2
    );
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

fn global_logs() -> &'static Arc<Mutex<Vec<String>>> {
    static GLOBAL: std::sync::OnceLock<Arc<Mutex<Vec<String>>>> = std::sync::OnceLock::new();
    GLOBAL.get_or_init(|| {
        let lines = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::set_global_default(Log(Arc::clone(&lines)))
            .expect("ipc_path tests own global tracing subscriber");
        lines
    })
}

async fn logged_in_dir<T>(dir: &Path, fut: impl Future<Output = T>) -> (T, Vec<String>) {
    let buf = global_logs();
    let start = buf.lock().unwrap().len();
    let val = fut.await;
    let prefix = dir.to_str().unwrap();
    let lines = buf.lock().unwrap()[start..]
        .iter()
        .filter(|l| l.contains(prefix))
        .cloned()
        .collect();
    (val, lines)
}

#[tokio::test]
async fn unreadable_dir_bg_sweep_stays_silent_and_collision_warns_once() {
    let bg = tempfile::tempdir().unwrap();
    let uid = uid_of(bg.path());
    dead_pair(&bg.path().join(".smg-a1"), &bg.path().join("old.sock"));

    let (unit_out, unit_lines) = logged_val(|| sweep_dir_with(bg.path(), None, uid, deny_read));
    assert!(!unit_out.done && unit_out.dir_err.is_none() && unit_out.side_errs.is_empty());
    assert!(unit_lines.is_empty(), "{unit_lines:?}");

    let _restore_bg = chmod(bg.path(), 0o333);
    if fs::read_dir(bg.path()).is_ok() {
        return;
    }
    let bg_path = bg.path().join("ok.sock");
    let ((), bg_lines) = logged_in_dir(bg.path(), async {
        let (listener, held) = listen(&bg_path).await.unwrap();
        assert!(leads_to(&bg_path, &listener));
        wait_until(|| matches!(SWEEPS.lock().get(bg.path()), Some(Some(_)))).await;
        drop(held);
    })
    .await;
    assert!(bg_lines.is_empty(), "{bg_lines:?}");

    let max_dir = tempfile::tempdir().unwrap();
    let path = longest_path(max_dir.path(), "h.sock");
    let near = path.parent().unwrap();
    dead_pairs_16(near);
    let restore = chmod(near, 0o333);
    let (res, lines) = logged_in_dir(near, listen_beside(side_names(&path, 0), &path)).await;
    let err = res.err().expect("16 dead pairs blocked in 0o333 dir");
    assert_eq!(err.kind(), ErrorKind::PermissionDenied, "{err}");
    assert_one_warning(&lines, &[near.to_str().unwrap()]);

    drop(restore);
    fs::remove_file(near.join("f.sock")).unwrap();
    SWEEPS.lock().remove(near);
    let _restore2 = chmod(near, 0o333);
    let ((), rlines) = logged_in_dir(near, async {
        let (listener, held) = listen_beside(side_names(&path, 0), &path)
            .await
            .expect("later nlink==1 dead solo socket reclaimed in 0o333 dir");
        assert_eq!(held.side(), near.join(format!("{OWN_NAME}f")));
        assert!(leads_to(&path, &listener));
        wait_until(|| matches!(SWEEPS.lock().get(near), Some(Some(_)))).await;
        drop(held);
    })
    .await;
    assert_one_warning(&rlines, &[near.to_str().unwrap()]);
}

#[tokio::test]
async fn untried_side_probe_failure_warns_without_overriding_addr_in_use() {
    let dir = tempfile::tempdir().unwrap();
    let path = longest_path(dir.path(), "in.sock");
    let near = path.parent().unwrap();
    assert_eq!(side_names(&path, 0)().unwrap(), near.join(".smg-00"));

    let mut live: Vec<_> = (0..16_usize)
        .map(|d| UnixListener::bind(near.join(format!("{OWN_NAME}{d:x}{d:x}"))).unwrap())
        .collect();

    let untried_lock_side = near.join(".smg-02");
    dead_socket(&untried_lock_side);
    let bad_untried_lock = lock_name(&untried_lock_side);
    fs::write(&bad_untried_lock, b"not-a-lock").unwrap();
    let (res, lines) = logged_in_dir(near, listen_beside(side_names(&path, 0), &path)).await;
    assert_eq!(res.err().unwrap().kind(), ErrorKind::AddrInUse);
    assert_one_warning(
        &lines,
        &[bad_untried_lock.to_str().unwrap(), "not a lock file"],
    );
    fs::remove_file(&bad_untried_lock).unwrap();
    fs::remove_file(&untried_lock_side).unwrap();

    let untried = near.join(".smg-01");
    dead_socket(&untried);
    let _restore_untried = chmod(&untried, 0o000);
    let probe = UnixDatagram::unbound().unwrap().connect(&untried).err();
    if !probe.is_some_and(|e| e.kind() == ErrorKind::PermissionDenied) {
        return;
    }

    let (res, lines) = logged_in_dir(near, listen_beside(side_names(&path, 0), &path)).await;
    let err = res.err().expect("all 16 tried suffixes are live");
    assert_eq!(err.kind(), ErrorKind::AddrInUse, "{err}");
    assert_one_warning(&lines, &[untried.to_str().unwrap()]);
    assert!(untried.exists());

    drop(live.pop());
    let tried_ff = near.join(".smg-ff");
    fs::remove_file(&tried_ff).unwrap();
    dead_socket(&tried_ff);
    let restore_ff = chmod(&tried_ff, 0o000);
    let (res, lines) = logged_in_dir(near, listen_beside(side_names(&path, 0), &path)).await;
    let err = res.err().expect("tried .smg-ff mode-000 blocks bind");
    assert_eq!(err.kind(), ErrorKind::PermissionDenied, "{err}");
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines.iter().any(|l| l.contains(untried.to_str().unwrap())));
    assert!(lines.iter().any(|l| l.contains(tried_ff.to_str().unwrap())));
    assert!(untried.exists() && tried_ff.exists());

    drop(restore_ff);
    let bad_ff_lock = lock_name(&tried_ff);
    fs::write(&bad_ff_lock, b"not-a-lock").unwrap();
    let (res, lines) = logged_in_dir(near, listen_beside(side_names(&path, 0), &path)).await;
    let err = res.err().expect("tried .smg-ff sentinel lock blocks bind");
    assert_eq!(err.kind(), ErrorKind::AlreadyExists, "{err}");
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines.iter().any(|l| l.contains(untried.to_str().unwrap())));
    assert!(lines
        .iter()
        .any(|l| l.contains(bad_ff_lock.to_str().unwrap())));
    fs::remove_file(&bad_ff_lock).unwrap();

    let (listener, held) = listen_beside(side_names(&path, 0), &path)
        .await
        .expect("reclaims tried .smg-ff despite untried mode-000");
    assert_eq!(held.side(), tried_ff);
    assert!(leads_to(&path, &listener));
    drop((held, live));
}

const BARE_RELATIVE_CHILD_ENV: &str = "SMG_IPC_BARE_RELATIVE_CHILD";

#[test]
fn bare_relative_path_matches_tried_side_errors_across_curdir_prefix() {
    if std::env::var_os(BARE_RELATIVE_CHILD_ENV).is_none() {
        let dir = tempfile::tempdir().unwrap();
        let child = {
            let _guard = FORK_GATE.write().unwrap();
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "ipc_path::tests::sweep_diagnostics::bare_relative_path_matches_tried_side_errors_across_curdir_prefix",
                    "--nocapture",
                ])
                .current_dir(dir.path())
                .env(BARE_RELATIVE_CHILD_ENV, "1")
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        };
        let output = child.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "bare relative child failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status,
        );
        assert!(
            stdout.contains("1 passed"),
            "bare relative child ran no test:\nstdout:\n{stdout}\nstderr:\n{stderr}",
        );
        return;
    }

    rt().block_on(async {
        let path = Path::new("in.sock");
        let mut sides = side_names(path, 0);
        let tried: Vec<PathBuf> = (0..MAX_SIDE_ATTEMPTS).map(|_| sides().unwrap()).collect();
        let last_tried = tried.last().unwrap();
        assert_eq!(tried[0], Path::new(".smg-0000000000000000"));
        assert_eq!(last_tried, Path::new(".smg-ffffffffffffffff"));

        let mut live: Vec<_> = tried
            .iter()
            .map(|s| UnixListener::bind(s).unwrap())
            .collect();

        let untried = PathBuf::from(".smg-01");
        dead_socket(&untried);
        let untried_lock = lock_name(&untried);
        fs::write(&untried_lock, b"not-a-lock").unwrap();

        let (res, lines) =
            logged_in_dir(Path::new("."), listen_beside(side_names(path, 0), path)).await;
        assert_eq!(res.err().unwrap().kind(), ErrorKind::AddrInUse);
        assert_one_warning(&lines, &[".smg-lock-.smg-01", "not a lock file"]);

        drop(live.pop());
        fs::remove_file(last_tried).unwrap();
        dead_socket(last_tried);
        let tried_lock = lock_name(last_tried);
        fs::write(&tried_lock, b"not-a-lock").unwrap();

        let direct = sweep_dir(Path::new("."), None);
        assert!(direct.done && direct.dir_err.is_none());
        assert!(
            direct.side_errs.iter().any(|(s, e)| {
                s == Path::new("./.smg-ffffffffffffffff")
                    && s != last_tried
                    && e.kind() == ErrorKind::AlreadyExists
            }),
            "{:?}",
            direct.side_errs
        );

        let (res, lines) =
            logged_in_dir(Path::new("."), listen_beside(side_names(path, 0), path)).await;
        let err = res
            .err()
            .expect("tried bare-relative side lock must block bind");
        assert_eq!(err.kind(), ErrorKind::AlreadyExists, "{err}");
        assert!(
            err.to_string().contains(".smg-lock-.smg-ffffffffffffffff"),
            "{err}"
        );
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines.iter().any(|l| l.contains(".smg-lock-.smg-01")));
        assert!(lines
            .iter()
            .any(|l| l.contains(".smg-lock-.smg-ffffffffffffffff")));

        fs::remove_file(&tried_lock).unwrap();
        let (listener, held) = listen_beside(side_names(path, 0), path)
            .await
            .expect("reclaims tried bare-relative dead side");
        assert_eq!(held.side(), last_tried.as_path());
        assert!(leads_to(path, &listener));
        drop((held, live));
        fs::remove_file(&untried_lock).unwrap();
        fs::remove_file(&untried).unwrap();
    });
}
