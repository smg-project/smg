use std::sync::mpsc as std_mpsc;

use smg_auth::{ApiKeyEntry, Role};
use tracing_test::traced_test;

use super::*;

fn write(dir: &Path, name: &str, content: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, content).expect("the file written");
    path
}

fn sources(api_key: SecretSource, tenants: Option<SecretSource>) -> SecretSources {
    SecretSources {
        api_key: Some(api_key),
        tenant_api_keys: tenants.map(|source| (source, 1)),
        control_plane_api_keys: Some((SecretSource::File, 1)),
        ..SecretSources::default()
    }
}

#[test]
fn a_reload_puts_the_files_keys_in_force_and_keeps_the_flags_key() {
    let dir = tempfile::tempdir().expect("a directory");
    let tenants = write(dir.path(), "tenants", "acme:t-one\n");
    let serving = AuthConfig::with_tenant_keys(
        Some("flag-key".into()),
        &[TenantApiKeyEntry {
            tenant_id: "acme".into(),
            key: "t-one".into(),
        }],
    );
    let reloader = SecretReloader::new(
        SecretFiles {
            tenant_api_keys: Some(tenants.clone()),
            ..SecretFiles::default()
        },
        &sources(SecretSource::Flag, Some(SecretSource::File)),
        Some("flag-key"),
        &[TenantApiKeyEntry {
            tenant_id: "acme".into(),
            key: "t-one".into(),
        }],
        KeySets::serving_alone(serving.clone()),
    )
    .expect("a file source");

    write(dir.path(), "tenants", "acme:t-two\nbeta:t-three\n");
    let report = reloader.reload().expect("reloaded");
    assert_eq!(report.files.len(), 1);
    assert_eq!(
        (report.files[0].setting, report.files[0].entries),
        ("tenant-api-keys-file", 2)
    );
    assert!(report.serving_changed);
    assert!(serving.contains_token("flag-key"), "the flag's key is kept");
    assert!(serving.contains_token("t-two") && serving.contains_token("t-three"));
    assert!(!serving.contains_token("t-one"), "the rotated key is out");

    let again = reloader.reload().expect("reloaded");
    assert!(!again.serving_changed, "the same file changes nothing");
}

/// A caller that leaves while the keys are reloaded: the future is
/// dropped at its await of the blocking task, the task puts the files'
/// keys in force all the same, and the reload's log line is written under
/// the caller's span. The runtime's one blocking thread is held until the
/// drop, so the first poll is pending by construction, and the line is
/// awaited before the keys are read.
#[traced_test]
#[test]
fn a_reload_whose_caller_leaves_still_logs_its_outcome() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .expect("a runtime");
    runtime.block_on(async {
        let dir = tempfile::tempdir().expect("a directory");
        let tenants = write(dir.path(), "tenants", "acme:t-one\n");
        let entries = [TenantApiKeyEntry {
            tenant_id: "acme".into(),
            key: "t-one".into(),
        }];
        let serving = AuthConfig::with_tenant_keys(Some("flag-key".into()), &entries);
        let reloader = Arc::new(
            SecretReloader::new(
                SecretFiles {
                    tenant_api_keys: Some(tenants),
                    ..SecretFiles::default()
                },
                &sources(SecretSource::Flag, Some(SecretSource::File)),
                Some("flag-key"),
                &entries,
                KeySets::serving_alone(serving.clone()),
            )
            .expect("a file source"),
        );
        write(dir.path(), "tenants", "acme:t-two\n");

        let (release, held) = std_mpsc::channel::<()>();
        let _hold = task::spawn_blocking(move || held.recv());
        let mut reload = Box::pin(Arc::clone(&reloader).reload_logged("route"));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(
            std::future::Future::poll(reload.as_mut(), &mut cx).is_pending(),
            "the reload yields at its await of the queued blocking task"
        );
        drop(reload);
        release.send(()).expect("the hold waits for its release");

        let logged = time::timeout(Duration::from_secs(10), async {
            while !logs_contain("the keys were reloaded from their files") {
                time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        assert!(
            logged.is_ok(),
            "the reload task logs its outcome without its caller"
        );
        assert!(
            serving.contains_token("t-two"),
            "the rotated key is in force"
        );
    });
}

#[test]
fn a_key_moved_to_another_tenant_changes_the_serving_set() {
    let dir = tempfile::tempdir().expect("a directory");
    let tenants = write(dir.path(), "tenants", "acme:t-one\nbeta:t-two\n");
    let start = [
        TenantApiKeyEntry {
            tenant_id: "acme".into(),
            key: "t-one".into(),
        },
        TenantApiKeyEntry {
            tenant_id: "beta".into(),
            key: "t-two".into(),
        },
    ];
    let serving = AuthConfig::with_tenant_keys(Some("flag-key".into()), &start);
    let reloader = SecretReloader::new(
        SecretFiles {
            tenant_api_keys: Some(tenants),
            ..SecretFiles::default()
        },
        &sources(SecretSource::Flag, Some(SecretSource::File)),
        Some("flag-key"),
        &start,
        KeySets::serving_alone(serving.clone()),
    )
    .expect("a file source");
    assert!(
        !reloader.reload().expect("reloaded").serving_changed,
        "the file as the start read it changes nothing"
    );

    // The same two keys, each under the other tenant: the hashes are
    // the start's, the identities behind them are not.
    write(dir.path(), "tenants", "beta:t-one\nacme:t-two\n");
    let report = reloader.reload().expect("reloaded");
    assert!(
        report.serving_changed,
        "a key moved to another tenant is a change"
    );
    assert!(serving.contains_token("t-one") && serving.contains_token("t-two"));
}

#[test]
fn an_api_key_file_rotates_the_shared_key() {
    let dir = tempfile::tempdir().expect("a directory");
    let file = write(dir.path(), "key", "k-one\n");
    let serving = AuthConfig::new(Some("k-one".into()));
    let reloader = SecretReloader::new(
        SecretFiles {
            api_key: Some(file),
            ..SecretFiles::default()
        },
        &sources(SecretSource::File, None),
        Some("k-one"),
        &[],
        KeySets::serving_alone(serving.clone()),
    )
    .expect("a file source");
    write(dir.path(), "key", "k-two\n");
    assert!(reloader.reload().expect("reloaded").serving_changed);
    assert!(serving.contains_token("k-two") && !serving.contains_token("k-one"));
    assert!(serving.is_enabled());
}

#[test]
fn a_bad_file_leaves_every_set_as_it_was() {
    let dir = tempfile::tempdir().expect("a directory");
    let tenants = write(dir.path(), "tenants", "acme:t-one\n");
    let cp = write(dir.path(), "cp", "ops:Ops:admin:cp-one\n");
    let serving = AuthConfig::with_tenant_keys(None, &[]);
    let set = ApiKeySet::new(vec![ApiKeyEntry::new("ops", "Ops", "cp-one", Role::Admin)]);
    let reloader = SecretReloader::new(
        SecretFiles {
            tenant_api_keys: Some(tenants.clone()),
            control_plane_api_keys: Some(cp.clone()),
            ..SecretFiles::default()
        },
        &sources(SecretSource::Flag, Some(SecretSource::File)),
        None,
        &[],
        KeySets {
            control_plane: Some(set.clone()),
            ..KeySets::serving_alone(serving.clone())
        },
    )
    .expect("file sources");
    reloader.reload().expect("the first reload");
    assert!(serving.contains_token("t-one"));

    write(dir.path(), "cp", "ops:Ops:owner:cp-two\n");
    write(dir.path(), "tenants", "acme:t-two\n");
    let BadFile(error) = reloader.reload().expect_err("the role is refused");
    let text = error.to_string();
    assert!(text.contains("control-plane-api-keys"), "{text}");
    assert!(!text.contains("cp-two"), "{text}");
    assert!(
        serving.contains_token("t-one"),
        "the tenant swap did not happen either"
    );
    assert!(set.find("cp-one").is_some() && set.find("cp-two").is_none());

    write(dir.path(), "cp", "# none\n");
    let BadFile(error) = reloader.reload().expect_err("an empty file is refused");
    assert!(error.to_string().contains("holds no entry"), "{error}");
    assert!(set.find("cp-one").is_some());
}

#[test]
fn a_reload_moves_the_keys_the_view_names() {
    let dir = tempfile::tempdir().expect("a directory");
    let file = write(dir.path(), "key", "k-one\n");
    let cp = write(dir.path(), "cp", "ops:Ops:admin:cp-one\n");
    let set = ApiKeySet::new(vec![ApiKeyEntry::new("ops", "Ops", "cp-one", Role::Admin)]);
    let reloader = SecretReloader::new(
        SecretFiles {
            api_key: Some(file),
            control_plane_api_keys: Some(cp),
            ..SecretFiles::default()
        },
        &sources(SecretSource::File, None),
        Some("k-one"),
        &[],
        KeySets {
            control_plane: Some(set),
            ..KeySets::serving_alone(AuthConfig::new(Some("k-one".into())))
        },
    )
    .expect("file sources");
    assert_eq!(
        reloader.keys_in_force(),
        KeysInForce::of(Some("k-one"), &[], Some(1)),
        "the start's record"
    );

    write(dir.path(), "key", "k-two\n");
    write(
        dir.path(),
        "cp",
        "ops:Ops:admin:cp-one\nsre:Sre:admin:cp-two\n",
    );
    reloader.reload().expect("reloaded");
    assert_eq!(
        reloader.keys_in_force(),
        KeysInForce::of(Some("k-two"), &[], Some(2)),
        "the reload's record"
    );
}

#[test]
fn a_reload_moves_the_tenant_keys_the_view_names() {
    let dir = tempfile::tempdir().expect("a directory");
    let tenants = write(dir.path(), "tenants", "acme:t-one\n");
    let start = [TenantApiKeyEntry {
        tenant_id: "acme".into(),
        key: "t-one".into(),
    }];
    let reloader = SecretReloader::new(
        SecretFiles {
            tenant_api_keys: Some(tenants),
            ..SecretFiles::default()
        },
        &sources(SecretSource::Flag, Some(SecretSource::File)),
        Some("flag-key"),
        &start,
        KeySets::serving_alone(AuthConfig::with_tenant_keys(
            Some("flag-key".into()),
            &start,
        )),
    )
    .expect("a file source");
    assert_eq!(
        reloader.keys_in_force(),
        KeysInForce::of(Some("flag-key"), &start, None),
        "the start's record"
    );

    write(dir.path(), "tenants", "beta:t-two\n");
    reloader.reload().expect("reloaded");
    let rotated = [TenantApiKeyEntry {
        tenant_id: "beta".into(),
        key: "t-two".into(),
    }];
    assert_eq!(
        reloader.keys_in_force(),
        KeysInForce::of(Some("flag-key"), &rotated, None),
        "the file's tenant is in the record, the start's is gone, the flag's key is kept"
    );
}

#[test]
fn a_refused_reload_leaves_the_record() {
    let dir = tempfile::tempdir().expect("a directory");
    let tenants = write(dir.path(), "tenants", "acme:t-one\n");
    let start = [TenantApiKeyEntry {
        tenant_id: "acme".into(),
        key: "t-one".into(),
    }];
    let reloader = SecretReloader::new(
        SecretFiles {
            tenant_api_keys: Some(tenants),
            ..SecretFiles::default()
        },
        &sources(SecretSource::Flag, Some(SecretSource::File)),
        Some("flag-key"),
        &start,
        KeySets::serving_alone(AuthConfig::with_tenant_keys(
            Some("flag-key".into()),
            &start,
        )),
    )
    .expect("a file source");

    // The line parses and breaks a start rule: the refusal is the last
    // gate before the swap, so the pin covers every earlier place the
    // record's write could move to.
    write(dir.path(), "tenants", "acme:flag-key\n");
    reloader
        .reload()
        .expect_err("the flag's shared key repeated by a tenant is refused");
    assert_eq!(
        reloader.keys_in_force(),
        KeysInForce::of(Some("flag-key"), &start, None),
        "a refused reload leaves the record as it was"
    );
}

#[test]
fn the_control_plane_keys_follow_their_file() {
    let dir = tempfile::tempdir().expect("a directory");
    let cp = write(dir.path(), "cp", "ops:Ops:admin:cp-one\n");
    let set = ApiKeySet::new(vec![ApiKeyEntry::new("ops", "Ops", "cp-one", Role::Admin)]);
    let reloader = SecretReloader::new(
        SecretFiles {
            control_plane_api_keys: Some(cp),
            ..SecretFiles::default()
        },
        &sources(SecretSource::Flag, None),
        None,
        &[],
        KeySets {
            control_plane: Some(set.clone()),
            ..KeySets::serving_alone(AuthConfig::new(None))
        },
    )
    .expect("a file source");
    let same = reloader.reload().expect("reloaded");
    assert!(!same.control_plane_changed);
    write(
        dir.path(),
        "cp",
        "ops:Ops:admin:cp-two\nro:Readers:user:cp-three\n",
    );
    let report = reloader.reload().expect("reloaded");
    assert!(report.control_plane_changed);
    assert_eq!(report.files[0].entries, 2);
    assert!(set.find("cp-one").is_none());
    assert_eq!(
        set.find("cp-three").map(|entry| entry.role),
        Some(Role::User)
    );
}

/// A tenant file the start would refuse is refused by the reload too,
/// by the file's field, and every key stands: a key repeated across two
/// tenants, the flag's shared key repeated by a tenant, an empty key.
#[test]
fn a_tenant_file_breaking_the_starts_rules_leaves_every_key_standing() {
    let dir = tempfile::tempdir().expect("a directory");
    let tenants = write(dir.path(), "tenants", "acme:t-one\n");
    let entries = [TenantApiKeyEntry {
        tenant_id: "acme".into(),
        key: "t-one".into(),
    }];
    let serving = AuthConfig::with_tenant_keys(Some("flag-key".into()), &entries);
    let reloader = SecretReloader::new(
        SecretFiles {
            tenant_api_keys: Some(tenants),
            ..SecretFiles::default()
        },
        &sources(SecretSource::Flag, Some(SecretSource::File)),
        Some("flag-key"),
        &entries,
        KeySets::serving_alone(serving.clone()),
    )
    .expect("a file source");

    for (content, rule) in [
        (
            "acme:t-two\nbeta:t-two\n",
            "a key repeated across two tenants",
        ),
        (
            "acme:flag-key\n",
            "the flag's shared key repeated by a tenant",
        ),
        ("acme:\n", "an empty key"),
    ] {
        write(dir.path(), "tenants", content);
        let BadFile(error) = reloader.reload().expect_err(rule);
        let text = error.to_string();
        assert!(text.contains("tenant-api-keys-file"), "{rule}: {text}");
        assert!(
            !text.contains("flag-key") && !text.contains("t-two"),
            "{rule}: a key reached the refusal: {text}"
        );
        assert!(
            serving.contains_token("t-one") && serving.contains_token("flag-key"),
            "{rule}: every key stands"
        );
    }
}

/// The watch: a rotation as a secret manager does it, a staged file
/// renamed over the key file, is in force without a call.
#[tokio::test]
async fn the_watch_puts_a_rotated_file_in_force_without_a_call() {
    let dir = tempfile::tempdir().expect("a directory");
    let file = write(dir.path(), "key", "k-one\n");
    let serving = AuthConfig::new(Some("k-one".into()));
    let reloader = Arc::new(
        SecretReloader::new(
            SecretFiles {
                api_key: Some(file.clone()),
                ..SecretFiles::default()
            },
            &sources(SecretSource::File, None),
            Some("k-one"),
            &[],
            KeySets::serving_alone(serving.clone()),
        )
        .expect("a file source"),
    );
    let handle = Arc::clone(&reloader)
        .start_watching()
        .expect("the directory is watched");

    let staged = write(dir.path(), "key.staged", "k-two\n");
    std::fs::rename(&staged, &file).expect("renamed over the key file");
    let deadline = time::Instant::now() + Duration::from_secs(10);
    while !serving.contains_token("k-two") {
        assert!(
            time::Instant::now() < deadline,
            "the rotation was not reloaded"
        );
        time::sleep(Duration::from_millis(50)).await;
    }
    assert!(!serving.contains_token("k-one"), "the old key is out");
    handle.abort();
}

/// A key rotated between the start's read of its file and the watch's
/// start raises no event: the watch reads the files once as it starts,
/// and the rotated key is in force without a further change.
#[tokio::test]
async fn a_rotation_before_the_watch_starts_is_in_force_once_it_starts() {
    let dir = tempfile::tempdir().expect("a directory");
    let file = write(dir.path(), "key", "k-one\n");
    let serving = AuthConfig::new(Some("k-one".into()));
    let reloader = Arc::new(
        SecretReloader::new(
            SecretFiles {
                api_key: Some(file.clone()),
                ..SecretFiles::default()
            },
            &sources(SecretSource::File, None),
            Some("k-one"),
            &[],
            KeySets::serving_alone(serving.clone()),
        )
        .expect("a file source"),
    );

    // Rotated before the watch exists: no event will ever report it.
    let staged = write(dir.path(), "key.staged", "k-two\n");
    std::fs::rename(&staged, &file).expect("renamed over the key file");
    let handle = Arc::clone(&reloader)
        .start_watching()
        .expect("the directory is watched");
    let deadline = time::Instant::now() + Duration::from_secs(10);
    while !serving.contains_token("k-two") {
        assert!(
            time::Instant::now() < deadline,
            "the rotation before the watch was not read"
        );
        time::sleep(Duration::from_millis(50)).await;
    }
    assert!(!serving.contains_token("k-one"), "the old key is out");
    handle.abort();
}

/// The key files' directory removed and recreated with a rotated key:
/// every key stands while it is gone, and the rotated key is in force
/// within the re-watch's second without a call. The key is written in
/// the same instant as the directory, before the re-watch's next tick,
/// so the re-watch's own wake is what reads it.
#[tokio::test]
async fn a_lost_directory_is_watched_again_and_its_rotated_key_put_in_force() {
    let root = tempfile::tempdir().expect("a directory");
    let dir = root.path().join("keys");
    std::fs::create_dir(&dir).expect("the key directory");
    let file = write(&dir, "key", "k-one\n");
    let serving = AuthConfig::new(Some("k-one".into()));
    let reloader = Arc::new(
        SecretReloader::new(
            SecretFiles {
                api_key: Some(file),
                ..SecretFiles::default()
            },
            &sources(SecretSource::File, None),
            Some("k-one"),
            &[],
            KeySets::serving_alone(serving.clone()),
        )
        .expect("a file source"),
    );
    let handle = Arc::clone(&reloader)
        .start_watching()
        .expect("the directory is watched");

    std::fs::remove_dir_all(&dir).expect("the directory removed");
    time::sleep(Duration::from_millis(300)).await;
    assert!(
        serving.contains_token("k-one"),
        "every key stands while the directory is gone"
    );

    std::fs::create_dir(&dir).expect("the directory again");
    write(&dir, "key", "k-two\n");
    let deadline = time::Instant::now() + Duration::from_secs(10);
    while !serving.contains_token("k-two") {
        assert!(
            time::Instant::now() < deadline,
            "the rotated key was not reloaded after the re-watch"
        );
        time::sleep(Duration::from_millis(50)).await;
    }
    assert!(!serving.contains_token("k-one"), "the old key is out");
    handle.abort();
}

/// A mounted secret in the kubelet's shape: the files in a timestamped
/// directory, `..data` pointing at it, each file a symlink through
/// `..data`. The kubelet rotates it by swapping the `..data` symlink,
/// which the watch sees through the file it reads.
#[cfg(unix)]
#[tokio::test]
async fn a_mounted_secret_swap_is_seen_through_the_data_symlink() {
    use std::os::unix::fs::symlink;

    let mount = tempfile::tempdir().expect("a directory");
    let first = mount.path().join("..2026_11_08_v1");
    std::fs::create_dir(&first).expect("the first version");
    write(&first, "key", "k-one\n");
    symlink("..2026_11_08_v1", mount.path().join("..data")).expect("..data");
    symlink("..data/key", mount.path().join("key")).expect("the file's link");
    let file = mount.path().join("key");

    let serving = AuthConfig::new(Some("k-one".into()));
    let reloader = Arc::new(
        SecretReloader::new(
            SecretFiles {
                api_key: Some(file),
                ..SecretFiles::default()
            },
            &sources(SecretSource::File, None),
            Some("k-one"),
            &[],
            KeySets::serving_alone(serving.clone()),
        )
        .expect("a file source"),
    );
    let handle = Arc::clone(&reloader)
        .start_watching()
        .expect("the mount is watched");

    let second = mount.path().join("..2026_11_08_v2");
    std::fs::create_dir(&second).expect("the second version");
    write(&second, "key", "k-two\n");
    symlink("..2026_11_08_v2", mount.path().join("..data_tmp")).expect("the new link");
    std::fs::rename(mount.path().join("..data_tmp"), mount.path().join("..data"))
        .expect("the swap");
    let deadline = time::Instant::now() + Duration::from_secs(10);
    while !serving.contains_token("k-two") {
        assert!(time::Instant::now() < deadline, "the swap was not reloaded");
        time::sleep(Duration::from_millis(50)).await;
    }
    handle.abort();
}

/// A key directory that cannot be watched refuses the start by the
/// flag and the directory, named once, never by a bare OS error.
#[tokio::test]
async fn a_directory_that_cannot_be_watched_is_refused_by_flag_and_directory() {
    let dir = tempfile::tempdir().expect("a directory");
    // A regular file where the key's directory should be.
    let blocker = write(dir.path(), "a-file", "");
    let reloader = Arc::new(
        SecretReloader::new(
            SecretFiles {
                api_key: Some(blocker.join("key")),
                ..SecretFiles::default()
            },
            &sources(SecretSource::File, None),
            Some("k-one"),
            &[],
            KeySets::serving_alone(AuthConfig::new(Some("k-one".into()))),
        )
        .expect("a file source"),
    );
    let error = reloader
        .start_watching()
        .expect_err("a file is no directory to watch");
    let text = error.to_string();
    let directory = blocker.display().to_string();
    assert!(
        text.starts_with("--secrets-auto-reload: cannot watch "),
        "{text}"
    );
    assert_eq!(
        text.matches(&directory).count(),
        1,
        "the directory once: {text}"
    );
    assert!(text.ends_with("not a directory"), "{text}");
}

/// The refusal names the directory as an absolute path and, for the two
/// kinds the inotify limits surface as, the limit to raise: `EMFILE` names
/// the instance limit and the open-file limit, the crate's watch-limit
/// kind the watch limit. Any other cause, `ENOSPC` as an io error among
/// them (the crate never passes it through), carries no hint.
#[cfg(target_os = "linux")]
#[test]
fn a_watch_refusal_names_the_absolute_directory_and_the_inotify_limit() {
    let instances = notify::Error::io(std::io::Error::from_raw_os_error(24));
    let text = watch_refused(Path::new("keys"), instances).to_string();
    let absolute = std::path::absolute("keys").expect("an absolute path");
    let prefix = format!(
        "--secrets-auto-reload: cannot watch {}: ",
        absolute.display()
    );
    assert!(text.starts_with(&prefix), "{text}");
    assert!(
        text.ends_with("(raise fs.inotify.max_user_instances, or the process's open-file limit)"),
        "{text}"
    );
    let watches = notify::Error::new(notify::ErrorKind::MaxFilesWatch);
    let text = watch_refused(Path::new("."), watches).to_string();
    assert!(
        text.ends_with("(raise fs.inotify.max_user_watches)"),
        "{text}"
    );
    assert!(!text.contains("cannot watch .:"), "{text}");
    for other in [20, 28] {
        let other = notify::Error::io(std::io::Error::from_raw_os_error(other));
        let text = watch_refused(Path::new("keys"), other).to_string();
        assert!(!text.contains("fs.inotify"), "{text}");
    }
}

/// The admin routes' fallback, in force when no control-plane keys are
/// configured, follows the shared key through a reload of its file: the
/// retired key is out there too.
#[test]
fn a_shared_key_reload_moves_the_admin_fallback_with_the_serving_set() {
    let dir = tempfile::tempdir().expect("a directory");
    let file = write(dir.path(), "key", "k-one\n");
    let serving = AuthConfig::new(Some("k-one".into()));
    let fallback = AuthConfig::new(Some("k-one".into()));
    let reloader = SecretReloader::new(
        SecretFiles {
            api_key: Some(file),
            ..SecretFiles::default()
        },
        &sources(SecretSource::File, None),
        Some("k-one"),
        &[],
        KeySets {
            admin_fallback: Some(fallback.clone()),
            ..KeySets::serving_alone(serving.clone())
        },
    )
    .expect("a file source");
    write(dir.path(), "key", "k-two\n");
    reloader.reload().expect("reloaded");
    assert!(serving.contains_token("k-two") && !serving.contains_token("k-one"));
    assert!(
        fallback.contains_token("k-two") && !fallback.contains_token("k-one"),
        "the fallback follows the shared key"
    );
}

/// A tenant key never reaches the fallback, and a shared key the flag
/// gave leaves the fallback as the start built it through a tenant-file
/// reload.
#[test]
fn the_admin_fallback_takes_the_shared_key_alone() {
    let dir = tempfile::tempdir().expect("a directory");
    let key = write(dir.path(), "key", "k-one\n");
    let tenants = write(dir.path(), "tenants", "acme:t-one\n");
    let start = [TenantApiKeyEntry {
        tenant_id: "acme".into(),
        key: "t-one".into(),
    }];
    let fallback = AuthConfig::new(Some("k-one".into()));
    let reloader = SecretReloader::new(
        SecretFiles {
            api_key: Some(key),
            tenant_api_keys: Some(tenants.clone()),
            ..SecretFiles::default()
        },
        &sources(SecretSource::File, Some(SecretSource::File)),
        Some("k-one"),
        &start,
        KeySets {
            admin_fallback: Some(fallback.clone()),
            ..KeySets::serving_alone(AuthConfig::with_tenant_keys(Some("k-one".into()), &start))
        },
    )
    .expect("file sources");
    write(dir.path(), "key", "k-two\n");
    write(dir.path(), "tenants", "acme:t-two\n");
    reloader.reload().expect("reloaded");
    assert!(fallback.contains_token("k-two"), "the shared key moved");
    assert!(
        !fallback.contains_token("t-two") && !fallback.contains_token("t-one"),
        "no tenant key reaches the fallback"
    );

    // The shared key from the flag: the fallback is not a reload's target.
    let flagged = AuthConfig::new(Some("flag-key".into()));
    let reloader = SecretReloader::new(
        SecretFiles {
            tenant_api_keys: Some(tenants),
            ..SecretFiles::default()
        },
        &sources(SecretSource::Flag, Some(SecretSource::File)),
        Some("flag-key"),
        &start,
        KeySets {
            admin_fallback: Some(flagged.clone()),
            ..KeySets::serving_alone(AuthConfig::with_tenant_keys(
                Some("flag-key".into()),
                &start,
            ))
        },
    )
    .expect("a file source");
    write(dir.path(), "tenants", "beta:t-three\n");
    reloader.reload().expect("reloaded");
    assert!(
        flagged.contains_token("flag-key") && !flagged.contains_token("t-three"),
        "the flag's key stands alone in the fallback"
    );
}

/// The record of `--secrets-auto-reload` names the settings whose files
/// are watched, in the order the reload reads them; no file, no name.
#[test]
fn the_watched_files_are_named_by_their_settings() {
    let files = SecretFiles {
        api_key: Some(PathBuf::from("/keys/api-key")),
        control_plane_api_keys: Some(PathBuf::from("/keys/control-plane")),
        ..SecretFiles::default()
    };
    assert_eq!(
        files.names().collect::<Vec<_>>(),
        ["api-key-file", "control-plane-api-keys-file"],
        "the settings with a file, in the reload's order"
    );
    assert_eq!(files.count(), 2);
    assert!(SecretFiles::default().names().next().is_none());
}

/// Every key's file has its own name in the record, the tenant file's
/// between the shared key's and the control plane's: one name per
/// setting, in the order the reload reads the files.
#[test]
fn every_watched_file_is_named_once_in_the_reload_order() {
    let files = SecretFiles {
        api_key: Some(PathBuf::from("/keys/api-key")),
        tenant_api_keys: Some(PathBuf::from("/keys/tenants")),
        control_plane_api_keys: Some(PathBuf::from("/keys/control-plane")),
    };
    assert_eq!(
        files.names().collect::<Vec<_>>(),
        [
            "api-key-file",
            "tenant-api-keys-file",
            "control-plane-api-keys-file"
        ],
        "one name per file, in the reload's order"
    );
    assert_eq!(files.count(), 3);
    let tenants_alone = SecretFiles {
        tenant_api_keys: Some(PathBuf::from("/keys/tenants")),
        ..SecretFiles::default()
    };
    assert_eq!(
        tenants_alone.names().collect::<Vec<_>>(),
        ["tenant-api-keys-file"],
        "the tenant file's own name"
    );
}

/// The record's order is the reload's: a reloader over all three files
/// reports them in the order the record names them.
#[test]
fn a_reload_of_every_file_reports_them_in_the_reload_order() {
    let dir = tempfile::tempdir().expect("a directory");
    let key = write(dir.path(), "key", "k-one\n");
    let tenants = write(dir.path(), "tenants", "acme:t-one\n");
    let cp = write(dir.path(), "cp", "ops:Ops:admin:cp-one\n");
    let start = [TenantApiKeyEntry {
        tenant_id: "acme".into(),
        key: "t-one".into(),
    }];
    let set = ApiKeySet::new(vec![ApiKeyEntry::new("ops", "Ops", "cp-one", Role::Admin)]);
    let reloader = SecretReloader::new(
        SecretFiles {
            api_key: Some(key),
            tenant_api_keys: Some(tenants),
            control_plane_api_keys: Some(cp),
        },
        &sources(SecretSource::File, Some(SecretSource::File)),
        Some("k-one"),
        &start,
        KeySets {
            control_plane: Some(set),
            ..KeySets::serving_alone(AuthConfig::with_tenant_keys(Some("k-one".into()), &start))
        },
    )
    .expect("file sources");
    let report = reloader.reload().expect("reloaded");
    assert_eq!(
        report
            .files
            .iter()
            .map(|file| file.setting)
            .collect::<Vec<_>>(),
        reloader.watched_names().collect::<Vec<_>>(),
        "the reload reports the files in the order the record names them"
    );
    assert_eq!(report.files.len(), 3, "every file read");
}

#[test]
fn no_key_from_a_file_means_no_reloader() {
    let files = SecretFiles {
        api_key: Some(PathBuf::from("/nowhere")),
        control_plane_api_keys: Some(PathBuf::from("/nowhere-either")),
        ..SecretFiles::default()
    };
    // A path with a value from the flag beside it is not a source; a
    // control-plane file without control-plane authentication is not one.
    assert!(SecretReloader::new(
        files,
        &sources(SecretSource::Flag, None),
        Some("k"),
        &[],
        KeySets::serving_alone(AuthConfig::new(Some("k".into()))),
    )
    .is_none());
}

#[cfg(unix)]
#[test]
fn relative_paths_deduplicate_to_a_single_normalized_watch_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let _ = write(dir.path(), "server.pem", "cert");
    let _ = write(dir.path(), "server.key", "key");

    // Build a relative path from the current working directory to `canon_dir`
    // without mutating process-global cwd (safe under parallel cargo test).
    let cwd = std::env::current_dir().expect("cwd");
    let canon_dir = std::fs::canonicalize(dir.path()).expect("canonical tempdir");
    let cert_file = canon_dir.join("server.pem");
    let key_file = canon_dir.join("server.key");
    let mut rel_dir = PathBuf::new();
    for component in cwd.components() {
        if matches!(component, Component::Normal(_)) {
            rel_dir.push("..");
        }
    }
    for component in canon_dir.components() {
        if let Component::Normal(seg) = component {
            rel_dir.push(seg);
        }
    }
    let rel_cert = rel_dir.join("server.pem");
    let rel_missing = rel_dir.join("not-yet-created.pem");
    assert!(rel_cert.is_relative());
    assert!(rel_missing.is_relative());

    let mut history = BTreeMap::new();
    let targets = watch_targets_for_paths_with_history(
        &[rel_cert, key_file, cert_file, rel_missing],
        &mut history,
        true,
    );
    assert_eq!(
        targets.len(),
        1,
        "relative and absolute forms of the same directory must deduplicate to one watch: {targets:?}"
    );
    let (watched_dir, names) = targets.into_iter().next().expect("one directory");
    assert_eq!(watched_dir, canon_dir);
    assert!(names.contains(&OsString::from("server.pem")));
    assert!(names.contains(&OsString::from("server.key")));
    assert!(names.contains(&OsString::from("not-yet-created.pem")));
}

#[cfg(unix)]
#[test]
fn startup_watch_survives_kubernetes_secret_revision_vanishing_mid_attach() {
    use std::os::unix::fs::symlink;

    let mount = tempfile::tempdir().expect("mount dir");
    let v1 = mount.path().join("..2026_v1");
    let v2 = mount.path().join("..2026_v2");
    std::fs::create_dir(&v1).expect("v1 dir");
    std::fs::create_dir(&v2).expect("v2 dir");
    std::fs::write(v1.join("tls.crt"), "v1-cert").expect("v1 cert");
    std::fs::write(v2.join("tls.crt"), "v2-cert").expect("v2 cert");

    let data_link = mount.path().join("..data");
    symlink(&v1, &data_link).expect("..data -> v1");
    let cert_link = mount.path().join("tls.crt");
    symlink("..data/tls.crt", &cert_link).expect("tls.crt -> ..data/tls.crt");

    let canon_v1 = std::fs::canonicalize(&v1).expect("canon v1");
    let canon_v2 = std::fs::canonicalize(&v2).expect("canon v2");
    let canon_mount = std::fs::canonicalize(mount.path()).expect("canon mount");

    let (wake, _woken) = mpsc::channel(1);
    let mut last_resolved = BTreeMap::new();
    let mut simulated_rotation = false;

    let watches = start_initial_watches_with(
        &[cert_link],
        &wake,
        &mut last_resolved,
        |dir, names, wake| {
            // Simulate kubelet rotating `..data -> ..2026_v2` and removing
            // `..2026_v1` right before the watcher attaches to `..2026_v1`.
            if !simulated_rotation && dir == canon_v1 {
                simulated_rotation = true;
                let tmp = mount.path().join("..data_tmp");
                symlink(&v2, &tmp).expect("..data_tmp -> v2");
                std::fs::rename(&tmp, &data_link).expect("swap ..data -> v2");
                std::fs::remove_dir_all(&v1).expect("remove old v1 revision");
            }
            DirectoryWatch::start(dir, names, wake)
        },
    )
    .expect("vanished K8s Secret revision mid-startup must re-resolve instead of aborting");

    assert!(simulated_rotation, "test must have exercised the race");
    assert!(
        watches
            .get(&canon_mount)
            .is_some_and(|watched| watched.watch.is_some()),
        "stable mount directory must remain watched"
    );
    assert!(
        watches
            .get(&canon_v2)
            .is_some_and(|watched| watched.watch.is_some()),
        "new Secret revision directory must be watched after retry"
    );
    assert!(
        !watches.contains_key(&canon_v1),
        "removed Secret revision directory must be pruned"
    );
}

#[cfg(unix)]
#[test]
fn parent_dir_traversal_across_symlink_resolves_target_not_lexical_parent() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().expect("root dir");
    let dir_a = root.path().join("a");
    let dir_b_sub = root.path().join("b").join("sub");
    let dir_b_certs = root.path().join("b").join("certs");
    std::fs::create_dir_all(&dir_a).expect("dir a");
    std::fs::create_dir_all(&dir_b_sub).expect("dir b/sub");
    std::fs::create_dir_all(&dir_b_certs).expect("dir b/certs");

    // `/a/link -> /b/sub`, so `/a/link/../certs/ca.pem` lives in `/b/certs`,
    // NOT `/a/certs` (which does not exist).
    let link = dir_a.join("link");
    symlink(&dir_b_sub, &link).expect("link -> b/sub");
    let missing_cert = link.join("..").join("certs").join("ca.pem");
    let canon_b_certs = std::fs::canonicalize(&dir_b_certs).expect("canon b/certs");
    let bogus_a_certs = std::fs::canonicalize(&dir_a)
        .expect("canon a")
        .join("certs");

    let mut history = BTreeMap::new();
    let targets = watch_targets_for_paths_with_history(&[missing_cert], &mut history, true);
    assert!(
        targets.contains_key(&canon_b_certs),
        "must watch real resolved parent /b/certs: {targets:?}"
    );
    assert!(
        !targets.contains_key(&bogus_a_certs),
        "must not lexically collapse .. across symlink to nonexistent /a/certs: {targets:?}"
    );
}

#[cfg(unix)]
#[test]
fn startup_watch_survives_ancestor_symlink_rotation_above_parent_dir() {
    use std::os::unix::fs::symlink;

    let mount = tempfile::tempdir().expect("mount dir");
    let rev1_tls = mount.path().join("rev1").join("tls");
    let rev2_tls = mount.path().join("rev2").join("tls");
    std::fs::create_dir_all(&rev1_tls).expect("rev1/tls");
    std::fs::create_dir_all(&rev2_tls).expect("rev2/tls");
    std::fs::write(rev1_tls.join("ca.pem"), "rev1-ca").expect("rev1 ca");
    std::fs::write(rev2_tls.join("ca.pem"), "rev2-ca").expect("rev2 ca");

    // Symlink sits ABOVE the certificate's immediate parent:
    //   mount/current -> rev1
    //   configured path: mount/current/tls/ca.pem
    // Immediate parent `tls` is a regular directory inside `rev1`.
    let current = mount.path().join("current");
    symlink(mount.path().join("rev1"), &current).expect("current -> rev1");
    let cert_path = current.join("tls").join("ca.pem");

    let canon_mount = std::fs::canonicalize(mount.path()).expect("canon mount");
    let canon_rev1_tls = std::fs::canonicalize(&rev1_tls).expect("canon rev1/tls");
    let canon_rev2_tls = std::fs::canonicalize(&rev2_tls).expect("canon rev2/tls");

    let (wake, _woken) = mpsc::channel(1);
    let mut last_resolved = BTreeMap::new();
    let mut simulated_rotation = false;

    let watches = start_initial_watches_with(
        &[cert_path],
        &wake,
        &mut last_resolved,
        |dir, names, wake| {
            // Rotate `mount/current -> rev2` and remove `rev1` right before
            // the watcher attaches to `rev1/tls`.
            if !simulated_rotation && dir == canon_rev1_tls {
                simulated_rotation = true;
                let tmp = mount.path().join("current.tmp");
                symlink(mount.path().join("rev2"), &tmp).expect("current.tmp -> rev2");
                std::fs::rename(&tmp, &current).expect("swap current -> rev2");
                std::fs::remove_dir_all(mount.path().join("rev1")).expect("remove rev1");
            }
            DirectoryWatch::start(dir, names, wake)
        },
    )
    .expect("rotation of symlink above parent dir during startup must retry instead of aborting");

    assert!(simulated_rotation, "test must have exercised the race");
    assert!(
        watches
            .get(&canon_mount)
            .is_some_and(|watched| watched.watch.is_some()),
        "ancestor symlink parent directory must remain watched"
    );
    assert!(
        watches
            .get(&canon_rev2_tls)
            .is_some_and(|watched| watched.watch.is_some()),
        "rotated rev2/tls directory must be watched after retry"
    );
    assert!(
        !watches.contains_key(&canon_rev1_tls),
        "removed rev1/tls directory must be pruned"
    );
}

#[tokio::test]
#[expect(
    deprecated,
    reason = "the paths of release 1.17 stay until a breaking release"
)]
async fn the_deprecated_free_functions_still_reload_and_watch() {
    let dir = tempfile::tempdir().expect("a directory");
    let reloader = Arc::new(
        SecretReloader::new(
            SecretFiles {
                api_key: Some(write(dir.path(), "key", "k-one\n")),
                ..SecretFiles::default()
            },
            &sources(SecretSource::File, None),
            Some("k-one"),
            &[],
            KeySets::serving_alone(AuthConfig::new(Some("k-one".into()))),
        )
        .expect("a file source"),
    );
    assert!(matches!(
        reload_logged(Arc::clone(&reloader), "route").await,
        Some(Ok(_))
    ));
    assert_eq!(
        reloader.files().names().collect::<Vec<_>>(),
        reloader.watched_names().collect::<Vec<_>>()
    );
    start_auto_reload(reloader)
        .expect("the directory is watched")
        .abort();
}
