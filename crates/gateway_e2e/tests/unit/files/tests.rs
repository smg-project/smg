use std::{cell::Cell, ptr, thread::LocalKey};

use super::*;

type Action = Cell<Option<fn(&Path)>>;

thread_local! {
    static SWAP_ON_PUBLISH: Cell<Option<PathBuf>> = const { Cell::new(None) };
    pub(super) static BEFORE_STAGING: Action = const { Cell::new(None) };
    pub(super) static BEFORE_WALK: Action = const { Cell::new(None) };
    pub(super) static BEFORE_RESTORE: Action = const { Cell::new(None) };
    static READ_ERROR: Cell<Option<i32>> = const { Cell::new(None) };
}

fn assert_same_folder(path: &Path, kept: &File) {
    let identity = |m: fs::Metadata| (m.dev(), m.ino());
    let current = path.symlink_metadata().ok().map(identity);
    assert_eq!(current, Some(identity(kept.metadata().unwrap())));
}

fn kept_in_staging(out: &Path, error: &anyhow::Error) -> PathBuf {
    assert!(out.read_dir().unwrap().next().is_none());
    let staged = out.with_file_name(staging_name()).join("run");
    let message = format!("{error:#}");
    assert!(message.contains(&staged.display().to_string()), "{message}");
    staged
}

pub(super) fn run(when: &'static LocalKey<Action>, path: &Path) {
    if let Some(action) = when.take() {
        action(path);
    }
}

fn replace(path: &Path) {
    fs::write(path.join("seen"), "logs").unwrap();
    fs::rename(path, path.with_file_name("moved")).unwrap();
    fs::rename(path.with_file_name("replacement"), path).unwrap();
}

pub(super) fn after_rename() {
    if let Some(path) = SWAP_ON_PUBLISH.take() {
        replace(&path);
    }
}

enum Swap {
    AtPublication,
    BeforeStaging,
}

fn replace_during_run(root: &Path, when: Swap) -> anyhow::Error {
    let make = || new_folder(root, ["run".to_string()]);
    match when {
        Swap::AtPublication => {
            SWAP_ON_PUBLISH.set(Some(root.join("run")));
            make().unwrap_err()
        }
        Swap::BeforeStaging => {
            let (out, folder) = make().unwrap();
            BEFORE_STAGING.set(Some(replace));
            folder.remove(&out).unwrap_err()
        }
    }
}

pub(super) fn read_result(entry: *mut libc::dirent, errno: &mut i32) -> *mut libc::dirent {
    if let Some(error) = READ_ERROR.take() {
        *errno = error;
        ptr::null_mut()
    } else {
        entry
    }
}

#[test]
fn emptying_a_moved_folder_uses_the_open_handle() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("run");
    let moved = root.path().join("moved");
    fs::create_dir_all(path.join("cell")).unwrap();
    fs::write(path.join("cell/seen"), "logs").unwrap();
    let handle = File::open(&path).unwrap();
    fs::rename(&path, &moved).unwrap();
    fs::create_dir_all(path.join("cell")).unwrap();
    fs::write(path.join("cell/seen"), "mine").unwrap();

    empty_folder(handle).unwrap();
    assert!(moved.read_dir().unwrap().next().is_none());
    let kept = fs::read_to_string(path.join("cell/seen"));
    assert_eq!(kept.ok().as_deref(), Some("mine"));
}

#[test]
fn emptying_uses_the_handle_even_when_either_name_is_reused() {
    for (staged, filled) in [(false, false), (false, true), (true, false), (true, true)] {
        let root = tempfile::tempdir().unwrap();
        let (out, folder) = new_folder(root.path(), ["run".to_string()]).unwrap();
        fs::write(out.join("seen"), "logs").unwrap();
        let private = root.path().join(staging_name());
        let replacement = root.path().join("replacement");
        fs::create_dir(&replacement).unwrap();
        let kept = File::open(&replacement).unwrap();
        if filled {
            fs::write(replacement.join("seen"), "mine").unwrap();
        }
        let slot = private.join("run");
        let reused = if staged {
            BEFORE_WALK.set(Some(|out| {
                let slot = out.with_file_name(staging_name()).join("run");
                fs::rename(&slot, slot.with_file_name("moved")).unwrap();
                fs::rename(out.with_file_name("replacement"), slot).unwrap();
            }));
            &slot
        } else {
            BEFORE_WALK.set(Some(|out| {
                fs::rename(out.with_file_name("replacement"), out).unwrap();
            }));
            &out
        };

        let closed = folder.remove(&out);
        assert_same_folder(reused, &kept);
        if filled {
            assert_eq!(fs::read_to_string(reused.join("seen")).unwrap(), "mine");
        } else {
            assert!(reused.read_dir().unwrap().next().is_none());
        }
        if staged {
            let error = format!("{:#}", closed.unwrap_err());
            assert!(error.contains("the run folder was replaced"), "{error}");
            assert!(!out.try_exists().unwrap());
            assert!(private.join("moved").read_dir().unwrap().next().is_none());
        } else {
            closed.unwrap();
            assert!(private.read_dir().unwrap().next().is_none());
        }
    }
}

#[test]
fn a_run_folder_requires_a_private_staging_directory() {
    use std::os::unix::fs::{symlink, PermissionsExt};

    let root = tempfile::tempdir().unwrap();
    let (out, folder) = new_folder(root.path(), ["run".to_string()]).unwrap();
    let path = root.path().join(staging_name());
    let staging = File::open(&path).unwrap();
    assert_eq!(staging.metadata().unwrap().mode() & 0o077, 0);
    let another = || new_folder(root.path(), ["next".to_string()]);
    fs::write(out.join("seen"), "logs").unwrap();
    staging
        .set_permissions(fs::Permissions::from_mode(0o755))
        .unwrap();
    assert!(folder.remove(&out).is_err());
    assert_eq!(fs::read_to_string(out.join("seen")).unwrap(), "logs");
    assert!(another().is_err());
    staging
        .set_permissions(fs::Permissions::from_mode(0o700))
        .unwrap();
    let moved = root.path().join("elsewhere");
    fs::rename(&path, &moved).unwrap();
    symlink(&moved, &path).unwrap();
    assert!(another().is_err());
    assert!(!root.path().join("next").try_exists().unwrap());
}

#[test]
fn cleanup_neither_recreates_staging_nor_uses_a_replacement() {
    for replaced in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let (out, folder) = new_folder(root.path(), ["run".to_string()]).unwrap();
        let staging = root.path().join(staging_name());
        let moved = root.path().join("moved");
        fs::write(out.join("seen"), "logs").unwrap();
        fs::rename(&staging, &moved).unwrap();
        if replaced {
            own_folders().create(&staging).unwrap();
        }

        let closed = folder.remove(&out);
        assert_eq!(staging.try_exists().unwrap(), replaced);
        let logs = fs::read_to_string(out.join("seen"));
        assert_eq!(logs.ok().as_deref(), Some("logs"));
        assert!(closed.is_err());
    }
}

#[test]
fn neither_publication_nor_cleanup_overwrites_an_empty_folder() {
    let root = tempfile::tempdir().unwrap();
    let occupied = root.path().join("taken");
    fs::create_dir(&occupied).unwrap();
    let kept = File::open(&occupied).unwrap();
    let names = ["taken".to_string(), "run".to_string()];
    let (out, folder) = new_folder(root.path(), names).unwrap();
    assert_same_folder(&occupied, &kept);
    assert_eq!(out, root.path().join("run"));
    let private = root.path().join(staging_name());
    assert!(private.read_dir().unwrap().next().is_none());

    let staged = private.join("run");
    fs::rename(occupied, &staged).unwrap();
    fs::write(out.join("seen"), "logs").unwrap();
    assert!(folder.remove(&out).is_err());
    assert_same_folder(&staged, &kept);
    assert_eq!(fs::read_to_string(out.join("seen")).unwrap(), "logs");
}

#[test]
fn a_run_folder_restore_uses_the_original_parent_and_never_overwrites() {
    fn move_parent(path: &Path) {
        let parent = path.parent().unwrap();
        fs::rename(parent, parent.with_file_name("original")).unwrap();
        fs::create_dir(parent).unwrap();
    }

    for occupied in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().join("parent");
        fs::create_dir(&parent).unwrap();
        let (out, folder) = new_folder(&parent, ["run".to_string()]).unwrap();
        fs::create_dir(parent.join("replacement")).unwrap();
        fs::write(parent.join("replacement/keep"), "mine").unwrap();
        BEFORE_STAGING.set(Some(replace));
        BEFORE_RESTORE.set(Some(if occupied {
            |path| fs::create_dir(path).unwrap()
        } else {
            move_parent
        }));
        let error = folder.remove(&out).unwrap_err();
        assert!(format!("{error:#}").contains("the run folder was replaced"));
        let kept = if occupied {
            kept_in_staging(&out, &error)
        } else {
            assert!(!out.try_exists().unwrap());
            root.path().join("original/run")
        };
        assert_eq!(fs::read_to_string(kept.join("keep")).unwrap(), "mine");
    }
}

#[test]
fn a_run_folder_replaced_during_publication_or_removal_survives() {
    for (when, filled) in [
        (Swap::AtPublication, true),
        (Swap::AtPublication, false),
        (Swap::BeforeStaging, false),
        (Swap::BeforeStaging, true),
    ] {
        let root = tempfile::tempdir().unwrap();
        let replacement = root.path().join("replacement");
        fs::create_dir(&replacement).unwrap();
        let kept = File::open(&replacement).unwrap();
        if filled {
            fs::write(replacement.join("keep"), "mine").unwrap();
        }
        let out = root.path().join("run");
        let error = replace_during_run(root.path(), when);
        assert_same_folder(&out, &kept);
        if filled {
            assert_eq!(fs::read_to_string(out.join("keep")).unwrap(), "mine");
        }
        let seen = root.path().join("moved/seen");
        assert_eq!(fs::read_to_string(seen).unwrap(), "logs");
        let error = format!("{error:#}");
        assert!(error.contains("the run folder was replaced"), "{error}");
    }
}

#[test]
fn a_run_folder_link_back_to_the_moved_folder_is_never_followed() {
    use std::os::unix::fs::symlink;

    for when in [Swap::AtPublication, Swap::BeforeStaging] {
        let root = tempfile::tempdir().unwrap();
        let moved = root.path().join("moved");
        symlink(&moved, root.path().join("replacement")).unwrap();
        replace_during_run(root.path(), when);
        assert_eq!(root.path().join("run").read_link().unwrap(), moved);
        assert_eq!(fs::read_to_string(moved.join("seen")).unwrap(), "logs");
    }
}

#[test]
fn a_directory_read_distinguishes_an_error_from_the_next_end_of_stream() {
    let root = tempfile::tempdir().unwrap();
    let mut entries = Entries::open(File::open(root.path()).unwrap()).unwrap();
    while entries.read().unwrap().is_some() {}

    for code in [libc::EIO, libc::ENOMEM] {
        READ_ERROR.set(Some(code));
        let failed = entries.read().unwrap_err();
        assert_eq!(failed.raw_os_error(), Some(code));
        assert_eq!(entries.read().unwrap(), None);
    }
}

#[test]
fn a_run_folder_reports_the_read_error_whether_empty_or_full() {
    for (code, filled, occupied) in [
        (libc::EIO, false, false),
        (libc::EIO, true, false),
        (libc::ENOMEM, false, false),
        (libc::ENOMEM, true, false),
        (libc::EIO, true, true),
    ] {
        let root = tempfile::tempdir().unwrap();
        let (out, folder) = new_folder(root.path(), ["run".to_string()]).unwrap();
        let original = File::open(&out).unwrap();
        if filled {
            fs::write(out.join("seen"), "logs").unwrap();
        }
        if occupied {
            BEFORE_RESTORE.set(Some(|path| fs::create_dir(path).unwrap()));
        }
        READ_ERROR.set(Some(code));
        let error = folder.remove(&out).unwrap_err();
        let cause = error.downcast_ref::<io::Error>();
        assert_eq!(cause.and_then(io::Error::raw_os_error), Some(code));
        let kept = if occupied {
            kept_in_staging(&out, &error)
        } else {
            out
        };
        assert_same_folder(&kept, &original);
        if filled {
            assert_eq!(fs::read_to_string(kept.join("seen")).unwrap(), "logs");
        }
    }
}
