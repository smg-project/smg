use std::collections::HashMap;

use super::*;
#[cfg(unix)]
use crate::testing::MountedFiles;
use crate::testing::{Authority, PlainFiles, ROUTER};

#[test]
fn plain_files_are_read_as_they_are() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let files = PlainFiles::new(&authority, &router, &[&router.serial]);
    let set = read(&files.files()).expect("files that read");
    assert_eq!(set.cert_chain, router.chain_pem.as_bytes());
    assert_eq!(set.private_key, router.key_pem.as_bytes());
    assert_eq!(set.roots, [authority.root_pem.as_bytes().to_vec()]);
    assert_eq!(set.deny_list.as_deref(), Some(&b""[..]));
    assert_eq!(
        set.allow_list.as_deref(),
        Some(format!("{}\n", router.serial).as_bytes())
    );
}

#[test]
fn a_list_that_is_not_set_is_not_read() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let plain = PlainFiles::new(&authority, &router, &[]);
    let files = PeerTlsFiles {
        deny_list: None,
        allow_list: None,
        ..plain.files()
    };
    let set = read(&files).expect("files that read");
    assert_eq!((set.deny_list, set.allow_list), (None, None));
}

#[test]
fn a_file_that_does_not_read_is_named() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let plain = PlainFiles::new(&authority, &router, &[]);
    fs::remove_file(plain.path("deny.txt")).expect("a removal");
    let Err(reason) = read(&plain.files()) else {
        panic!("a missing file was read");
    };
    assert!(
        reason.starts_with(&format!("{}: ", plain.path("deny.txt").display())),
        "{reason}"
    );
}

#[test]
fn the_directories_of_the_files_are_each_named_once() {
    let files = PeerTlsFiles {
        cert_chain: "/run/key/chain.pem".into(),
        private_key: "/run/key/key.pem".into(),
        roots: vec!["/run/public/roots.pem".into(), "extra-roots.pem".into()],
        deny_list: Some("/run/public/deny.txt".into()),
        allow_list: None,
    };
    let directories: Vec<_> = files.directories().into_iter().collect();
    assert_eq!(
        directories,
        [
            PathBuf::from("/run/key"),
            PathBuf::from("/run/public"),
            PathBuf::from(".")
        ]
    );
}

#[cfg(unix)]
fn set<'a>(chain: &'a str, key: &'a str) -> [(&'static str, &'a str); 5] {
    [
        ("chain.pem", chain),
        ("key.pem", key),
        ("roots.pem", "roots"),
        ("deny.txt", ""),
        ("allow.txt", ""),
    ]
}

#[cfg(unix)]
#[test]
fn a_set_is_read_from_the_directory_that_the_link_names() {
    let mounted = MountedFiles::new(&set("chain 1", "key 1"));
    let first = read(&mounted.files()).expect("files that read");
    assert_eq!(
        (first.cert_chain, first.private_key),
        (b"chain 1".to_vec(), b"key 1".to_vec())
    );

    mounted.put(&set("chain 2", "key 2"));
    let second = read(&mounted.files()).expect("files that read");
    assert_eq!(
        (second.cert_chain, second.private_key),
        (b"chain 2".to_vec(), b"key 2".to_vec())
    );
}

/// The link moves between the read of the certificate and the read of
/// its key. The key still comes from the directory the certificate came
/// from: a reader that followed each file's own link would hold the
/// certificate of one set with the key of the next.
#[cfg(unix)]
#[test]
fn the_link_is_taken_once_for_all_the_files_of_a_directory() {
    let mounted = MountedFiles::new(&set("chain 1", "key 1"));
    let next = mounted.stage(&set("chain 2", "key 2"));
    let mut sets = HashMap::new();

    let chain = read_in_set(&mounted.path("chain.pem"), &mut sets).expect("a read");
    mounted.point_at(&next);
    let key = read_in_set(&mounted.path("key.pem"), &mut sets).expect("a read");
    assert_eq!((chain, key), (b"chain 1".to_vec(), b"key 1".to_vec()));

    assert_eq!(
        fs::read(mounted.path("key.pem")).expect("a read"),
        b"key 2",
        "the file's own link names the new set by now"
    );
    let both = read(&mounted.files()).expect("files that read");
    assert_eq!(
        (both.cert_chain, both.private_key),
        (b"chain 2".to_vec(), b"key 2".to_vec())
    );
}

/// A volume that projects its files under a directory links the directory
/// into `..data`, and each file below it is a plain file. The link is
/// still taken once: the key comes from the set its certificate came from
/// though the link moved between the two reads. The directory to watch is
/// the volume's, where the link moves.
#[cfg(unix)]
#[test]
fn a_file_below_a_linked_directory_is_read_in_its_volumes_set() {
    use std::os::unix::fs::symlink;

    let mounted = MountedFiles::new(&[]);
    let stage = |chain: &str, key: &str| {
        let name = mounted.stage(&[]);
        let tls = mounted.path(&name).join("tls");
        fs::create_dir(&tls).expect("a directory");
        fs::write(tls.join("chain.pem"), chain).expect("a write");
        fs::write(tls.join("key.pem"), key).expect("a write");
        name
    };
    mounted.point_at(&stage("chain 1", "key 1"));
    symlink("..data/tls", mounted.path("tls")).expect("a link");
    let next = stage("chain 2", "key 2");
    let (chain_path, key_path) = (
        mounted.path("tls").join("chain.pem"),
        mounted.path("tls").join("key.pem"),
    );
    let mut sets = HashMap::new();

    let chain = read_in_set(&chain_path, &mut sets).expect("a read");
    mounted.point_at(&next);
    let key = read_in_set(&key_path, &mut sets).expect("a read");
    assert_eq!((chain, key), (b"chain 1".to_vec(), b"key 1".to_vec()));
    assert_eq!(
        fs::read(&key_path).expect("a read"),
        b"key 2",
        "the path itself names the new set by now"
    );

    let files = PeerTlsFiles {
        cert_chain: chain_path.clone(),
        private_key: key_path,
        roots: vec![chain_path],
        deny_list: None,
        allow_list: None,
    };
    let directories: Vec<_> = files.directories().into_iter().collect();
    assert_eq!(directories, [mounted.directory.path().to_path_buf()]);
    let both = read(&files).expect("files that read");
    assert_eq!(
        (both.cert_chain, both.private_key),
        (b"chain 2".to_vec(), b"key 2".to_vec())
    );
}

#[cfg(unix)]
#[test]
fn a_set_whose_directory_is_gone_does_not_read() {
    let mounted = MountedFiles::new(&set("chain 1", "key 1"));
    mounted.point_at("..00000099");
    let Err(reason) = read(&mounted.files()) else {
        panic!("a missing set was read");
    };
    assert!(reason.contains("chain.pem"), "{reason}");
}
