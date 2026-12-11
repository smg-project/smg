use std::time::Duration;

use super::*;
use crate::{
    testing::{chain_of, lines, Authority, Pair, PlainFiles, ENGINE, ROUTER},
    Refusal,
};

/// The time `ahead` of now.
fn ahead(ahead: Duration) -> UnixTime {
    UnixTime::since_unix_epoch(Duration::from_secs(UnixTime::now().as_secs()) + ahead)
}

#[test]
fn files_that_read_load_and_read_unchanged_again() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let files = PlainFiles::new(&authority, &router, &[&router.serial]);
    let trust = PeerTrust::load(files.files()).expect("files that read");
    assert_eq!(trust.files(), &files.files());
    assert_eq!(trust.live_connections(), 0);
    assert_eq!(trust.reload(), Reloaded::Unchanged);
    assert_eq!(trust.reload(), Reloaded::Unchanged);
}

#[test]
fn a_key_that_is_not_the_certificates_does_not_load() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let files = PlainFiles::new(&authority, &router, &[]);
    files.put("key.pem", &authority.issue(ENGINE).key_pem);
    let Err(LoadError::Unreadable(reason)) = PeerTrust::load(files.files()) else {
        panic!("a key of another certificate loaded");
    };
    assert!(
        reason.contains("key.pem are not a certificate and its key"),
        "{reason}"
    );
}

#[test]
fn a_file_that_is_missing_or_holds_nothing_of_its_kind_does_not_load() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    for (name, content, said) in [
        ("chain.pem", "", "chain.pem: holds no certificate"),
        ("key.pem", "", "key.pem: not a PEM private key"),
        (
            "roots.pem",
            "no roots here",
            "roots.pem: holds no certificate",
        ),
        (
            "deny.txt",
            "Not A Serial\n",
            "deny.txt: line 1 is no serial number",
        ),
        ("allow.txt", "\u{0}\u{ff}", "allow.txt: "),
    ] {
        let files = PlainFiles::new(&authority, &router, &[]);
        files.put(name, content);
        let Err(LoadError::Unreadable(reason)) = PeerTrust::load(files.files()) else {
            panic!("{name} loaded");
        };
        assert!(reason.contains(said), "{name}: {reason}");
    }

    let files = PlainFiles::new(&authority, &router, &[]);
    std::fs::remove_file(files.path("roots.pem")).expect("a removal");
    let Err(error) = PeerTrust::load(files.files()) else {
        panic!("a missing file loaded");
    };
    assert!(
        error
            .to_string()
            .starts_with("the peer TLS files do not read: "),
        "{error}"
    );
}

#[test]
fn a_set_that_stops_reading_is_told_once_and_one_that_reads_again_is_used() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let files = PlainFiles::new(&authority, &router, &[&router.serial]);
    let trust = files.trust();

    files.put("allow.txt", "Not A Serial\n");
    let Reloaded::Unreadable { reason, closed } = trust.reload() else {
        panic!("a list that is no list was read");
    };
    assert!(reason.contains("allow.txt: line 1"), "{reason}");
    assert_eq!(closed, 0);
    assert_eq!(trust.reload(), Reloaded::Unchanged);

    std::fs::remove_file(files.path("allow.txt")).expect("a removal");
    assert!(matches!(trust.reload(), Reloaded::Unreadable { .. }));
    assert_eq!(trust.reload(), Reloaded::Unchanged);

    files.put("allow.txt", "");
    assert_eq!(
        trust.reload(),
        Reloaded::Changed {
            checked: 0,
            closed: 0
        }
    );
    assert_eq!(trust.reload(), Reloaded::Unchanged);
}

/// A listener is told of each reload that changes what is in use, and of no
/// other, once the reload has judged the connections: what it reads of a
/// connection then is that reload's answer, and stays the answer after the
/// connection is gone.
#[test]
fn a_listener_is_told_of_each_change_once_the_connections_are_judged() {
    let pair = Pair::new();
    let live = pair
        .acceptor(&[ROUTER])
        .list(&chain_of(&pair.dialer))
        .expect("a peer that passes");
    let standing = live.standing();
    assert_eq!(standing.refusal(), None);
    let told = Arc::new(Mutex::new(Vec::new()));
    pair.listener_trust.on_change({
        let (told, standing) = (Arc::clone(&told), standing.clone());
        move || {
            told.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(standing.refusal());
        }
    });
    let told = || told.lock().unwrap_or_else(PoisonError::into_inner).clone();

    assert_eq!(pair.listener_trust.reload(), Reloaded::Unchanged);
    assert_eq!(told(), [], "a read that changed nothing");

    pair.listener_files
        .put("deny.txt", &lines(&[&pair.dialer.serial]));
    assert_eq!(
        pair.listener_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 1
        }
    );
    assert_eq!(told(), [Some(Refusal::Denied)]);
    assert_eq!(pair.listener_trust.reload(), Reloaded::Unchanged);
    assert_eq!(told().len(), 1);

    drop(live);
    assert_eq!(pair.listener_trust.live_connections(), 0);
    assert_eq!(standing.refusal(), Some(Refusal::Denied));

    // Files that stop reading are a change too.
    std::fs::remove_file(pair.listener_files.path("deny.txt")).expect("a removal");
    assert!(matches!(
        pair.listener_trust.reload(),
        Reloaded::Unreadable { .. }
    ));
    assert_eq!(told().len(), 2);
}

/// A certificate runs out of date with no file changed. The check of the
/// dates leaves a peer that is in date alone. It closes the connection of
/// one that no longer is, and tells the listeners once, with the answer
/// already written.
#[test]
fn a_peer_whose_certificate_ran_out_of_date_is_closed_with_no_file_changed() {
    // The certificates of a pair are good for an hour.
    const IN_DATE: Duration = Duration::from_secs(30 * 60);
    const OUT_OF_DATE: Duration = Duration::from_secs(2 * 60 * 60);

    let pair = Pair::new();
    let live = pair
        .acceptor(&[ROUTER])
        .list(&chain_of(&pair.dialer))
        .expect("a peer that passes");
    let standing = live.standing();
    let told = Arc::new(Mutex::new(Vec::new()));
    pair.listener_trust.on_change({
        let (told, standing) = (Arc::clone(&told), standing.clone());
        move || {
            told.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(standing.refusal());
        }
    });
    let told = || told.lock().unwrap_or_else(PoisonError::into_inner).clone();

    assert_eq!(pair.listener_trust.recheck_at(ahead(IN_DATE)), (1, 0));
    assert_eq!(live.refusal(), None);
    assert_eq!(told(), [], "a check that closed nothing");

    assert_eq!(pair.listener_trust.recheck_at(ahead(OUT_OF_DATE)), (1, 1));
    assert_eq!(live.refusal(), Some(Refusal::NotInDate));
    assert_eq!(told(), [Some(Refusal::NotInDate)]);
    assert_eq!(pair.listener_trust.live_connections(), 0);

    // The files never changed, and a closed connection is not closed twice.
    assert_eq!(pair.listener_trust.reload(), Reloaded::Unchanged);
    assert_eq!(pair.listener_trust.recheck_at(ahead(OUT_OF_DATE)), (0, 0));
    assert_eq!(told().len(), 1);
}
