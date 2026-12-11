use std::time::Duration;

use tokio::time::timeout;

use super::*;
use crate::{
    testing::{chain_of, handshake, lines, Authority, Pair, PlainFiles, ENGINE, ROUTER},
    Refusal, RETIRE_GRACE,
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
/// dates leaves a peer that is in date alone. It retires the connection of
/// one that no longer is: a peer that renewed in time holds another
/// certificate by now, which only a new handshake shows. The connection is
/// closed at the first check a grace later, and no listener is told, since
/// no rule changed.
#[test]
fn a_peer_whose_certificate_ran_out_of_date_is_retired_and_closed_a_grace_later() {
    // The certificates of a pair are good for an hour.
    const IN_DATE: Duration = Duration::from_secs(30 * 60);
    const OUT_OF_DATE: Duration = Duration::from_secs(2 * 60 * 60);
    let rechecked = |checked, retired, closed| Rechecked {
        checked,
        retired,
        closed,
    };

    let pair = Pair::new();
    let live = pair
        .acceptor(&[ROUTER])
        .list(&chain_of(&pair.dialer))
        .expect("a peer that passes");
    let told = Arc::new(Mutex::new(0_usize));
    pair.listener_trust.on_change({
        let told = Arc::clone(&told);
        move || *told.lock().unwrap_or_else(PoisonError::into_inner) += 1
    });
    let check = |ahead_by| pair.listener_trust.recheck_at(ahead(ahead_by));

    assert_eq!(check(IN_DATE), rechecked(1, 0, 0));
    assert!(!live.is_retired());

    assert_eq!(check(OUT_OF_DATE), rechecked(1, 1, 0));
    assert!(live.is_retired());
    assert_eq!(live.refusal(), None, "a retired connection is not closed");
    assert_eq!(pair.listener_trust.live_connections(), 1);

    // It is retired once, and open until the grace is over.
    let last_second = OUT_OF_DATE + RETIRE_GRACE - Duration::from_secs(1);
    assert_eq!(check(last_second), rechecked(1, 0, 0));
    assert_eq!(live.refusal(), None);

    assert_eq!(check(OUT_OF_DATE + RETIRE_GRACE), rechecked(1, 0, 1));
    assert_eq!(live.refusal(), Some(Refusal::NotInDate));
    assert_eq!(pair.listener_trust.live_connections(), 0);

    // The files never changed, and a closed connection is not closed twice.
    assert_eq!(pair.listener_trust.reload(), Reloaded::Unchanged);
    assert_eq!(check(OUT_OF_DATE + RETIRE_GRACE), rechecked(0, 0, 0));
    assert_eq!(*told.lock().unwrap_or_else(PoisonError::into_inner), 0);
}

/// A refusal by a list is no matter of dates: it closes a retired
/// connection at once, as it closes any other.
#[test]
fn a_retired_connection_is_closed_at_once_by_a_list() {
    const OUT_OF_DATE: Duration = Duration::from_secs(2 * 60 * 60);

    let pair = Pair::new();
    let live = pair
        .acceptor(&[ROUTER])
        .list(&chain_of(&pair.dialer))
        .expect("a peer that passes");
    pair.listener_trust.recheck_at(ahead(OUT_OF_DATE));
    assert!(live.is_retired());
    assert_eq!(live.refusal(), None);

    pair.listener_files
        .put("deny.txt", &lines(&[&pair.dialer.serial]));
    assert_eq!(
        pair.listener_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 1
        }
    );
    assert_eq!(live.refusal(), Some(Refusal::Denied));
}

/// A side that takes a new certificate of its own retires the connections
/// it dialled with the old one: the peer would close them when the old one
/// runs out of date. A connection it accepted stays, and so does every
/// connection when a reload changes a list and no certificate.
#[tokio::test]
async fn a_side_that_changes_its_certificate_retires_the_connections_it_dialled() {
    let pair = Pair::new();
    let (dialed, accepted) = handshake(&pair.connector(&[ENGINE]), &pair.acceptor(&[ROUTER])).await;
    let (_near, near_live) = dialed.expect("a dial that passes");
    let (_far, far_live) = accepted.expect("an accept that passes");
    assert!(!near_live.is_retired());

    // A list changes, and no certificate.
    let other = pair.authority.issue(ROUTER);
    pair.dialer_files.put("deny.txt", &lines(&[&other.serial]));
    assert_eq!(
        pair.dialer_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 0
        }
    );
    assert!(!near_live.is_retired());

    // Each side takes a new certificate. The new ones stand on both allow
    // lists, as the old ones do.
    let (router, engine) = (pair.authority.issue(ROUTER), pair.authority.issue(ENGINE));
    let allow = lines(&[
        &pair.dialer.serial,
        &pair.listener.serial,
        &router.serial,
        &engine.serial,
    ]);
    for (files, own) in [
        (&pair.dialer_files, &router),
        (&pair.listener_files, &engine),
    ] {
        files.put("allow.txt", &allow);
        files.put("key.pem", &own.key_pem);
        files.put("chain.pem", &own.chain_pem);
    }
    assert!(matches!(
        pair.listener_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 0
        }
    ));
    assert!(!far_live.is_retired(), "an accepted connection stays");

    let retiring = near_live.standing();
    assert!(matches!(
        pair.dialer_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 0
        }
    ));
    assert!(near_live.is_retired());
    assert_eq!(near_live.refusal(), None);
    timeout(Duration::from_secs(1), retiring.retired())
        .await
        .expect("a wait that ends at the retirement");

    // The next dial presents the new certificate, and is not retired.
    let (dialed, accepted) = handshake(&pair.connector(&[ENGINE]), &pair.acceptor(&[ROUTER])).await;
    let (_near, next_live) = dialed.expect("a dial that passes");
    let (_far, next_far) = accepted.expect("an accept that passes");
    assert!(!next_live.is_retired());
    assert_eq!(next_far.peer().serial, router.serial);
}
