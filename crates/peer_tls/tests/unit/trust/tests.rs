use std::time::{Duration, Instant};

use rcgen::SanType;
use time::OffsetDateTime;
use tokio::time::timeout;

use super::*;
use crate::{
    testing::{chain_of, handshake, lines, Authority, Pair, PlainFiles, ENGINE, ROUTER},
    Refusal, RETIRE_GRACE,
};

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
fn a_set_that_stops_reading_is_held_for_a_grace_and_one_that_reads_again_is_used() {
    let authority = Authority::new();
    let router = authority.issue(ROUTER);
    let files = PlainFiles::new(&authority, &router, &[&router.serial]);
    let trust = files.trust();
    let start = Instant::now();
    let at = |secs| start + Duration::from_secs(secs);

    files.put("allow.txt", "Not A Serial\n");
    let Reloaded::Held { reason } = trust.reload_at(at(0)) else {
        panic!("a list that is no list was read, or the set was not held");
    };
    assert!(reason.contains("allow.txt: line 1"), "{reason}");
    assert_eq!(trust.reload_at(at(5)), Reloaded::Unchanged);
    std::fs::remove_file(files.path("allow.txt")).expect("a removal");
    assert!(matches!(trust.reload_at(at(9)), Reloaded::Held { .. }));
    let Reloaded::Unreadable { reason, closed } = trust.reload_at(at(10)) else {
        panic!("the set was held past its grace");
    };
    assert!(reason.contains("allow.txt"), "{reason}");
    assert_eq!(closed, 0);
    assert_eq!(trust.reload_at(at(11)), Reloaded::Unchanged);

    files.put("allow.txt", "Still No Serial\n");
    assert!(matches!(
        trust.reload_at(at(12)),
        Reloaded::Unreadable { closed: 0, .. }
    ));

    files.put("allow.txt", "");
    assert_eq!(
        trust.reload_at(at(13)),
        Reloaded::Changed {
            checked: 0,
            closed: 0
        }
    );
    assert_eq!(trust.reload_at(at(14)), Reloaded::Unchanged);

    files.put("allow.txt", "Not A Serial\n");
    assert!(matches!(trust.reload_at(at(20)), Reloaded::Held { .. }));
    files.put("allow.txt", &lines(&[&router.serial]));
    assert!(matches!(trust.reload_at(at(25)), Reloaded::Changed { .. }));
    assert_eq!(trust.reload_at(at(60)), Reloaded::Unchanged);
}

#[tokio::test]
async fn a_set_written_file_by_file_closes_no_connection() {
    let pair = Pair::new();
    let (dialed, accepted) = handshake(&pair.connector(&[ENGINE]), &pair.acceptor(&[ROUTER])).await;
    let (_near, _near_live) = dialed.expect("a dial that passes");
    let (_far, far_live) = accepted.expect("an accept that passes");
    let told = Arc::new(Mutex::new(0_usize));
    pair.listener_trust.on_change({
        let told = Arc::clone(&told);
        move || *told.lock().unwrap_or_else(PoisonError::into_inner) += 1
    });
    let told = || *told.lock().unwrap_or_else(PoisonError::into_inner);
    let start = Instant::now();

    let renewed = pair.authority.issue(ENGINE);
    pair.listener_files.put("chain.pem", &renewed.chain_pem);
    let Reloaded::Held { reason } = pair.listener_trust.reload_at(start) else {
        panic!("a key of another certificate read as a set, or closed the connections");
    };
    assert!(
        reason.contains("are not a certificate and its key"),
        "{reason}"
    );
    assert_eq!(far_live.refusal(), None);
    assert_eq!(pair.listener_trust.live_connections(), 1);
    assert_eq!(told(), 0, "a held set is no change");
    let (dialed, accepted) = handshake(&pair.connector(&[ENGINE]), &pair.acceptor(&[ROUTER])).await;
    let (_stream, live) = dialed.expect("a dial under the set that is held");
    assert!(accepted.is_ok());
    assert_eq!(live.peer().serial, pair.listener.serial);
    drop(live);

    pair.listener_files.put("key.pem", &renewed.key_pem);
    assert!(matches!(
        pair.listener_trust
            .reload_at(start + Duration::from_secs(5)),
        Reloaded::Changed { closed: 0, .. }
    ));
    assert_eq!(far_live.refusal(), None);
    assert_eq!(told(), 1);
}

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

    let stopped = Instant::now();
    std::fs::remove_file(pair.listener_files.path("deny.txt")).expect("a removal");
    assert!(matches!(
        pair.listener_trust.reload_at(stopped),
        Reloaded::Held { .. }
    ));
    assert_eq!(told().len(), 1);
    assert!(matches!(
        pair.listener_trust.reload_at(stopped + UNREADABLE_GRACE),
        Reloaded::Unreadable { .. }
    ));
    assert_eq!(told().len(), 2);
}

#[test]
fn a_peer_whose_certificate_ran_out_of_date_is_retired_and_closed_a_grace_later() {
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
    assert!(!live.standing().is_retired_for_renewal_alone());
    assert_eq!(live.refusal(), None, "a retired connection is not closed");
    assert_eq!(pair.listener_trust.live_connections(), 1);

    let last_second = OUT_OF_DATE + RETIRE_GRACE - Duration::from_secs(1);
    assert_eq!(check(last_second), rechecked(1, 0, 0));
    assert_eq!(live.refusal(), None);

    assert_eq!(check(OUT_OF_DATE + RETIRE_GRACE), rechecked(1, 0, 1));
    assert_eq!(live.refusal(), Some(Refusal::NotInDate));
    assert_eq!(pair.listener_trust.live_connections(), 0);

    assert_eq!(pair.listener_trust.reload(), Reloaded::Unchanged);
    assert_eq!(check(OUT_OF_DATE + RETIRE_GRACE), rechecked(0, 0, 0));
    assert_eq!(*told.lock().unwrap_or_else(PoisonError::into_inner), 0);
}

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

#[test]
fn a_list_closes_at_once_a_connection_whose_certificate_is_out_of_date() {
    /// A certificate's end is a whole second, so the listing has a second at the least.
    const GOOD_FOR: Duration = Duration::from_secs(2);

    for list in ["deny.txt", "allow.txt"] {
        let authority = Authority::new();
        let router = authority.issue_with(|params| {
            params.subject_alt_names =
                vec![SanType::URI(ROUTER.try_into().expect("an IA5 string"))];
            params.not_after = OffsetDateTime::now_utc() + GOOD_FOR;
        });
        let engine = authority.issue(ENGINE);
        let pair = Pair::of(authority, router, engine);
        let live = pair
            .acceptor(&[ROUTER])
            .list(&chain_of(&pair.dialer))
            .expect("a peer that passes");

        std::thread::sleep(GOOD_FOR + Duration::from_secs(1));
        assert_eq!(
            pair.listener_trust.recheck(),
            Rechecked {
                checked: 1,
                retired: 1,
                closed: 0
            },
            "{list}"
        );
        assert_eq!(live.refusal(), None, "{list}");

        let (content, refusal) = match list {
            "deny.txt" => (lines(&[&pair.dialer.serial]), Refusal::Denied),
            _ => (
                lines(&[&pair.authority.issue(ROUTER).serial]),
                Refusal::NotAllowed,
            ),
        };
        pair.listener_files.put(list, &content);
        assert_eq!(
            pair.listener_trust.reload(),
            Reloaded::Changed {
                checked: 1,
                closed: 1
            },
            "{list}"
        );
        assert_eq!(live.refusal(), Some(refusal), "{list}");
        assert_eq!(pair.listener_trust.live_connections(), 0, "{list}");
    }
}

#[tokio::test]
async fn a_side_that_changes_its_certificate_retires_the_connections_it_dialled() {
    let pair = Pair::new();
    let (dialed, accepted) = handshake(&pair.connector(&[ENGINE]), &pair.acceptor(&[ROUTER])).await;
    let (_near, near_live) = dialed.expect("a dial that passes");
    let (_far, far_live) = accepted.expect("an accept that passes");
    assert!(!near_live.is_retired());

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
    assert!(retiring.is_retired_for_renewal_alone());
    assert!(!far_live.standing().is_retired_for_renewal_alone());
    assert!(retiring.is_retired_for_renewal_alone_at(ahead(Duration::from_secs(50 * 60))));
    assert!(!retiring.is_retired_for_renewal_alone_at(ahead(Duration::from_secs(61 * 60))));
    assert!(near_live.is_retired(), "no check moved the connection");

    let (dialed, accepted) = handshake(&pair.connector(&[ENGINE]), &pair.acceptor(&[ROUTER])).await;
    let (_near, next_live) = dialed.expect("a dial that passes");
    let (_far, next_far) = accepted.expect("an accept that passes");
    assert!(!next_live.is_retired());
    assert!(!next_live.standing().is_retired_for_renewal_alone());
    assert_eq!(next_far.peer().serial, router.serial);

    const OUT_OF_DATE: Duration = Duration::from_secs(2 * 60 * 60);
    let rechecked = pair.dialer_trust.recheck_at(ahead(OUT_OF_DATE));
    assert_eq!(rechecked.retired, 1, "the next connection alone");
    assert!(near_live.is_retired());
    assert!(!retiring.is_retired_for_renewal_alone());
    assert!(!next_live.standing().is_retired_for_renewal_alone());
}
