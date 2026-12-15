//! A replica that led once over no row, then followed another leader's
//! list, and takes the lead again over that list.

use std::{sync::Arc, time::Instant};

use super::{member, read, SECOND};
use crate::{
    service::replication::Log,
    store::{MemoryStore, Position},
};

/// How the replica follows a leader between its first take and the next.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Follow {
    /// It restores from a leader's snapshot that holds a row.
    Restore,
    /// It restores from a leader's snapshot that holds none.
    RestoreOfNoRow,
    /// A leader's registration lands.
    Registration,
    /// A leader's registration at an epoch past the next is refused.
    RegistrationRefused,
    /// A leader's term start rises over a row of the replica's first lead.
    TermStart,
    /// A leader's term start rises over no row.
    TermStartOverNoRow,
    /// A term start at the term the replica took, over a row of its own.
    TermStartAtItsTake,
}

/// `standby` follows a leader that registered one worker, as `how` says.
fn follows(standby: &MemoryStore, how: Follow) {
    let leader = MemoryStore::new();
    let change = leader.upsert(member("http://w0:8000"));
    let epoch = MemoryStore::epoch(&leader);
    let row = leader.row(change.id());
    let start = Position { seq: 1, term: 1 };
    match how {
        Follow::Restore => assert!(standby.restore_from(leader.checkpoint())),
        Follow::RestoreOfNoRow => assert!(standby.restore_from(MemoryStore::new().checkpoint())),
        Follow::Registration => standby.follow(Position::default(), epoch, change, row),
        Follow::RegistrationRefused => standby.follow(Position::default(), epoch + 1, change, row),
        Follow::TermStart => {
            standby.upsert(member("http://w1:8000"));
            standby.follow_term(start);
        }
        Follow::TermStartOverNoRow => standby.follow_term(start),
        Follow::TermStartAtItsTake => {
            standby.set_term(start.term);
            standby.upsert(member("http://w1:8000"));
            standby.follow_term(start);
        }
    }
}

/// A standby holds its leader's rows and their statuses, so its list counts
/// as proven at once when it leads: wherever it came to follow a leader over
/// a row, and only there, whatever its first lead held, opened or not.
#[test]
fn a_followed_list_is_proven_at_the_take_whatever_an_earlier_lead_held() {
    const PROVEN: [bool; 3] = [false; 3];
    const UNPROVEN: [bool; 3] = [true, false, true];
    let table = [
        (Follow::Restore, PROVEN),
        (Follow::RestoreOfNoRow, UNPROVEN),
        (Follow::Registration, PROVEN),
        (Follow::RegistrationRefused, UNPROVEN),
        (Follow::TermStart, PROVEN),
        (Follow::TermStartOverNoRow, UNPROVEN),
        (Follow::TermStartAtItsTake, UNPROVEN),
    ];
    let first = Instant::now();
    let taken = first + 10 * SECOND;
    let (mut found, mut expected) = (Vec::new(), Vec::new());
    for (how, word) in table {
        for opened in [true, false] {
            let standby = MemoryStore::new();
            standby.lead_taken();
            if opened {
                standby.lead_opened(first);
            }
            follows(&standby, how);
            standby.lead_taken();
            standby.lead_opened(taken);
            found.push((how, opened, read(&standby, taken)));
            expected.push((how, opened, word));
        }
    }
    assert_eq!(found, expected);
}

/// What reaches a replica that took term 1 over no row and opened its lead, in order.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    /// It registers a worker of its own, under the term it leads.
    Register,
    /// Its applier holds the place after the log's head for the next leader's term start.
    HoldStart,
    /// Its applier holds the place after the log's head for a term start of a later leader.
    HoldLaterStart,
    /// The term start is followed at the place held.
    FollowStart,
    /// Its applier holds the next place for that leader's registration of a worker.
    HoldWorker,
    /// The registration is followed at the place held.
    FollowWorker,
    /// It takes a later term.
    Take,
}

/// A followed event proves the list only where the replica then stands in its leader's history.
#[test]
fn a_followed_event_proves_the_list_only_where_the_replica_then_stands_in_its_leaders_history() {
    use Step::{FollowStart, FollowWorker, HoldLaterStart, HoldStart, HoldWorker, Register, Take};
    const PROVEN: [bool; 3] = [false; 3];
    const UNPROVEN: [bool; 3] = [true, false, true];
    let table: [(&[Step], _); 6] = [
        (&[Register, HoldStart, FollowStart], PROVEN),
        // Its own write took the start's place: the term start is let go.
        (&[HoldStart, Register, FollowStart], UNPROVEN),
        // The log follows term 2 as its own write takes the later start's place.
        (
            &[
                HoldStart,
                FollowStart,
                HoldLaterStart,
                Register,
                FollowStart,
            ],
            UNPROVEN,
        ),
        (&[Register, HoldStart, Take, FollowStart], UNPROVEN),
        (&[HoldStart, FollowStart, HoldWorker, FollowWorker], PROVEN),
        // An overtaken registration stands as the replica's own write: its tables hold the row.
        (
            &[HoldStart, FollowStart, HoldWorker, Take, FollowWorker],
            PROVEN,
        ),
    ];
    let first = Instant::now();
    let taken = first + 10 * SECOND;
    let leader = MemoryStore::new();
    let change = leader.upsert(member("http://w0:8000"));
    let (epoch, row) = (MemoryStore::epoch(&leader), leader.row(change.id()));
    let (mut found, mut expected) = (Vec::new(), Vec::new());
    for (steps, word) in table {
        let log = Arc::new(Log::new(16));
        let standby = MemoryStore::journaled(Arc::<Log>::clone(&log));
        let take = |term| {
            standby.lead_taken();
            standby.set_term(term);
        };
        take(1);
        standby.lead_opened(first);
        let mut held = None;
        for &step in steps {
            match step {
                Register => {
                    standby.upsert(member("http://w1:8000"));
                }
                HoldStart | HoldLaterStart | HoldWorker => {
                    let next = Position {
                        seq: log.head().seq + 1,
                        term: if step == HoldLaterStart { 3 } else { 2 },
                    };
                    held = Some((next, log.adopt(next).expect("the place after the head")));
                }
                FollowStart => {
                    let (at, _place) = held.take().expect("a place held");
                    standby.follow_term(at);
                }
                FollowWorker => {
                    let (at, _place) = held.take().expect("a place held");
                    standby.follow(at, epoch, change, row.clone());
                }
                Take => take(3),
            }
        }
        // A term above every one the steps raised: the journal takes it as its lead.
        take(4);
        assert!(log.leads(4).is_ok(), "{steps:?}");
        standby.lead_opened(taken);
        found.push((steps, read(&standby, taken)));
        expected.push((steps, word));
    }
    assert_eq!(found, expected);
}
