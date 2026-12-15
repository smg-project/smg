//! A replica that led once over no row, then followed another leader's
//! list, and takes the lead again over that list.

use std::time::Instant;

use super::{member, read, SECOND};
use crate::store::{MemoryStore, Position};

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
