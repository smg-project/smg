//! A replica that led once over no row, then followed another leader's
//! list, and takes the lead again over that list.

use std::time::Instant;

use super::{member, read, SECOND};
use crate::store::MemoryStore;

/// A replica whose first lead held no row follows a list, and leads again
/// inside the first lead's bound: the list reads proven at the take, and
/// again once the lead has opened.
fn leads_again_over_a_followed_list(first_lead_opened: bool) {
    let leader = MemoryStore::new();
    leader.upsert(member("http://w0:8000"));
    let first = Instant::now();
    let standby = MemoryStore::new();
    standby.lead_taken();
    if first_lead_opened {
        standby.lead_opened(first);
    }
    assert!(
        standby.restore_from(leader.checkpoint()),
        "the standby follows"
    );
    let taken = first + 10 * SECOND;
    standby.lead_taken();
    assert_eq!(read(&standby, taken), [false; 3], "at the take");
    standby.lead_opened(taken);
    assert_eq!(read(&standby, taken), [false; 3], "at the opening");
}

/// A standby holds its leader's rows and their statuses, so its list counts
/// as proven at once when it leads.
#[test]
#[ignore = "finding: a list followed after a first lead over no row stays unproven at the next take"]
fn a_followed_list_is_proven_at_the_take_after_a_first_lead_that_opened() {
    leads_again_over_a_followed_list(true);
}

/// The same, where the first lead never opened.
#[test]
#[ignore = "finding: a list followed after a first lead over no row stays unproven at the next take"]
fn a_followed_list_is_proven_at_the_take_after_a_first_lead_that_never_opened() {
    leads_again_over_a_followed_list(false);
}
