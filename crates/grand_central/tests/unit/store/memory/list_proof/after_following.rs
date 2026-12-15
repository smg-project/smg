//! A replica that led once over no row, then followed another leader's
//! list, and takes the lead again over that list.

use std::time::Instant;

use super::{member, read, SECOND};
use crate::store::MemoryStore;

/// A standby holds its leader's rows and their statuses, so its list counts
/// as proven at once when it leads: also where its first lead, long before,
/// held no row, opened or not.
#[test]
#[ignore = "finding: a list followed after a first lead over no row stays unproven at the next take"]
fn a_followed_list_is_proven_at_the_take_whatever_an_earlier_lead_held() {
    let leader = MemoryStore::new();
    leader.upsert(member("http://w0:8000"));
    let first = Instant::now();
    for opened in [true, false] {
        let standby = MemoryStore::new();
        standby.lead_taken();
        if opened {
            standby.lead_opened(first);
        }
        assert!(
            standby.restore_from(leader.checkpoint()),
            "the standby follows"
        );
        let taken = first + 10 * SECOND;
        standby.lead_taken();
        standby.lead_opened(taken);
        assert_eq!(
            read(&standby, taken),
            [false; 3],
            "first lead opened: {opened}"
        );
    }
}
