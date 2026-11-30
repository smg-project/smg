//! The cases of a world's list of members ([`StoreSnapshot::lists`]): a
//! join and a leave are in force when the write answers. A join lists its
//! member and a leave takes it out with its vetoes, each in the one world
//! its write publishes.

use std::time::{Duration, Instant};

use super::{facts, member, ASKER, MODEL};
use crate::{
    engine::view::{Role, WorkerId},
    store::{MembershipChange, MemoryStore, VetoWrite, WorkerFacts},
};

/// The workers [`ASKER`]'s run of vetoes names in the store's standing
/// world, in the run's order.
fn vetoed(store: &MemoryStore) -> Vec<WorkerId> {
    store.with_snapshot(|world| {
        let run = world.gateway_vetoes(ASKER);
        run.vetoes().iter().map(|&(id, _)| id).collect()
    })
}

/// A join lists its member in the one world its write publishes, and a
/// leave takes it out in one. A write in place publishes none: the member
/// stands listed as it was.
#[test]
fn a_join_and_a_leave_are_in_force_when_the_write_answers() {
    let store = MemoryStore::new();
    let published = store.publications();
    let id = member(&store, "http://a:8000");
    assert!(store.lists(id), "listed when the join answers");
    assert_eq!(store.publications(), published + 1, "one world a join");
    let refreshed = WorkerFacts {
        max_running: Some(8),
        ..facts("http://a:8000", Role::Single, &[MODEL])
    };
    assert_eq!(store.upsert(refreshed), MembershipChange::Relabelled { id });
    assert_eq!(store.publications(), published + 1, "none a refresh");
    assert!(store.lists(id));
    let revision = store.row(id).expect("the row").revision;
    store.remove(id, revision).expect("removed");
    assert!(!store.lists(id), "listed no more when the leave answers");
    assert_eq!(store.publications(), published + 2, "one world a leave");
}

/// A leave takes its member's vetoes out in the world it publishes, the
/// one that lists the member no more. A world taken before the leave
/// holds the member and its veto still.
#[test]
fn a_leave_takes_its_members_vetoes_out_in_the_world_it_publishes() {
    let store = MemoryStore::new();
    let mut ids = ["http://a:8000", "http://b:8000"].map(|key| member(&store, key));
    ids.sort_unstable();
    let [leaves, stays] = ids;
    let until = Instant::now() + Duration::from_secs(60);
    for id in ids {
        store.gateway_veto(ASKER, id, Some(until));
    }
    assert_eq!(vetoed(&store), ids);
    let (before, published) = (store.snapshot(), store.publications());
    let revision = store.row(leaves).expect("the row").revision;
    store.remove(leaves, revision).expect("removed");
    assert_eq!(store.publications(), published + 1, "one world");
    assert!(!store.lists(leaves) && store.lists(stays));
    assert_eq!(vetoed(&store), [stays]);
    assert!(before.lists(leaves), "the world before the leave");
    assert_eq!(before.gateway_vetoes(ASKER).vetoes().len(), 2);
}

/// A member back under the id that left is listed again when its write
/// answers, and no veto of the life that left stands on it.
#[test]
fn a_join_again_under_the_id_that_left_is_listed_with_no_veto_of_the_life_before() {
    let store = MemoryStore::new();
    let id = member(&store, "http://a:8000");
    let now = Instant::now();
    store.gateway_veto(ASKER, id, Some(now + Duration::from_secs(60)));
    let revision = store.row(id).expect("the row").revision;
    store.remove(id, revision).expect("removed");
    // The same key and incarnation after the leave: the same id.
    let back = member(&store, "http://a:8000");
    assert_eq!(back, id);
    assert!(store.lists(back));
    assert_eq!(vetoed(&store), []);
    assert!(!store.vetoed(ASKER, back, now));
}

/// A veto on a worker with no row is written into no world, through
/// either door of the store: a world's run names that world's members
/// alone.
#[test]
fn a_veto_on_a_worker_with_no_row_is_written_into_no_world() {
    let store = MemoryStore::new();
    let stays = member(&store, "http://a:8000");
    let gone = member(&store, "http://b:8000");
    let revision = store.row(gone).expect("the row").revision;
    store.remove(gone, revision).expect("removed");
    let (now, published) = (Instant::now(), store.publications());
    let until = now + Duration::from_secs(60);
    store.gateway_veto(ASKER, gone, Some(until));
    let noted = store.gateway_veto_noted(ASKER, gone, Some(until), None, false, now);
    assert_eq!(noted, VetoWrite::NoRow);
    assert_eq!(store.publications(), published, "no world of either");
    assert_eq!(vetoed(&store), []);
    // A veto on the member that stands is written, in a world that lists it.
    store.gateway_veto(ASKER, stays, Some(until));
    assert_eq!(vetoed(&store), [stays]);
    assert!(store.lists(stays));
}
