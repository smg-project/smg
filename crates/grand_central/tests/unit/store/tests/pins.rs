//! Retained pins follow the same worker to a new ID in place or on return within the absence limit.
//! A role change means a different worker. Followers apply this rule to writes and snapshots.

use super::*;

/// Simulates a keyed dispatch in the current engine's session table.
pub(crate) fn pinned(store: &MemoryStore, key: u64, worker: WorkerId) {
    let world = store.snapshot();
    let table = world.spec().engine().sessions();
    table.dispatched(Session::from_raw(key), SessionVerdict::Pinned, worker, 0);
}

/// The worker `key`'s first pin names in that table.
pub(crate) fn pin_of(store: &MemoryStore, key: u64) -> Option<WorkerId> {
    let world = store.snapshot();
    let table = world.spec().engine().sessions();
    table.pins(Session::from_raw(key)).map(|pins| pins[0])
}

fn pins_held(store: &MemoryStore) -> usize {
    store.snapshot().spec().engine().sessions().len()
}

#[test]
fn a_key_registered_again_as_the_worker_it_was_takes_its_pins() {
    let store = MemoryStore::new();
    let (a, b) = (
        ready(&store, "http://a:8000"),
        ready(&store, "http://b:8000"),
    );
    pinned(&store, 11, a);
    pinned(&store, 12, b);
    pinned(&store, 13, a);
    let of = |key: u64| pin_of(&store, key);
    let revision = store.row(a).expect("the row").revision;
    store.remove(a, revision).expect("removed");
    assert_eq!((of(11), of(13)), (Some(a), Some(a)));
    let again = store.upsert(facts("http://a:8000", 2)).id();
    assert_ne!(again, a);
    assert_eq!((of(11), of(13)), (Some(again), Some(again)));
    assert_eq!(of(12), Some(b));
    let life = store.upsert(facts("http://b:8000", 2)).id();
    assert_ne!(life, b);
    assert_eq!(of(12), Some(life), "a new life of the same worker");
    let revision = store.row(again).expect("the row").revision;
    store.remove(again, revision).expect("removed");
    store.upsert(WorkerFacts {
        role: Role::Decode,
        ..facts("http://a:8000", 3)
    });
    assert_eq!((of(11), of(13)), (None, None));
    assert_eq!(pins_held(&store), 1);
    store.upsert(WorkerFacts {
        role: Role::Prefill,
        ..facts("http://b:8000", 3)
    });
    assert_eq!(pins_held(&store), 0, "the old worker's pin");
}

type Hook = Box<dyn FnOnce()>;

thread_local! {
    static AT_RELEASE: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

/// Accepts writes and runs this thread's hook after the store releases the write locks.
/// Take the hook first so a nested write cannot invoke it again.
struct AtTheRelease;

impl Journal for AtTheRelease {
    fn member(
        &self,
        _: Option<Position>,
        _: Option<u64>,
        _: u64,
        _: MembershipChange,
        _: Option<&WorkerRow>,
        _: Option<&WorkerRow>,
    ) -> bool {
        true
    }

    fn status(
        &self,
        _: Option<Position>,
        _: Option<u64>,
        _: u64,
        _: WorkerId,
        _: WorkerStatus,
        _: WorkerStatus,
        _: bool,
        _: Arc<[String]>,
    ) -> bool {
        true
    }

    fn term_rose(&self, _: u64) {}

    fn generation(&self, _: Option<Position>, _: u64) {}

    fn term_followed(&self, _: Position) {}

    fn head(&self) -> Position {
        Position::default()
    }

    fn followed(&self) -> Option<u64> {
        None
    }

    fn led(&self) -> Option<u64> {
        // It keeps no log, so it tracks no take.
        None
    }

    fn released(&self) {
        let hook = AT_RELEASE.with(|held| held.borrow_mut().take());
        if let Some(hook) = hook {
            hook();
        }
    }

    fn restart(&self, _: Position) -> bool {
        true
    }
}

/// The journal runs the third registration at the second's lock release.
#[test]
fn registrations_of_one_key_rename_its_pins_in_their_order() {
    use std::rc::Rc;

    let store = Rc::new(MemoryStore::journaled(Arc::new(AtTheRelease)));
    let of = |key: u64| pin_of(&store, key);
    let third_behind = |key: &'static str| {
        let third = Rc::new(Cell::new(None));
        let (behind, seen) = (Rc::clone(&store), Rc::clone(&third));
        let register = move || seen.set(Some(behind.upsert(facts(key, 3)).id()));
        AT_RELEASE.set(Some(Box::new(register)));
        third
    };
    let a = ready(&store, "http://a:8000");
    pinned(&store, 11, a);
    let third = third_behind("http://a:8000");
    store.upsert(facts("http://a:8000", 2));
    assert!(third.get().is_some(), "the hook ran");
    assert_eq!(of(11), third.get());
    let b = ready(&store, "http://b:8000");
    pinned(&store, 12, b);
    let revision = store.row(b).expect("the row").revision;
    store.remove(b, revision).expect("removed");
    let third = third_behind("http://b:8000");
    store.upsert(facts("http://b:8000", 2));
    assert!(third.get().is_some(), "the hook ran");
    assert_eq!(of(12), third.get());
}

/// On a role change at return, the old pin must still be visible at unlock and disappear afterward.
#[test]
fn a_returned_keys_old_pins_are_forgotten_behind_the_workers_lock() {
    use std::rc::Rc;

    let store = Rc::new(MemoryStore::journaled(Arc::new(AtTheRelease)));
    let a = ready(&store, "http://a:8000");
    pinned(&store, 11, a);
    let revision = store.row(a).expect("the row").revision;
    store.remove(a, revision).expect("removed");
    let at_release = Rc::new(Cell::new(None));
    let (behind, seen) = (Rc::clone(&store), Rc::clone(&at_release));
    AT_RELEASE.set(Some(Box::new(move || seen.set(Some(pin_of(&behind, 11))))));
    store.upsert(WorkerFacts {
        role: Role::Decode,
        ..facts("http://a:8000", 2)
    });
    assert_eq!(at_release.get(), Some(Some(a)), "forgotten under the lock");
    assert_eq!(pin_of(&store, 11), None, "another worker takes no pin");
}

/// The longest session TTL in the spec bounds the absence.
#[test]
fn a_key_registered_again_past_the_absences_time_takes_no_pin() {
    let store = MemoryStore::new();
    let ruled = manual_ruled(1, 1, 1);
    store.apply(ruled).expect("above the unbound start");
    let a = ready(&store, "http://a:8000");
    pinned(&store, 11, a);
    let revision = store.row(a).expect("the row").revision;
    store.remove(a, revision).expect("removed");
    assert_eq!(pin_of(&store, 11), Some(a), "inside its time");
    std::thread::sleep(Duration::from_millis(1_100));
    store.upsert(facts("http://a:8000", 2));
    assert_eq!(pin_of(&store, 11), None);
}

/// Expiry needs no further membership write or decision.
#[test]
fn the_tick_ends_the_absence_of_a_key_that_stays_away() {
    let store = MemoryStore::new();
    let ruled = manual_ruled(1, 1, 1);
    store.apply(ruled).expect("above the unbound start");
    let a = ready(&store, "http://a:8000");
    pinned(&store, 21, a);
    let revision = store.row(a).expect("the row").revision;
    store.remove(a, revision).expect("removed");
    store.end_gone(Instant::now());
    assert_eq!(pin_of(&store, 21), Some(a), "inside its time");
    store.end_gone(Instant::now() + Duration::from_millis(1_100));
    assert_eq!(pin_of(&store, 21), None);
}

#[test]
fn a_followed_key_registered_again_as_the_worker_it_was_takes_its_pins() {
    let (leader, follower) = (MemoryStore::new(), MemoryStore::new());
    let join = |facts: WorkerFacts| {
        let change = leader.upsert(facts);
        followed(&leader, &follower, change);
        change.id()
    };
    let leave = |id: WorkerId| {
        let revision = leader.row(id).expect("the row").revision;
        let change = leader.remove(id, revision).expect("removed");
        followed(&leader, &follower, change);
    };
    let (a, b) = (
        join(facts("http://a:8000", 1)),
        join(facts("http://b:8000", 1)),
    );
    pinned(&follower, 11, a);
    pinned(&follower, 12, b);
    let of = |key: u64| pin_of(&follower, key);
    leave(a);
    assert_eq!(of(11), Some(a), "none is dropped");
    let again = join(facts("http://a:8000", 2));
    assert_ne!(again, a);
    assert_eq!(of(11), Some(again));
    assert_eq!(of(12), Some(b));
    let life = join(facts("http://b:8000", 2));
    assert_ne!(life, b);
    assert_eq!(of(12), Some(life), "a new life of the same worker");
    leave(again);
    join(WorkerFacts {
        role: Role::Decode,
        ..facts("http://a:8000", 3)
    });
    assert_eq!(of(11), None);
    assert_eq!(pins_held(&follower), 1);
    join(WorkerFacts {
        role: Role::Prefill,
        ..facts("http://b:8000", 3)
    });
    assert_eq!(pins_held(&follower), 0, "the old worker's pin");
}

/// A follower times absence locally from the removal it applied, even for a return by snapshot.
#[test]
fn a_followed_key_registered_again_past_the_absences_time_takes_no_pin() {
    let leader = MemoryStore::new();
    let followers = [MemoryStore::new(), MemoryStore::new()];
    let joined = leader.upsert(facts("http://a:8000", 1));
    let revision = leader.row(joined.id()).expect("the row");
    for follower in &followers {
        follower
            .apply(manual_ruled(1, 1, 1))
            .expect("above the unbound start");
        followed(&leader, follower, joined);
        pinned(follower, 11, joined.id());
    }
    let removed = leader.remove(joined.id(), revision.revision);
    let removed = removed.expect("removed");
    for follower in &followers {
        followed(&leader, follower, removed);
        assert_eq!(pin_of(follower, 11), Some(joined.id()), "inside its time");
    }
    std::thread::sleep(Duration::from_millis(1_100));
    let again = leader.upsert(facts("http://a:8000", 2));
    followed(&leader, &followers[0], again);
    assert!(followers[1].watch_from(leader.checkpoint()));
    for follower in &followers {
        assert_eq!(pin_of(follower, 11), None);
    }
}

/// The follower must retain the absence across promotion.
#[test]
fn a_key_a_follower_saw_leave_takes_its_pins_at_the_followers_own_write() {
    let (leader, follower) = (MemoryStore::new(), MemoryStore::new());
    let joined = leader.upsert(facts("http://a:8000", 1));
    followed(&leader, &follower, joined);
    pinned(&follower, 11, joined.id());
    let revision = leader.row(joined.id()).expect("the row");
    let removed = leader.remove(joined.id(), revision.revision);
    followed(&leader, &follower, removed.expect("removed"));
    let again = follower.upsert(facts("http://a:8000", 2)).id();
    assert_eq!(pin_of(&follower, 11), Some(again));
}

/// Watch and restore must account for keys that left even when the follower missed the writes.
#[test]
fn a_snapshot_moves_the_pins_of_the_rows_it_drops() {
    for restore in [false, true] {
        let (leader, follower) = (MemoryStore::new(), MemoryStore::new());
        let lay = || {
            let cut = leader.checkpoint();
            if restore {
                follower.restore_from(cut)
            } else {
                follower.watch_from(cut)
            }
        };
        let keys = [
            "http://a:8000",
            "http://b:8000",
            "http://c:8000",
            "http://d:8000",
        ];
        let [a, b, c, d] = keys.map(|key| leader.upsert(facts(key, 1)).id());
        assert!(lay());
        for (key, worker) in [(11, a), (12, b), (13, c), (14, d)] {
            pinned(&follower, key, worker);
        }
        let of = |key: u64| pin_of(&follower, key);
        let leave = |id: WorkerId| {
            let revision = leader.row(id).expect("the row").revision;
            leader.remove(id, revision).expect("removed");
        };
        leave(a);
        let again = leader.upsert(facts("http://a:8000", 2)).id();
        leave(b);
        leader.upsert(WorkerFacts {
            role: Role::Decode,
            ..facts("http://b:8000", 2)
        });
        leave(c);
        assert!(lay());
        assert_eq!(of(11), Some(again));
        assert_eq!(of(12), None, "another worker under the key");
        assert_eq!((of(13), of(14)), (Some(c), Some(d)), "none is dropped");
        let back = leader.upsert(facts("http://c:8000", 2));
        followed(&leader, &follower, back);
        assert_eq!(of(13), Some(back.id()), "the dropped key was on file");
    }
}

/// For duplicate IDs, both watch and restore must use the final row for pins and the key index.
#[test]
fn a_cut_that_names_an_id_twice_moves_a_keys_pins_by_its_last_row() {
    for restore in [false, true] {
        let (leader, follower) = (MemoryStore::new(), MemoryStore::new());
        let lay = |cut| {
            if restore {
                follower.restore_from(cut)
            } else {
                follower.watch_from(cut)
            }
        };
        let first = leader.upsert(facts("http://a:8000", 1)).id();
        assert!(lay(leader.checkpoint()));
        pinned(&follower, 11, first);
        let revision = leader.row(first).expect("the row").revision;
        leader.remove(first, revision).expect("removed");
        leader.upsert(facts("http://a:8000", 2));
        let mut cut = leader.checkpoint();
        let again = cut.rows.first().expect("the key's next life").clone();
        let other = WorkerFacts {
            key: "http://b:8000".to_owned(),
            role: Role::Decode,
            ..again.facts.clone()
        };
        cut.rows.push(WorkerRow {
            facts: other,
            ..again
        });
        assert!(lay(cut));
        assert_eq!(pin_of(&follower, 11), None, "by the id's last row");
    }
}

#[test]
fn a_cut_that_names_an_id_twice_leaves_its_earlier_key_free() {
    for restore in [false, true] {
        let (leader, follower) = (MemoryStore::new(), MemoryStore::new());
        let lay = |cut| {
            if restore {
                follower.restore_from(cut)
            } else {
                follower.watch_from(cut)
            }
        };
        leader.upsert(facts("http://a:8000", 1));
        let mut cut = leader.checkpoint();
        let first = cut.rows.first().expect("the row").clone();
        let other = WorkerFacts {
            key: "http://b:8000".to_owned(),
            ..first.facts.clone()
        };
        cut.rows.push(WorkerRow {
            facts: other,
            ..first.clone()
        });
        assert!(lay(cut));
        assert_eq!(follower.by_key("http://a:8000"), None, "the earlier key");
        let last = follower.by_key("http://b:8000").map(|row| row.id);
        assert_eq!(last, Some(first.id), "the id's last row");
        let back = follower.upsert(facts("http://a:8000", 2));
        assert!(
            matches!(back, MembershipChange::Registered { .. }),
            "{back:?}"
        );
        let last = follower.by_key("http://b:8000").map(|row| row.id);
        assert_eq!(last, Some(first.id));
    }
}

/// A bare watch or restore needs the old row to record an absence. `follow_handed` kept none.
#[test]
fn a_bare_snapshot_that_drops_a_member_the_handed_entry_wrote_files_nothing() {
    for restore in [false, true] {
        let (leader, follower) = (MemoryStore::new(), MemoryStore::new());
        let kept = follower.upsert(facts("http://a:8000", 1)).id();
        let row = WorkerRow {
            id: identity("http://b:8000", 1),
            facts: facts("http://b:8000", 1),
            status: WorkerStatus::Pending,
            overloaded: false,
            revision: 1,
            admitted_at: Instant::now(),
            maker: Default::default(),
        };
        let handed = row.id;
        let epoch = follower.epoch() + 1;
        let registered = MembershipChange::Registered { id: handed };
        follower.follow_handed(Position::default(), epoch, registered, Some(row), None);
        assert_eq!(follower.epoch(), epoch, "the handed registration landed");
        assert_eq!(follower.row(handed), None, "the store kept no row of it");
        pinned(&follower, 11, kept);
        pinned(&follower, 12, handed);
        let cut = leader.checkpoint();
        let laid = if restore {
            follower.restore_from(cut)
        } else {
            follower.watch_from(cut)
        };
        assert!(laid);
        assert_eq!(pin_of(&follower, 11), Some(kept), "filed by the kept row");
        assert_eq!(pin_of(&follower, 12), None, "nothing is filed");
    }
}

/// For a handed member, a bare snapshot lacks the old row needed to match a new ID.
#[test]
fn a_bare_snapshot_that_holds_a_handed_members_key_again_ends_its_pins() {
    for restore in [false, true] {
        let (leader, follower) = (MemoryStore::new(), MemoryStore::new());
        let kept = follower.upsert(facts("http://a:8000", 1)).id();
        let row = WorkerRow {
            id: identity("http://b:8000", 1),
            facts: facts("http://b:8000", 1),
            status: WorkerStatus::Pending,
            overloaded: false,
            revision: 1,
            admitted_at: Instant::now(),
            maker: Default::default(),
        };
        let handed = row.id;
        let epoch = follower.epoch() + 1;
        let registered = MembershipChange::Registered { id: handed };
        follower.follow_handed(Position::default(), epoch, registered, Some(row), None);
        assert_eq!(follower.epoch(), epoch, "the handed registration landed");
        assert_eq!(follower.row(handed), None, "the store kept no row of it");
        pinned(&follower, 11, kept);
        pinned(&follower, 12, handed);
        let next = ["http://a:8000", "http://b:8000"].map(|key| leader.upsert(facts(key, 2)).id());
        assert_ne!(next, [kept, handed]);
        let cut = leader.checkpoint();
        let laid = if restore {
            follower.restore_from(cut)
        } else {
            follower.watch_from(cut)
        };
        assert!(laid);
        assert_eq!(pin_of(&follower, 11), Some(next[0]), "by the kept row");
        assert_eq!(pin_of(&follower, 12), None, "no row tells the worker");
    }
}

/// Omitting a key again preserves its recorded absence while it remains within the time limit.
#[test]
fn a_snapshot_returns_a_key_that_had_left_to_its_pins() {
    let (leader, follower) = (MemoryStore::new(), MemoryStore::new());
    let [a, b] = ["http://a:8000", "http://b:8000"].map(|key| {
        let change = leader.upsert(facts(key, 1));
        followed(&leader, &follower, change);
        change.id()
    });
    pinned(&follower, 11, a);
    pinned(&follower, 12, b);
    let of = |key: u64| pin_of(&follower, key);
    for id in [a, b] {
        let revision = leader.row(id).expect("the row").revision;
        let change = leader.remove(id, revision).expect("removed");
        followed(&leader, &follower, change);
    }
    assert!(follower.watch_from(leader.checkpoint()));
    assert_eq!((of(11), of(12)), (Some(a), Some(b)), "both stay on file");
    let again = leader.upsert(facts("http://a:8000", 2)).id();
    assert!(follower.watch_from(leader.checkpoint()));
    assert_eq!((of(11), of(12)), (Some(again), Some(b)));
    let back = leader.upsert(facts("http://b:8000", 2));
    followed(&leader, &follower, back);
    assert_eq!(of(12), Some(back.id()), "still on file behind two cuts");
}

/// With the list full, a snapshot drops pins for keys it would otherwise record as absent.
#[test]
fn a_snapshot_files_no_more_keys_than_the_list_holds() {
    use super::super::memory::GONE_KEYS;
    let (leader, follower) = (MemoryStore::new(), MemoryStore::new());
    let ids: Vec<WorkerId> = (0..GONE_KEYS + 2)
        .map(|at| leader.upsert(facts(&format!("http://w{at}:8000"), 1)).id())
        .collect();
    assert!(follower.watch_from(leader.checkpoint()));
    for (key, &id) in (1..).zip(&ids) {
        pinned(&follower, key, id);
    }
    assert!(follower.watch_from(MemoryStore::new().checkpoint()));
    assert_eq!(pins_held(&follower), GONE_KEYS);
}
