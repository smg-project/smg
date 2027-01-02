use std::{
    cell::RefCell,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::load::state::LoadSnapshot;

use super::{
    super::taken_of, at_call, at_prefill, decide, frame_for, leased_pair, member, pairs_of, preset,
    served, served_call, served_pair, shed_of, side_member, stock_pair_plan, taken_at, Checked,
    FrameBuffers, Part, BOOKED, GATEWAY,
};
use crate::{
    engine::{
        decision::{Decision, ShedReason},
        view::{Role, WireModes, WorkerId},
    },
    service::controller::gateway_places::{Asking, GatewayPlaces, Joins, Taken},
    store::{
        snapshot::LISTS_LOOKUPS, MembershipChange, MemoryStore, Registrant, RestoredSpec,
        WorkerFacts,
    },
    tracking::lease::{Dispatch, Side},
    worker_host::{
        tests::{on_let_go, JournaledReplica},
        Members, Objects,
    },
};

/// Run `asked` after the store publishes the removal and releases its locks, while the holder
/// still counts the removal and the registry still lists the object.
pub(super) fn inside_removal<A: 'static>(
    replica: &Rc<JournaledReplica>,
    id: WorkerId,
    asked: impl FnOnce(&MemoryStore, &Objects<Members>) -> A + 'static,
) -> A {
    let stood = replica.objects.registry().len();
    let answer = Rc::new(RefCell::new(None));
    let (within, said) = (Rc::clone(replica), Rc::clone(&answer));
    on_let_go(move || {
        let (store, objects) = (&within.store, &within.objects);
        assert!(objects.leaving(), "the holder counts the removal");
        let listed = store.deciding(|world| world.lists(id));
        assert!(!listed, "the world the removal published");
        assert_eq!(objects.registry().len(), stood, "the object stands");
        *said.borrow_mut() = Some(asked(store, objects));
    });
    let row = replica.objects.read_row(id).expect("the row stands");
    let removed = replica.objects.remove(&replica.store, id, row.revision);
    assert_eq!(removed, Some(MembershipChange::Removed { id }));
    assert!(!replica.objects.leaving(), "the count is let go");
    assert_eq!(replica.objects.registry().len(), stood - 1, "it left");
    let answer = answer.borrow_mut().take();
    answer.expect("the store's write let its locks go")
}

fn named(decision: &Decision) -> Vec<WorkerId> {
    let picked = decision.pick().into_iter();
    let targets = picked.flat_map(|pick| pick.targets.iter());
    targets.map(|target| target.id).collect()
}

#[test]
fn a_single_decision_inside_a_removal_names_the_leaving_worker_on_no_target() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    let spec = preset("random", 1);
    store.apply(spec).expect("above the unbound start");
    let (stays, leaves) = (member(store, objects, 0), member(store, objects, 1));
    let now = Instant::now();
    let asked = move |store: &MemoryStore, objects: &Objects<Members>| {
        let frame = |n: u8| frame_for(BOOKED, n, u64::from(n));
        let decided = |n| served(store, objects, frame(n), GATEWAY, (now, now), None);
        (1..=8).map(|n| named(&decided(n))).collect::<Vec<_>>()
    };
    for both in asked(store, objects) {
        assert_eq!(both.len(), 2, "an alternate behind the first");
    }
    store.gateway_veto(GATEWAY, leaves, Some(now + Duration::from_secs(60)));
    assert_eq!(asked(store, objects), vec![vec![stays]; 8], "the veto");
    let inside = inside_removal(&replica, leaves, asked);
    assert_eq!(inside, vec![vec![stays]; 8], "the leaving worker is named");
}

#[test]
fn a_decision_inside_the_removal_of_its_models_one_worker_is_shed_as_under_a_veto() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    let spec = preset("random", 1);
    store.apply(spec).expect("above the unbound start");
    let leaves = member(store, objects, 0);
    let now = Instant::now();
    let asked = move |store: &MemoryStore, objects: &Objects<Members>| {
        let frame = frame_for(BOOKED, 1, 1);
        shed_of(&served(store, objects, frame, GATEWAY, (now, now), None))
    };
    assert_eq!(asked(store, objects), None, "a pick ahead of the removal");
    let inside = inside_removal(&replica, leaves, asked);
    assert_eq!(inside, Some((ShedReason::NoEndpoints, "healthy")));
    let behind = Some((ShedReason::NoEndpoints, "none"));
    assert_eq!(asked(store, objects), behind, "over no worker");
}

#[test]
fn a_decision_inside_a_removal_takes_a_member_that_joined_behind_its_world() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    let spec = preset("random", 1);
    store.apply(spec).expect("above the unbound start");
    let leaves = member(store, objects, 0);
    let older = store.snapshot();
    let key = String::from("http://late:8000");
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec![BOOKED.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    let written = objects.upsert(store, facts, Registrant::Control);
    let late = written.expect("the store takes the write").id();
    let row = objects.read_row(late).expect("the row");
    objects.connect_row(store, late, row.revision);
    assert!(!older.lists(late), "the world taken before the join");
    let now = Instant::now();
    let mut inside = inside_removal(&replica, leaves, move |store, objects| {
        let frame = frame_for(BOOKED, 1, 1);
        let request = Checked::new(frame).expect("a frame the record holds");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let decided = decide(store, &older, objects, &taken, &mut frames, &loads, &own);
        named(&decided.expect("the engine decides").0)
    });
    inside.sort_unstable();
    let mut both = [leaves, late];
    both.sort_unstable();
    assert_eq!(inside, both, "the member is held back");
}

#[test]
fn a_pairs_decision_inside_a_removal_names_the_leaving_decode_on_no_target() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let prefill = side_member(store, objects, "p0", Role::Prefill, None);
    let stays = side_member(store, objects, "d0", Role::Decode, None);
    let leaves = side_member(store, objects, "d1", Role::Decode, None);
    MemoryStore::set_term(store, 1);
    let now = Instant::now();
    let later = |n| {
        let mut frame = at_prefill(n, WireModes::NONE, None);
        frame.decode_later = true;
        frame
    };
    let asked = move |store: &MemoryStore, objects: &Objects<Members>| {
        let decided = |n| served_pair(store, objects, later(n), GATEWAY, now);
        (1..=8).map(|n| pairs_of(&decided(n))).collect::<Vec<_>>()
    };
    let ahead = asked(store, objects);
    let names = |decode| ahead.iter().flatten().any(|&(_, named)| named == decode);
    assert!(names(stays) && names(leaves), "either decode: {ahead:?}");
    let inside = inside_removal(&replica, leaves, move |store, objects| {
        let (filed, _, decode) = leased_pair(store, objects, later(9), now);
        assert_eq!(decode, None, "the decode side stands chosen");
        let mut pairs = asked(store, objects);
        pairs.push(pairs_of(&filed));
        pairs
    });
    for pairs in inside {
        assert!(!pairs.is_empty(), "a pick");
        let whole = pairs.iter().all(|&pair| pair == (prefill, stays));
        assert!(whole, "the leaving decode is named: {pairs:?}");
    }
}

#[test]
fn a_pairs_decision_inside_a_removal_names_the_leaving_prefill_on_no_target() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let stays = side_member(store, objects, "p0", Role::Prefill, None);
    let leaves = side_member(store, objects, "p1", Role::Prefill, None);
    let decode = side_member(store, objects, "d0", Role::Decode, None);
    let now = Instant::now();
    let asked = move |store: &MemoryStore, objects: &Objects<Members>| {
        let frame = |n| at_prefill(n, WireModes::NONE, None);
        let decided = |n| served_pair(store, objects, frame(n), GATEWAY, now);
        (1..=8).map(|n| pairs_of(&decided(n))).collect::<Vec<_>>()
    };
    let ahead = asked(store, objects);
    let names = |prefill| ahead.iter().flatten().any(|&(named, _)| named == prefill);
    assert!(names(stays) && names(leaves), "either prefill: {ahead:?}");
    for pairs in inside_removal(&replica, leaves, asked) {
        assert!(!pairs.is_empty(), "a pick");
        let whole = pairs.iter().all(|&pair| pair == (stays, decode));
        assert!(whole, "the leaving prefill is named: {pairs:?}");
    }
}

#[test]
fn a_decode_calls_decision_inside_a_removal_names_the_leaving_decode_on_no_target() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let prefill = side_member(store, objects, "p0", Role::Prefill, None);
    let stays = side_member(store, objects, "d0", Role::Decode, None);
    let leaves = side_member(store, objects, "d1", Role::Decode, None);
    MemoryStore::set_term(store, 1);
    let now = Instant::now();
    let mut frame = at_prefill(1, WireModes::NONE, None);
    frame.decode_later = true;
    let (first, lease, _) = leased_pair(store, objects, frame, now);
    let sent = Dispatch {
        side: Side::Prefill,
        target_index: 0,
        since_decision_micros: 0,
    };
    assert!(MemoryStore::dispatched(store, GATEWAY, lease.id, sent, now));
    let chosen = pairs_of(&first)[0].1;
    let asked = move |store: &MemoryStore, objects: &Objects<Members>| {
        let loads = Arc::new(LoadSnapshot::default());
        let held = (prefill, Some((chosen, 0)));
        let decided = |n| {
            let frame = at_call(n, lease.id, WireModes::NONE, None);
            served_call(store, objects, frame, (GATEWAY, now), held, (&loads, None))
        };
        (2..=9).map(|n| pairs_of(&decided(n))).collect::<Vec<_>>()
    };
    let ahead = asked(store, objects);
    let names = |decode| ahead.iter().flatten().any(|&(_, named)| named == decode);
    assert!(names(stays) && names(leaves), "either decode: {ahead:?}");
    for pairs in inside_removal(&replica, leaves, asked) {
        assert!(!pairs.is_empty(), "a pick");
        let whole = pairs.iter().all(|&pair| pair == (prefill, stays));
        assert!(whole, "the leaving decode is named: {pairs:?}");
    }
}

fn take_lists_lookups() -> usize {
    LISTS_LOOKUPS.with(|n| n.replace(0))
}

#[test]
fn a_decision_inside_a_removal_excludes_leaving_worker_with_zero_lists_lookups_regardless_of_pool_size(
) {
    for n in [8usize, 64] {
        let replica = Rc::new(JournaledReplica::new());
        let (store, objects) = (&replica.store, &replica.objects);
        store
            .apply(preset("random", 1))
            .expect("above the unbound start");
        let ids: Vec<WorkerId> = (0..n).map(|i| member(store, objects, i)).collect();
        let leaves = ids[n / 2];
        let now = Instant::now();
        let (picks, lookups) = inside_removal(&replica, leaves, move |store, objects| {
            let _ = take_lists_lookups();
            let picks: Vec<Vec<WorkerId>> = (1..=16)
                .map(|seed| {
                    let frame = frame_for(BOOKED, seed, u64::from(seed));
                    named(&served(store, objects, frame, GATEWAY, (now, now), None))
                })
                .collect();
            let lookups = take_lists_lookups();
            (picks, lookups)
        });
        assert!(
            picks.iter().all(|p| !p.is_empty() && !p.contains(&leaves)),
            "n={n}: leaving worker must never be picked"
        );
        assert_eq!(
            lookups, 0,
            "n={n}: departure decision must not probe world/store.lists per worker"
        );
    }
}

#[test]
fn a_replacement_inside_a_departure_excludes_old_worker_in_o1() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let ids: Vec<WorkerId> = (0..8).map(|i| member(store, objects, i)).collect();
    let old = ids[0];
    let now = Instant::now();
    let result = Rc::new(RefCell::new(None));
    let (within, out) = (Rc::clone(&replica), Rc::clone(&result));
    on_let_go(move || {
        let (store, objects) = (&within.store, &within.objects);
        assert!(objects.leaving(), "replacement raises leaving");
        let _ = take_lists_lookups();
        let picks: Vec<Vec<WorkerId>> = (1..=16)
            .map(|seed| {
                let frame = frame_for(BOOKED, seed, u64::from(seed));
                named(&served(store, objects, frame, GATEWAY, (now, now), None))
            })
            .collect();
        let lookups = take_lists_lookups();
        *out.borrow_mut() = Some((picks, lookups));
    });
    let mut next_facts = objects.read_row(old).expect("old row").facts;
    next_facts.incarnation += 1;
    let change = objects
        .upsert(store, next_facts, Registrant::Control)
        .expect("replacement succeeds");
    let MembershipChange::Replaced {
        old: replaced_old,
        new: replaced_new,
    } = change
    else {
        panic!("expected Replaced, got {change:?}");
    };
    assert_eq!(replaced_old, old);
    assert!(!objects.leaving(), "leaving clears after replacement");
    let (picks, lookups) = result.borrow_mut().take().expect("on_let_go ran");
    assert!(
        picks.iter().all(|p| !p.is_empty() && !p.contains(&old)),
        "old worker excluded during replacement"
    );
    assert_eq!(
        lookups, 0,
        "replacement departure must not scan world/store.lists"
    );
    let new_row = objects.read_row(replaced_new).expect("new row");
    objects.connect_row(store, replaced_new, new_row.revision);
    let after: Vec<WorkerId> = (1..=64)
        .flat_map(|seed| {
            let frame = frame_for(BOOKED, seed, u64::from(seed));
            named(&served(store, objects, frame, GATEWAY, (now, now), None))
        })
        .collect();
    assert!(
        after.contains(&replaced_new) && !after.contains(&old),
        "new worker routes after replacement"
    );
}

#[test]
fn a_worker_that_leaves_and_rejoins_routes_again_after_departure_clears() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let first = member(store, objects, 0);
    let facts = objects.read_row(first).expect("row").facts;
    let now = Instant::now();
    let (shed_inside, lookups) = inside_removal(&replica, first, move |store, objects| {
        let _ = take_lists_lookups();
        let shed = shed_of(&served(
            store,
            objects,
            frame_for(BOOKED, 1, 1),
            GATEWAY,
            (now, now),
            None,
        ));
        (shed, take_lists_lookups())
    });
    assert_eq!(shed_inside, Some((ShedReason::NoEndpoints, "healthy")));
    assert_eq!(lookups, 0);
    assert_eq!(
        shed_of(&served(
            store,
            objects,
            frame_for(BOOKED, 2, 2),
            GATEWAY,
            (now, now),
            None,
        )),
        Some((ShedReason::NoEndpoints, "none"))
    );
    let rejoined = objects
        .upsert(store, facts, Registrant::Control)
        .expect("rejoin")
        .id();
    let row = objects.read_row(rejoined).expect("rejoined row");
    objects.connect_row(store, rejoined, row.revision);
    let _ = take_lists_lookups();
    let picked = named(&served(
        store,
        objects,
        frame_for(BOOKED, 3, 3),
        GATEWAY,
        (now, now),
        None,
    ));
    assert_eq!(picked, vec![rejoined]);
    assert_eq!(take_lists_lookups(), 0);
}

#[test]
fn a_multi_model_worker_departure_excludes_it_on_every_served_model_in_o1() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let add = |name: &str, models: Vec<String>| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models,
            dp_size: 1,
            max_running: Some(4),
            ..WorkerFacts::default()
        };
        let id = objects
            .upsert(store, facts, Registrant::Control)
            .expect("upsert")
            .id();
        let row = objects.read_row(id).expect("row");
        objects.connect_row(store, id, row.revision);
        id
    };
    let stay_a = add("a0", vec!["model-a".to_owned()]);
    let stay_b = add("b0", vec!["model-b".to_owned()]);
    let leaves = add("shared", vec!["model-a".to_owned(), "model-b".to_owned()]);
    let now = Instant::now();
    let (picks_a, picks_b, lookups) = inside_removal(&replica, leaves, move |store, objects| {
        let _ = take_lists_lookups();
        let a: Vec<Vec<WorkerId>> = (1..=8)
            .map(|n| {
                named(&served(
                    store,
                    objects,
                    frame_for("model-a", n, u64::from(n)),
                    GATEWAY,
                    (now, now),
                    None,
                ))
            })
            .collect();
        let b: Vec<Vec<WorkerId>> = (1..=8)
            .map(|n| {
                named(&served(
                    store,
                    objects,
                    frame_for("model-b", n, u64::from(n)),
                    GATEWAY,
                    (now, now),
                    None,
                ))
            })
            .collect();
        (a, b, take_lists_lookups())
    });
    assert_eq!(picks_a, vec![vec![stay_a]; 8]);
    assert_eq!(picks_b, vec![vec![stay_b]; 8]);
    assert_eq!(lookups, 0);
}

#[test]
fn a_pairs_decision_inside_a_removal_scans_zero_ids_across_roles() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let prefills: Vec<WorkerId> = (0..8)
        .map(|i| side_member(store, objects, &format!("p{i}"), Role::Prefill, None))
        .collect();
    let _decodes: Vec<WorkerId> = (0..8)
        .map(|i| side_member(store, objects, &format!("d{i}"), Role::Decode, None))
        .collect();
    let leaves = prefills[3];
    let now = Instant::now();
    let (pairs, lookups) = inside_removal(&replica, leaves, move |store, objects| {
        let _ = take_lists_lookups();
        let pairs: Vec<Vec<(WorkerId, WorkerId)>> = (1..=16)
            .map(|n| {
                pairs_of(&served_pair(
                    store,
                    objects,
                    at_prefill(n, WireModes::NONE, None),
                    GATEWAY,
                    now,
                ))
            })
            .collect();
        (pairs, take_lists_lookups())
    });
    assert!(
        pairs
            .iter()
            .all(|ps| !ps.is_empty() && ps.iter().all(|&(p, _)| p != leaves)),
        "leaving prefill excluded"
    );
    assert_eq!(
        lookups, 0,
        "PD departure must not scan prefill or decode IDs"
    );
}

#[test]
fn a_restore_dropping_many_workers_excludes_all_gone_in_o1_with_zero_lists_lookups() {
    use std::collections::BTreeSet;

    let leader = JournaledReplica::new();
    let standby = Rc::new(JournaledReplica::new());
    for replica in [&leader, &*standby] {
        replica
            .store
            .apply(preset("random", 1))
            .expect("above the unbound start");
    }
    let kept: BTreeSet<WorkerId> = (0..4)
        .map(|i| {
            let id = member(&leader.store, &leader.objects, i);
            let row = leader.objects.read_row(id).expect("row");
            let id2 = standby
                .objects
                .upsert(&standby.store, row.facts, Registrant::Control)
                .expect("standby upsert")
                .id();
            assert_eq!(id, id2);
            let row2 = standby.objects.read_row(id2).expect("row2");
            standby
                .objects
                .connect_row(&standby.store, id2, row2.revision);
            id
        })
        .collect();
    let gone: BTreeSet<WorkerId> = (4..12)
        .map(|i| member(&standby.store, &standby.objects, i))
        .collect();
    let add_other = |i: usize| {
        let key = format!("http://other{i}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models: vec!["model-other".to_owned()],
            dp_size: 1,
            max_running: Some(4),
            ..WorkerFacts::default()
        };
        let id = standby
            .objects
            .upsert(&standby.store, facts, Registrant::Control)
            .expect("upsert")
            .id();
        let row = standby.objects.read_row(id).expect("row");
        standby
            .objects
            .connect_row(&standby.store, id, row.revision);
    };
    for i in 0..4 {
        add_other(i);
    }
    let mut cut = leader.objects.checkpoint(&leader.store);
    cut.at.term = 1;
    cut.at.seq = 100;
    cut.epoch = 100;
    let now = Instant::now();
    let seen = Rc::new(RefCell::new(None));
    let (within, out) = (Rc::clone(&standby), Rc::clone(&seen));
    on_let_go(move || {
        let (store, objects) = (&within.store, &within.objects);
        assert!(objects.leaving(), "restore raises leaving");
        let _ = take_lists_lookups();
        let picks: Vec<Vec<WorkerId>> = (1..=16)
            .map(|n| {
                named(&served(
                    store,
                    objects,
                    frame_for(BOOKED, n, u64::from(n)),
                    GATEWAY,
                    (now, now),
                    None,
                ))
            })
            .collect();
        let emptied = shed_of(&served(
            store,
            objects,
            frame_for("model-other", 1, 1),
            GATEWAY,
            (now, now),
            None,
        ));
        let lookups = take_lists_lookups();
        *out.borrow_mut() = Some((picks, emptied, lookups));
    });
    assert!(standby.objects.restore_from(&standby.store, cut));
    assert!(!standby.objects.leaving());
    let (picks, emptied, lookups) = seen.borrow_mut().take().expect("on_let_go ran");
    assert!(
        picks
            .iter()
            .all(|p| !p.is_empty() && p.iter().all(|id| kept.contains(id) && !gone.contains(id))),
        "restore excluded all gone workers"
    );
    assert_eq!(
        emptied,
        Some((ShedReason::NoEndpoints, "healthy")),
        "emptied model sheds healthy during restore"
    );
    assert_eq!(lookups, 0, "batch restore must perform zero lists lookups");
    assert_eq!(
        shed_of(&served(
            &standby.store,
            &standby.objects,
            frame_for("model-other", 2, 2),
            GATEWAY,
            (now, now),
            None,
        )),
        Some((ShedReason::NoEndpoints, "none"))
    );
}

#[test]
fn a_stale_world_excludes_a_worker_that_joined_and_left_after_it_in_o1() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    for i in 0..16 {
        member(store, objects, i);
    }
    let older = store.snapshot();
    let late = member(store, objects, 99);
    assert!(!older.lists(late));
    let now = Instant::now();
    let (picks, lookups) = inside_removal(&replica, late, move |store, objects| {
        let _ = take_lists_lookups();
        let request = Checked::new(frame_for(BOOKED, 1, 1)).expect("frame");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let decided = decide(store, &older, objects, &taken, &mut frames, &loads, &own)
            .expect("decides")
            .0;
        (named(&decided), take_lists_lookups())
    });
    assert!(!picks.is_empty() && !picks.contains(&late));
    assert!(
        lookups <= 2,
        "stale world must probe only departing worker, not all 17 members: got {lookups}"
    );
}

#[test]
fn an_uncut_fleet_and_refreshed_generation_exclude_leaving_worker_without_full_scan() {
    use smg_worker::UNKNOWN_MODEL_ID;

    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let ids: Vec<WorkerId> = (0..16).map(|i| member(store, objects, i)).collect();
    let leaves = ids[4];
    let stays = ids[0];
    let now = Instant::now();
    // Prime BOOKED so its model generation is cut while the global generation stays uncut.
    let _ = served(
        store,
        objects,
        frame_for(BOOKED, 1, 1),
        GATEWAY,
        (now, now),
        None,
    );
    let (wild_picks, refreshed_picks, lookups) = inside_removal(
        &replica,
        leaves,
        move |store, objects| {
            let _ = take_lists_lookups();
            let global_gen = objects.registry().global_generation();
            assert!(
                !global_gen.is_cut(),
                "entering leaving must not force-cut an uncut global generation"
            );
            let snap_guard = objects.leaving_snapshot().expect("leaving snapshot");
            let snap = snap_guard.as_deref().expect("leaving snapshot");
            assert!(
                matches!(snap.places(&global_gen, Role::Single), Some(Err(ids)) if ids == [leaves])
            );
            let booked_gen = objects
                .registry()
                .model_generation(BOOKED)
                .expect("booked generation");
            assert!(matches!(snap.places(&booked_gen, Role::Single), Some(Ok(s)) if s.len() == 1));
            // Wildcard generation was uncut at departure start; resolves via O(1) place_of.
            let wild: Vec<Vec<WorkerId>> = (1..=8)
                .map(|n| {
                    named(&served(
                        store,
                        objects,
                        frame_for(UNKNOWN_MODEL_ID, n, u64::from(n)),
                        GATEWAY,
                        (now, now),
                        None,
                    ))
                })
                .collect();
            // Concurrent refresh_models publishes a brand-new Arc<Members> mid-departure.
            let obj_id = objects.object(stays).expect("stays object");
            let worker = objects.registry().get(&obj_id).expect("worker");
            let card = openai_protocol::model_card::ModelCard::new;
            assert!(objects
                .registry()
                .refresh_models(&worker, vec![card(BOOKED), card("extra-card")]));
            let refreshed_gen = objects
                .registry()
                .model_generation(BOOKED)
                .expect("refreshed generation");
            assert!(
                matches!(snap.places(&refreshed_gen, Role::Single), Some(Err(ids)) if ids == [leaves])
            );
            let refreshed: Vec<Vec<WorkerId>> = (1..=8)
                .map(|n| {
                    named(&served(
                        store,
                        objects,
                        frame_for(BOOKED, n, u64::from(n)),
                        GATEWAY,
                        (now, now),
                        None,
                    ))
                })
                .collect();
            (wild, refreshed, take_lists_lookups())
        },
    );
    assert!(wild_picks
        .iter()
        .all(|p| !p.is_empty() && !p.contains(&leaves)));
    assert!(refreshed_picks
        .iter()
        .all(|p| !p.is_empty() && !p.contains(&leaves)));
    assert_eq!(lookups, 0);
}

#[test]
fn a_pre_store_unwind_does_not_exclude_live_workers_and_a_post_store_unwind_distrusts_epoch() {
    let leader = JournaledReplica::new();
    let standby = JournaledReplica::new();
    standby
        .store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let stays = member(&standby.store, &standby.objects, 0);
    let now = Instant::now();
    // Prime BOOKED so its generation is cut before the unwind.
    assert_eq!(
        named(&served(
            &standby.store,
            &standby.objects,
            frame_for(BOOKED, 1, 1),
            GATEWAY,
            (now, now),
            None,
        )),
        vec![stays]
    );
    let mut empty_cut = leader.objects.checkpoint(&leader.store);
    empty_cut.at.term = 1;
    empty_cut.at.seq = 10;
    empty_cut.epoch = 10;
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _ = standby.objects.restore_from_with(
            &standby.store,
            empty_cut,
            |_, _, _| -> Result<bool, ()> {
                panic!("pre-store panic");
            },
        );
    }));
    assert!(unwound.is_err());
    assert!(
        !standby.objects.leaving(),
        "pre-store unwind must release leaving count"
    );
    assert!(
        standby.objects.leaving_snapshot().is_none(),
        "pre-store unwind must clear leaving snapshot"
    );
    // An unrelated join advances members_epoch; live worker on BOOKED must stay routable.
    let other_facts = WorkerFacts {
        key: "http://unrelated:8000".to_owned(),
        engine: "http://unrelated:8000".to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec!["model-other".to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    let _ = standby
        .objects
        .upsert(&standby.store, other_facts, Registrant::Control)
        .expect("unrelated join");
    assert_eq!(
        named(&served(
            &standby.store,
            &standby.objects,
            frame_for(BOOKED, 2, 2),
            GATEWAY,
            (now, now),
            None,
        )),
        vec![stays],
        "pre-store unwind must never exclude a still-live worker after a later join"
    );

    // Post-store unwind: store removes `leaves` while keeping `stays`, then panics before reconcile.
    let stays_l = member(&leader.store, &leader.objects, 0);
    let stays2 = member(&standby.store, &standby.objects, 1);
    assert_eq!(stays_l, stays);
    let mut keep_stays = leader.objects.checkpoint(&leader.store);
    keep_stays.at.term = 1;
    keep_stays.at.seq = 20;
    keep_stays.epoch = 20;
    let unwound2 = catch_unwind(AssertUnwindSafe(|| {
        let _ = standby.objects.restore_from_with(
            &standby.store,
            keep_stays,
            |s, c, d| -> Result<bool, ()> {
                assert!(s
                    .restore_handed(c, d, RestoredSpec::None, || {})
                    .expect("restore_handed"));
                panic!("post-store panic");
            },
        );
    }));
    assert!(unwound2.is_err());
    assert!(
        standby.objects.leaving(),
        "post-store unwind keeps leaving armed"
    );
    let snap_guard = standby
        .objects
        .leaving_snapshot()
        .expect("post-store unwind retains snapshot");
    let snap = snap_guard.as_deref().expect("snapshot");
    assert!(
        !snap.trust_epoch(),
        "post-store unwind must distrust epoch so live workers are verified"
    );
    for n in 3..=10 {
        assert_eq!(
            named(&served(
                &standby.store,
                &standby.objects,
                frame_for(BOOKED, n, u64::from(n)),
                GATEWAY,
                (now, now),
                None,
            )),
            vec![stays],
            "post-store unwind still excludes departed worker {stays2:?} and routes live {stays:?}"
        );
    }
}

#[test]
fn an_unaffected_model_gets_empty_precomputed_places_during_batch_restore() {
    let leader = JournaledReplica::new();
    let standby = Rc::new(JournaledReplica::new());
    standby
        .store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let kept: Vec<WorkerId> = (0..2)
        .map(|i| {
            let id = member(&leader.store, &leader.objects, i);
            let id2 = member(&standby.store, &standby.objects, i);
            assert_eq!(id, id2);
            id
        })
        .collect();
    for i in 0..12 {
        let key = format!("http://other{i}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models: vec!["model-other".to_owned()],
            dp_size: 1,
            max_running: Some(4),
            ..WorkerFacts::default()
        };
        let id = standby
            .objects
            .upsert(&standby.store, facts, Registrant::Control)
            .expect("upsert")
            .id();
        let row = standby.objects.read_row(id).expect("row");
        standby
            .objects
            .connect_row(&standby.store, id, row.revision);
    }
    let now = Instant::now();
    // Prime both models so both generations are cut before restore_from.
    assert!(!named(&served(
        &standby.store,
        &standby.objects,
        frame_for(BOOKED, 1, 1),
        GATEWAY,
        (now, now),
        None,
    ))
    .is_empty());
    assert!(!named(&served(
        &standby.store,
        &standby.objects,
        frame_for("model-other", 1, 1),
        GATEWAY,
        (now, now),
        None,
    ))
    .is_empty());
    let mut cut = leader.objects.checkpoint(&leader.store);
    cut.at.term = 1;
    cut.at.seq = 100;
    cut.epoch = 100;
    let seen = Rc::new(RefCell::new(None));
    let (within, out) = (Rc::clone(&standby), Rc::clone(&seen));
    on_let_go(move || {
        let (store, objects) = (&within.store, &within.objects);
        let booked_gen = objects
            .registry()
            .model_generation(BOOKED)
            .expect("booked generation");
        let other_gen = objects
            .registry()
            .model_generation("model-other")
            .expect("other generation");
        let snap_guard = objects.leaving_snapshot().expect("leaving snapshot");
        let snap = snap_guard.as_deref().expect("leaving snapshot");
        let booked_places = snap
            .places(&booked_gen, Role::Single)
            .map(|r| r.map(<[u32]>::len).map_err(<[WorkerId]>::len));
        let other_places = snap
            .places(&other_gen, Role::Single)
            .map(|r| r.map(<[u32]>::len).map_err(<[WorkerId]>::len));
        let _ = take_lists_lookups();
        let picks: Vec<Vec<WorkerId>> = (1..=8)
            .map(|n| {
                named(&served(
                    store,
                    objects,
                    frame_for(BOOKED, n, u64::from(n)),
                    GATEWAY,
                    (now, now),
                    None,
                ))
            })
            .collect();
        *out.borrow_mut() = Some((booked_places, other_places, picks, take_lists_lookups()));
    });
    assert!(standby.objects.restore_from(&standby.store, cut));
    let (booked_places, other_places, picks, lookups) =
        seen.borrow_mut().take().expect("on_let_go ran");
    assert_eq!(
        booked_places, None,
        "unaffected cut model must hit empty precomputed entry (None), not Err fallback"
    );
    assert_eq!(
        other_places,
        Some(Ok(12)),
        "affected cut model must have all 12 departing places precomputed"
    );
    assert!(picks
        .iter()
        .all(|p| !p.is_empty() && p.iter().all(|id| kept.contains(id))));
    assert_eq!(lookups, 0);
}

#[test]
fn taken_of_borrows_precomputed_leaving_slice_directly_via_taken_whole() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let ids: Vec<WorkerId> = (0..8).map(|i| member(store, objects, i)).collect();
    let leaves = ids[3];
    let now = Instant::now();
    // Prime BOOKED so its generation is cut before departure.
    assert!(!named(&served(
        store,
        objects,
        frame_for(BOOKED, 1, 1),
        GATEWAY,
        (now, now),
        None,
    ))
    .is_empty());
    let borrowed = inside_removal(&replica, leaves, move |store, objects| {
        let world = store.snapshot();
        let snap = objects.leaving_snapshot().expect("leaving snapshot");
        let gen = objects
            .registry()
            .model_generation(BOOKED)
            .expect("booked generation");
        let precomputed_ptr: *const [u32] = match snap
            .as_deref()
            .expect("snapshot")
            .places(&gen, Role::Single)
        {
            Some(Ok(slice)) => {
                assert_eq!(slice.len(), 1);
                slice
            }
            other => panic!("expected precomputed Ok slice for affected cut model, got {other:?}"),
        };
        let reach = objects.reach(&gen, Role::Single);
        let lent = objects.lent(&gen, Role::Single);
        let front = world.front();
        let records = front.members_of(lent).records(world.spec(), front.clock());
        let mut places = GatewayPlaces::default();
        let mut joins = Joins::default();
        let leaving = (store, world.as_ref(), snap);
        let asking = Asking {
            gateway: GATEWAY,
            wires: Some(WireModes::HTTP),
            subset: None,
            defer_merge: false,
        };
        let taken = taken_of(
            &mut places,
            &mut joins,
            Some(&leaving),
            (reach, records),
            asking,
            (world.gateway_vetoes(GATEWAY), &gen, now),
        );
        match taken {
            Taken::Held(held) => {
                ptr::eq(held.stalled, precomputed_ptr) && ptr::eq(held.held, precomputed_ptr)
            }
            other => panic!("expected Taken::Held borrowing precomputed slice, got {other:?}"),
        }
    });
    assert!(
        borrowed,
        "taken_of must borrow precomputed LeavingSnapshot slice directly via taken_whole"
    );
}

#[test]
fn an_empty_gone_post_store_unwind_distrusts_the_next_leaving_snapshot() {
    let leader = JournaledReplica::new();
    let standby = JournaledReplica::new();
    standby
        .store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let w_l = member(&leader.store, &leader.objects, 0);
    let w = member(&standby.store, &standby.objects, 0);
    assert_eq!(w_l, w);
    let now = Instant::now();
    assert_eq!(
        named(&served(
            &standby.store,
            &standby.objects,
            frame_for(BOOKED, 1, 1),
            GATEWAY,
            (now, now),
            None,
        )),
        vec![w]
    );
    let mut same_cut = leader.objects.checkpoint(&leader.store);
    same_cut.at.term = 1;
    same_cut.at.seq = 10;
    same_cut.epoch = 10;
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _ = standby.objects.restore_from_with(
            &standby.store,
            same_cut,
            |s, c, d| -> Result<bool, ()> {
                assert!(d.is_empty(), "checkpoint drops no workers");
                assert!(s
                    .restore_handed(c, d, RestoredSpec::None, || {})
                    .expect("restore_handed"));
                panic!("post-store empty-gone panic");
            },
        );
    }));
    assert!(unwound.is_err());
    assert!(
        standby.objects.leaving(),
        "empty-gone post-store unwind keeps leaving armed"
    );
    assert!(standby.objects.leaving_snapshot().is_none());

    let row = standby.objects.read_row(w).expect("w stands");
    assert_eq!(
        standby.objects.remove(&standby.store, w, row.revision),
        Some(MembershipChange::Removed { id: w })
    );
    assert!(
        standby.objects.leaving(),
        "count stays armed across subsequent leave"
    );
    let snap = standby
        .objects
        .leaving_snapshot()
        .expect("subsequent leave snapshot stays alive");
    assert!(
        !snap.as_deref().expect("snapshot").trust_epoch(),
        "snapshot built while leaving is already armed must distrust epoch"
    );
    drop(snap);

    let rejoined = member(&standby.store, &standby.objects, 0);
    assert_eq!(
        rejoined, w,
        "same key and incarnation reuse the same WorkerId"
    );
    assert_eq!(
        named(&served(
            &standby.store,
            &standby.objects,
            frame_for(BOOKED, 2, 2),
            GATEWAY,
            (now, now),
            None,
        )),
        vec![w],
        "re-registered worker with same id must remain routable after prior empty-gone unwind"
    );
}

#[test]
fn a_refresh_models_dropping_a_card_still_excludes_the_departing_worker_on_that_model() {
    use openai_protocol::model_card::ModelCard;

    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let add = |key: &str, models: &[&str]| {
        let facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models: models.iter().map(|&m| m.to_owned()).collect(),
            dp_size: 1,
            max_running: Some(4),
            ..WorkerFacts::default()
        };
        let id = objects
            .upsert(store, facts, Registrant::Control)
            .expect("upsert")
            .id();
        let row = objects.read_row(id).expect("row");
        objects.connect_row(store, id, row.revision);
        id
    };
    let stays_b = add("http://stays-b:8000", &["model-b"]);
    let leaves = add("http://leaves-ab:8000", &["model-a", "model-b"]);
    let untouched = add("http://untouched-c:8000", &["model-c"]);
    let obj_id = objects.object(leaves).expect("leaves object");
    let worker = objects.registry().get(&obj_id).expect("worker");
    assert!(objects
        .registry()
        .refresh_models(&worker, vec![ModelCard::new("model-a")]));
    let now = Instant::now();
    for model in ["model-a", "model-b", "model-c"] {
        assert!(!named(&served(
            store,
            objects,
            frame_for(model, 1, 1),
            GATEWAY,
            (now, now),
            None,
        ))
        .is_empty());
    }
    let (b_places, c_places, b_picks, lookups) =
        inside_removal(&replica, leaves, move |store, objects| {
            let snap_guard = objects.leaving_snapshot().expect("leaving snapshot");
            let snap = snap_guard.as_deref().expect("snapshot");
            let gen_b = objects
                .registry()
                .model_generation("model-b")
                .expect("gen b");
            let gen_c = objects
                .registry()
                .model_generation("model-c")
                .expect("gen c");
            let b_places = snap
                .places(&gen_b, Role::Single)
                .map(|r| r.map(<[u32]>::len).map_err(<[WorkerId]>::len));
            let c_places = snap
                .places(&gen_c, Role::Single)
                .map(|r| r.map(<[u32]>::len).map_err(<[WorkerId]>::len));
            let _ = take_lists_lookups();
            let picks: Vec<Vec<WorkerId>> = (1..=16)
                .map(|n| {
                    named(&served(
                        store,
                        objects,
                        frame_for("model-b", n, u64::from(n)),
                        GATEWAY,
                        (now, now),
                        None,
                    ))
                })
                .collect();
            (b_places, c_places, picks, take_lists_lookups())
        });
    assert_eq!(
        b_places,
        Some(Ok(1)),
        "dropped card model-b must still precompute departing place"
    );
    assert_eq!(
        c_places, None,
        "unaffected cut model-c must stay on taken_under fast path"
    );
    assert!(b_picks.iter().all(|p| p == &[stays_b]));
    assert_eq!(lookups, 0);
    assert_eq!(
        named(&served(
            store,
            objects,
            frame_for("model-c", 2, 2),
            GATEWAY,
            (now, now),
            None,
        )),
        vec![untouched]
    );
}
