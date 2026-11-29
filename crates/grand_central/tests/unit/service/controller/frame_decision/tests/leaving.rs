//! The cases of a decision made inside a removal: behind the world the
//! store's write of the removal published, and ahead of the object's end.
//! The holder counts the removal there ([`Objects::leaving`]), and each
//! taking of a gateway's places holds the leaving worker back
//! ([`super::super::taken_of_members`]).

use std::{
    cell::RefCell,
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::load::state::LoadSnapshot;

use super::{
    at_call, at_prefill, decide, frame_for, leased_pair, member, pairs_of, preset, served,
    served_call, served_pair, shed_of, side_member, stock_pair_plan, taken_at, Checked,
    FrameBuffers, Part, BOOKED, GATEWAY,
};
use crate::{
    engine::{
        decision::{Decision, ShedReason},
        view::{Role, WireModes, WorkerId},
    },
    store::{HealthSink, LeasesStore, MembershipChange, MemoryStore, Registrant, WorkerFacts},
    tracking::lease::{Dispatch, Side},
    worker_host::{
        tests::{on_let_go, JournaledReplica},
        Members, Objects,
    },
};

/// What `asked` answers inside the removal of the row `id`, a removal
/// through the holder of `replica`: where the store's write of it has let
/// its locks go. There the holder counts the removal, the world the write
/// published names the worker no more, and the registry lists every object
/// it listed. Behind the removal the count is let go and the object has
/// left.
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
        let slot = store.deciding(|world| world.booked_of(id));
        assert_eq!(slot, None, "the world the removal published");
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

/// Every worker a decision names, its alternates with it.
fn named(decision: &Decision) -> Vec<WorkerId> {
    let picked = decision.pick().into_iter();
    let targets = picked.flat_map(|pick| pick.targets.iter());
    targets.map(|target| target.id).collect()
}

/// A single request's decision inside a removal names the leaving worker
/// on no target: not first, and not as an alternate, which a dispatch
/// takes with no decision more. Ahead of the removal a whole decision
/// names both workers. The gateway's veto then holds the second back. The
/// world the removal publishes holds that veto no more: inside the removal
/// the worker is held back as no member.
#[test]
fn a_single_decision_inside_a_removal_names_the_leaving_worker_on_no_target() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    let spec = preset("random", 1);
    store.apply(spec).expect("above the unbound start");
    let (stays, leaves) = (member(store, objects, 0), member(store, objects, 1));
    let now = Instant::now();
    // The workers each of eight frames names.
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

/// A decision inside the removal of its model's one worker is shed as one
/// whose worker a gateway's veto holds back: with no endpoint, under the
/// health stage. Behind the removal it is shed as one over no worker.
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

/// A decision inside a removal takes a member inside its registration
/// window as before. The decision reads a world older than that member's
/// build, as one in flight does: the store's slower lookup names the
/// member's slot, so it is held back by nothing. That world lists the
/// leaving worker too, which the decision takes under that world's vetoes.
#[test]
fn a_decision_inside_a_removal_takes_a_member_inside_its_registration_window() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    let spec = preset("random", 1);
    store.apply(spec).expect("above the unbound start");
    let leaves = member(store, objects, 0);
    // One more member, written ready and never published: the build that
    // lists it is still owed.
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
    let row = store.get(late).expect("the row");
    objects.connect_row(store, late, row.revision);
    let older = store.snapshot();
    assert_eq!(older.booked_of(late), None, "no world lists it yet");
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

/// A pair's decision inside the removal of a decode names that decode on
/// no target, and a frame that asks its decode later is filed no chosen
/// decode that is leaving: a dispatch that names the chosen side needs no
/// decode call. Ahead of the removal a pick names either decode.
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
    LeasesStore::set_term(store, 1);
    let now = Instant::now();
    // A frame that asks its decode later.
    let later = |n| {
        let mut frame = at_prefill(n, WireModes::NONE, None);
        frame.decode_later = true;
        frame
    };
    // The pairs each of eight such frames names.
    let asked = move |store: &MemoryStore, objects: &Objects<Members>| {
        let decided = |n| served_pair(store, objects, later(n), GATEWAY, now);
        (1..=8).map(|n| pairs_of(&decided(n))).collect::<Vec<_>>()
    };
    let ahead = asked(store, objects);
    let names = |decode| ahead.iter().flatten().any(|&(_, named)| named == decode);
    assert!(names(stays) && names(leaves), "either decode: {ahead:?}");
    let inside = inside_removal(&replica, leaves, move |store, objects| {
        // One more is filed: its decode side stands chosen, with no lease.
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

/// A pair's decision inside the removal of a prefill names that prefill on
/// no target. Ahead of the removal a pick names either prefill.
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
    // The pairs each of eight frames names.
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

/// A decode call's decision inside the removal of a decode names that
/// decode on no target. The pair is held ahead of the removal, with its
/// prefill sent. Ahead of the removal a call's pick names either decode.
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
    LeasesStore::set_term(store, 1);
    let now = Instant::now();
    let mut frame = at_prefill(1, WireModes::NONE, None);
    frame.decode_later = true;
    let (first, lease, _) = leased_pair(store, objects, frame, now);
    let sent = Dispatch {
        side: Side::Prefill,
        target_index: 0,
        since_decision_micros: 0,
    };
    assert!(LeasesStore::dispatched(store, GATEWAY, lease.id, sent, now));
    let chosen = pairs_of(&first)[0].1;
    // The pairs each of eight calls behind the held prefill names.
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
