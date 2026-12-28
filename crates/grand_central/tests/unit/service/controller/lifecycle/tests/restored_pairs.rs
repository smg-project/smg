use std::{
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use super::{
    super::{dispatched, released},
    a_completed, a_dispatched, a_released, completed, counting_under, decided, decode_on,
    issued_pair,
    lease_on_file::{Bed, Event, DISPATCH_TTL, GATEWAY, GENERATION},
    open,
    restored::{listed, restored, sent, sides, SERVED},
    sends_under, under_bucket,
};
use crate::{
    engine::{
        decision::{Pair, Target, Targets},
        decision_slot::DecisionSlot,
        sticky_sessions::SessionVerdict,
        view::{fingerprint, Session, WorkerId},
    },
    service::{controller::gateways::tests::lease, proto},
    store::{DecodeSide, LeaseState, MemoryStore, PickRecord},
    tracking::lease::{LeaseId, ReleaseReason, Side, REMEMBERED},
};

const DECODE: WorkerId = WorkerId(9);

fn side(id: u64, side: proto::Side, dispatched: bool) -> proto::LeaseAssertion {
    let mut said = sent(id);
    said.dispatched = dispatched;
    if side == proto::Side::Decode {
        said.worker_id = DECODE.0;
    }
    said.lease.as_mut().expect("a lease").side = side.into();
    said
}

fn frame(id: u64, side: proto::Side) -> proto::Dispatched {
    proto::Dispatched {
        side: side.into(),
        ..a_dispatched(id)
    }
}

fn word(event: &Event) -> (&'static str, Side, WorkerId) {
    match event {
        Event::Issued(lease, _) => ("issued", lease.side, lease.booked),
        Event::Dispatched(lease, _, side, _) => ("dispatched", *side, lease.booked),
        Event::Completed(lease, _) => ("completed", lease.side, lease.booked),
        Event::Released(lease, _) => ("released", lease.side, lease.booked),
    }
}

fn words(bed: &Bed) -> Vec<(&'static str, Side, WorkerId)> {
    bed.told().iter().map(word).collect()
}

fn stands(store: &MemoryStore, id: u64) -> Option<(LeaseState, LeaseState)> {
    let pair = sides(store, id)?;
    Some((pair.record.state, pair.decode?.state))
}

#[test]
fn a_listed_pair_is_filed_by_its_prefills_dispatch_and_its_decode_follows() {
    let bed = Bed::new();
    let at = bed.now + Duration::from_secs(40);
    let mut chosen = side(2, proto::Side::Decode, false);
    chosen.chosen = true;
    let pages = listed(vec![
        side(1, proto::Side::Decode, true),
        chosen,
        side(2, proto::Side::Prefill, true),
        side(1, proto::Side::Prefill, true),
    ]);
    assert_eq!(restored(&bed.store, &pages, at), 4, "a side a count");
    let sent = LeaseState::Dispatched { at };
    assert_eq!(stands(&bed.store, 1), Some((sent, sent)));
    assert_eq!(stands(&bed.store, 2), Some((sent, LeaseState::Chosen)));
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Prefill, SERVED),
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Prefill, SERVED),
            ("dispatched", Side::Decode, DECODE),
            ("issued", Side::Prefill, SERVED),
            ("dispatched", Side::Prefill, SERVED),
        ]
    );
    let hand = open(&bed.store, GATEWAY);
    dispatched(&bed.store, &hand, &frame(2, proto::Side::Decode), at).expect("the frame reads");
    assert_eq!(stands(&bed.store, 2), Some((sent, sent)));
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
        ]
    );
}

#[test]
fn a_retry_beside_a_hello_ends_neither_side_of_a_pair_it_lists_as_dispatched() {
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Set where the pages end, also by an unwind, so the threads beside them end too.
    struct Ends<'a>(&'a AtomicBool);

    impl Drop for Ends<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    const PAIRS: u64 = 2_000;

    let bed = Bed::new();
    let (store, now) = (bed.store.with_decision_slots(2), bed.now);
    let request = fingerprint(&sent(1).request_id);
    let ends = AtomicBool::new(false);
    let cut = thread::scope(|threads| {
        for slot in [0, 1] {
            let (store, ends) = (&store, &ends);
            threads.spawn(move || {
                let _acting = DecisionSlot::new(slot).enter();
                while !ends.load(Ordering::Relaxed) {
                    let _ = store.asked_again(GATEWAY, request);
                }
            });
        }
        let _ends = Ends(&ends);
        let mut cut = 0;
        for id in 1..=PAIRS {
            let pages = listed(vec![
                side(id, proto::Side::Prefill, true),
                side(id, proto::Side::Decode, true),
            ]);
            assert_eq!(restored(&store, &pages, now), 2);
            let whole = LeaseState::Dispatched { at: now };
            cut += u64::from(stands(&store, id) != Some((whole, whole)));
        }
        cut
    });
    assert_eq!(cut, 0, "of {PAIRS} pairs");
}

#[test]
fn a_decode_listed_alone_is_filed_under_a_prefill_that_ended() {
    let bed = Bed::new();
    let at = bed.now + Duration::from_secs(40);
    let pages = listed(vec![side(1, proto::Side::Decode, true)]);
    assert_eq!(restored(&bed.store, &pages, at), 1);
    let pair = sides(&bed.store, 1).expect("on file");
    assert_eq!(
        (pair.record.state, pair.record.target),
        (LeaseState::Completed, WorkerId(0)),
        "an ended side that names no worker"
    );
    let decode = pair.decode.map(|decode| (decode.state, decode.target));
    assert_eq!(decode, Some((LeaseState::Dispatched { at }, DECODE)));
    assert_eq!(MemoryStore::live(&bed.store, GATEWAY), 1);
    let ended = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(1, DECODE)
    };
    completed(&bed.store, &open(&bed.store, GATEWAY), &ended).expect("the frame reads");
    assert_eq!(sides(&bed.store, 1), None, "its last side's end");
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
            ("completed", Side::Decode, DECODE),
        ]
    );
}

#[test]
fn a_waiting_pair_is_filed_by_its_prefills_own_dispatch() {
    let bed = Bed::new();
    let at = bed.now + Duration::from_secs(40);
    let pages = listed(vec![
        side(1, proto::Side::Prefill, false),
        side(1, proto::Side::Decode, false),
        side(2, proto::Side::Prefill, true),
    ]);
    assert_eq!(restored(&bed.store, &pages, at), 2, "the pair that waits");
    assert_eq!([1, 2].map(|id| sides(&bed.store, id)), [None; 2]);
    assert_eq!(bed.told(), []);
    let hand = open(&bed.store, GATEWAY);
    for side in [proto::Side::Prefill, proto::Side::Decode] {
        dispatched(&bed.store, &hand, &frame(1, side), at).expect("the frame reads");
    }
    let sent = LeaseState::Dispatched { at };
    assert_eq!(stands(&bed.store, 1), Some((sent, sent)));
    dispatched(&bed.store, &hand, &frame(2, proto::Side::Prefill), at).expect("the frame reads");
    assert_eq!(sides(&bed.store, 2), None, "not restored");
}

#[test]
fn a_dispatched_side_no_page_lists_is_released_where_the_pages_list_a_pair() {
    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    for id in [1, 2] {
        let places = (SERVED, DECODE);
        issued_pair(
            &bed.store,
            (id, GENERATION),
            places,
            LeaseState::ISSUED,
            bed.now,
        );
        dispatched(&bed.store, &hand, &frame(id, proto::Side::Prefill), bed.now)
            .expect("the frame reads");
    }
    let held = (LeaseState::Dispatched { at: bed.now }, LeaseState::ISSUED);
    assert_eq!([1, 2].map(|id| stands(&bed.store, id)), [Some(held); 2]);
    let _ = bed.told();

    let at = bed.now + Duration::from_secs(1);
    let mut prefill = side(2, proto::Side::Prefill, true);
    prefill.chosen = true;
    let pages = listed(vec![prefill, side(2, proto::Side::Decode, false)]);
    assert_eq!(restored(&bed.store, &pages, at), 2, "on file, as held");
    assert_eq!(stands(&bed.store, 2), Some(held));
    let expired = LeaseState::Released(ReleaseReason::Expired);
    assert_eq!(stands(&bed.store, 1), Some((expired, LeaseState::ISSUED)));
    assert_eq!(words(&bed), [("released", Side::Prefill, SERVED)]);
}

#[test]
fn a_dispatched_side_no_page_lists_is_released_where_the_hello_states_all() {
    use super::restored::restored_behind;
    use crate::service::controller::hello_pages::tests::{counted, pin, pin_page};

    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    let places = (SERVED, DECODE);
    issued_pair(
        &bed.store,
        (1, GENERATION),
        places,
        LeaseState::ISSUED,
        bed.now,
    );
    dispatched(&bed.store, &hand, &frame(1, proto::Side::Prefill), bed.now)
        .expect("the frame reads");
    let held = (LeaseState::Dispatched { at: bed.now }, LeaseState::ISSUED);
    assert_eq!(stands(&bed.store, 1), Some(held));
    let _ = bed.told();

    let at = bed.now + Duration::from_secs(1);
    let mut pages = counted(0, 1);
    let pins = pin_page(vec![pin(41, SERVED.0, 30)], true);
    pages.page(&pins).expect("the page reads");
    assert_eq!(restored_behind(&bed.store, &pages, false, at), 0);
    assert_eq!(stands(&bed.store, 1), Some(held), "no word: it stays");
    assert!(words(&bed).is_empty(), "and nobody is told of it");

    assert_eq!(restored_behind(&bed.store, &pages, true, at), 0);
    let expired = LeaseState::Released(ReleaseReason::Expired);
    assert_eq!(stands(&bed.store, 1), Some((expired, LeaseState::ISSUED)));
    assert_eq!(words(&bed), [("released", Side::Prefill, SERVED)]);
}

#[test]
fn a_pair_on_file_is_handed_each_dispatch_its_page_states_that_still_moves_a_side() {
    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    let waits = LeaseState::ISSUED;
    for (id, stands) in [(1, waits), (2, LeaseState::Chosen), (3, waits)] {
        let places = (SERVED, DECODE);
        issued_pair(&bed.store, (id, GENERATION), places, stands, bed.now);
    }
    dispatched(&bed.store, &hand, &frame(2, proto::Side::Prefill), bed.now)
        .expect("the frame reads");
    let _ = bed.told();
    let deadline = |id: u64| sides(&bed.store, id).map(|pair| pair.record.dispatch_deadline);
    let first = bed.now + DISPATCH_TTL;
    assert_eq!([1, 2, 3].map(deadline), [Some(first); 3]);

    let at = bed.now + Duration::from_secs(3);
    let pages = listed(vec![
        side(1, proto::Side::Prefill, true),
        side(1, proto::Side::Decode, false),
        side(2, proto::Side::Prefill, true),
        side(2, proto::Side::Decode, true),
        side(3, proto::Side::Decode, true),
    ]);
    assert_eq!(restored(&bed.store, &pages, at), 5);
    let sent = LeaseState::Dispatched { at };
    let held = LeaseState::Dispatched { at: bed.now };
    assert_eq!(stands(&bed.store, 1), Some((sent, waits)));
    assert_eq!(stands(&bed.store, 2), Some((held, sent)));
    assert_eq!(stands(&bed.store, 3), Some((waits, sent)));
    assert_eq!(
        words(&bed),
        [
            ("dispatched", Side::Prefill, SERVED),
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
        ]
    );
    let new = at + DISPATCH_TTL;
    assert_eq!(
        [1, 2, 3].map(deadline),
        [Some(new), Some(first), Some(new)],
        "a lease a side of which waited takes a new deadline"
    );
    let behind = Duration::from_secs(1);
    assert!(MemoryStore::expire(&bed.store, first + behind).is_empty());
    assert_eq!(MemoryStore::expire(&bed.store, new + behind).len(), 1);
    let abandoned = LeaseState::Released(ReleaseReason::Abandoned);
    assert_eq!(stands(&bed.store, 3), Some((abandoned, sent)));
    assert_eq!(words(&bed), [("released", Side::Prefill, SERVED)]);
}

#[test]
fn a_side_the_deadline_ended_beside_one_in_flight_is_taken_up_by_its_pages_dispatch() {
    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    let places = (SERVED, DECODE);
    issued_pair(
        &bed.store,
        (1, GENERATION),
        places,
        LeaseState::Chosen,
        bed.now,
    );
    issued_pair(
        &bed.store,
        (2, GENERATION),
        places,
        LeaseState::ISSUED,
        bed.now,
    );
    for (id, side) in [(1, proto::Side::Prefill), (2, proto::Side::Decode)] {
        dispatched(&bed.store, &hand, &frame(id, side), bed.now).expect("the frame reads");
    }
    let called = decode_on(DECODE, LeaseState::ISSUED);
    MemoryStore::issue_decode(&bed.store, GATEWAY, LeaseId(1), called, bed.now)
        .expect("the side stands chosen");
    bed.deadline_passes();
    let held = LeaseState::Dispatched { at: bed.now };
    let abandoned = LeaseState::Released(ReleaseReason::Abandoned);
    assert_eq!(stands(&bed.store, 1), Some((held, abandoned)));
    assert_eq!(stands(&bed.store, 2), Some((abandoned, held)));
    let _ = bed.told();

    let at = bed.now + Duration::from_secs(40);
    let both =
        |id: u64| [proto::Side::Prefill, proto::Side::Decode].map(|part| side(id, part, true));
    let pages = listed([both(1), both(2)].concat());
    assert_eq!(restored(&bed.store, &pages, at), 4);
    let sent = LeaseState::Dispatched { at };
    assert_eq!(stands(&bed.store, 1), Some((held, sent)));
    assert_eq!(stands(&bed.store, 2), Some((sent, held)));
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
            ("issued", Side::Prefill, SERVED),
            ("dispatched", Side::Prefill, SERVED),
        ]
    );
}

#[test]
fn a_side_taken_up_outlasts_every_lay_behind_it_while_another_thread_works() {
    let store = Arc::new(MemoryStore::new());
    let (t0, hand) = (Instant::now(), open(&store, GATEWAY));
    let places = (SERVED, DECODE);
    issued_pair(&store, (1, GENERATION), places, LeaseState::ISSUED, t0);
    dispatched(&store, &hand, &frame(1, proto::Side::Decode), t0).expect("the frame reads");
    let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
    assert_eq!(MemoryStore::expire(&store, end).len(), 1);
    let held = LeaseState::Dispatched { at: t0 };
    let abandoned = LeaseState::Released(ReleaseReason::Abandoned);
    assert_eq!(stands(&store, 1), Some((abandoned, held)));

    let at = t0 + Duration::from_secs(40);
    let waiting = u64::try_from(REMEMBERED).expect("a count");
    let mut leases = [proto::Side::Prefill, proto::Side::Decode]
        .map(|part| side(1, part, true))
        .to_vec();
    leases.extend((2..=waiting + 1).map(|id| {
        let mut waits = sent(id);
        waits.dispatched = false;
        waits
    }));
    let pages = listed(leases);
    let (worked, works) = mpsc::channel();
    let (take, takes) = mpsc::channel::<()>();
    let worker = Arc::clone(&store);
    thread::scope(|scope| {
        scope.spawn(move || {
            let place = worker.at_work();
            worked.send(()).expect("the case waits");
            let _ = takes.recv();
            place.apply();
        });
        works.recv().expect("the thread is at work");
        let stand = restored(&store, &pages, at);
        assert_eq!(u64::from(stand), waiting + 2);
        assert_eq!(
            stands(&store, 1),
            Some((abandoned, held)),
            "its dispatch waits for the take"
        );
        drop(take);
    });
    let sent = LeaseState::Dispatched { at };
    assert_eq!(stands(&store, 1), Some((sent, held)));
}

#[test]
fn a_remembered_pair_whose_prefill_waits_is_filed_by_its_decode_listed_alone() {
    let bed = Bed::new();
    for id in [1, 2, 3] {
        let places = (SERVED, DECODE);
        issued_pair(
            &bed.store,
            (id, GENERATION),
            places,
            LeaseState::ISSUED,
            bed.now,
        );
    }
    let given_up = proto::Released {
        side: proto::Side::Decode.into(),
        ..a_released(3)
    };
    released(&bed.store, &open(&bed.store, GATEWAY), &given_up).expect("the frame reads");
    let end = bed.deadline_passes();
    assert_eq!([1, 2, 3].map(|id| sides(&bed.store, id)), [None; 3]);
    let _ = bed.told();

    let at = end + Duration::from_secs(40);
    let pages = listed(vec![
        side(1, proto::Side::Decode, true),
        side(2, proto::Side::Decode, false),
        side(3, proto::Side::Decode, true),
    ]);
    assert_eq!(
        restored(&bed.store, &pages, at),
        2,
        "the third's decode had ended"
    );
    let sent = LeaseState::Dispatched { at };
    let pair = sides(&bed.store, 1).expect("the decode's dispatch files it");
    assert_eq!(
        (pair.record.state, pair.record.target),
        (LeaseState::Completed, SERVED),
        "the remembered prefill, ended"
    );
    assert_eq!(pair.decode.map(|decode| decode.state), Some(sent));
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
        ]
    );
    assert_eq!([2, 3].map(|id| sides(&bed.store, id)), [None; 2]);
    let hand = open(&bed.store, GATEWAY);
    dispatched(&bed.store, &hand, &frame(2, proto::Side::Decode), at).expect("the frame reads");
    assert_eq!(stands(&bed.store, 2), Some((LeaseState::Completed, sent)));
}

#[test]
fn a_decode_restored_alone_is_booked_on_its_own_worker_at_the_issue() {
    const SIZE: u32 = 3_000;
    let store = under_bucket();
    let at = Instant::now() + Duration::from_secs(40);
    let now_micros = store.micros(at);
    let leads = |seed: u64| {
        let decision = decided(&store, SIZE, seed, now_micros);
        decision.pick().expect("a pick").targets.as_slice()[0].id
    };
    let owner = leads(1);
    assert_eq!(leads(2), owner, "nothing is booked yet");
    let mut said = side(1, proto::Side::Decode, true);
    said.worker_id = owner.0;
    said.lease.as_mut().expect("a lease").tokens = SIZE;
    assert_eq!(restored(&store, &listed(vec![said]), at), 1);
    assert_ne!(leads(3), owner, "the owner carries the decode's tokens");
}

#[test]
fn a_decode_dispatched_pair_with_waiting_prefill_restores_and_counts_both_sides() {
    let bed = Bed::new();
    let at = bed.now + Duration::from_secs(40);
    let pages = listed(vec![
        side(1, proto::Side::Prefill, false),
        side(1, proto::Side::Decode, true),
    ]);
    assert_eq!(restored(&bed.store, &pages, at), 2, "both sides restored");
    let decode_sent = LeaseState::Dispatched { at };
    assert_eq!(
        stands(&bed.store, 1),
        Some((LeaseState::ISSUED, decode_sent))
    );
    assert_eq!(MemoryStore::live(&bed.store, GATEWAY), 1);
    let laid = sides(&bed.store, 1)
        .and_then(|pair| pair.decode)
        .expect("decode on file");
    assert!(laid.picked.restored());
    assert_eq!(laid.replayed_at(), Some(at));
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Prefill, SERVED),
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
        ]
    );

    let hand = open(&bed.store, GATEWAY);
    let later = at + Duration::from_secs(1);
    dispatched(&bed.store, &hand, &frame(1, proto::Side::Prefill), later)
        .expect("prefill dispatch reads");
    let prefill_sent = LeaseState::Dispatched { at: later };
    assert_eq!(stands(&bed.store, 1), Some((prefill_sent, decode_sent)));
    assert_eq!(words(&bed), [("dispatched", Side::Prefill, SERVED)]);

    let prefill_done = proto::Completed {
        side: proto::Side::Prefill.into(),
        ..a_completed(1, SERVED)
    };
    completed(&bed.store, &hand, &prefill_done).expect("prefill completion reads");
    assert_eq!(
        stands(&bed.store, 1),
        Some((LeaseState::Completed, decode_sent))
    );
    assert_eq!(MemoryStore::live(&bed.store, GATEWAY), 1);

    let decode_done = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(1, DECODE)
    };
    completed(&bed.store, &hand, &decode_done).expect("decode completion reads");
    assert_eq!(sides(&bed.store, 1), None);
    assert_eq!(MemoryStore::live(&bed.store, GATEWAY), 0);
    assert_eq!(
        words(&bed),
        [
            ("completed", Side::Prefill, SERVED),
            ("completed", Side::Decode, DECODE),
        ]
    );

    const LIMIT_MS: u32 = 3_000;
    let store = Arc::new(MemoryStore::new());
    let _count = counting_under(&store, 1, Some(LIMIT_MS));
    let t_restore = Instant::now() + Duration::from_secs(90);
    let pages = listed(vec![
        side(1, proto::Side::Prefill, false),
        side(1, proto::Side::Decode, true),
    ]);
    assert_eq!(restored(&store, &pages, t_restore), 2);
    let inside = store.micros(t_restore) + 1_000_000;
    assert_eq!(
        sends_under(&store, LIMIT_MS, DECODE, inside),
        1,
        "decode counted at restore"
    );
    assert_eq!(
        sends_under(&store, LIMIT_MS, SERVED, inside),
        0,
        "prefill waits for its own dispatch"
    );
    let hand = open(&store, GATEWAY);
    let t_prefill = t_restore + Duration::from_millis(500);
    dispatched(&store, &hand, &frame(1, proto::Side::Prefill), t_prefill)
        .expect("prefill dispatch reads");
    assert_eq!(
        sends_under(&store, LIMIT_MS, SERVED, inside),
        1,
        "prefill counted at its subsequent dispatch"
    );
    assert_eq!(
        sends_under(&store, LIMIT_MS, DECODE, inside),
        1,
        "decode stays counted"
    );
    completed(&store, &hand, &prefill_done).expect("prefill completion reads");
    completed(&store, &hand, &decode_done).expect("decode completion reads");
    assert_eq!(MemoryStore::live(&store, GATEWAY), 0);
}

#[test]
fn a_decode_dispatched_pair_with_waiting_prefill_handles_on_file_and_remembered_states() {
    let bed = Bed::new();
    let places = (SERVED, DECODE);
    issued_pair(
        &bed.store,
        (1, GENERATION),
        places,
        LeaseState::ISSUED,
        bed.now,
    );
    let _ = bed.told();

    let at = bed.now + Duration::from_secs(2);
    let pages = listed(vec![
        side(1, proto::Side::Prefill, false),
        side(1, proto::Side::Decode, true),
    ]);
    assert_eq!(
        restored(&bed.store, &pages, at),
        2,
        "dispatches decode on file"
    );
    let sent = LeaseState::Dispatched { at };
    assert_eq!(stands(&bed.store, 1), Some((LeaseState::ISSUED, sent)));
    assert_eq!(words(&bed), [("dispatched", Side::Decode, DECODE)]);

    let again = at + Duration::from_secs(1);
    assert_eq!(
        restored(&bed.store, &pages, again),
        2,
        "already held on file"
    );
    assert_eq!(stands(&bed.store, 1), Some((LeaseState::ISSUED, sent)));
    assert!(words(&bed).is_empty());

    let bed = Bed::new();
    for (id, decode_state) in [(1, LeaseState::Chosen), (2, LeaseState::ISSUED)] {
        issued_pair(&bed.store, (id, GENERATION), places, decode_state, bed.now);
    }
    let given_up = proto::Released {
        side: proto::Side::Decode.into(),
        ..a_released(2)
    };
    released(&bed.store, &open(&bed.store, GATEWAY), &given_up).expect("release reads");
    let end = bed.deadline_passes();
    assert_eq!([1, 2].map(|id| sides(&bed.store, id)), [None; 2]);
    let _ = bed.told();

    let at = end + Duration::from_secs(10);
    let pages = listed(vec![
        side(1, proto::Side::Prefill, false),
        side(1, proto::Side::Decode, true),
        side(2, proto::Side::Prefill, false),
        side(2, proto::Side::Decode, true),
    ]);
    assert_eq!(
        restored(&bed.store, &pages, at),
        2,
        "remembered chosen pair restores; pair with released decode is refused"
    );
    let sent = LeaseState::Dispatched { at };
    assert_eq!(stands(&bed.store, 1), Some((LeaseState::ISSUED, sent)));
    assert_eq!(sides(&bed.store, 2), None);
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Prefill, SERVED),
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
        ]
    );
    let hand = open(&bed.store, GATEWAY);
    dispatched(&bed.store, &hand, &frame(1, proto::Side::Prefill), at)
        .expect("prefill dispatch reads");
    assert_eq!(stands(&bed.store, 1), Some((sent, sent)));
    assert_eq!(words(&bed), [("dispatched", Side::Prefill, SERVED)]);
}

#[test]
fn a_waiting_pair_is_filed_by_its_decodes_own_dispatch() {
    for chosen in [false, true] {
        let bed = Bed::new();
        let at = bed.now + Duration::from_secs(40);
        let mut decode = side(1, proto::Side::Decode, false);
        decode.chosen = chosen;
        let pages = listed(vec![side(1, proto::Side::Prefill, false), decode]);
        assert_eq!(restored(&bed.store, &pages, at), 2, "the pair that waits");
        assert_eq!(sides(&bed.store, 1), None);
        assert_eq!(bed.told(), []);

        let hand = open(&bed.store, GATEWAY);
        dispatched(&bed.store, &hand, &frame(1, proto::Side::Decode), at).expect("the frame reads");
        let sent = LeaseState::Dispatched { at };
        assert_eq!(stands(&bed.store, 1), Some((LeaseState::ISSUED, sent)));
        let laid = sides(&bed.store, 1)
            .and_then(|pair| pair.decode)
            .expect("the decode is on file");
        assert!(laid.picked.restored());
        assert_eq!(laid.replayed_at(), (!chosen).then_some(at));
        assert_eq!(
            words(&bed),
            [
                ("issued", Side::Prefill, SERVED),
                ("issued", Side::Decode, DECODE),
                ("dispatched", Side::Decode, DECODE),
            ]
        );

        dispatched(&bed.store, &hand, &frame(1, proto::Side::Prefill), at)
            .expect("the frame reads");
        assert_eq!(stands(&bed.store, 1), Some((sent, sent)));
        assert_eq!(words(&bed), [("dispatched", Side::Prefill, SERVED)]);
    }
}

#[test]
fn a_pair_replayed_on_an_alternate_decode_target_recovers_its_prefill_dispatch_on_reconnect() {
    let alt = WorkerId(10);
    for decode_state in [LeaseState::ISSUED, LeaseState::Chosen] {
        let bed = Bed::new();
        let hand = open(&bed.store, GATEWAY);
        let mut targets = Targets::new();
        for decode_id in [DECODE, alt] {
            targets.push(Target {
                id: SERVED,
                pair: Some(Pair {
                    decode_id,
                    ..Pair::default()
                }),
                ..Target::default()
            });
        }
        let mut record = lease(GATEWAY, 1, bed.now);
        (record.lease.side, record.lease.generation) = (Side::Prefill, GENERATION);
        record.target = SERVED;
        record.picked = PickRecord::of(&targets);
        let decode = DecodeSide {
            target: DECODE,
            picked: PickRecord::of_decodes(&targets),
            session: Session::NONE,
            session_verdict: SessionVerdict::None,
            state: decode_state,
            tokens: 0,
            target_index: 0,
            untold: false,
        };
        MemoryStore::issue_pair(&bed.store, record, decode).expect("the key is free");
        let end = bed.deadline_passes();
        assert_eq!(sides(&bed.store, 1), None, "expired pair leaves file");
        let _ = bed.told();

        let late = end + Duration::from_secs(5);
        let alt_decode = proto::Dispatched {
            target_index: 1,
            ..frame(1, proto::Side::Decode)
        };
        dispatched(&bed.store, &hand, &alt_decode, late).expect("alt decode replay reads");
        let held = sides(&bed.store, 1).expect("replayed pair on file");
        let held_decode = held.decode.expect("decode side");
        assert_eq!(held.record.state, LeaseState::ISSUED);
        assert_eq!(held_decode.state, LeaseState::Dispatched { at: late });
        assert_eq!((held_decode.target, held_decode.target_index), (alt, 1));
        assert_eq!(
            held_decode.target_at(0),
            None,
            "slot 0 is absent after move"
        );
        let _ = bed.told();

        let reconnect = late + Duration::from_secs(2);
        let mut decode_listed = side(1, proto::Side::Decode, true);
        decode_listed.worker_id = alt.0;
        let pages = listed(vec![side(1, proto::Side::Prefill, true), decode_listed]);
        assert_eq!(restored(&bed.store, &pages, reconnect), 2);
        assert_eq!(
            stands(&bed.store, 1),
            Some((
                LeaseState::Dispatched { at: reconnect },
                LeaseState::Dispatched { at: late },
            )),
            "decode_state={decode_state:?}: reconnect Hello must recover waiting prefill dispatch"
        );
        assert_eq!(words(&bed), [("dispatched", Side::Prefill, SERVED)]);
        assert!(
            MemoryStore::expire(
                &bed.store,
                reconnect + DISPATCH_TTL + Duration::from_secs(1)
            )
            .is_empty(),
            "recovered prefill must not expire as abandoned"
        );
    }
}
