use std::{
    future::Future,
    pin::pin,
    sync::atomic::{AtomicBool, Ordering},
    task::{Context, Poll, Wake, Waker},
    thread,
};

use parking_lot::Mutex;
use smg_worker::{identity::basic::RequestCompletionSink, test_support::without_runtime_state};

use super::*;
use crate::{
    engine::{
        framework::admission::booked::tests::{before_put, before_sent},
        in_process::{document::tests::behind_the_store, tests::after_say_load},
        records::worker_id,
    },
    tracking::{Placed, Placement},
};

struct RecordingWake(AtomicBool);

impl Wake for RecordingWake {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn recording_waker() -> (Arc<RecordingWake>, Waker) {
    let wake = Arc::new(RecordingWake(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&wake));
    (wake, waker)
}

fn counting_validated(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    AppliedSpec::validate_in(document, &catalog, &[]).expect("document validates")
}

fn counting_hosted(document: &PolicySpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(counting_validated(document))))
}

fn single_metric_spec(generation: u64, metric: &str, limit: u32) -> PolicySpec {
    let load_limits = json!({
        "single": [{ "limit": limit, "metrics": [{ "name": metric }] }]
    });
    holding(stock("round_robin"), generation, load_limits, 8)
}

fn plain_spec(generation: u64) -> PolicySpec {
    let mut document = stock("round_robin");
    document.generation = generation;
    document
}

fn placed_of(placement: Placement<'_>) -> Placed {
    let worker = Arc::clone(&placement.worker);
    let side = Box::new(placement.kept().sides().0);
    Placed::by_engine(worker, Some(side), None)
}

#[tokio::test]
async fn reload_enabling_sent_in_flight_counts_unsent_request_without_guard_and_wakes_on_release() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
            .map(Placement::kept)
    };

    let first = place(None).expect("gen 1 places");
    assert_eq!(list[0].load(), 0);

    engine
        .apply(counting_validated(&single_metric_spec(
            2,
            "sent.in_flight",
            1,
        )))
        .expect("gen 2 applies");
    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("gen 2 must hold at 1/1 behind gen 1 unsent request with no guard");
    };
    assert_eq!(stood(engine).0, [[1.0]]);

    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(first);
    assert!(
        woke.0.load(Ordering::SeqCst),
        "dropping gen 1 unsent placement must wake gen 2 ticket immediately"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let second = place(Some(ticket)).expect("woken gen 2 ticket places");
    drop(second);
    assert_eq!(stood(engine).0, [[0.0]]);
}

#[tokio::test]
async fn reload_enabling_sent_in_flight_transfers_unsent_request_to_guard_and_releases_on_send() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
            .map(Placement::kept)
    };

    let first = place(None).expect("gen 1 places");
    engine
        .apply(counting_validated(&single_metric_spec(
            2,
            "sent.in_flight",
            2,
        )))
        .expect("gen 2 applies");

    let placed_first = placed_of(first);
    let guard_first = placed_first.guard(None);
    assert_eq!(list[0].load(), 1);
    let second = place(None).expect("first counts once after transfer to guard: 1/2 leaves room");
    assert_eq!(stood(engine).0, [[2.0]]);

    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("third request must hold at 2/2");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(guard_first);
    assert!(woke.0.load(Ordering::SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop((
        place(Some(ticket)).expect("third places"),
        second,
        placed_first,
    ));

    let engine2 = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
    let list2 = pool(1);
    let members2 = PublishedList::new(Arc::clone(&list2));
    let place2 = |ticket: Option<Ticket>| {
        engine2
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members2.lent()),
            ))
            .map(Placement::kept)
    };
    let mut unsent = place2(None).expect("gen 1 places");
    engine2
        .apply(counting_validated(&single_metric_spec(
            2,
            "sent.in_flight",
            1,
        )))
        .expect("gen 2 applies");
    let Err(Unplaced::Held(t2)) = place2(None) else {
        panic!("gen 2 must hold behind gen 1 unsent request");
    };
    let mut turn2 = pin!(engine2.turn(t2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    unsent.sent(Side::Single);
    assert!(
        woke2.0.load(Ordering::SeqCst),
        "unguarded send of gen 1 request must release its unsent unit and wake gen 2 ticket"
    );
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    drop((place2(Some(t2)).expect("t2 places"), unsent));
}

#[tokio::test]
async fn reload_enabling_sent_in_flight_preserves_ahead_guard_acquired_before_or_after_reload() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
            .map(Placement::kept)
    };

    let first = placed_of(place(None).expect("gen 1 places"));
    let ahead = first.ahead(None);
    assert_eq!(list[0].load(), 1);

    engine
        .apply(counting_validated(&single_metric_spec(
            2,
            "sent.in_flight",
            2,
        )))
        .expect("gen 2 applies");
    let second = place(None).expect("gen 1 request with ahead guard counts once under limit 2");
    assert_eq!(stood(engine).0, [[2.0]]);

    let Err(Unplaced::Held(t3)) = place(None) else {
        panic!("third request must hold at 2/2");
    };
    let mut turn3 = pin!(engine.turn(t3));
    let (woke3, waker3) = recording_waker();
    let mut cx3 = Context::from_waker(&waker3);
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());

    drop(ahead);
    assert_eq!(list[0].load(), 0);
    assert!(
        turn3.as_mut().poll(&mut cx3).is_pending(),
        "dropping pre-reload ahead guard before send must restore unsent unit and keep t3 held"
    );
    assert_eq!(stood(engine).0, [[2.0]]);

    woke3.0.store(false, Ordering::SeqCst);
    drop(first);
    assert!(woke3.0.load(Ordering::SeqCst));
    assert_eq!(turn3.as_mut().poll(&mut cx3), Poll::Ready(Turn::Now));
    drop((place(Some(t3)).expect("t3 places"), second));

    let engine2 = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
    let list2 = pool(1);
    let members2 = PublishedList::new(Arc::clone(&list2));
    let place2 = |ticket: Option<Ticket>| {
        engine2
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members2.lent()),
            ))
            .map(Placement::kept)
    };
    let r1 = place2(None).expect("gen 1 places");
    engine2
        .apply(counting_validated(&single_metric_spec(
            2,
            "sent.in_flight",
            1,
        )))
        .expect("gen 2 applies");
    let Err(Unplaced::Held(t2)) = place2(None) else {
        panic!("gen 2 must hold behind gen 1 unsent request");
    };
    let mut turn2 = pin!(engine2.turn(t2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    let ahead2 = r1.guard_ahead(None);
    assert_eq!(list2[0].load(), 1);
    assert_eq!(stood(engine2).0, [[1.0]]);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    drop(ahead2);
    assert_eq!(list2[0].load(), 0);
    assert!(
        turn2.as_mut().poll(&mut cx2).is_pending(),
        "dropping post-reload ahead guard before send must restore unsent unit"
    );
    assert_eq!(stood(engine2).0, [[1.0]]);

    woke2.0.store(false, Ordering::SeqCst);
    drop(r1);
    assert!(woke2.0.load(Ordering::SeqCst));
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    drop(place2(Some(t2)).expect("t2 places"));
}

#[tokio::test]
async fn guard_acquired_while_sent_in_flight_is_off_counts_once_when_re_enabled() {
    for (label, gen2) in [
        ("sent_requests", single_metric_spec(2, "sent.requests", 4)),
        ("plain_no_admission", plain_spec(2)),
    ] {
        let engine = counting_hosted(&single_metric_spec(1, "sent.in_flight", 2));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let place = |ticket: Option<Ticket>| {
            engine
                .place(&request(
                    -100,
                    0,
                    ticket,
                    WorkerLists::Single(members.lent()),
                ))
                .map(Placement::kept)
        };

        let first = placed_of(place(None).expect("gen 1 places"));
        assert_eq!(list[0].load(), 0);

        engine
            .apply(counting_validated(&gen2))
            .expect("gen 2 applies");
        // Drop any thread-local reference to gen 1 by touching gen 2.
        let _ = engine.spec();

        let ahead = first.ahead(None);
        assert_eq!(list[0].load(), 1);

        engine
            .apply(counting_validated(&single_metric_spec(
                3,
                "sent.in_flight",
                2,
            )))
            .expect("gen 3 applies");
        let second = place(None).unwrap_or_else(|err| {
            panic!("{label}: request whose guard was made with sent.in_flight off must count once under limit 2, got {err:?}")
        });
        assert_eq!(stood(engine).0, [[2.0]], "{label}: total load must be 2.0");

        let Err(Unplaced::Held(t3)) = place(None) else {
            panic!("{label}: third request must hold at 2/2");
        };
        let mut turn3 = pin!(engine.turn(t3));
        let (woke3, waker3) = recording_waker();
        let mut cx3 = Context::from_waker(&waker3);
        assert!(turn3.as_mut().poll(&mut cx3).is_pending());

        drop(ahead);
        assert_eq!(list[0].load(), 0);
        assert!(
            turn3.as_mut().poll(&mut cx3).is_pending(),
            "{label}: dropping ahead guard before send must restore unsent unit and keep t3 held"
        );
        assert_eq!(stood(engine).0, [[2.0]]);

        woke3.0.store(false, Ordering::SeqCst);
        drop(first);
        assert!(woke3.0.load(Ordering::SeqCst));
        assert_eq!(turn3.as_mut().poll(&mut cx3), Poll::Ready(Turn::Now));
        drop((place(Some(t3)).expect("t3 places"), second));
    }
}

#[tokio::test]
async fn reload_keeping_sent_in_flight_preserves_unsent_booking_and_ahead_restore() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.in_flight", 1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
            .map(Placement::kept)
    };

    let first = place(None).expect("gen 1 places");
    engine
        .apply(counting_validated(&single_metric_spec(
            2,
            "sent.in_flight",
            1,
        )))
        .expect("gen 2 applies");
    let Err(Unplaced::Held(t2)) = place(None) else {
        panic!("gen 2 must hold behind gen 1 unsent request");
    };
    let mut turn2 = pin!(engine.turn(t2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    drop(first);
    assert!(woke2.0.load(Ordering::SeqCst));
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));

    let p2 = placed_of(place(Some(t2)).expect("t2 places"));
    let ahead = p2.ahead(None);
    engine
        .apply(counting_validated(&single_metric_spec(
            3,
            "sent.in_flight",
            1,
        )))
        .expect("gen 3 applies");
    let Err(Unplaced::Held(t3)) = place(None) else {
        panic!("gen 3 must hold at 1/1 behind gen 2 ahead guard");
    };
    let mut turn3 = pin!(engine.turn(t3));
    let (woke3, waker3) = recording_waker();
    let mut cx3 = Context::from_waker(&waker3);
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());

    drop(ahead);
    assert!(
        turn3.as_mut().poll(&mut cx3).is_pending(),
        "dropping gen 2 ahead guard after gen 3 reload must keep t3 held while unsent"
    );
    woke3.0.store(false, Ordering::SeqCst);
    drop(p2);
    assert!(woke3.0.load(Ordering::SeqCst));
    assert_eq!(turn3.as_mut().poll(&mut cx3), Poll::Ready(Turn::Now));
    drop(place(Some(t3)).expect("t3 places"));
}

#[test]
fn retired_worker_re_registered_behind_reload_starts_at_zero_in_flight() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.requests", 1));
    let retired = PublishedList::new(pool(1));
    let first = engine
        .place(&request(-100, 0, None, WorkerLists::Single(retired.lent())))
        .map(Placement::kept)
        .expect("gen 1 places");
    drop(retired);
    engine.sweep(Instant::now());

    engine
        .apply(counting_validated(&single_metric_spec(
            2,
            "sent.in_flight",
            1,
        )))
        .expect("gen 2 applies");
    let again = PublishedList::new(pool(1));
    let second = engine
        .place(&request(-100, 0, None, WorkerLists::Single(again.lent())))
        .map(Placement::kept)
        .expect("re-registered worker starts with zero in-flight units");
    assert_eq!(stood(engine).0, [[1.0]]);
    drop(first);
    assert_eq!(stood(engine).0, [[1.0]]);
    drop(second);
    assert_eq!(stood(engine).0, [[0.0]]);
}

#[tokio::test]
async fn reload_enabling_sent_in_flight_counts_unsent_request_on_unobservable_worker() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
    let raw = pool(1);
    let worker = without_runtime_state(Arc::clone(&raw[0]));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([worker]);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
            .map(Placement::kept)
    };

    let first = place(None).expect("gen 1 places on unobservable worker");
    engine
        .apply(counting_validated(&single_metric_spec(
            2,
            "sent.in_flight",
            1,
        )))
        .expect("gen 2 applies");
    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("gen 2 must hold at 1/1 behind gen 1 unsent booking on unobservable worker");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(first);
    assert!(woke.0.load(Ordering::SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(place(Some(ticket)).expect("woken ticket places"));
}

#[tokio::test]
async fn late_gen1_pick_after_reload_closes_gen2_sent_in_flight_limit() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
            .map(Placement::kept)
    };
    drop(place(None).expect("gen 1 staffs worker"));

    let reloaded = AtomicBool::new(false);
    let admits = |_: &dyn Worker| {
        if !reloaded.swap(true, Ordering::SeqCst) {
            engine
                .apply(counting_validated(&single_metric_spec(
                    2,
                    "sent.in_flight",
                    1,
                )))
                .expect("gen 2 applies mid-place");
            drop(place(None).expect("gen 2 probe staffs worker at 0/1"));
            assert_eq!(stood(engine).0, [[0.0]]);
        }
        true
    };
    let late_gen1 = engine
        .place(&PlaceRequest {
            admits: Some(&admits),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(Placement::kept)
        .expect("late gen 1 pick finishes behind reload");
    assert!(reloaded.load(Ordering::SeqCst));

    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("late gen 1 pick must close gen 2 sent.in_flight limit");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(late_gen1);
    assert!(woke.0.load(Ordering::SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(place(Some(ticket)).expect("woken ticket places"));
    assert_eq!(stood(engine).0, [[0.0]]);
}

#[tokio::test]
async fn metadata_replacement_preserves_unsent_in_flight_and_ahead_restore_across_reload() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
    let original = pool(1);
    let list1 = PublishedList::new(Arc::clone(&original));
    let first = placed_of(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(list1.lent())))
            .map(Placement::kept)
            .expect("gen 1 places"),
    );
    let ahead = first.ahead(None);
    assert_eq!(original[0].load(), 1);

    let replaced = pool(1);
    assert!(replaced[0].inherit_shared_state_from(original[0].as_ref()));
    assert_eq!(replaced[0].load(), 1);
    let list2 = PublishedList::new(Arc::clone(&replaced));

    engine
        .apply(counting_validated(&single_metric_spec(
            2,
            "sent.in_flight",
            2,
        )))
        .expect("gen 2 applies");
    let place2 = |ticket: Option<Ticket>| {
        engine
            .place(&request(-100, 0, ticket, WorkerLists::Single(list2.lent())))
            .map(Placement::kept)
    };
    let second = place2(None).expect("gen 2 places second at 2/2");
    assert_eq!(stood(engine).0, [[2.0]]);

    let Err(Unplaced::Held(t3)) = place2(None) else {
        panic!("third request must hold at 2/2");
    };
    let mut turn3 = pin!(engine.turn(t3));
    let (woke3, waker3) = recording_waker();
    let mut cx3 = Context::from_waker(&waker3);
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());

    drop(ahead);
    assert_eq!(replaced[0].load(), 0);
    assert!(
        turn3.as_mut().poll(&mut cx3).is_pending(),
        "dropping pre-reload ahead guard after metadata replacement must restore unsent unit on replacement"
    );
    assert_eq!(stood(engine).0, [[2.0]]);

    woke3.0.store(false, Ordering::SeqCst);
    drop(first);
    assert!(woke3.0.load(Ordering::SeqCst));
    assert_eq!(turn3.as_mut().poll(&mut cx3), Poll::Ready(Turn::Now));
    drop((place2(Some(t3)).expect("t3 places"), second));

    let engine2 = counting_hosted(&single_metric_spec(1, "sent.in_flight", 1));
    let orig2 = pool(1);
    let list_a = PublishedList::new(Arc::clone(&orig2));
    let mut unsent = engine2
        .place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
        .map(Placement::kept)
        .expect("same-gen places on original");
    let repl2 = pool(1);
    assert!(repl2[0].inherit_shared_state_from(orig2[0].as_ref()));
    let list_b = PublishedList::new(Arc::clone(&repl2));
    let Err(Unplaced::Held(t_same)) =
        engine2.place(&request(-100, 0, None, WorkerLists::Single(list_b.lent())))
    else {
        panic!("same-gen metadata replacement must keep unsent unit and hold at 1/1");
    };
    let mut turn_same = pin!(engine2.turn(t_same));
    let (woke_same, waker_same) = recording_waker();
    let mut cx_same = Context::from_waker(&waker_same);
    assert!(turn_same.as_mut().poll(&mut cx_same).is_pending());

    unsent.sent(Side::Single);
    assert!(
        woke_same.0.load(Ordering::SeqCst),
        "unguarded send after same-gen metadata replacement must wake waiter"
    );
    assert_eq!(
        turn_same.as_mut().poll(&mut cx_same),
        Poll::Ready(Turn::Now)
    );
    drop((
        engine2
            .place(&request(
                -100,
                0,
                Some(t_same),
                WorkerLists::Single(list_b.lent()),
            ))
            .map(Placement::kept)
            .expect("woken same-gen ticket places"),
        unsent,
    ));
}

#[tokio::test]
async fn late_old_generation_join_does_not_overwrite_newer_worker_slot() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
    let _ = engine.in_force();
    let old_list = Arc::new(PublishedList::new(pool(1)));
    let new_list = Arc::new(PublishedList::new(pool(1)));

    let gen3_first: Arc<Mutex<Option<Placement<'static>>>> = Arc::new(Mutex::new(None));
    let gen1_late: Arc<Mutex<Option<Placement<'static>>>> = Arc::new(Mutex::new(None));
    let (old_for_hook, new_for_hook) = (Arc::clone(&old_list), Arc::clone(&new_list));
    let (gen3_slot, gen1_slot) = (Arc::clone(&gen3_first), Arc::clone(&gen1_late));

    behind_the_store(move || {
        let placed3 = thread::spawn(move || {
            engine
                .place(&request(
                    -100,
                    0,
                    None,
                    WorkerLists::Single(new_for_hook.lent()),
                ))
                .map(Placement::kept)
                .expect("gen 3 places on replacement registration")
        })
        .join()
        .expect("gen 3 thread finishes");
        *gen3_slot.lock() = Some(placed3);

        let placed1 = engine
            .place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(old_for_hook.lent()),
            ))
            .map(Placement::kept)
            .expect("late gen 1 staffs old registration");
        *gen1_slot.lock() = Some(placed1);
    });
    engine
        .apply(counting_validated(&single_metric_spec(
            3,
            "sent.in_flight",
            1,
        )))
        .expect("gen 3 applies");

    engine
        .apply(counting_validated(&single_metric_spec(
            4,
            "sent.in_flight",
            1,
        )))
        .expect("gen 4 applies");
    let Err(Unplaced::Held(t4)) = engine.place(&request(
        -100,
        0,
        None,
        WorkerLists::Single(new_list.lent()),
    )) else {
        panic!("gen 4 must still see gen 3 unsent unit on replacement worker");
    };
    let mut turn4 = pin!(engine.turn(t4));
    let (woke4, waker4) = recording_waker();
    let mut cx4 = Context::from_waker(&waker4);
    assert!(turn4.as_mut().poll(&mut cx4).is_pending());

    drop(gen1_late.lock().take());
    assert!(turn4.as_mut().poll(&mut cx4).is_pending());

    drop(gen3_first.lock().take());
    assert!(woke4.0.load(Ordering::SeqCst));
    assert_eq!(turn4.as_mut().poll(&mut cx4), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&request(
                -100,
                0,
                Some(t4),
                WorkerLists::Single(new_list.lent()),
            ))
            .map(Placement::kept)
            .expect("woken gen 4 ticket places"),
    );
}

#[tokio::test]
async fn swept_list_preserves_unsent_in_flight_for_same_worker_across_reload() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
    let worker = Arc::clone(&pool(1)[0]);
    let members = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    let first = engine
        .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
        .map(Placement::kept)
        .expect("gen 1 places");
    drop(members);
    engine.sweep(Instant::now());

    engine
        .apply(counting_validated(&single_metric_spec(
            2,
            "sent.in_flight",
            1,
        )))
        .expect("gen 2 applies");
    let republished = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    let Err(Unplaced::Held(ticket)) = engine.place(&request(
        -100,
        0,
        None,
        WorkerLists::Single(republished.lent()),
    )) else {
        panic!("gen 2 must still see unsent unit after sweep and republish of same worker");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(first);
    assert!(woke.0.load(Ordering::SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&request(
                -100,
                0,
                Some(ticket),
                WorkerLists::Single(republished.lent()),
            ))
            .map(Placement::kept)
            .expect("woken ticket places"),
    );
}

#[tokio::test]
async fn late_gen1_sent_in_flight_pick_closes_gen3_published_before_applied_updates() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.in_flight", 2));
    let members = Arc::new(PublishedList::new(pool(1)));
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
            .map(Placement::kept)
            .expect("gen 1 staffs worker"),
    );

    let late_slot: Arc<Mutex<Option<Placement<'static>>>> = Arc::new(Mutex::new(None));
    let (members_for_hook, late_for_hook) = (Arc::clone(&members), Arc::clone(&late_slot));
    behind_the_store(move || {
        let m_gen3 = Arc::clone(&members_for_hook);
        thread::spawn(move || {
            drop(
                engine
                    .place(&request(-100, 0, None, WorkerLists::Single(m_gen3.lent())))
                    .map(Placement::kept)
                    .expect("gen 3 probe staffs worker at 0/1"),
            );
        })
        .join()
        .expect("gen 3 probe finishes");

        let late = engine
            .place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(members_for_hook.lent()),
            ))
            .map(Placement::kept)
            .expect("late gen 1 pick runs before applied updates");
        *late_for_hook.lock() = Some(late);
    });
    engine
        .apply(counting_validated(&single_metric_spec(
            3,
            "sent.in_flight",
            1,
        )))
        .expect("gen 3 applies");

    let Err(Unplaced::Held(ticket)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
    else {
        panic!("late gen 1 sent.in_flight pick must close gen 3 published before applied updates");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(late_slot.lock().take());
    assert!(woke.0.load(Ordering::SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&request(
                -100,
                0,
                Some(ticket),
                WorkerLists::Single(members.lent()),
            ))
            .map(Placement::kept)
            .expect("woken gen 3 ticket places"),
    );
}

#[tokio::test]
async fn concurrent_reload_during_say_wakes_new_generation_ticket() {
    for (label, mid_gen, send_instead_of_drop) in [
        ("cross_gen_release_under_gen2", true, false),
        ("same_gen_release_under_gen1", false, false),
        ("same_gen_dispatch_under_gen1", false, true),
    ] {
        let engine = counting_hosted(&single_metric_spec(1, "sent.requests", 2));
        let members = Arc::new(PublishedList::new(pool(1)));
        let mut first = engine
            .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
            .map(Placement::kept)
            .expect("gen 1 places");
        let next_gen = if mid_gen {
            engine
                .apply(counting_validated(&single_metric_spec(
                    2,
                    "sent.requests",
                    2,
                )))
                .expect("gen 2 applies");
            let _ = engine.in_force();
            3
        } else {
            2
        };

        let queued = Arc::new(Mutex::new(None));
        let (members_for_hook, queued_for_hook) = (Arc::clone(&members), Arc::clone(&queued));
        after_say_load(move || {
            engine
                .apply(counting_validated(&single_metric_spec(
                    next_gen,
                    "sent.in_flight",
                    1,
                )))
                .expect("concurrent reload applies mid-say");
            let Err(Unplaced::Held(ticket)) = engine.place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(members_for_hook.lent()),
            )) else {
                panic!("{label}: reloaded generation must hold behind gen 1 unsent booking");
            };
            let mut turn = Box::pin(engine.turn(ticket));
            let (woke, waker) = recording_waker();
            let mut cx = Context::from_waker(&waker);
            assert!(turn.as_mut().poll(&mut cx).is_pending());
            *queued_for_hook.lock() = Some((ticket, turn, woke, waker));
        });

        if send_instead_of_drop {
            first.sent(Side::Single);
        } else {
            drop(first);
        }

        let (ticket, mut turn, woke, waker) = queued
            .lock()
            .take()
            .expect("after_say_load hook ran and queued ticket");
        assert!(
            woke.0.load(Ordering::SeqCst),
            "{label}: concurrent reload during say must not lose wakeup on released booking"
        );
        let mut cx = Context::from_waker(&waker);
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(
            engine
                .place(&request(
                    -100,
                    0,
                    Some(ticket),
                    WorkerLists::Single(members.lent()),
                ))
                .map(Placement::kept)
                .expect("woken ticket places"),
        );
    }
}

#[tokio::test]
async fn alternate_target_guard_pairing_ahead_restore_and_cancel_rejudge_booked_worker() {
    let rand_spec = |generation: u64, metric: &str, limit: u32| {
        let load_limits = json!({
            "single": [{ "limit": limit, "metrics": [{ "name": metric }] }]
        });
        holding(stock("random"), generation, load_limits, 8)
    };
    let engine = counting_hosted(&rand_spec(1, "sent.requests", 2));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members.lent()),
            ))
            .map(Placement::kept)
    };

    let booked_id = Mutex::new(None);
    let refuse_booked = |worker: &dyn Worker| {
        let id = worker_id(worker);
        let mut slot = booked_id.lock();
        if slot.is_none() {
            *slot = Some(id);
            return false;
        }
        *slot != Some(id)
    };
    let first = engine
        .place(&PlaceRequest {
            admits: Some(&refuse_booked),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(Placement::kept)
        .expect("gen 1 books first target and selects alternate");
    let id_a = booked_id.lock().expect("first target refused by admits");
    let id_b = first.id();
    assert_ne!(id_a, id_b);
    let (worker_a, worker_b) = if worker_id(list[0].as_ref()) == id_a {
        (&list[0], &list[1])
    } else {
        (&list[1], &list[0])
    };

    engine
        .apply(counting_validated(&rand_spec(2, "sent.in_flight", 1)))
        .expect("gen 2 applies");
    let only_b = PublishedList::new(Arc::from([Arc::clone(worker_b)]));
    let place_b = || {
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(only_b.lent())))
            .map(Placement::kept)
    };
    let on_b = place_b().expect("B is open at 0/1 while A holds booked unit");
    assert_eq!(on_b.id(), id_b);

    let Err(Unplaced::Held(t_wait)) = place(None) else {
        panic!("pool must hold at 2/2 when A has booked unit and B has on_b");
    };
    assert_eq!(stood(engine).0, [[1.0, 1.0]]);
    let mut turn_wait = pin!(engine.turn(t_wait));
    let (woke_wait, waker_wait) = recording_waker();
    let mut cx_wait = Context::from_waker(&waker_wait);
    assert!(turn_wait.as_mut().poll(&mut cx_wait).is_pending());

    let placed_first = placed_of(first);
    let ahead = placed_first.ahead(None);
    assert_eq!(worker_a.load(), 0);
    assert_eq!(worker_b.load(), 1);
    assert!(
        woke_wait.0.load(Ordering::SeqCst),
        "pairing ahead guard onto alternate B must remove A's unit and wake waiter on A"
    );
    assert_eq!(
        turn_wait.as_mut().poll(&mut cx_wait),
        Poll::Ready(Turn::Now)
    );
    engine.give_up(t_wait, ReleaseReason::Abandoned);
    drop(on_b);

    drop(ahead);
    assert_eq!(worker_b.load(), 0);
    let second =
        place_b().expect("B is open at 0/1 after ahead restore returns unit to booked worker A");
    let Err(Unplaced::Held(t3)) = place(None) else {
        panic!("ahead restore on alternate B must rejudge and close booked worker A");
    };
    let mut turn3 = pin!(engine.turn(t3));
    let (woke3, waker3) = recording_waker();
    let mut cx3 = Context::from_waker(&waker3);
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());

    drop(placed_first);
    assert!(
        woke3.0.load(Ordering::SeqCst),
        "unsent cancellation of alternate-target placement must rejudge booked worker A and wake waiter"
    );
    assert_eq!(turn3.as_mut().poll(&mut cx3), Poll::Ready(Turn::Now));
    drop((place(Some(t3)).expect("t3 places"), second));

    let booked_id2 = Mutex::new(None);
    let refuse_booked2 = |worker: &dyn Worker| {
        let id = worker_id(worker);
        let mut slot = booked_id2.lock();
        if slot.is_none() {
            *slot = Some(id);
            return false;
        }
        *slot != Some(id)
    };
    let mut alt_send = engine
        .place(&PlaceRequest {
            admits: Some(&refuse_booked2),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(Placement::kept)
        .expect("gen 2 books first target and selects alternate");
    let id_a2 = booked_id2.lock().expect("first target refused");
    let id_b2 = alt_send.id();
    assert_ne!(id_a2, id_b2);
    let other_worker = if worker_id(list[0].as_ref()) == id_b2 {
        &list[0]
    } else {
        &list[1]
    };
    let only_b2 = PublishedList::new(Arc::from([Arc::clone(other_worker)]));
    let hold_b2 = engine
        .place(&request(-100, 0, None, WorkerLists::Single(only_b2.lent())))
        .map(Placement::kept)
        .expect("alternate worker is open at 0/1");
    engine
        .apply(counting_validated(&rand_spec(3, "sent.in_flight", 1)))
        .expect("gen 3 applies");
    let Err(Unplaced::Held(t4)) = place(None) else {
        panic!("gen 3 must hold behind alternate-target booking on A and hold_b2 on B");
    };
    let mut turn4 = pin!(engine.turn(t4));
    let (woke4, waker4) = recording_waker();
    let mut cx4 = Context::from_waker(&waker4);
    assert!(turn4.as_mut().poll(&mut cx4).is_pending());

    alt_send.sent(Side::Single);
    assert!(
        woke4.0.load(Ordering::SeqCst),
        "unguarded send on alternate B must rejudge booked worker A across reload and wake waiter"
    );
    assert_eq!(turn4.as_mut().poll(&mut cx4), Poll::Ready(Turn::Now));
    drop((place(Some(t4)).expect("t4 places"), hold_b2, alt_send));
}

#[tokio::test]
async fn same_gen_metadata_replacement_mid_unguarded_send_wakes_waiter() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.in_flight", 1));
    let orig = pool(1);
    let list_a = PublishedList::new(Arc::clone(&orig));
    let mut unsent = engine
        .place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
        .map(Placement::kept)
        .expect("places on original");

    let repl = pool(1);
    assert!(repl[0].inherit_shared_state_from(orig[0].as_ref()));
    let list_b = Arc::new(PublishedList::new(Arc::clone(&repl)));

    let queued = Arc::new(Mutex::new(None));
    let (list_for_hook, queued_for_hook) = (Arc::clone(&list_b), Arc::clone(&queued));
    before_sent(move || {
        let Err(Unplaced::Held(ticket)) = engine.place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(list_for_hook.lent()),
        )) else {
            panic!("replacement mid-send must hold at 1/1 behind unsent unit");
        };
        let mut turn = Box::pin(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());
        *queued_for_hook.lock() = Some((ticket, turn, woke, waker));
    });

    unsent.sent(Side::Single);

    let (ticket, mut turn, woke, waker) = queued.lock().take().expect("before_sent hook ran");
    assert!(
        woke.0.load(Ordering::SeqCst),
        "same-gen metadata replacement mid-unguarded send must rejudge replacement and wake waiter"
    );
    let mut cx = Context::from_waker(&waker);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop((
        engine
            .place(&request(
                -100,
                0,
                Some(ticket),
                WorkerLists::Single(list_b.lent()),
            ))
            .map(Placement::kept)
            .expect("woken ticket places"),
        unsent,
    ));
}

#[tokio::test]
async fn same_gen_metadata_replacement_mid_pick_closes_replacement() {
    let engine = counting_hosted(&single_metric_spec(1, "sent.in_flight", 1));
    let orig = pool(1);
    let list_a = PublishedList::new(Arc::clone(&orig));
    // Staff original worker at 0/1 first so pick sees the existing senders table.
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
            .map(Placement::kept)
            .expect("staffs original"),
    );

    let repl = pool(1);
    assert!(repl[0].inherit_shared_state_from(orig[0].as_ref()));
    let list_b = Arc::new(PublishedList::new(Arc::clone(&repl)));
    let list_for_hook = Arc::clone(&list_b);
    before_put(move || {
        // `attempt == 1` staffs `list_b` (retiring `orig` and restating `repl` at 0/1) without
        // taking a booking on `self.bookings`.
        drop(
            engine
                .place(&request(
                    -100,
                    1,
                    None,
                    WorkerLists::Single(list_for_hook.lent()),
                ))
                .map(Placement::kept)
                .expect("retry staffs replacement at 0/1"),
        );
    });

    let first = engine
        .place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
        .map(Placement::kept)
        .expect("first request places on original while replacement binds");

    let Err(Unplaced::Held(ticket)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(list_b.lent())))
    else {
        panic!("same-gen metadata replacement mid-pick must close replacement at 1/1");
    };
    let mut turn = pin!(engine.turn(ticket));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(first);
    assert!(woke.0.load(Ordering::SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&request(
                -100,
                0,
                Some(ticket),
                WorkerLists::Single(list_b.lent()),
            ))
            .map(Placement::kept)
            .expect("woken ticket places"),
    );
}

#[tokio::test]
async fn alternate_ahead_guard_restore_closes_booked_worker_before_callbacks() {
    #[derive(Debug)]
    struct ReentrantProbe {
        engine: &'static InProcess,
        only_a: Arc<PublishedList>,
        placed_on_a: Arc<AtomicBool>,
        ran: Arc<AtomicBool>,
    }

    impl ReentrantProbe {
        fn probe(&self) {
            self.ran.store(true, Ordering::SeqCst);
            if let Ok(extra) = self
                .engine
                .place(&request(
                    -100,
                    0,
                    None,
                    WorkerLists::Single(self.only_a.lent()),
                ))
                .map(Placement::kept)
            {
                self.placed_on_a.store(true, Ordering::SeqCst);
                drop(extra);
            }
        }
    }

    impl Wake for ReentrantProbe {
        fn wake(self: Arc<Self>) {
            self.probe();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.probe();
        }
    }

    impl RequestCompletionSink for ReentrantProbe {
        fn request_completed(&self, _worker: &dyn Worker) {
            self.probe();
        }
    }

    let rand_spec = |generation: u64, metric: &str, limit: u32| {
        let load_limits = json!({
            "single": [{ "limit": limit, "metrics": [{ "name": metric }] }]
        });
        holding(stock("random"), generation, load_limits, 8)
    };
    let engine = counting_hosted(&rand_spec(1, "sent.requests", 2));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));

    let booked_id = Mutex::new(None);
    let refuse_booked = |worker: &dyn Worker| {
        let id = worker_id(worker);
        let mut slot = booked_id.lock();
        if slot.is_none() {
            *slot = Some(id);
            return false;
        }
        *slot != Some(id)
    };
    let first = engine
        .place(&PlaceRequest {
            admits: Some(&refuse_booked),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(Placement::kept)
        .expect("books A and selects alternate B");
    let id_a = booked_id.lock().expect("first target refused");
    assert_ne!(id_a, first.id());
    let (worker_a, worker_b) = if worker_id(list[0].as_ref()) == id_a {
        (&list[0], &list[1])
    } else {
        (&list[1], &list[0])
    };
    engine
        .apply(counting_validated(&rand_spec(2, "sent.in_flight", 1)))
        .expect("gen 2 applies");
    let only_a = Arc::new(PublishedList::new(Arc::from([Arc::clone(worker_a)])));
    let only_b = PublishedList::new(Arc::from([Arc::clone(worker_b)]));
    // Staff A into gen 2 before pairing `ahead()` so `pair_primary_guard` leaves A's member
    // latched open at 0/1 when the unit transfers to B.
    let Err(Unplaced::Held(t_staff)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(only_a.lent())))
    else {
        panic!("gen 2 must staff A and hold at 1/1 behind gen 1 booking");
    };
    engine.give_up(t_staff, ReleaseReason::Abandoned);
    // Use a second engine on worker B so B's deferred observer wakes a waiter without re-entering
    // `engine`'s ticket queue lock while probing `engine` on worker A.
    let engine_b = counting_hosted(&single_metric_spec(1, "sent.in_flight", 1));

    let placed_first = placed_of(first);
    let ahead = placed_first.ahead(None);
    assert_eq!(worker_a.load(), 0);
    assert_eq!(worker_b.load(), 1);

    let Err(Unplaced::Held(t_b)) =
        engine_b.place(&request(-100, 0, None, WorkerLists::Single(only_b.lent())))
    else {
        panic!("engine_b on B must hold at 1/1 while ahead guard holds B");
    };
    let obs_placed = Arc::new(AtomicBool::new(false));
    let obs_ran = Arc::new(AtomicBool::new(false));
    let obs_waker = Waker::from(Arc::new(ReentrantProbe {
        engine,
        only_a: Arc::clone(&only_a),
        placed_on_a: Arc::clone(&obs_placed),
        ran: Arc::clone(&obs_ran),
    }));
    let mut turn_b = pin!(engine_b.turn(t_b));
    let mut cx_b = Context::from_waker(&obs_waker);
    assert!(turn_b.as_mut().poll(&mut cx_b).is_pending());

    let sink_placed = Arc::new(AtomicBool::new(false));
    let sink_ran = Arc::new(AtomicBool::new(false));
    let sink = Arc::new(ReentrantProbe {
        engine,
        only_a: Arc::clone(&only_a),
        placed_on_a: Arc::clone(&sink_placed),
        ran: Arc::clone(&sink_ran),
    });
    worker_b.set_completion_sink(Some(sink));

    drop(ahead);
    worker_b.set_completion_sink(None);

    assert!(
        obs_ran.load(Ordering::SeqCst),
        "B deferred observer must wake engine_b waiter"
    );
    assert!(
        sink_ran.load(Ordering::SeqCst),
        "B completion sink must run"
    );
    assert!(
        !obs_placed.load(Ordering::SeqCst),
        "alternate ahead restore must close booked worker A before B's deferred observers run"
    );
    assert!(
        !sink_placed.load(Ordering::SeqCst),
        "alternate ahead restore must close booked worker A before B's completion sink runs"
    );
    engine_b.give_up(t_b, ReleaseReason::Abandoned);
    drop(placed_first);
}
