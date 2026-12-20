use std::{
    future::Future,
    pin::pin,
    sync::atomic::{AtomicBool, Ordering},
    task::{Context, Poll, Wake, Waker},
};

use smg_worker::test_support::without_runtime_state;

use super::*;
use crate::tracking::{Placed, Placement};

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
