use super::*;
use crate::engine::framework::admission::{sizing::tests as sizing_tests, Part};

#[test]
fn sized_queue_above_4096_slots_tracks_overflow_and_sweep_clears_it() {
    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": "candidate.in_flight", "multiplier": 1.0 }
            ]
        }]
    });
    let queues = json!([{
        "priority": -1,
        "size": 8,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
        "order": "first-fit",
    }]);
    let spec = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = counting_hosted(&spec);
    let workers = 4200_usize;
    let list = pool(workers);
    let members = PublishedList::new(Arc::clone(&list));
    let seed = engine
        .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
        .map(Placement::kept)
        .expect("staffs 4200 workers");
    drop(seed);
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    assert_eq!(sizing_tests::member_slots(&room, 0).len(), workers);
    assert_eq!(room.measure(0).room, 100.0);
    assert!(sizing_tests::dirty_slots(&room, 0).is_empty());

    let all_guards: Vec<_> = (0..workers)
        .map(|i| Placed::from(Arc::clone(&list[i])).guard(None))
        .collect();
    assert_eq!(sizing_tests::overflow_slots(&room, 0).len(), workers - 4096);
    assert_eq!(room.measure(0).room, 99.0);
    assert!(sizing_tests::dirty_slots(&room, 0).is_empty());

    let mut all_guards = all_guards;
    drop(all_guards.swap_remove(4100));
    assert_eq!(
        sizing_tests::overflow_slots(&room, 0).len(),
        1,
        "dropping one overflow worker marks only its overflow slot"
    );
    assert_eq!(room.measure(0).room, 100.0);
    assert!(sizing_tests::overflow_slots(&room, 0).is_empty());

    let extra: Vec<_> = (4096..workers)
        .map(|i| Placed::from(Arc::clone(&list[i])).guard(None))
        .collect();
    assert_eq!(sizing_tests::overflow_slots(&room, 0).len(), workers - 4096);
    engine.sweep(Instant::now());
    assert!(
        sizing_tests::overflow_slots(&room, 0).is_empty(),
        "sweep refresh_slot must clear every overflow slot"
    );
    assert_eq!(room.measure(0).room, 99.0);
    drop((extra, all_guards));
}

#[test]
fn sized_queue_listed_guard_drop_refreshes_room_with_external_guard() {
    let load_limits = json!({
        "single": [{
            "limit": 2.5,
            "metrics": [{ "name": "candidate.in_flight", "multiplier": 1.0 }]
        }]
    });
    let queues = json!([
        {
            "priority": -1,
            "size": 8,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "can_preempt": true,
            "order": "first-fit",
        },
        {
            "priority": -11,
            "size": 8,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "preemptible": "before_first_byte",
            "order": "first-fit",
        }
    ]);
    let spec = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = counting_hosted(&spec);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let (p_listed, _preempted) = engine.preemptible(|| {
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
            .map(Placement::kept)
    });
    let g_listed = placed_guard(p_listed.expect("listed request places at 1/2.5"));
    let _end_listed = RequestEnd::of(&g_listed);
    assert!(!_end_listed.is_empty());

    engine.sweep(Instant::now());
    let ext = Placed::from(Arc::clone(&list[0])).guard(None);
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    assert_eq!(room.measure(0).room, 0.5);
    assert!(sizing_tests::dirty_slots(&room, 0).is_empty());

    drop(g_listed);
    assert!(
        sizing_tests::dirty_slots(&room, 0).is_empty(),
        "GuardHold::drop restate unconditionally refreshes and clears slot 0"
    );
    assert_eq!(
        room.measure(0).room,
        1.5,
        "dropping listed guard while retaining RequestEnd must refresh room from 0.5 to 1.5"
    );
    assert!(room.fits(
        Part {
            tokens: 0,
            uncached: 0,
            output: 0,
        },
        FIRST
    ));
    drop((ext, _end_listed));
}

#[tokio::test(start_paused = true)]
async fn sized_queue_records_unobservable_slot_and_wakes_on_capacity_gain() {
    let raw = pool(2);
    let unobs = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    assert!(unobs.runtime_state().is_none());
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&raw[0]), Arc::clone(&unobs)]);
    let members = PublishedList::new(Arc::clone(&list));
    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": "candidate.in_flight", "multiplier": 10.0 }
            ]
        }]
    });
    let queues = json!([{
        "priority": -1,
        "size": 8,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
        "order": "first-fit",
    }]);
    let spec = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = counting_hosted(&spec);
    let place = |tokens: &[u32], ticket: Option<Ticket>| {
        engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(tokens),
                    ..Prompt::NONE
                },
                ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };

    let tokens70 = [7_u32; 70];
    let tokens10 = [7_u32; 10];
    let tokens75 = [7_u32; 75];
    let tokens50 = [7_u32; 50];

    let mut ext: Vec<_> = (0..10)
        .map(|_| Placed::from(Arc::clone(&unobs)).guard(None))
        .collect();
    let p0a = place(&tokens70, None).expect("worker 0 at 80/100");
    let p0b = place(&tokens10, None).expect("worker 0 at 100/100");
    engine.sweep(tokio::time::Instant::now().into_std());

    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    let slots = sizing_tests::member_slots(&room, 0);
    assert_eq!(slots.len(), 2);
    assert_eq!(slots.iter().filter(|(_, u)| *u).count(), 1);
    assert_eq!(slots.iter().filter(|(_, u)| !*u).count(), 1);

    let Err(Unplaced::Held(t1)) = place(&tokens75, None) else {
        panic!("t1 (cost 85) must queue while both workers are full");
    };
    let Err(Unplaced::Held(t2)) = place(&tokens50, None) else {
        panic!("t2 (cost 60) must queue behind t1");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut turn2 = pin!(engine.turn(t2));
    let (woke1, waker1) = recording_waker();
    let (woke2, waker2) = recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    ext.truncate(8);
    engine.sweep(tokio::time::Instant::now().into_std());
    assert_eq!(room.measure(0).room, 20.0);

    ext.truncate(2);
    drop(p0b);
    assert!(
        !woke1.0.load(Ordering::SeqCst) && turn1.as_mut().poll(&mut cx1).is_pending(),
        "t1 (cost 85) still exceeds 80 room"
    );
    assert!(
        woke2.0.load(Ordering::SeqCst) && turn2.as_mut().poll(&mut cx2) == Poll::Ready(Turn::Now),
        "t2 (cost 60) must wake from unobservable worker 1's newly freed 80 room"
    );
    drop((
        place(&tokens50, Some(t2)).expect("t2 places on worker 1"),
        p0a,
        ext,
    ));
}
