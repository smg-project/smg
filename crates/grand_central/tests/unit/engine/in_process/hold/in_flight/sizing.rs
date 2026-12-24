use super::*;
use crate::{
    document::spec::AdmissionLoadLimit,
    engine::{
        framework::admission::{sizing::tests as sizing_tests, Part},
        in_process::tickets::tests::take_wake,
    },
};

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

    let wake_orders = engine.ticket_wake();
    let _ = take_wake(&wake_orders);
    ext.truncate(2);
    drop(p0b);
    assert!(
        take_wake(&wake_orders),
        "inline wake must schedule off-path unobservable reconciliation"
    );
    engine.wake_tickets(tokio::time::Instant::now().into_std());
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

#[test]
fn sized_queue_above_4096_slots_updates_only_changed_worker() {
    use std::sync::atomic::AtomicUsize;

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 1.0 }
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
    assert_eq!(room.measure(0).room, 100.0);

    let mut all_guards: Vec<_> = (0..workers)
        .map(|i| Placed::from(Arc::clone(&list[i])).guard(None))
        .collect();
    assert_eq!(room.measure(0).room, 99.0);

    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let _hook = on_worker_load(move |_| {
        reads_cb.fetch_add(1, Ordering::SeqCst);
    });

    drop(all_guards.swap_remove(4100));
    let _ = reads.swap(0, Ordering::SeqCst);
    assert_eq!(room.measure(0).room, 100.0);
    let overflow_reads = reads.swap(0, Ordering::SeqCst);
    assert_eq!(
        overflow_reads, 1,
        "single dirty slot at 4100 scanned {overflow_reads} worker loads (expected 1)"
    );

    let extra: Vec<_> = (4096..workers)
        .map(|i| Placed::from(Arc::clone(&list[i])).guard(None))
        .collect();
    engine.sweep(Instant::now());
    let _ = reads.swap(0, Ordering::SeqCst);
    assert_eq!(room.measure(0).room, 99.0);
    let post_sweep = reads.swap(0, Ordering::SeqCst);
    assert_eq!(
        post_sweep, 0,
        "first measure after sweeping overflow slots scanned {post_sweep} worker loads (expected 0)"
    );
    drop((extra, all_guards));
}

#[test]
fn sized_queue_clean_measure_and_fits_scale_sublinearly_with_pool_size() {
    use std::sync::atomic::AtomicUsize;

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 10.0 }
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
    let tokens80 = [7_u32; 80];
    let tokens40 = [7_u32; 40];

    for workers in [64_usize, 512] {
        let engine = counting_hosted(&spec);
        let list = pool(workers);
        let members = PublishedList::new(Arc::clone(&list));
        let mut placements = Vec::with_capacity(workers);
        for i in 0..workers {
            let tokens = if i + 1 == workers {
                &tokens40[..]
            } else {
                &tokens80[..]
            };
            placements.push(
                engine
                    .place(&PlaceRequest {
                        prompt: Prompt {
                            tokens: Some(tokens),
                            ..Prompt::NONE
                        },
                        ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                    })
                    .map(Placement::kept)
                    .expect("initial worker placement fits"),
            );
        }
        let room = engine
            .document
            .load()
            .room("batch", MODEL, FIRST)
            .expect("sized pool room");
        assert_eq!(room.measure(0).room, 50.0, "w={workers}");

        let reads = Arc::new(AtomicUsize::new(0));
        let reads_cb = Arc::clone(&reads);
        let _hook = on_worker_load(move |_| {
            reads_cb.fetch_add(1, Ordering::SeqCst);
        });

        assert_eq!(room.measure(0).room, 50.0, "w={workers}");
        let clean_measure = reads.swap(0, Ordering::SeqCst);
        assert_eq!(
            clean_measure, 0,
            "clean measure on {workers} workers scanned {clean_measure} loads (expected 0)"
        );

        assert!(!room.fits(
            Part {
                tokens: 45,
                uncached: 0,
                output: 0,
            },
            FIRST
        ));
        let failed_fit = reads.swap(0, Ordering::SeqCst);
        assert_eq!(
            failed_fit, 0,
            "clean failed fit on {workers} workers scanned {failed_fit} loads (expected 0)"
        );

        assert!(room.fits(
            Part {
                tokens: 35,
                uncached: 0,
                output: 0,
            },
            FIRST
        ));
        let hit_fit = reads.swap(0, Ordering::SeqCst);
        assert!(
            hit_fit <= 1,
            "clean succeeding fit on last worker of {workers} scanned {hit_fit} loads (expected <= 1)"
        );

        drop(placements.swap_remove(workers / 2));
        let _ = reads.swap(0, Ordering::SeqCst);
        assert_eq!(room.measure(0).room, 100.0, "w={workers}");
        let dirty_one = reads.swap(0, Ordering::SeqCst);
        assert_eq!(
            dirty_one, 1,
            "single dirty slot on {workers} workers scanned {dirty_one} loads (expected 1)"
        );
        assert_eq!(room.measure(0).room, 100.0, "w={workers}");
        assert_eq!(reads.swap(0, Ordering::SeqCst), 0, "w={workers}");
        drop(placements);
    }
}

#[test]
fn sized_queue_padded_bound_failed_fit_reads_zero_worker_loads() {
    use std::sync::atomic::AtomicUsize;

    let load_limits = json!({
        "single": [{
            "limit": 2198,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 1e-9 }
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
    let workers = 64_usize;
    let list = pool(workers);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens1538 = [7_u32; 1538];
    let mut base = Vec::with_capacity(workers);
    for _ in 0..workers {
        base.push(
            engine
                .place(&PlaceRequest {
                    prompt: Prompt {
                        tokens: Some(&tokens1538),
                        ..Prompt::NONE
                    },
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
                .expect("base 1538/2198 fits"),
        );
    }
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    let _ = room.measure(0);

    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let _hook = on_worker_load(move |_| {
        reads_cb.fetch_add(1, Ordering::SeqCst);
    });

    assert!(!room.fits(
        Part {
            tokens: 660,
            uncached: 0,
            output: 0,
        },
        FIRST
    ));
    let failed_reads = reads.swap(0, Ordering::SeqCst);
    assert_eq!(
        failed_reads, 0,
        "padded-bound failed fit scanned {failed_reads} worker loads (expected 0)"
    );
    drop(base);
}

#[test]
fn sized_queue_unobservable_pool_reads_bounded() {
    use std::sync::atomic::AtomicUsize;

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 10.0 }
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
    let workers = 64_usize;
    let raw = pool(workers);
    let list: Arc<[Arc<dyn Worker>]> = raw
        .iter()
        .map(|w| smg_worker::test_support::without_runtime_state(Arc::clone(w)))
        .collect();
    let members = PublishedList::new(Arc::clone(&list));
    let tokens50 = [7_u32; 50];
    let mut base = Vec::with_capacity(workers);
    for i in 0..workers {
        let prompt = if i + 1 == workers {
            Prompt::NONE
        } else {
            Prompt {
                tokens: Some(&tokens50),
                ..Prompt::NONE
            }
        };
        base.push(
            engine
                .place(&PlaceRequest {
                    prompt,
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
                .expect("base placement fits"),
        );
    }
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    assert_eq!(room.measure(0).room, 90.0);

    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let _hook = on_worker_load(move |_| {
        reads_cb.fetch_add(1, Ordering::SeqCst);
    });

    assert_eq!(room.measure(0).room, 90.0);
    let pruned_measure = reads.swap(0, Ordering::SeqCst);
    assert!(
        pruned_measure <= 1,
        "clean measure on 64 unobservable workers scanned {pruned_measure} loads (expected <= 1)"
    );
    assert!(room.fits(
        Part {
            tokens: 70,
            uncached: 0,
            output: 0,
        },
        FIRST
    ));
    let last_hit = reads.swap(0, Ordering::SeqCst);
    assert!(
        last_hit <= 1,
        "fitting check targeting last unobservable worker scanned {last_hit} loads (expected <= 1)"
    );

    drop(base);

    let engine2 = counting_hosted(&spec);
    let mut base2 = Vec::with_capacity(workers);
    for _ in 0..workers {
        base2.push(
            engine2
                .place(&PlaceRequest {
                    prompt: Prompt {
                        tokens: Some(&tokens50),
                        ..Prompt::NONE
                    },
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
                .expect("base 60/100 fits"),
        );
    }
    let room2 = engine2
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    let _ = room2.measure(0);
    let _ = reads.swap(0, Ordering::SeqCst);
    assert_eq!(room2.measure(0).room, 40.0);
    let uniform_measure = reads.swap(0, Ordering::SeqCst);
    assert_eq!(
        uniform_measure, 0,
        "clean measure on 64 uniform unobservable workers scanned {uniform_measure} loads (expected 0)"
    );
    assert!(!room2.fits(
        Part {
            tokens: 35,
            uncached: 0,
            output: 0,
        },
        FIRST
    ));
    let tight_failed = reads.swap(0, Ordering::SeqCst);
    assert_eq!(
        tight_failed, 0,
        "cost-45 failed fit on 64 uniform unobservable workers scanned {tight_failed} loads (expected 0)"
    );
    assert!(!room2.fits(
        Part {
            tokens: 55,
            uncached: 0,
            output: 0,
        },
        FIRST
    ));
    let pruned_reads = reads.swap(0, Ordering::SeqCst);
    assert_eq!(
        pruned_reads, 0,
        "failed fit ruled out by booked tokens scanned {pruned_reads} loads (expected 0)"
    );
    assert!(room2.fits(
        Part {
            tokens: 20,
            uncached: 0,
            output: 0,
        },
        FIRST
    ));
    let hit_reads = reads.swap(0, Ordering::SeqCst);
    assert!(
        hit_reads <= 1,
        "fitting check when first unobservable worker fits scanned {hit_reads} loads (expected <= 1)"
    );
    assert_eq!(room2.measure(0).room, 40.0);
    drop(base2);
}

#[tokio::test(start_paused = true)]
async fn sized_queue_maintenance_refresh_panic_closes_worker_for_starved_ticket() {
    use std::sync::atomic::AtomicUsize;

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 10.0 }
            ]
        }]
    });
    let queues = json!([{
        "priority": -1,
        "size": 8,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 100,
        "order": "first-fit",
    }]);
    let spec = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = counting_hosted(&spec);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens50 = [7_u32; 50];
    let tokens60 = [7_u32; 60];
    let p0 = engine
        .place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens50),
                ..Prompt::NONE
            },
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(Placement::kept)
        .expect("worker at 60/100");
    let mut ext: Vec<_> = (0..4)
        .map(|_| Placed::from(Arc::clone(&list[0])).guard(None))
        .collect();
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    let Err(Unplaced::Held(t)) = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens60),
            ..Prompt::NONE
        },
        ..request(-100, 0, None, WorkerLists::Single(members.lent()))
    }) else {
        panic!("cost-70 ticket must queue while worker is at 100/100");
    };
    let mut turn = pin!(engine.turn(t));
    let (woke, waker) = recording_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    // Drop one external guard (100 -> 90/100): worker reopens (room 10, t needs 70).
    // Sweep then succeeds on restate's own two reads and panics on `refresh_slot`'s 3rd read.
    ext.pop();
    assert_eq!(room.measure(0).room, 10.0);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        if calls_cb.fetch_add(1, Ordering::SeqCst) == 2 {
            panic_any("worker load panics during maintenance refresh_slot");
        }
    });
    engine.sweep(tokio::time::Instant::now().into_std());
    assert_eq!(
        calls.load(Ordering::SeqCst),
        3,
        "3rd read must have panicked"
    );
    drop(_hook);

    tokio::time::advance(Duration::from_millis(200)).await;
    assert!(
        !room.book(
            Part {
                tokens: 1,
                uncached: 0,
                output: 0,
            },
            FIRST
        ),
        "panicked worker must not remain free for unsized starved booking"
    );
    assert!(
        !woke.0.load(Ordering::SeqCst) && turn.as_mut().poll(&mut cx).is_pending(),
        "starved ticket must stay pending while worker load is panicked"
    );
    drop((ext, p0));
}

#[test]
fn sized_queue_query_refresh_panic_closes_worker_for_starved_ticket() {
    use std::sync::atomic::AtomicUsize;

    use crate::engine::framework::admission::booked::Measure;

    let load_limits = json!({
        "single": [
            {
                "limit": 100,
                "metrics": [
                    { "name": "sent.tokens", "multiplier": 1.0 },
                    { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 10.0 }
                ]
            },
            {
                "limit": 100,
                "metrics": [
                    { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 10.0 }
                ]
            }
        ]
    });
    let queues = json!([{
        "priority": -1,
        "size": 8,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 100,
        "order": "first-fit",
    }]);
    let spec = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = counting_hosted(&spec);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens50 = [7_u32; 50];
    let p0 = engine
        .place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens50),
                ..Prompt::NONE
            },
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(Placement::kept)
        .expect("worker at 60/100");
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    assert_eq!(room.measure(0).room, 40.0);

    // Increment load to mark slot 0 dirty while keeping both rules open.
    let ext = Placed::from(Arc::clone(&list[0])).guard(None);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        if calls_cb.fetch_add(1, Ordering::SeqCst) == 1 {
            panic_any("worker load panics on second rule during query refresh");
        }
    });
    let _ = room.measure(0);
    assert_eq!(calls.load(Ordering::SeqCst), 2, "2nd rule read must panic");
    drop(_hook);

    assert!(
        !room.book(
            Part {
                tokens: 1,
                uncached: 0,
                output: 0,
            },
            FIRST
        ),
        "query-time load panic must close worker for starved unsized booking"
    );
    assert_eq!(
        room.measure(0),
        Measure::FULL,
        "query-time load panic must rebuild all rules' leaves as full"
    );
    assert_eq!(
        sizing_tests::root_room(&room, 0, 0),
        f64::NEG_INFINITY,
        "rule 0 tree root must be empty after injected panic"
    );
    assert_eq!(
        sizing_tests::root_room(&room, 0, 1),
        f64::NEG_INFINITY,
        "rule 1 tree root must be empty after injected panic"
    );
    drop((ext, p0));
}

#[test]
fn sized_queue_racing_refresh_does_not_overwrite_newer_leaf() {
    use parking_lot::Mutex;

    use crate::engine::framework::admission::at_the_in_flight_read;

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 10.0 }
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
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
            .map(Placement::kept)
            .expect("staffs worker"),
    );
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    let keep = Placed::from(Arc::clone(&list[0])).guard(None);
    let drop_me: Arc<Mutex<Option<Vec<_>>>> = Arc::new(Mutex::new(Some(
        (0..8)
            .map(|_| Placed::from(Arc::clone(&list[0])).guard(None))
            .collect(),
    )));
    assert_eq!(sizing_tests::dirty_slots(&room, 0), vec![0]);

    let saw_root = Arc::new(Mutex::new(None::<f64>));
    let saw_fit = Arc::new(AtomicBool::new(false));
    let room_inner = Arc::clone(&room);
    let drop_cb = Arc::clone(&drop_me);
    let saw_root_cb = Arc::clone(&saw_root);
    let saw_fit_cb = Arc::clone(&saw_fit);
    at_the_in_flight_read(move || {
        // Drop 8 guards so room rises 10 -> 90, then let a racing refresh install room 90.
        drop(drop_cb.lock().take());
        assert_eq!(room_inner.measure(0).room, 90.0);
        let room_retry = Arc::clone(&room_inner);
        let root_out = Arc::clone(&saw_root_cb);
        let fit_out = Arc::clone(&saw_fit_cb);
        at_the_in_flight_read(move || {
            *root_out.lock() = Some(sizing_tests::root_room(&room_retry, 0, 0));
            fit_out.store(
                room_retry.fits(
                    Part {
                        tokens: 50,
                        uncached: 0,
                        output: 0,
                    },
                    FIRST,
                ),
                Ordering::SeqCst,
            );
        });
    });

    assert_eq!(room.measure(0).room, 90.0);
    assert_eq!(
        *saw_root.lock(),
        Some(90.0),
        "stale racing refresh must not overwrite newer room-90 leaf before retry"
    );
    assert!(
        saw_fit.load(Ordering::SeqCst),
        "concurrent fits(cost 60) during stale refresh retry must see room 90"
    );
    drop(keep);
}

#[test]
fn sized_queue_concurrent_query_during_unlocked_refresh_sees_fresh_leaf() {
    use crate::engine::framework::admission::at_the_in_flight_read;

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 10.0 }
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
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
            .map(Placement::kept)
            .expect("staffs worker"),
    );
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    let mut ext: Vec<_> = (0..9)
        .map(|_| Placed::from(Arc::clone(&list[0])).guard(None))
        .collect();
    assert_eq!(room.measure(0).room, 10.0);

    // Free 40 room (10 -> 50); slot 0 is dirty while cached leaf still holds room 10.
    ext.truncate(5);
    let saw_fit = Arc::new(AtomicBool::new(false));
    let room_inner = Arc::clone(&room);
    let saw_fit_cb = Arc::clone(&saw_fit);
    at_the_in_flight_read(move || {
        saw_fit_cb.store(
            room_inner.fits(
                Part {
                    tokens: 30,
                    uncached: 0,
                    output: 0,
                },
                FIRST,
            ),
            Ordering::SeqCst,
        );
    });
    assert_eq!(room.measure(0).room, 50.0);
    assert!(
        saw_fit.load(Ordering::SeqCst),
        "concurrent fits() while another query unlocked refresh must see fresh room 50"
    );
    drop(ext);
}

#[tokio::test(start_paused = true)]
async fn sized_queue_unobservable_inline_wake_reads_bounded() {
    use std::sync::atomic::AtomicUsize;

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 10.0 }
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
    let workers = 64_usize;
    let raw = pool(workers);
    let list: Arc<[Arc<dyn Worker>]> = raw
        .iter()
        .map(|w| smg_worker::test_support::without_runtime_state(Arc::clone(w)))
        .collect();
    let members = PublishedList::new(Arc::clone(&list));
    let tokens90 = [7_u32; 90];
    let tokens40 = [7_u32; 40];

    let engine = counting_hosted(&spec);
    let mut base = Vec::with_capacity(workers);
    for _ in 0..workers {
        base.push(
            engine
                .place(&PlaceRequest {
                    prompt: Prompt {
                        tokens: Some(&tokens90),
                        ..Prompt::NONE
                    },
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
                .expect("base 100/100 fits"),
        );
    }
    let Err(Unplaced::Held(t1)) = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens40),
            ..Prompt::NONE
        },
        ..request(-100, 0, None, WorkerLists::Single(members.lent()))
    }) else {
        panic!("cost-50 ticket must queue while all 64 workers are full");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let (woke1, waker1) = recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());

    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    let _ = room.measure(0);

    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let _hook = on_worker_load(move |_| {
        reads_cb.fetch_add(1, Ordering::SeqCst);
    });

    drop(base.remove(0));
    let wake_reads = reads.swap(0, Ordering::SeqCst);
    assert!(
        woke1.0.load(Ordering::SeqCst) && turn1.as_mut().poll(&mut cx1) == Poll::Ready(Turn::Now),
        "dropping worker 0 placement must wake queued cost-50 ticket"
    );
    assert!(
        wake_reads <= 8,
        "inline wake on 64 unobservable workers scanned {wake_reads} loads (expected <= 8)"
    );
    drop((_hook, base));

    let engine2 = counting_hosted(&spec);
    let mut guards = Vec::with_capacity(workers);
    for _ in 0..workers {
        let p = engine2
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&tokens90),
                    ..Prompt::NONE
                },
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
            .expect("base 100/100 fits");
        guards.push(placed_guard(p));
    }
    let Err(Unplaced::Held(t2)) = engine2.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens40),
            ..Prompt::NONE
        },
        ..request(-100, 0, None, WorkerLists::Single(members.lent()))
    }) else {
        panic!("cost-50 ticket must queue while all 64 dispatched workers are full");
    };
    let mut turn2 = pin!(engine2.turn(t2));
    let (woke2, waker2) = recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());

    let room2 = engine2
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    let _ = room2.measure(0);

    let reads2 = Arc::new(AtomicUsize::new(0));
    let reads2_cb = Arc::clone(&reads2);
    let _hook2 = on_worker_load(move |_| {
        reads2_cb.fetch_add(1, Ordering::SeqCst);
    });

    drop(guards.remove(0));
    let guard_wake_reads = reads2.swap(0, Ordering::SeqCst);
    assert!(
        woke2.0.load(Ordering::SeqCst) && turn2.as_mut().poll(&mut cx2) == Poll::Ready(Turn::Now),
        "dropping worker 0 guard must wake queued cost-50 ticket"
    );
    assert!(
        guard_wake_reads <= 8,
        "inline guard-drop wake on 64 unobservable workers scanned {guard_wake_reads} loads (expected <= 8)"
    );
    drop((_hook2, guards));

    let engine3 = counting_hosted(&spec);
    let tokens80 = [7_u32; 80];
    let tokens85 = [7_u32; 85];
    let seed = engine3
        .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
        .map(Placement::kept)
        .expect("staffs 64 unobservable workers");
    drop(seed);
    let ext: Vec<_> = list
        .iter()
        .map(|w| Placed::from(Arc::clone(w)).guard(None))
        .collect();
    engine3.sweep(tokio::time::Instant::now().into_std());
    let mut base3 = Vec::with_capacity(workers);
    for _ in 0..workers {
        base3.push(
            engine3
                .place(&PlaceRequest {
                    prompt: Prompt {
                        tokens: Some(&tokens80),
                        ..Prompt::NONE
                    },
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
                .expect("unsent cost-90 pick fills guarded worker to 100/100"),
        );
    }
    let Err(Unplaced::Held(t3)) = engine3.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens85),
            ..Prompt::NONE
        },
        ..request(-100, 0, None, WorkerLists::Single(members.lent()))
    }) else {
        panic!("cost-95 ticket must queue while all 64 guarded workers are full");
    };
    let mut turn3 = pin!(engine3.turn(t3));
    let (woke3, waker3) = recording_waker();
    let mut cx3 = Context::from_waker(&waker3);
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());
    let p_last = base3.pop().expect("64th unsent pick");
    drop(base3);
    let room3 = engine3
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    assert_eq!(room3.measure(0).room, 90.0);
    let wake_orders3 = engine3.ticket_wake();
    let _ = take_wake(&wake_orders3);

    let reads3 = Arc::new(AtomicUsize::new(0));
    let reads3_cb = Arc::clone(&reads3);
    let _hook3 = on_worker_load(move |_| {
        reads3_cb.fetch_add(1, Ordering::SeqCst);
    });
    drop(p_last);
    let queued_wake_reads = reads3.swap(0, Ordering::SeqCst);
    assert!(
        !woke3.0.load(Ordering::SeqCst) && turn3.as_mut().poll(&mut cx3).is_pending(),
        "cost-95 head must remain queued while every worker keeps a 10-unit guard"
    );
    assert!(
        queued_wake_reads <= 8,
        "inline release leaving cost-95 head queued on 64 guarded unobservable workers scanned {queued_wake_reads} loads (expected <= 8)"
    );
    drop((_hook3, ext));
    assert!(take_wake(&wake_orders3));
    engine3.wake_tickets(tokio::time::Instant::now().into_std());
    assert!(
        woke3.0.load(Ordering::SeqCst) && turn3.as_mut().poll(&mut cx3) == Poll::Ready(Turn::Now),
        "deferred wake_tickets must reconcile unobservable workers and wake cost-95 head"
    );
}

#[tokio::test(start_paused = true)]
async fn sized_queue_unobservable_live_guards_rejected_fit_causes_zero_reads() {
    use std::sync::atomic::AtomicUsize;

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 10.0 }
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
    let workers = 64_usize;
    let raw = pool(workers);
    let list: Arc<[Arc<dyn Worker>]> = raw
        .iter()
        .map(|w| smg_worker::test_support::without_runtime_state(Arc::clone(w)))
        .collect();
    let members = PublishedList::new(Arc::clone(&list));

    // Part A: uniform external guard per worker (10/100 -> room 90); cost-95 rejected fit must
    // prune at the root with 0 live worker reads on every call.
    let engine = counting_hosted(&spec);
    let seed = engine
        .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
        .map(Placement::kept)
        .expect("staffs 64 unobservable workers");
    drop(seed);
    let ext: Vec<_> = list
        .iter()
        .map(|w| Placed::from(Arc::clone(w)).guard(None))
        .collect();
    engine.sweep(tokio::time::Instant::now().into_std());
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    assert_eq!(room.measure(0).room, 90.0);

    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let _hook = on_worker_load(move |_| {
        reads_cb.fetch_add(1, Ordering::SeqCst);
    });

    assert_eq!(room.measure(0).room, 90.0);
    assert_eq!(
        reads.swap(0, Ordering::SeqCst),
        0,
        "clean measure on 64 unobservable workers with external guards must read 0 loads"
    );
    let ask95 = Part {
        tokens: 85,
        uncached: 0,
        output: 0,
    };
    assert!(!room.fits(ask95, FIRST));
    let first_ext_reads = reads.swap(0, Ordering::SeqCst);
    assert_eq!(
        first_ext_reads, 0,
        "cost-95 rejected fit on 64 unobservable workers with 1 external guard each scanned {first_ext_reads} loads (expected 0)"
    );
    assert!(!room.fits(ask95, FIRST));
    let second_ext_reads = reads.swap(0, Ordering::SeqCst);
    assert_eq!(
        second_ext_reads, 0,
        "repeated cost-95 rejected fit scanned {second_ext_reads} loads (expected 0)"
    );
    drop((_hook, ext));

    // Part B: uniform placed_guard per worker (50 tokens + 1 guard = 60/100 -> room 40);
    // cost-45 rejected fit must prune at the root with 0 live worker reads.
    let engine2 = counting_hosted(&spec);
    let tokens50 = [7_u32; 50];
    let mut guards = Vec::with_capacity(workers);
    for _ in 0..workers {
        let p = engine2
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&tokens50),
                    ..Prompt::NONE
                },
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
            .expect("base 60/100 fits");
        guards.push(placed_guard(p));
    }
    let room2 = engine2
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    assert_eq!(room2.measure(0).room, 40.0);

    let reads2 = Arc::new(AtomicUsize::new(0));
    let reads2_cb = Arc::clone(&reads2);
    let _hook2 = on_worker_load(move |_| {
        reads2_cb.fetch_add(1, Ordering::SeqCst);
    });
    assert!(!room2.fits(
        Part {
            tokens: 35,
            uncached: 0,
            output: 0,
        },
        FIRST
    ));
    let guard_reads = reads2.swap(0, Ordering::SeqCst);
    assert_eq!(
        guard_reads, 0,
        "cost-45 rejected fit on 64 unobservable workers with placed guards scanned {guard_reads} loads (expected 0)"
    );
    drop((_hook2, guards));
}

#[tokio::test(start_paused = true)]
async fn sized_queue_unobservable_inline_wake_wakes_first_fit_follower_with_unsent_pick() {
    let raw = pool(2);
    let unobs = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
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

    // Fill worker 1 with 10 external guards while staffing worker 0 to 100/100, then replace 2
    // external guards on worker 1 with an unsent cost-20 pick so both workers sit at 100/100.
    let mut ext: Vec<_> = (0..10)
        .map(|_| Placed::from(Arc::clone(&unobs)).guard(None))
        .collect();
    let p0a = place(&tokens70, None).expect("worker 0 at 80/100");
    let p0b = place(&tokens10, None).expect("worker 0 at 100/100");
    ext.truncate(8);
    engine.sweep(tokio::time::Instant::now().into_std());
    let p1 = place(&tokens10, None).expect("unsent cost-20 pick fills worker 1 to 100/100");
    assert_eq!(p1.worker.url(), unobs.url());

    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");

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

    // Drop 2 external guards on worker 1 and sweep so worker 1 sits at 80/100 (unsent cost-20
    // pick + 6 external guards, room 20).
    ext.truncate(6);
    engine.sweep(tokio::time::Instant::now().into_std());
    assert_eq!(room.measure(0).room, 20.0);

    let wake_orders = engine.ticket_wake();
    let _ = take_wake(&wake_orders);
    ext.clear();
    drop(p0b);
    assert!(
        take_wake(&wake_orders),
        "inline wake must schedule off-path unobservable reconciliation"
    );
    engine.wake_tickets(tokio::time::Instant::now().into_std());
    assert!(
        !woke1.0.load(Ordering::SeqCst) && turn1.as_mut().poll(&mut cx1).is_pending(),
        "t1 (cost 85) still exceeds 80 room"
    );
    assert!(
        woke2.0.load(Ordering::SeqCst) && turn2.as_mut().poll(&mut cx2) == Poll::Ready(Turn::Now),
        "inline wake must wake cost-60 first-fit follower on unobservable worker 1's 80 room"
    );
    drop((
        place(&tokens50, Some(t2)).expect("t2 places on worker 1"),
        p0a,
        p1,
    ));
}

#[tokio::test(start_paused = true)]
async fn sized_queue_unobservable_inline_wake_does_not_let_followers_overtake_fitting_head() {
    let raw = pool(2);
    let unobs = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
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
    let tokens50 = [7_u32; 50];
    let tokens10 = [7_u32; 10];

    let mut ext: Vec<_> = (0..10)
        .map(|_| Placed::from(Arc::clone(&unobs)).guard(None))
        .collect();
    let p0a = place(&tokens70, None).expect("worker 0 at 80/100");
    let p0b = place(&tokens10, None).expect("worker 0 at 100/100");
    ext.truncate(8);
    engine.sweep(tokio::time::Instant::now().into_std());
    let p1 = place(&tokens10, None).expect("unsent cost-20 pick fills worker 1 to 100/100");
    assert_eq!(p1.worker.url(), unobs.url());

    let Err(Unplaced::Held(t1)) = place(&tokens50, None) else {
        panic!("t1 (cost 60) must queue while both workers are full");
    };
    let Err(Unplaced::Held(t2)) = place(&tokens10, None) else {
        panic!("t2 (cost 20) must queue behind t1");
    };
    let Err(Unplaced::Held(t3)) = place(&tokens10, None) else {
        panic!("t3 (cost 20) must queue behind t2");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut turn2 = pin!(engine.turn(t2));
    let mut turn3 = pin!(engine.turn(t3));
    let (woke1, waker1) = recording_waker();
    let (woke2, waker2) = recording_waker();
    let (woke3, waker3) = recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    let mut cx2 = Context::from_waker(&waker2);
    let mut cx3 = Context::from_waker(&waker3);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());

    ext.truncate(7);
    engine.sweep(tokio::time::Instant::now().into_std());
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    assert_eq!(room.measure(0).room, 10.0);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());

    let wake_orders = engine.ticket_wake();
    let _ = take_wake(&wake_orders);
    ext.clear();
    drop(p0b);
    assert!(
        !woke2.0.load(Ordering::SeqCst) && !woke3.0.load(Ordering::SeqCst),
        "younger cost-20 followers must not overtake cost-60 head before unobservable reconciliation"
    );
    assert!(
        take_wake(&wake_orders),
        "inline wake must defer unobservable sized order to wake_tickets"
    );
    engine.wake_tickets(tokio::time::Instant::now().into_std());
    assert!(
        woke1.0.load(Ordering::SeqCst) && turn1.as_mut().poll(&mut cx1) == Poll::Ready(Turn::Now),
        "cost-60 head must reconcile unobservable worker 1's 80 room and win before followers"
    );
    assert!(
        woke2.0.load(Ordering::SeqCst) && turn2.as_mut().poll(&mut cx2) == Poll::Ready(Turn::Now),
        "first cost-20 follower must take the second open turn on worker 0"
    );
    assert!(
        !woke3.0.load(Ordering::SeqCst) && turn3.as_mut().poll(&mut cx3).is_pending(),
        "second cost-20 follower must stay queued once cost-60 head and first follower hold both turns"
    );
    drop((
        place(&tokens50, Some(t1)).expect("t1 places on worker 1"),
        place(&tokens10, Some(t2)).expect("t2 places on worker 0"),
        p0a,
        p1,
    ));
}

fn assert_unobservable_inline_wake_defers_before_overtake(
    queues: Value,
    priority: i32,
    label: &str,
) {
    let raw = pool(2);
    let unobs = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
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
    let spec = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = counting_hosted(&spec);
    let place = |tokens: &[u32], ticket: Option<Ticket>| {
        engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(tokens),
                    ..Prompt::NONE
                },
                ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };

    let tokens70 = [7_u32; 70];
    let tokens50 = [7_u32; 50];
    let tokens10 = [7_u32; 10];

    let mut ext: Vec<_> = (0..10)
        .map(|_| Placed::from(Arc::clone(&unobs)).guard(None))
        .collect();
    let p0a = place(&tokens70, None).expect("worker 0 at 80/100");
    let p0b = place(&tokens10, None).expect("worker 0 at 100/100");
    ext.truncate(8);
    engine.sweep(tokio::time::Instant::now().into_std());
    let p1 = place(&tokens10, None).expect("unsent cost-20 pick fills worker 1 to 100/100");
    assert_eq!(p1.worker.url(), unobs.url());

    let Err(Unplaced::Held(t1)) = place(&tokens50, None) else {
        panic!("{label}: t1 (cost 60) must queue while both workers are full");
    };
    let Err(Unplaced::Held(t2)) = place(&tokens10, None) else {
        panic!("{label}: t2 (cost 20) must queue behind t1");
    };
    let Err(Unplaced::Held(t3)) = place(&tokens10, None) else {
        panic!("{label}: t3 (cost 20) must queue behind t2");
    };
    let mut turn1 = pin!(engine.turn(t1));
    let mut turn2 = pin!(engine.turn(t2));
    let mut turn3 = pin!(engine.turn(t3));
    let (woke1, waker1) = recording_waker();
    let (woke2, waker2) = recording_waker();
    let (woke3, waker3) = recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    let mut cx2 = Context::from_waker(&waker2);
    let mut cx3 = Context::from_waker(&waker3);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());

    ext.truncate(7);
    engine.sweep(tokio::time::Instant::now().into_std());
    let room = engine
        .document
        .load()
        .room("batch", MODEL, FIRST)
        .expect("sized pool room");
    assert_eq!(room.measure(0).room, 10.0);
    assert!(turn1.as_mut().poll(&mut cx1).is_pending());
    assert!(turn2.as_mut().poll(&mut cx2).is_pending());
    assert!(turn3.as_mut().poll(&mut cx3).is_pending());

    let wake_orders = engine.ticket_wake();
    let _ = take_wake(&wake_orders);
    ext.clear();
    drop(p0b);
    assert!(
        !woke1.0.load(Ordering::SeqCst)
            && !woke2.0.load(Ordering::SeqCst)
            && !woke3.0.load(Ordering::SeqCst),
        "{label}: no follower may overtake fitting head before wake_tickets"
    );
    assert!(
        take_wake(&wake_orders),
        "{label}: inline wake must defer unobservable sized order to wake_tickets"
    );
    engine.wake_tickets(tokio::time::Instant::now().into_std());
    assert!(
        woke1.0.load(Ordering::SeqCst) && turn1.as_mut().poll(&mut cx1) == Poll::Ready(Turn::Now),
        "{label}: cost-60 head must win after wake_tickets reconciles unobservable worker 1"
    );
    assert!(
        woke2.0.load(Ordering::SeqCst) && turn2.as_mut().poll(&mut cx2) == Poll::Ready(Turn::Now),
        "{label}: first cost-20 follower must take second open turn on worker 0"
    );
    assert!(
        !woke3.0.load(Ordering::SeqCst) && turn3.as_mut().poll(&mut cx3).is_pending(),
        "{label}: second cost-20 follower must stay queued"
    );
    drop((
        place(&tokens50, Some(t1)).expect("t1 places on worker 1"),
        place(&tokens10, Some(t2)).expect("t2 places on worker 0"),
        p0a,
        p1,
    ));
}

#[tokio::test(start_paused = true)]
async fn sized_queue_unobservable_inline_wake_best_fit_defers_before_overtake() {
    let queues = json!([{
        "priority": -1,
        "size": 8,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
        "order": "best-fit",
    }]);
    assert_unobservable_inline_wake_defers_before_overtake(queues, -100, "best-fit");
}

#[tokio::test(start_paused = true)]
async fn sized_queue_unobservable_inline_wake_mixed_first_fit_and_best_fit_defers_before_overtake()
{
    let queues = json!([
        {
            "priority": -10,
            "size": 8,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": "first-fit",
        },
        {
            "priority": -100,
            "size": 8,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": "best-fit",
        }
    ]);
    assert_unobservable_inline_wake_defers_before_overtake(queues, -10, "mixed first-fit+best-fit");
}

#[tokio::test(start_paused = true)]
async fn sized_queue_best_fit_unobservable_sweep_only_host_wakes_head_promptly() {
    let raw = pool(1);
    let unobs = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&unobs)]);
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
        "timeout_ms": 100,
        "starvation_threshold_ms": 99,
        "order": "best-fit",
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

    let tokens90 = [7_u32; 90];
    let tokens70 = [7_u32; 70];
    let tokens10 = [7_u32; 10];

    for off_runtime in [false, true] {
        let p0 = place(&tokens90, None).expect("fills unobservable worker to 100/100");
        let Err(Unplaced::Held(t1)) = place(&tokens70, None) else {
            panic!("t1 (cost 80) must queue behind full worker");
        };
        let Err(Unplaced::Held(t2)) = place(&tokens10, None) else {
            panic!("t2 (cost 20) must queue behind t1");
        };
        let mut turn1 = pin!(engine.turn(t1));
        let mut turn2 = pin!(engine.turn(t2));
        let (_woke1, waker1) = recording_waker();
        let (_woke2, waker2) = recording_waker();
        let mut cx1 = Context::from_waker(&waker1);
        let mut cx2 = Context::from_waker(&waker2);
        assert!(turn1.as_mut().poll(&mut cx1).is_pending());
        assert!(turn2.as_mut().poll(&mut cx2).is_pending());
        tokio::time::sleep(Duration::from_millis(10)).await;
        if off_runtime {
            thread::spawn(move || drop(p0))
                .join()
                .expect("off-runtime release thread");
        } else {
            drop(p0);
        }
        let got1 = tokio::time::timeout(Duration::from_millis(50), &mut turn1)
            .await
            .unwrap_or_else(|_| {
                panic!("off_runtime={off_runtime}: 100ms best-fit head timed out waiting for sweep")
            });
        assert_eq!(
            got1,
            Turn::Now,
            "off_runtime={off_runtime}: best-fit head must wake promptly without InProcess::run"
        );
        let p1 = place(&tokens70, Some(t1)).expect("t1 places using 80/100");
        let got2 = tokio::time::timeout(Duration::from_millis(50), &mut turn2)
            .await
            .unwrap_or_else(|_| {
                panic!("off_runtime={off_runtime}: best-fit follower timed out waiting for sweep")
            });
        assert_eq!(
            got2,
            Turn::Now,
            "off_runtime={off_runtime}: cost-20 follower must wake promptly into remaining 20 room"
        );
        let p2 = place(&tokens10, Some(t2)).expect("t2 places using remaining 20/100");
        drop((p1, p2));
    }
}

#[tokio::test(start_paused = true)]
async fn sized_queue_turn_blocked_wake_tickets_drains_dirty_unobservable_leaves_off_path() {
    use std::sync::atomic::AtomicUsize;

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "sent.tokens", "multiplier": 1.0 },
                { "name": AdmissionLoadLimit::IN_FLIGHT, "multiplier": 10.0 }
            ]
        }]
    });
    let queues = json!([{
        "priority": -1,
        "size": 64,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
        "order": "first-fit",
    }]);
    let spec = queued(holding(stock("round_robin"), 1, load_limits, 64), queues);
    let workers = 64_usize;
    let raw = pool(workers);
    let list: Arc<[Arc<dyn Worker>]> = raw
        .iter()
        .map(|w| smg_worker::test_support::without_runtime_state(Arc::clone(w)))
        .collect();
    let members = PublishedList::new(Arc::clone(&list));
    let tokens90 = [7_u32; 90];
    let tokens40 = [7_u32; 40];

    let engine = counting_hosted(&spec);
    let mut base = Vec::with_capacity(workers);
    for _ in 0..workers {
        base.push(
            engine
                .place(&PlaceRequest {
                    prompt: Prompt {
                        tokens: Some(&tokens90),
                        ..Prompt::NONE
                    },
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
                .expect("base 100/100 fills worker"),
        );
    }
    let mut held = Vec::with_capacity(workers);
    for _ in 0..workers {
        let Err(Unplaced::Held(t)) = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens40),
                ..Prompt::NONE
            },
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        }) else {
            panic!("cost-50 ticket must queue while all 64 workers are full");
        };
        held.push(t);
    }
    let last = held.pop().expect("64th queued ticket");
    let mut turn_last = pin!(engine.turn(last));
    let (woke_last, waker_last) = recording_waker();
    let mut cx_last = Context::from_waker(&waker_last);
    assert!(turn_last.as_mut().poll(&mut cx_last).is_pending());

    let wake_orders = engine.ticket_wake();
    let _ = take_wake(&wake_orders);
    drop(base.drain(..workers - 1));
    assert!(
        take_wake(&wake_orders),
        "turn-blocked 64th ticket must defer order to wake_tickets"
    );
    engine.wake_tickets(tokio::time::Instant::now().into_std());
    assert!(
        !woke_last.0.load(Ordering::SeqCst) && turn_last.as_mut().poll(&mut cx_last).is_pending(),
        "64th ticket stays waiting while 63 turns remain unredeemed"
    );

    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let _hook = on_worker_load(move |_| {
        reads_cb.fetch_add(1, Ordering::SeqCst);
    });
    drop(base.pop().expect("64th pick"));
    let inline_reads = reads.swap(0, Ordering::SeqCst);
    assert!(
        woke_last.0.load(Ordering::SeqCst)
            && turn_last.as_mut().poll(&mut cx_last) == Poll::Ready(Turn::Now),
        "64th release must wake 64th queued ticket"
    );
    assert!(
        inline_reads <= 8,
        "inline release after turn-blocked wake_tickets scanned {inline_reads} loads (expected <= 8)"
    );
    drop(_hook);
    for t in held {
        engine.give_up(t, ReleaseReason::ClientGone);
    }
}
