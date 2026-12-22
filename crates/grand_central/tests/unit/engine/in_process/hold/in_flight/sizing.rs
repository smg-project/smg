use super::*;
use crate::{
    document::spec::AdmissionLoadLimit,
    engine::framework::admission::{sizing::tests as sizing_tests, Part},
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
    assert_eq!(
        pruned_measure, 1,
        "branch-and-bound measure on 64 unobservable workers scanned {pruned_measure} loads (expected 1)"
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
