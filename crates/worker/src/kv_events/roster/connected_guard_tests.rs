use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Barrier,
    },
    thread,
    time::Duration,
};

use arc_swap::ArcSwap;
use parking_lot::RwLock;

use super::EngineRoster;
use crate::{
    identity::basic::{ConnectionMode, Worker},
    test_support::{no_health_check, BasicWorkerBuilder},
};

fn rank_worker(base: &str, rank: usize, size: usize) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(base)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .dp_config(rank, size)
            .build(),
    )
}

#[test]
fn mark_connected_and_for_rank_connected_transition_flags_and_respect_closed_gates() {
    let w0 = rank_worker("grpc://e:9100", 0, 3);
    let w1 = rank_worker("grpc://e:9100", 1, 3);
    let w2 = rank_worker("grpc://e:9100", 2, 3);

    let g0 = Arc::new(RwLock::new(true));
    let g1 = Arc::new(RwLock::new(false));
    let g2 = Arc::new(RwLock::new(true));

    let c0 = Arc::new(AtomicBool::new(false));
    let c1 = Arc::new(AtomicBool::new(false));
    let c2 = Arc::new(AtomicBool::new(false));

    let roster = EngineRoster::from_entries([
        (&w0, None, Arc::clone(&g0), Arc::clone(&c0)),
        (&w1, None, Arc::clone(&g1), Arc::clone(&c1)),
        (&w2, None, Arc::clone(&g2), Arc::clone(&c2)),
    ]);

    let mut visited = 0usize;
    assert!(roster.for_rank(0, |_| {
        assert!(!c0.load(Ordering::SeqCst));
        visited += 1;
    }));
    assert_eq!(visited, 1);
    assert!(!c0.load(Ordering::SeqCst));

    assert!(roster.for_rank_connected(0, |_| {
        assert!(
            c0.load(Ordering::SeqCst),
            "connected must be set before visit executes"
        );
        visited += 1;
    }));
    assert_eq!(visited, 2);
    assert!(c0.load(Ordering::SeqCst));
    assert!(!c1.load(Ordering::SeqCst));
    assert!(!c2.load(Ordering::SeqCst));

    for _ in 0..8 {
        assert!(roster.for_rank_connected(0, |_| {
            assert!(c0.load(Ordering::SeqCst));
            visited += 1;
        }));
    }
    assert_eq!(visited, 10);

    assert!(!roster.for_rank_connected(1, |_| visited += 1));
    assert_eq!(visited, 10);
    assert!(!c1.load(Ordering::SeqCst));

    roster.mark_connected();
    assert!(c0.load(Ordering::SeqCst));
    assert!(c1.load(Ordering::SeqCst));
    assert!(c2.load(Ordering::SeqCst));

    roster.mark_connected();
    assert!(c0.load(Ordering::SeqCst));
    assert!(c1.load(Ordering::SeqCst));
    assert!(c2.load(Ordering::SeqCst));
}

#[test]
fn reconnect_with_fresh_flag_transitions_across_generations() {
    let w0 = rank_worker("grpc://e:9101", 0, 1);
    let g1 = Arc::new(RwLock::new(true));
    let c1 = Arc::new(AtomicBool::new(false));
    let slot = ArcSwap::from_pointee(EngineRoster::from_entries([(
        &w0,
        None,
        Arc::clone(&g1),
        Arc::clone(&c1),
    )]));

    assert!(!c1.load(Ordering::SeqCst));
    assert!(slot.load().for_rank_connected(0, |_| {}));
    assert!(c1.load(Ordering::SeqCst));

    *g1.write() = false;
    let g2 = Arc::new(RwLock::new(true));
    let c2 = Arc::new(AtomicBool::new(false));
    slot.store(Arc::new(EngineRoster::from_entries([(
        &w0,
        None,
        Arc::clone(&g2),
        Arc::clone(&c2),
    )])));
    assert!(c1.load(Ordering::SeqCst));
    assert!(!c2.load(Ordering::SeqCst));

    assert!(slot.load().for_rank_connected(0, |_| {
        assert!(c2.load(Ordering::SeqCst));
    }));
    assert!(c2.load(Ordering::SeqCst));

    *g2.write() = false;
    let g3 = Arc::new(RwLock::new(true));
    let c3 = Arc::new(AtomicBool::new(false));
    slot.store(Arc::new(EngineRoster::from_entries([(
        &w0,
        None,
        Arc::clone(&g3),
        Arc::clone(&c3),
    )])));
    assert!(!c3.load(Ordering::SeqCst));
    slot.load().mark_connected();
    assert!(c3.load(Ordering::SeqCst));
}

#[test]
fn concurrent_batch_delivery_and_disconnect_reconnect_preserve_connected_visibility() {
    const RANKS: usize = 4;
    const ROUNDS: usize = 400;

    let workers: Vec<Arc<dyn Worker>> = (0..RANKS)
        .map(|rank| rank_worker("grpc://e:9102", rank, RANKS))
        .collect();

    let make_generation = || {
        let gates: Vec<_> = (0..RANKS).map(|_| Arc::new(RwLock::new(true))).collect();
        let flags: Vec<_> = (0..RANKS)
            .map(|_| Arc::new(AtomicBool::new(false)))
            .collect();
        let roster =
            Arc::new(EngineRoster::from_entries(workers.iter().enumerate().map(
                |(i, w)| (w, None, Arc::clone(&gates[i]), Arc::clone(&flags[i])),
            )));
        (roster, gates, flags)
    };

    let (init_roster, mut active_gates, mut active_flags) = make_generation();
    let shared_roster = ArcSwap::new(init_roster);
    let witnesses: Vec<AtomicUsize> = (0..RANKS).map(|_| AtomicUsize::new(0)).collect();
    let stop = AtomicBool::new(false);
    let deliveries = AtomicUsize::new(0);
    let reconnects = AtomicUsize::new(0);
    let witnessed_connected = AtomicUsize::new(0);
    let (first_delivery_tx, first_delivery_rx) = mpsc::sync_channel::<()>(1);
    let start = Barrier::new(4);

    struct StopOnDrop<'a>(&'a AtomicBool);
    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    thread::scope(|scope| {
        for tid in 0..2usize {
            let shared_roster = &shared_roster;
            let witnesses = &witnesses;
            let stop = &stop;
            let deliveries = &deliveries;
            let first_delivery_tx = first_delivery_tx.clone();
            let start = &start;
            scope.spawn(move || {
                start.wait();
                let mut step = tid;
                while !stop.load(Ordering::Relaxed) {
                    let rank = step % RANKS;
                    let snap = shared_roster.load();
                    if snap.for_rank_connected(rank as i32, |_| {
                        witnesses[rank].fetch_add(1, Ordering::Release);
                    }) && deliveries.fetch_add(1, Ordering::Relaxed) == 0
                    {
                        let _ = first_delivery_tx.try_send(());
                    }
                    step = step.wrapping_add(1);
                }
            });
        }
        drop(first_delivery_tx);

        {
            let shared_roster = &shared_roster;
            let stop = &stop;
            let start = &start;
            scope.spawn(move || {
                start.wait();
                while !stop.load(Ordering::Relaxed) {
                    shared_roster.load().mark_connected();
                    thread::yield_now();
                }
            });
        }

        let _stop_on_exit = StopOnDrop(&stop);
        start.wait();
        let mut prev_witness = [0usize; RANKS];
        for round in 0..ROUNDS {
            if round == 0 {
                first_delivery_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("delivery thread must run at least once before closing initial gates");
            } else {
                thread::yield_now();
            }
            for gate in &active_gates {
                *gate.write() = false;
            }
            for rank in 0..RANKS {
                let now = witnesses[rank].load(Ordering::Acquire);
                let flag = active_flags[rank].load(Ordering::SeqCst);
                if now > prev_witness[rank] {
                    assert!(
                        flag,
                        "rank {rank} delivered {} batches on old membership without connected=true",
                        now - prev_witness[rank]
                    );
                    witnessed_connected.fetch_add(1, Ordering::Relaxed);
                }
                prev_witness[rank] = now;
            }
            let (next_roster, next_gates, next_flags) = make_generation();
            shared_roster.store(next_roster);
            active_gates = next_gates;
            active_flags = next_flags;
            reconnects.fetch_add(1, Ordering::Relaxed);
        }
    });

    assert_eq!(reconnects.load(Ordering::Relaxed), ROUNDS);
    assert!(
        deliveries.load(Ordering::Relaxed) > 0,
        "delivery threads must exercise for_rank_connected"
    );
    assert!(
        witnessed_connected.load(Ordering::Relaxed) > 0,
        "controller must observe post-delivery connected flags across disconnect boundaries"
    );
}
