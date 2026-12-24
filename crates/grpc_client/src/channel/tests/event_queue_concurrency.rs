use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Barrier, Mutex,
    },
    time::Duration,
};

use smg_worker::worker::{EngineDial, TransportState};

use super::{super::TransportNotice, *};

type LiveCell = Arc<Mutex<Option<(Channel, Arc<End>)>>>;

/// Thread `PRRT_kwDOQarUxs7ItAun`: interleaved 10 own + 15 foreign + 10 own + 15 foreign
/// failures must keep FIFO origin order so a panic on failure #26 (the 1st of the second own
/// burst) resumes on the drainer, while a panic on failure #36 (the 1st of the second foreign
/// burst) is logged instead of unwinding the drainer.
#[test]
fn compaction_preserves_fifo_origin_order_for_interleaved_panics() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("rt");
    rt.block_on(async {
        let peer = OkPeer::start("127.0.0.1:0").await;
        for (panic_at, expect_unwind) in [(26_usize, true), (36_usize, false)] {
            let cell: LiveCell = Arc::new(Mutex::new(None));
            let (p1_tx, p1_rx) = mpsc::channel::<()>();
            let (p2_tx, p2_rx) = mpsc::channel::<()>();
            let (p3_tx, p3_rx) = mpsc::channel::<()>();
            let (rel_tx, rel_rx) = mpsc::channel::<()>();
            let p2_rx = Arc::new(Mutex::new(p2_rx));
            let rel_rx = Arc::new(Mutex::new(rel_rx));
            let count = Arc::new(AtomicUsize::new(0));
            let dial = EngineDial::default().with_transport_hook(Some(Arc::new({
                let cell = Arc::clone(&cell);
                let count = Arc::clone(&count);
                let p2_rx = Arc::clone(&p2_rx);
                let rel_rx = Arc::clone(&rel_rx);
                move |_| {
                    let idx = count.fetch_add(1, Ordering::AcqRel);
                    if idx == 0 {
                        let ch = cell.lock().expect("cell").as_ref().expect("ch").0.clone();
                        for _ in 0..10 {
                            ch.shared.notify(TransportNotice::DialFailed);
                        }
                        let _ = p1_tx.send(());
                        let _ = p2_rx
                            .lock()
                            .expect("p2")
                            .recv_timeout(Duration::from_secs(5));
                        for _ in 0..10 {
                            ch.shared.notify(TransportNotice::DialFailed);
                        }
                        let _ = p3_tx.send(());
                        let _ = rel_rx
                            .lock()
                            .expect("rel")
                            .recv_timeout(Duration::from_secs(5));
                    }
                    assert!(idx != panic_at, "simulated panic at failure #{panic_at}");
                }
            })));
            let ch = super::super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial)
                .await
                .expect("connect");
            let end = Arc::clone(&ch.shared.live().expect("live").end);
            *cell.lock().expect("cell") = Some((ch.clone(), Arc::clone(&end)));

            let s1 = Arc::clone(&ch.shared);
            let e1 = Arc::clone(&end);
            let t1 = std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    s1.notify(TransportNotice::ConnectionConfirmed { end: &e1, epoch: 0 });
                }))
            });
            p1_rx.recv_timeout(Duration::from_secs(5)).expect("phase 1");

            let s2 = Arc::clone(&ch.shared);
            let t2 = std::thread::spawn(move || {
                for _ in 0..15 {
                    s2.notify(TransportNotice::DialFailed);
                }
            });
            t2.join().expect("t2");
            drop(p2_tx);
            p3_rx.recv_timeout(Duration::from_secs(5)).expect("phase 3");

            let s3 = Arc::clone(&ch.shared);
            let t3 = std::thread::spawn(move || {
                for _ in 0..15 {
                    s3.notify(TransportNotice::DialFailed);
                }
            });
            t3.join().expect("t3");
            assert_eq!(
                ch.shared.events.lock().expect("events").entries.len(),
                4,
                "4 interleaved origin bursts must stay in 4 FIFO entries, not merged out of order"
            );

            drop(rel_tx);
            let res = t1.join().expect("t1 joined");
            assert_eq!(
                res.is_err(),
                expect_unwind,
                "panic_at={panic_at}: expected unwind={expect_unwind}"
            );
            assert_eq!(count.load(Ordering::Acquire), 51);
            *cell.lock().expect("cell") = None;
            drop(ch);
        }
        peer.stop().await;
    });
}

/// Thread `PRRT_kwDOQarUxs7ItAuu`: dropping a caught panic payload whose own `Drop` panics must
/// not abort `drain_events`, drop remaining coalesced counts, or strand later queued notices.
#[test]
fn panicking_payload_destructor_does_not_abort_drain_or_strand_events() {
    struct PanicOnDrop {
        drops: Arc<AtomicUsize>,
        depth: usize,
    }
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::AcqRel);
            if self.depth > 0 {
                std::panic::panic_any(Self {
                    drops: Arc::clone(&self.drops),
                    depth: self.depth - 1,
                });
            }
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("rt");
    rt.block_on(async {
        let peer = OkPeer::start("127.0.0.1:0").await;

        // Case A: foreign coalesced Failed(count=2) + trailing Connected; 1st foreign Failed
        // panics with a payload whose Drop panics (6 deep -> exercises bounded loop + forget).
        let drops_a = Arc::new(AtomicUsize::new(0));
        let (in_tx, in_rx) = mpsc::channel::<()>();
        let (rel_tx, rel_rx) = mpsc::channel::<()>();
        let rel_rx = Arc::new(Mutex::new(rel_rx));
        let events_a = Arc::new(Mutex::new(Vec::<TransportState>::new()));
        let dial_a = EngineDial::default().with_transport_hook(Some(Arc::new({
            let drops = Arc::clone(&drops_a);
            let events = Arc::clone(&events_a);
            let rel_rx = Arc::clone(&rel_rx);
            move |state| {
                let mut log = events.lock().expect("events");
                let idx = log.len();
                log.push(state);
                drop(log);
                if idx == 0 {
                    let _ = in_tx.send(());
                    let _ = rel_rx
                        .lock()
                        .expect("rel")
                        .recv_timeout(Duration::from_secs(5));
                }
                if idx == 1 {
                    std::panic::panic_any(PanicOnDrop {
                        drops: Arc::clone(&drops),
                        depth: 6,
                    });
                }
            }
        })));
        let ch_a = super::super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial_a)
            .await
            .expect("connect A");
        let end_a = Arc::clone(&ch_a.shared.live().expect("live A").end);

        let s1 = Arc::clone(&ch_a.shared);
        let e1 = Arc::clone(&end_a);
        let t1 = std::thread::spawn(move || {
            s1.notify(TransportNotice::ConnectionConfirmed { end: &e1, epoch: 0 });
        });
        in_rx.recv_timeout(Duration::from_secs(5)).expect("t1 in");

        let s2 = Arc::clone(&ch_a.shared);
        let e2 = Arc::clone(&end_a);
        let t2 = std::thread::spawn(move || {
            s2.notify(TransportNotice::DialFailed);
            s2.notify(TransportNotice::DialFailed);
            s2.notify(TransportNotice::ConnectionConfirmed { end: &e2, epoch: 4 });
        });
        t2.join().expect("t2");

        drop(rel_tx);
        t1.join()
            .expect("foreign PanicOnDrop must not unwind drainer");
        assert_eq!(
            *events_a.lock().expect("events_a"),
            [
                TransportState::Connected,
                TransportState::Failed,
                TransportState::Failed,
                TransportState::Connected,
            ],
            "remaining coalesced Failed and trailing Connected must not be stranded"
        );
        assert!(
            drops_a.load(Ordering::Acquire) >= 1,
            "release_panic_payload must actually attempt to drop the discarded payload"
        );
        assert!(ch_a
            .shared
            .events
            .lock()
            .expect("events")
            .entries
            .is_empty());
        drop(ch_a);

        // Case B: drainer's 2nd own panic carries a PanicOnDrop payload (discarded because
        // `own_panic` already holds the 1st own panic) while a trailing Connected is queued.
        let drops_b = Arc::new(AtomicUsize::new(0));
        let cell_b: LiveCell = Arc::new(Mutex::new(None));
        let events_b = Arc::new(Mutex::new(Vec::<TransportState>::new()));
        let dial_b = EngineDial::default().with_transport_hook(Some(Arc::new({
            let drops = Arc::clone(&drops_b);
            let cell = Arc::clone(&cell_b);
            let events = Arc::clone(&events_b);
            move |state| {
                let mut log = events.lock().expect("events");
                let idx = log.len();
                log.push(state);
                drop(log);
                if idx == 0 {
                    let (ch, end) = cell.lock().expect("cell").as_ref().expect("ch").clone();
                    ch.shared.notify(TransportNotice::DialFailed);
                    ch.shared.notify(TransportNotice::DialFailed);
                    ch.shared.notify(TransportNotice::ConnectionConfirmed {
                        end: &end,
                        epoch: 4,
                    });
                }
                assert!(idx != 1, "first own panic");
                if idx == 2 {
                    std::panic::panic_any(PanicOnDrop {
                        drops: Arc::clone(&drops),
                        depth: 2,
                    });
                }
            }
        })));
        let ch_b = super::super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial_b)
            .await
            .expect("connect B");
        let end_b = Arc::clone(&ch_b.shared.live().expect("live B").end);
        *cell_b.lock().expect("cell") = Some((ch_b.clone(), Arc::clone(&end_b)));

        let own = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ch_b.shared.notify(TransportNotice::ConnectionConfirmed {
                end: &end_b,
                epoch: 0,
            });
        }));
        assert!(own.is_err(), "first own panic must still be resumed");
        assert_eq!(
            *events_b.lock().expect("events_b"),
            [
                TransportState::Connected,
                TransportState::Failed,
                TransportState::Failed,
                TransportState::Connected,
            ],
            "discarding second own PanicOnDrop must not strand trailing Connected"
        );
        assert!(drops_b.load(Ordering::Acquire) >= 1);
        *cell_b.lock().expect("cell") = None;
        drop(ch_b);
        peer.stop().await;
    });
}

/// Thread `PRRT_kwDOQarUxs7ItAuq`: real-OS-thread stress test (4 threads, 100,000 enqueues total)
/// proving every accepted notice is delivered exactly once, two drainers never run concurrently,
/// and the queue ends empty with `drainer == None`.
#[test]
fn drainer_election_delivers_100k_enqueues_exactly_once_with_mutual_exclusion() {
    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let delivered = Arc::new(AtomicUsize::new(0));
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new({
        let active = Arc::clone(&active);
        let max_active = Arc::clone(&max_active);
        let delivered = Arc::clone(&delivered);
        move |_| {
            let now = active.fetch_add(1, Ordering::AcqRel) + 1;
            max_active.fetch_max(now, Ordering::AcqRel);
            delivered.fetch_add(1, Ordering::AcqRel);
            active.fetch_sub(1, Ordering::AcqRel);
        }
    })));
    let ch = Channel::unconnected_with("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT, &dial)
        .expect("channel");

    let threads = 4_usize;
    let per_thread = 25_000_usize;
    let start = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let shared = Arc::clone(&ch.shared);
        let start = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            start.wait();
            for _ in 0..per_thread {
                shared.notify(TransportNotice::DialFailed);
            }
        }));
    }
    for handle in handles {
        handle.join().expect("worker finished");
    }

    assert_eq!(
        delivered.load(Ordering::Acquire),
        threads * per_thread,
        "every accepted notice must be delivered exactly once"
    );
    assert_eq!(
        max_active.load(Ordering::Acquire),
        1,
        "two drainers must never run concurrently"
    );
    let queue = ch.shared.events.lock().expect("events");
    assert!(queue.entries.is_empty());
    assert!(queue.drainer.is_none());
}

/// Thread `PRRT_kwDOQarUxs7ItAuq` (Race B): 4 real OS threads racing `notify` across 300 rounds
/// with a panicking hook; whichever thread wins election MUST observe its own panic (never become
/// drainer with `origin == None` and swallow its own panic).
#[test]
fn drainer_election_handoff_never_suppresses_elected_drainers_own_panic() {
    let delivered = Arc::new(AtomicUsize::new(0));
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new({
        let delivered = Arc::clone(&delivered);
        move |_| {
            delivered.fetch_add(1, Ordering::AcqRel);
            panic!("every hook panics");
        }
    })));
    let ch = Channel::unconnected_with("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT, &dial)
        .expect("channel");

    let threads = 4_usize;
    let rounds = 300_usize;
    let barrier = Arc::new(Barrier::new(threads));
    let round_panics = Arc::new(AtomicUsize::new(0));
    for _ in 0..rounds {
        round_panics.store(0, Ordering::Release);
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let shared = Arc::clone(&ch.shared);
            let barrier = Arc::clone(&barrier);
            let round_panics = Arc::clone(&round_panics);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    shared.notify(TransportNotice::DialFailed);
                }));
                if res.is_err() {
                    round_panics.fetch_add(1, Ordering::AcqRel);
                }
            }));
        }
        for handle in handles {
            handle.join().expect("thread finished");
        }
        // At least 1 thread was elected drainer in this round and MUST have resumed its own panic.
        assert!(
            round_panics.load(Ordering::Acquire) >= 1,
            "an elected drainer swallowed its own panic due to non-atomic election"
        );
    }
    assert_eq!(delivered.load(Ordering::Acquire), threads * rounds);
    let queue = ch.shared.events.lock().expect("events");
    assert!(queue.entries.is_empty());
    assert!(queue.drainer.is_none());
}

/// Exhaustive state-space interleaving model of the single-lock atomic election protocol across
/// 3 concurrent threads (every thread enqueues and drains until empty): verifies mutual exclusion,
/// exact delivery count, zero lost wakeups, and exact origin ownership in every reachable state.
#[test]
fn drainer_election_exhaustive_interleaving_model() {
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum Pc {
        BeforeEnqueue,
        Draining,
        InHook { own: bool },
        Done,
    }
    #[derive(Clone, PartialEq, Eq, Hash)]
    struct State {
        pcs: [Pc; 3],
        drainer: Option<usize>,
        /// Queued entries as `(origin_is_drainer_id: Option<usize>, count)`.
        queue: Vec<(Option<usize>, u8)>,
        delivered: u8,
    }

    let init = State {
        pcs: [Pc::BeforeEnqueue; 3],
        drainer: None,
        queue: Vec::new(),
        delivered: 0,
    };
    let mut visited = HashSet::new();
    let mut stack = vec![init];
    let mut terminal_states = 0_usize;

    while let Some(state) = stack.pop() {
        if !visited.insert(state.clone()) {
            continue;
        }
        // Invariant 1: at most one thread is ever draining or in the hook.
        let active_drainers = state
            .pcs
            .iter()
            .filter(|pc| matches!(pc, Pc::Draining | Pc::InHook { .. }))
            .count();
        assert!(active_drainers <= 1, "two drainers active simultaneously");
        assert_eq!(active_drainers == 1, state.drainer.is_some());

        // Invariant 2: queue never exceeds 2 entries (1 own + 1 foreign) when each thread pushes once.
        assert!(state.queue.len() <= 2);

        if state.pcs.iter().all(|&pc| pc == Pc::Done) {
            // Terminal invariants: empty queue, no drainer, all 3 enqueues delivered exactly once.
            assert!(
                state.queue.is_empty(),
                "lost wakeup: queue non-empty at exit"
            );
            assert!(state.drainer.is_none(), "drainer leaked at exit");
            assert_eq!(state.delivered, 3, "exact delivery violated");
            terminal_states += 1;
            continue;
        }

        for tid in 0..3 {
            match state.pcs[tid] {
                Pc::BeforeEnqueue => {
                    // Atomic enqueue + election under `events`.
                    let mut next = state.clone();
                    let elected = next.drainer.is_none();
                    if elected {
                        next.drainer = Some(tid);
                    }
                    let origin = (next.drainer == Some(tid)).then_some(tid);
                    if elected {
                        assert_eq!(origin, Some(tid), "elected drainer must own its event");
                    } else {
                        assert_eq!(origin, None, "foreign pusher must get None origin");
                    }
                    if let Some(last) = next.queue.last_mut().filter(|(o, _)| *o == origin) {
                        last.1 += 1;
                    } else {
                        next.queue.push((origin, 1));
                    }
                    next.pcs[tid] = if elected { Pc::Draining } else { Pc::Done };
                    stack.push(next);
                }
                Pc::Draining => {
                    // Atomic pop + final-empty clear under `events`.
                    let mut next = state.clone();
                    if let Some((origin, count)) = next.queue.first_mut() {
                        let own = *origin == Some(tid);
                        *count -= 1;
                        if *count == 0 {
                            next.queue.remove(0);
                        }
                        next.pcs[tid] = Pc::InHook { own };
                    } else {
                        next.drainer = None;
                        next.pcs[tid] = Pc::Done;
                    }
                    stack.push(next);
                }
                Pc::InHook { own: _ } => {
                    let mut next = state.clone();
                    next.delivered += 1;
                    next.pcs[tid] = Pc::Draining;
                    stack.push(next);
                }
                Pc::Done => {}
            }
        }
    }
    assert!(visited.len() > 20);
    assert!(terminal_states > 0);
}

#[test]
fn clear_drainer_guard_clears_only_its_own_thread_id() {
    use super::super::{ClearDrainer, EventQueue};

    let events = Mutex::new(EventQueue::default());
    let me = std::thread::current().id();
    let other = std::thread::spawn(|| std::thread::current().id())
        .join()
        .expect("other thread id");
    assert_ne!(me, other);

    events.lock().expect("events").drainer = Some(me);
    drop(ClearDrainer {
        events: &events,
        owner: me,
    });
    assert!(
        events.lock().expect("events").drainer.is_none(),
        "ClearDrainer must clear drainer when owner matches"
    );

    events.lock().expect("events").drainer = Some(other);
    drop(ClearDrainer {
        events: &events,
        owner: me,
    });
    assert_eq!(
        events.lock().expect("events").drainer,
        Some(other),
        "ClearDrainer must not clear another drainer's ownership"
    );
}

#[test]
fn stalled_hook_compacts_1000_failures_from_four_foreign_threads_into_one_entry() {
    let (in_tx, in_rx) = mpsc::channel::<()>();
    let (rel_tx, rel_rx) = mpsc::channel::<()>();
    let rel_rx = Arc::new(Mutex::new(rel_rx));
    let delivered = Arc::new(AtomicUsize::new(0));
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new({
        let delivered = Arc::clone(&delivered);
        let rel_rx = Arc::clone(&rel_rx);
        move |_| {
            if delivered.fetch_add(1, Ordering::AcqRel) == 0 {
                let _ = in_tx.send(());
                let _ = rel_rx
                    .lock()
                    .expect("rel")
                    .recv_timeout(Duration::from_secs(5));
            }
        }
    })));
    let ch = Channel::unconnected_with("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT, &dial)
        .expect("channel");
    let s1 = Arc::clone(&ch.shared);
    let t1 = std::thread::spawn(move || s1.notify(TransportNotice::DialFailed));
    in_rx.recv_timeout(Duration::from_secs(5)).expect("t1 in");

    let start = Arc::new(Barrier::new(4));
    let mut foreign = Vec::new();
    for _ in 0..4 {
        let shared = Arc::clone(&ch.shared);
        let start = Arc::clone(&start);
        foreign.push(std::thread::spawn(move || {
            start.wait();
            for _ in 0..250 {
                shared.notify(TransportNotice::DialFailed);
            }
        }));
    }
    for h in foreign {
        h.join().expect("foreign finished");
    }
    assert_eq!(
        ch.shared.events.lock().expect("events").entries.len(),
        1,
        "all 4 foreign threads share origin=None under atomic election and compact to 1 entry"
    );
    drop(rel_tx);
    t1.join().expect("t1 joined");
    assert_eq!(delivered.load(Ordering::Acquire), 1001);
}
