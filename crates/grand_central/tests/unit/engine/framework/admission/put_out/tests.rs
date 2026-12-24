use std::{cell::Cell, sync::atomic::AtomicBool, task::Wake};

use super::*;
use crate::engine::framework::admission::BandTerms;

fn entry(lowest: i32, highest: i32) -> BandTerms {
    BandTerms {
        bands: (lowest, highest),
        ..BandTerms::default()
    }
}

fn list_reaching(reach: QueuePreemptible) -> Box<List> {
    let entries = BandEntries::of([entry(100, i32::MAX), entry(0, 99), entry(-100, -1)]);
    let entries = entries.putting_out([
        (true, QueuePreemptible::Never),
        (true, reach),
        (false, reach),
    ]);
    List::of(&entries, "model").expect("an entry states the right")
}

fn list() -> Box<List> {
    list_reaching(QueuePreemptible::BeforeFirstByte)
}

const PART: Part = Part {
    tokens: 10,
    uncached: 0,
    output: 0,
};

impl List {
    fn list(&self, part: Part, pools: u8, band: i32, carried: Carried) -> Option<Arc<Listed>> {
        self.list_as(
            (part, pools, band),
            [None, None],
            GuardOwner::default(),
            Mark::new(),
            Some(carried),
            |_| {},
        )
    }
}

#[derive(Default)]
struct Woken(AtomicBool);

impl Wake for Woken {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Relaxed);
    }
}

#[test]
fn entries_that_state_no_right_keep_no_list() {
    let entries = BandEntries::of([entry(100, i32::MAX), entry(0, 99)]);
    assert!(List::of(&entries, "model").is_none());
    let reach = QueuePreemptible::BeforeFirstByte;
    let entries = entries.putting_out([(false, reach), (false, reach)]);
    assert!(List::of(&entries, "model").is_none());
}

#[test]
fn a_queue_that_says_never_has_no_request_listed() {
    let list = list_reaching(QueuePreemptible::Never);
    for band in [99, 0, -1, -100] {
        assert!(!list.holds(band), "the band {band}");
        let listed = list.list(PART, 1, band, Carried::default());
        assert!(listed.is_none(), "the band {band}");
    }
    assert_eq!(list.held(), (0, 0));
    assert!(list.put_out(100, 150, |_| true).is_none());
}

#[test]
fn under_always_a_request_is_put_out_behind_its_first_byte_to_end() {
    let list = list_reaching(QueuePreemptible::Always);
    let sent = list.list(PART, 1, -50, Carried::default());
    let sent = sent.expect("listed");
    let first_byte = |chosen: &Listed| {
        assert!(list.first_byte(chosen), "the byte may go");
        true
    };
    let out = list.put_out_held(100, 150, |_| true, first_byte);
    assert!(out.is_none(), "the first byte won during the second look");
    assert!(list.first_byte(&sent), "told again, the same answer");
    assert_eq!(list.held(), (1, 1), "it stands listed behind the byte");
    let out = list.put_out(100, 150, |_| true).expect("put out");
    assert!(Arc::ptr_eq(&out, &sent));
    assert!(!sent.sent_none(), "a byte went: the request ends");
    assert!(list.first_byte(&sent), "the byte went ahead of the put-out");
    let waker = Waker::from(Arc::new(Woken::default()));
    assert!(sent
        .poll_put_out(&mut Context::from_waker(&waker))
        .is_ready());
    assert!(list.let_go(&sent), "its placement is still to end");
    assert!(list.ended(&sent), "the end hands the room on");
    assert!(!list.ended(&sent), "one room, once");
    assert!(!sent.sent_none(), "and it is put back at no later word");
    let unsent = list.list(PART, 1, -50, Carried::default());
    let unsent = unsent.expect("listed");
    assert!(list.put_out(100, 150, |_| true).is_some());
    assert!(unsent.sent_none());
    assert!(!list.first_byte(&unsent), "no byte may go");
    let ended = list.list(PART, 1, -50, Carried::default());
    let ended = ended.expect("listed");
    assert!(list.first_byte(&ended));
    assert!(!list.ended(&ended), "nobody put it out");
    assert!(list.put_out(100, 150, |_| true).is_none());
}

#[test]
fn a_host_that_commits_leaves_no_request_to_evict_even_under_always() {
    for streaming in [false, true] {
        let list = list_reaching(QueuePreemptible::Always);
        let placed = || list.list(PART, 1, 0, Carried::default()).expect("listed");
        let kept = placed();
        if streaming {
            assert!(list.first_byte(&kept));
        }
        // Commit after the arrival reads the mark, before it tries to take it.
        let out = list.put_out(100, 150, |_| {
            assert!(list.commit(&kept));
            true
        });
        assert!(out.is_none());
        assert_eq!(list.held(), (1, 0));
        assert!(list.commit(&kept));
        assert!(list.put_out(100, 150, |_| true).is_none());
        assert!(!list.let_go(&kept));
        assert!(!list.any_under(100), "the commit left the list once");

        let lost = placed();
        if streaming {
            assert!(list.first_byte(&lost));
        }
        assert!(list.put_out(100, 150, |_| true).is_some());
        assert!(!list.commit(&lost));
        assert!(list.ended(&lost));
        assert!(!list.commit(&lost), "the eviction still won after release");
    }
}

#[test]
fn a_request_that_sent_nothing_goes_ahead_of_one_that_sent_a_byte() {
    let list = list_reaching(QueuePreemptible::Always);
    let lower = list.list(PART, 1, -50, Carried::default());
    let lower = lower.expect("listed");
    assert!(list.first_byte(&lower));
    let newer_lower = list.list(PART, 1, -50, Carried::default());
    let newer_lower = newer_lower.expect("listed");
    assert!(list.first_byte(&newer_lower));
    let higher = list.list(PART, 1, 50, Carried::default());
    let higher = higher.expect("listed");
    for expected in [&higher, &newer_lower, &lower] {
        let out = list.put_out(100, 150, |_| true).expect("put out");
        assert!(Arc::ptr_eq(&out, expected), "the band {}", out.band);
    }
    assert!(list.put_out(100, 150, |_| true).is_none());
}

#[test]
fn a_band_is_listed_under_an_entry_with_the_right_alone() {
    let list = list();
    assert!(list.list(PART, 1, 100, Carried::default()).is_none());
    assert!(list.list(PART, 1, i32::MAX, Carried::default()).is_none());
    let middle = list.list(PART, 1, 99, Carried::default());
    assert_eq!(middle.map(|listed| listed.band), Some(99));
    assert!(list.list(PART, 1, -500, Carried::default()).is_none());
    assert_eq!(list.held(), (1, 1));
}

#[test]
fn a_queue_with_a_ceiling_of_its_own_keeps_its_class() {
    let reach = QueuePreemptible::BeforeFirstByte;
    let entries = BandEntries::of([
        BandTerms {
            limit_percent: 100,
            ..entry(100, i32::MAX)
        },
        BandTerms {
            limit_percent: 75,
            ..entry(0, 99)
        },
        BandTerms {
            limit_percent: 50,
            ..entry(-100, -1)
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, reach),
        (false, reach),
    ]);
    let (ranges, stated) = entries.ranges();
    assert_eq!(stated, 3);
    assert_eq!(
        ranges[..3],
        [
            (-100, -1, reach),
            (0, 99, reach),
            (100, i32::MAX, QueuePreemptible::Never),
        ]
    );
    let list = List::of(&entries, "model").expect("an entry states the right");
    let large = Part {
        tokens: 40,
        uncached: 0,
        output: 0,
    };
    let only = list
        .list(large, 1, -50, Carried::default())
        .expect("listed");
    for _ in 0..32 {
        list.list(PART, 1, 50, Carried::default()).expect("listed");
    }
    let out = list
        .put_out(100, 100, |listed| listed.part.tokens >= 22)
        .expect("put out");
    assert!(Arc::ptr_eq(&out, &only), "the band {}", out.band);
}

#[test]
fn an_arrival_puts_out_a_band_under_its_own_entry_alone() {
    let list = list();
    let own = list.list(PART, 1, 50, Carried::default()).expect("listed");
    assert!(list.put_out(0, 0, |_| true).is_none());
    let out = list.put_out(100, 0, |_| true).expect("put out");
    assert!(Arc::ptr_eq(&out, &own));
    assert!(
        list.put_out(100, 0, |_| true).is_none(),
        "one request, once"
    );
}

#[test]
fn the_lowest_class_goes_first_and_in_it_the_request_placed_last() {
    let list = list();
    let first = list.list(PART, 1, -50, Carried::default()).expect("listed");
    let second = list.list(PART, 1, -50, Carried::default()).expect("listed");
    let higher = list.list(PART, 1, 50, Carried::default()).expect("listed");
    for expected in [&second, &first, &higher] {
        let out = list.put_out(100, 0, |_| true).expect("put out");
        assert!(Arc::ptr_eq(&out, expected), "the band {}", out.band);
    }
    assert!(list.put_out(100, 0, |_| true).is_none());
}

#[test]
fn inside_a_queue_the_request_placed_last_goes_whatever_its_number() {
    let list = list();
    let lower = list.list(PART, 1, -90, Carried::default()).expect("listed");
    let newer = list.list(PART, 1, -10, Carried::default()).expect("listed");
    let out = list.put_out(100, 0, |_| true).expect("put out");
    assert!(
        Arc::ptr_eq(&out, &newer),
        "the one placed last, though its number is the higher"
    );
    let out = list.put_out(100, 0, |_| true).expect("put out");
    assert!(Arc::ptr_eq(&out, &lower));
}

#[test]
fn a_request_whose_part_does_not_serve_stays() {
    let list = list();
    let small = list.list(PART, 1, -50, Carried::default()).expect("listed");
    let large = Part {
        tokens: 30,
        uncached: 0,
        output: 0,
    };
    let large = list.list(large, 1, 50, Carried::default()).expect("listed");
    let out = list
        .put_out(100, 0, |listed| listed.first_part().tokens >= 20)
        .expect("put out");
    assert!(Arc::ptr_eq(&out, &large));
    assert!(!list.ended(&small), "the small one was never put out");
}

#[test]
fn the_first_byte_and_a_put_out_take_one_mark() {
    let list = list();
    let sent = list.list(PART, 1, 0, Carried::default()).expect("listed");
    assert!(list.first_byte(&sent));
    assert!(list.put_out(100, 0, |_| true).is_none());
    assert!(list.first_byte(&sent), "told again, the same answer");
    assert!(!list.ended(&sent));
    let out = list.list(PART, 1, 0, Carried::default()).expect("listed");
    assert!(list.put_out(100, 0, |_| true).is_some());
    assert!(!list.first_byte(&out));
    assert!(list.let_go(&out), "its placement is still to end");
    assert!(list.ended(&out), "the end hands the room on");
    assert!(!list.ended(&out), "one room, once");
    assert!(!list.let_go(&out), "nothing is left to hand on");
    assert!(!list.first_byte(&out), "it was put out all the same");
    let ended = list.list(PART, 1, 0, Carried::default()).expect("listed");
    assert!(!list.ended(&ended));
    assert!(list.put_out(100, 0, |_| true).is_none());
    assert!(list.first_byte(&ended), "an ended listing passes");
    let gone = list.list(PART, 1, 0, Carried::default()).expect("listed");
    assert!(!list.let_go(&gone));
    assert!(list.put_out(100, 0, |_| true).is_none());
}

#[test]
fn a_put_out_wakes_the_wait_of_its_request() {
    let list = list();
    let listed = list.list(PART, 1, 0, Carried::default()).expect("listed");
    let woken = Arc::new(Woken::default());
    let waker = Waker::from(Arc::clone(&woken));
    let mut cx = Context::from_waker(&waker);
    assert!(listed.poll_put_out(&mut cx).is_pending());
    assert!(!woken.0.load(Relaxed));
    assert!(list.put_out(100, 0, |_| true).is_some());
    assert!(woken.0.load(Relaxed), "the wait is woken");
    assert!(listed.poll_put_out(&mut cx).is_ready());
}

#[test]
fn an_arrival_reads_32_entries_at_the_most() {
    let list = list();
    for _ in 0..80 {
        list.list(PART, 1, -50, Carried::default()).expect("listed");
    }
    let looks = Cell::new(0);
    let serves = |_: &Listed| {
        looks.set(looks.get() + 1);
        false
    };
    assert!(list.put_out(100, 0, serves).is_none());
    assert_eq!(looks.get(), REACH);
}

#[test]
fn an_arrival_that_finds_every_count_at_zero_reads_no_entry() {
    let list = list();
    let ended = list.list(PART, 1, -50, Carried::default()).expect("listed");
    assert!(!list.ended(&ended));
    assert_eq!(list.held(), (1, 0));
    let serves = |_: &Listed| panic!("no entry is read");
    assert!(list.put_out(100, 0, serves).is_none());
}

#[test]
fn a_listing_drops_the_ended_entries_that_outnumber_the_live_ones() {
    let list = list();
    let listed: Vec<_> = (0..3 * SHARDS)
        .map(|_| list.list(PART, 1, -50, Carried::default()).expect("listed"))
        .collect();
    for listed in &listed {
        assert!(!list.ended(listed));
    }
    assert_eq!(list.held(), (3 * SHARDS, 0));
    list.list(PART, 1, -50, Carried::default()).expect("listed");
    assert_eq!(list.held(), (3 * SHARDS - 3 + 1, 1));
    list.sweep();
    assert_eq!(list.held(), (1, 1));
}

#[test]
fn ended_entries_that_do_not_outnumber_the_live_ones_stand_until_the_sweep() {
    let list = list();
    let listed: Vec<_> = (0..4 * SHARDS)
        .map(|_| list.list(PART, 1, -50, Carried::default()).expect("listed"))
        .collect();
    for listed in listed.iter().take(2 * SHARDS) {
        assert!(!list.ended(listed));
    }
    for _ in 0..SHARDS {
        list.list(PART, 1, -50, Carried::default()).expect("listed");
    }
    assert_eq!(list.held(), (5 * SHARDS, 3 * SHARDS));
    list.sweep();
    assert_eq!(list.held(), (3 * SHARDS, 3 * SHARDS));
}

#[test]
fn a_room_that_is_owed_is_taken_once_and_forgiven_whole() {
    let list = list();
    assert!(!list.take_owed(), "nothing is owed at first");
    list.owe();
    list.owe();
    assert!(list.take_owed());
    assert!(list.take_owed());
    assert!(!list.take_owed(), "each room owed is taken once");
    list.owe();
    list.forgive();
    assert!(!list.take_owed(), "no ticket waits: nothing is owed more");
}

#[cfg(feature = "controller")]
#[test]
fn a_lease_that_one_arrival_named_is_put_out_by_no_other() {
    let list = list();
    let woken = Arc::new(Woken::default());
    let waker = Waker::from(Arc::clone(&woken));
    let sent = Cell::new(false);
    let before = |_: &Listed| {
        assert!(!list.any_under(100));
        sent.set(true);
    };
    let listed = list
        .list_as(
            (PART, 1, -50),
            [None, None],
            GuardOwner::default(),
            Mark::waking(waker),
            None,
            before,
        )
        .expect("listed");
    assert!(sent.get());
    let refused = list.put_out_held(100, 120, |_| true, |_| false);
    assert!(refused.is_none(), "the credit no longer covers the arrival");
    assert_eq!(listed.named_by(), None, "nobody named it yet");
    // The walk ends under no lock, so two arrivals may choose one entry: the one whose band the
    // entry takes first tries the mark. The first arrival took the band, and not its mark yet.
    let named = listed.named.as_ref().expect("a lease's entry");
    let first = named.compare_exchange(UNNAMED, 150, Relaxed, Relaxed);
    assert!(first.is_ok(), "the entry takes one band");
    let second = list.put_out(100, 120, |_| true);
    assert!(second.is_none(), "the second arrival gives up");
    assert!(listed.stands(), "nobody took its mark");
    assert!(!woken.0.load(Relaxed), "and nobody was told");
    assert!(listed.take(PUT_OUT), "the first arrival's swap");
    assert!(list.ended(&listed), "the request was put out");
    assert_eq!(listed.named_by(), Some(150), "by the arrival that named it");
}

#[test]
fn decode_membership_and_credit_moves_stay_atomic_to_single_gives_reads() {
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            Barrier,
        },
        thread,
        time::{Duration, Instant},
    };

    use smg_worker::{
        identity::basic::Worker,
        load::state::{one_rank_load_reqs_only, LoadSnapshot},
        test_support::ready_worker,
        worker::WorkerStatus,
    };

    use super::super::Hold;
    use crate::{
        engine::{
            decision::{Pair, Target},
            records::{worker_id, DecisionClock},
        },
        stages::cost_terms::{Coefficients, CostTerm},
        tracking::{
            dispatch_credit::{DispatchCredit, SentSettings},
            lease::Lease,
        },
    };

    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    const MODEL: &str = "model-a";
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        role: "decode",
        index: 0,
        pool: 1,
        terms: Coefficients::of(&[(CostTerm::SentTokens, 1.0)]),
        request_terms: Default::default(),
        loads: false,
        bound: 100.0,
        rest: 100,
        reopen: 50,
        sent: Some(Arc::clone(&tally)),
        untold: None,
        uncached: 0.0,
        left: None,
        signals: Box::default(),
        capacity: None,
    };
    let hold = Hold {
        enforce: true,
        entries: BandEntries::of([entry(0, 99), entry(-100, -1)]).putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]),
        ..Hold::NONE
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("load limits");
    let workers: Arc<[Arc<dyn Worker>]> = [
        ready_worker("http://worker-0:8000", MODEL),
        ready_worker("http://worker-1:8000", MODEL),
    ]
    .into();
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    let loads = LoadSnapshot::from_loads_for_test(
        workers
            .iter()
            .map(|worker| {
                let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
                report.sampled_at = Some(start);
                (worker.url().to_owned(), report)
            })
            .collect(),
    );
    admitted.staffed(
        &limits,
        1,
        (&workers, &ids, None),
        Some(&loads),
        &clock,
        start,
    );

    let decode_target = |id| Target {
        pair: Some(Pair {
            decode_id: id,
            ..Pair::default()
        }),
        ..Target::default()
    };
    let target_a = decode_target(ids[0]);
    let target_b = decode_target(ids[1]);
    let sent = start + Duration::from_secs(1);
    let lease = Lease {
        issued_micros: clock.micros(sent),
        tokens: 105,
        ..Lease::default()
    };
    let b_target = Target {
        id: ids[1],
        ..Target::default()
    };
    tally.dispatched(&lease, &b_target, Side::Single, 0, || true);
    admitted.sent(
        ids[1],
        0,
        Part {
            tokens: 105,
            uncached: 0,
            output: 0,
        },
    );
    workers[0].set_status(WorkerStatus::NotReady);
    admitted.swept(&clock, sent);

    let listed = admitted
        .list_placed(
            &limits,
            (
                Part {
                    tokens: 90,
                    uncached: 0,
                    output: 0,
                },
                DECODES,
                -50,
            ),
            &target_a,
            None,
            Carried::default(),
        )
        .expect("listed");
    let level = limits.hold.entries.level_of(0);
    assert!(
        !limits.gives(&listed, (DECODES, 0), level, None),
        "initial (A, 90) listing cannot reopen B"
    );

    let [_, on_a] = admitted.members_of(&limits, DECODES, &target_a);
    let [_, on_b] = admitted.members_of(&limits, DECODES, &target_b);
    let worker_a = on_a.as_ref().and_then(Weak::upgrade).expect("worker A");
    let worker_b = on_b.as_ref().and_then(Weak::upgrade).expect("worker B");
    let assert_decode = |item: &Listed, expected: &Arc<WorkerLoad>, tokens: i64, msg: &str| {
        let (frees, on) = limits.frees_on(item, 1);
        assert_eq!(frees, [1, tokens, 0], "{msg}");
        assert!(
            on.as_ref().is_some_and(|on| Arc::ptr_eq(on, expected)),
            "{msg}"
        );
    };
    *listed.decode.lock() = DecodeState {
        on: on_b,
        tokens: Some(90),
    };
    assert!(
        limits.gives(&listed, (DECODES, 0), level, None),
        "mismatched (B, 90) state must reopen B at the 50-token mark"
    );
    listed.set_decode(Some(&admitted), &limits, &target_a, None, 90);
    assert!(!limits.gives(&listed, (DECODES, 0), level, None));
    assert_decode(&listed, &worker_a, 90, "set_decode returns to (A, 90)");

    listed.set_decode(Some(&admitted), &limits, &target_b, None, 20);
    assert_decode(
        &listed,
        &worker_b,
        20,
        "set_decode moves listing to worker B with 20-token credit",
    );
    assert!(
        !limits.gives(&listed, (DECODES, 0), level, None),
        "consistent (B, 20) leaves 85 > 50 tokens on B"
    );
    listed.set_decode(Some(&admitted), &limits, &target_a, None, 90);
    assert_decode(&listed, &worker_a, 90, "set_decode restores (A, 90)");

    let mirror = admitted
        .list_placed(
            &limits,
            (
                Part {
                    tokens: 20,
                    uncached: 0,
                    output: 0,
                },
                DECODES,
                -50,
            ),
            &target_b,
            None,
            Carried::default(),
        )
        .expect("mirror listed");
    assert!(
        !limits.gives(&mirror, (DECODES, 0), level, None),
        "initial (B, 20) listing leaves 85 > 50 tokens on B"
    );
    mirror.set_decode(Some(&admitted), &limits, &target_a, None, 90);
    assert_decode(
        &mirror,
        &worker_a,
        90,
        "mirror set_decode moves listing to worker A with 90-token credit",
    );
    assert!(
        !limits.gives(&mirror, (DECODES, 0), level, None),
        "moved (A, 90) listing cannot reopen B"
    );
    mirror.set_decode(Some(&admitted), &limits, &target_b, None, 20);
    assert_decode(&mirror, &worker_b, 20, "mirror set_decode restores (B, 20)");

    let stop = AtomicBool::new(false);
    let saw_bad = AtomicBool::new(false);
    let reads = AtomicUsize::new(0);
    let started = Barrier::new(2);
    thread::scope(|scope| {
        let _stop = Stop(&stop);
        scope.spawn(|| {
            started.wait();
            while !stop.load(Acquire) {
                if limits.gives(&listed, (DECODES, 0), level, None)
                    || limits.gives(&mirror, (DECODES, 0), level, None)
                {
                    saw_bad.store(true, Ordering::Release);
                    break;
                }
                reads.fetch_add(1, Ordering::Release);
            }
        });
        started.wait();
        for round in 0..20_000 {
            if saw_bad.load(Acquire) {
                break;
            }
            listed.set_decode(Some(&admitted), &limits, &target_b, None, 20);
            listed.set_decode(Some(&admitted), &limits, &target_a, None, 90);
            mirror.set_decode(Some(&admitted), &limits, &target_a, None, 90);
            mirror.set_decode(Some(&admitted), &limits, &target_b, None, 20);
            if round == 0 || round == 10_000 {
                let seen = reads.load(Acquire);
                let deadline = Instant::now() + Duration::from_secs(5);
                while reads.load(Acquire) < seen + 2 && !saw_bad.load(Acquire) {
                    assert!(
                        Instant::now() < deadline,
                        "reader must complete a gives check between writer iterations"
                    );
                    thread::yield_now();
                }
            }
        }
    });
    assert!(
        !saw_bad.load(Acquire),
        "single gives reads never observe (B, 90) across concurrent set_decode updates"
    );
    assert_decode(
        &listed,
        &worker_a,
        90,
        "set_decode keeps original (A, 90) state",
    );
    assert_decode(
        &mirror,
        &worker_b,
        20,
        "mirror set_decode keeps original (B, 20) state",
    );
}

#[test]
fn sent_listed_updates_first_pool_member_and_credit_atomically() {
    use std::{
        sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            Barrier,
        },
        thread,
        time::{Duration, Instant},
    };

    use smg_worker::{
        identity::basic::Worker,
        load::state::{one_rank_load_reqs_only, LoadSnapshot},
        test_support::ready_worker,
        worker::WorkerStatus,
    };

    use super::super::Hold;
    use crate::{
        engine::{
            decision::Target,
            records::{worker_id, DecisionClock},
        },
        stages::cost_terms::{Coefficients, CostTerm},
        tracking::{
            dispatch_credit::{DispatchCredit, SentSettings},
            lease::Lease,
        },
    };

    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    const MODEL: &str = "model-a";
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        role: "single",
        index: 0,
        pool: 0,
        terms: Coefficients::of(&[(CostTerm::SentTokens, 1.0)]),
        request_terms: Default::default(),
        loads: false,
        bound: 100.0,
        rest: 100,
        reopen: 50,
        sent: Some(Arc::clone(&tally)),
        untold: None,
        uncached: 0.0,
        left: None,
        signals: Box::default(),
        capacity: None,
    };
    let hold = Hold {
        enforce: true,
        entries: BandEntries::of([entry(0, 99), entry(-100, -1)]).putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]),
        ..Hold::NONE
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("load limits");
    let workers: Arc<[Arc<dyn Worker>]> = [
        ready_worker("http://first-worker-0:8000", MODEL),
        ready_worker("http://first-worker-1:8000", MODEL),
    ]
    .into();
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    let loads = LoadSnapshot::from_loads_for_test(
        workers
            .iter()
            .map(|worker| {
                let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
                report.sampled_at = Some(start);
                (worker.url().to_owned(), report)
            })
            .collect(),
    );
    admitted.staffed(
        &limits,
        0,
        (&workers, &ids, None),
        Some(&loads),
        &clock,
        start,
    );

    let target_a = Target {
        id: ids[0],
        ..Target::default()
    };
    let target_b = Target {
        id: ids[1],
        ..Target::default()
    };
    let sent = start + Duration::from_secs(1);
    let lease = Lease {
        issued_micros: clock.micros(sent),
        tokens: 105,
        ..Lease::default()
    };
    tally.dispatched(&lease, &target_b, Side::Single, 0, || true);
    admitted.sent(
        ids[1],
        0,
        Part {
            tokens: 105,
            uncached: 0,
            output: 0,
        },
    );
    workers[0].set_status(WorkerStatus::NotReady);
    admitted.swept(&clock, sent);

    let listed = admitted
        .list_placed(
            &limits,
            (
                Part {
                    tokens: 90,
                    uncached: 0,
                    output: 0,
                },
                FIRST,
                -50,
            ),
            &target_a,
            None,
            Carried::default(),
        )
        .expect("listed");
    let level = limits.hold.entries.level_of(0);
    assert!(
        !limits.gives(&listed, (FIRST, 0), level, None),
        "initial (A, 90) listing cannot reopen B"
    );

    let [on_a, _] = admitted.members_of(&limits, FIRST, &target_a);
    let [on_b, _] = admitted.members_of(&limits, FIRST, &target_b);
    let worker_a = on_a.as_ref().and_then(Weak::upgrade).expect("worker A");
    let worker_b = on_b.as_ref().and_then(Weak::upgrade).expect("worker B");
    let assert_first = |item: &Listed, expected: &Arc<WorkerLoad>, tokens: i64, msg: &str| {
        let (frees, on) = limits.frees_on(item, 0);
        assert_eq!(frees, [1, tokens, 0], "{msg}");
        assert!(
            on.as_ref().is_some_and(|on| Arc::ptr_eq(on, expected)),
            "{msg}"
        );
    };

    *listed.first.lock() = FirstState {
        on: on_b,
        part: Some(Part {
            tokens: 90,
            uncached: 0,
            output: 0,
        }),
    };
    assert!(
        limits.gives(&listed, (FIRST, 0), level, None),
        "mismatched (B, 90) state must reopen B at the 50-token mark"
    );
    admitted.sent_listed(&limits, &listed, Side::Single, &target_a, Some((90, 0)));
    assert_first(&listed, &worker_a, 90, "sent_listed restores (A, 90)");
    assert!(!limits.gives(&listed, (FIRST, 0), level, None));

    admitted.sent_listed(&limits, &listed, Side::Single, &target_b, Some((20, 0)));
    assert_first(
        &listed,
        &worker_b,
        20,
        "sent_listed moves pool 0 listing to worker B with 20-token credit",
    );
    assert!(
        !limits.gives(&listed, (FIRST, 0), level, None),
        "consistent (B, 20) leaves 85 > 50 tokens on B"
    );
    admitted.sent_listed(&limits, &listed, Side::Single, &target_a, Some((90, 0)));

    let stop = AtomicBool::new(false);
    let saw_bad = AtomicBool::new(false);
    let reads = AtomicUsize::new(0);
    let started = Barrier::new(2);
    thread::scope(|scope| {
        let _stop = Stop(&stop);
        scope.spawn(|| {
            started.wait();
            while !stop.load(Acquire) {
                if limits.gives(&listed, (FIRST, 0), level, None) {
                    saw_bad.store(true, Ordering::Release);
                    break;
                }
                reads.fetch_add(1, Ordering::Release);
            }
        });
        started.wait();
        for round in 0..20_000 {
            if saw_bad.load(Acquire) {
                break;
            }
            admitted.sent_listed(&limits, &listed, Side::Single, &target_b, Some((20, 0)));
            admitted.sent_listed(&limits, &listed, Side::Single, &target_a, Some((90, 0)));
            if round == 0 || round == 10_000 {
                let seen = reads.load(Acquire);
                let deadline = Instant::now() + Duration::from_secs(5);
                while reads.load(Acquire) < seen + 2 && !saw_bad.load(Acquire) {
                    assert!(
                        Instant::now() < deadline,
                        "reader must complete a gives check between writer iterations"
                    );
                    thread::yield_now();
                }
            }
        }
    });
    assert!(
        !saw_bad.load(Acquire),
        "single gives reads never observe torn (B, 90) across concurrent sent_listed updates"
    );
    assert_first(
        &listed,
        &worker_a,
        90,
        "sent_listed keeps original (A, 90) state",
    );
}
