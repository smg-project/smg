use std::{cell::Cell, sync::atomic::AtomicBool, task::Wake};

use super::*;
use crate::engine::framework::admission::BandTerms;

impl LoadLimits {
    pub(crate) fn listed_locked(&self) -> bool {
        self.outs
            .as_deref()
            .is_some_and(|list| list.shards.iter().any(|shard| shard.listed.is_locked()))
    }
}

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

impl Admitted {
    pub(crate) fn list_placed(
        &self,
        room: &Arc<LoadLimits>,
        (part, pools, band): (Part, u8, i32),
        placed: &Target,
        carried: Carried,
    ) -> Option<Arc<Listed>> {
        self.list_placed_with(room, (part, pools, band), placed, None, carried)
    }
}

impl List {
    fn list(&self, part: Part, pools: u8, band: i32, carried: Carried) -> Option<Arc<Listed>> {
        self.list_as(
            (part, pools, band),
            [None, None],
            (
                (WorkerId(0), 0),
                None,
                (None, None),
                Owns {
                    guards: false,
                    booking: true,
                },
            ),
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
    list.sweep(&mut Vec::new());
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
    list.sweep(&mut Vec::new());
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
            (
                (WorkerId(0), 0),
                None,
                (None, None),
                Owns {
                    guards: false,
                    booking: true,
                },
            ),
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
        let (frees, on, _) = limits.frees_on(item, 1);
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
    listed.set_decode(Some(&admitted), &limits, &target_a, 90);
    assert!(!limits.gives(&listed, (DECODES, 0), level, None));
    assert_decode(&listed, &worker_a, 90, "set_decode returns to (A, 90)");

    listed.set_decode(Some(&admitted), &limits, &target_b, 20);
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
    listed.set_decode(Some(&admitted), &limits, &target_a, 90);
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
            Carried::default(),
        )
        .expect("mirror listed");
    assert!(
        !limits.gives(&mirror, (DECODES, 0), level, None),
        "initial (B, 20) listing leaves 85 > 50 tokens on B"
    );
    mirror.set_decode(Some(&admitted), &limits, &target_a, 90);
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
    mirror.set_decode(Some(&admitted), &limits, &target_b, 20);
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
            listed.set_decode(Some(&admitted), &limits, &target_b, 20);
            listed.set_decode(Some(&admitted), &limits, &target_a, 90);
            mirror.set_decode(Some(&admitted), &limits, &target_a, 90);
            mirror.set_decode(Some(&admitted), &limits, &target_b, 20);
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

fn any_shard_locked(list: &List) -> bool {
    list.shards.iter().any(|shard| shard.listed.is_locked())
}

#[test]
fn list_as_prune_drops_host_waker_outside_shard_lock_on_reentry() {
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering::SeqCst},
            mpsc,
        },
        thread,
    };

    struct ReenterShardOnDrop {
        list: Arc<List>,
        saw_locked: Arc<AtomicBool>,
        reentered: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop re-enters the same shard during list_as pruning"
    )]
    impl Wake for ReenterShardOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for ReenterShardOnDrop {
        fn drop(&mut self) {
            if any_shard_locked(&self.list) {
                self.saw_locked.store(true, SeqCst);
            }
            let _ = self.list.held();
            let mut drained = Vec::new();
            self.list.sweep(&mut drained);
            let _ = self.list.put_out(100, 0, |_| true);
            for _ in 0..SHARDS {
                let extra = self
                    .list
                    .list(PART, 1, -50, Carried::default())
                    .expect("re-entrant list succeeds");
                assert!(!self.list.ended(&extra));
            }
            self.reentered.store(true, SeqCst);
        }
    }

    let list: Arc<List> = Arc::from(list());
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicBool::new(false));
    let first = list.list(PART, 1, -50, Carried::default()).expect("listed");
    let waker = Waker::from(Arc::new(ReenterShardOnDrop {
        list: Arc::clone(&list),
        saw_locked: Arc::clone(&saw_locked),
        reentered: Arc::clone(&reentered),
    }));
    assert!(first
        .poll_put_out(&mut Context::from_waker(&waker))
        .is_pending());
    drop(waker);
    assert!(!list.ended(&first));
    drop(first);

    let (tx, rx) = mpsc::channel();
    let bg = Arc::clone(&list);
    let handle = thread::spawn(move || {
        for _ in 0..(SHARDS - 1) {
            let entry = bg.list(PART, 1, -50, Carried::default()).expect("listed");
            assert!(!bg.ended(&entry));
        }
        let wrapping = bg
            .list(PART, 1, -50, Carried::default())
            .expect("wrapping list succeeds");
        assert_eq!(bg.held().1, 1);
        assert!(!bg.ended(&wrapping));
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(5))
        .expect("re-entrant waker drop during list_as prune must not deadlock on shard.listed");
    handle.join().expect("thread finished");
    assert!(
        !saw_locked.load(SeqCst),
        "shard.listed was held during Waker::drop"
    );
    assert!(reentered.load(SeqCst), "re-entrant Waker::drop ran");
}

#[test]
fn list_as_prune_with_panicking_wakers_unlocks_shard_contains_second_panic_and_strands_nothing() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    };

    struct PanicOnDrop {
        list: Arc<List>,
        msg: &'static str,
        saw_locked: Arc<AtomicBool>,
        drops: Arc<AtomicUsize>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop panics to verify unlocked drop, containment, and zero stranded state"
    )]
    impl Wake for PanicOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            if any_shard_locked(&self.list) {
                self.saw_locked.store(true, SeqCst);
            }
            self.drops.fetch_add(1, SeqCst);
            panic!("{}", self.msg);
        }
    }

    let list: Arc<List> = Arc::from(list());
    let saw_locked = Arc::new(AtomicBool::new(false));
    let drops = Arc::new(AtomicUsize::new(0));
    let arm = |entry: &Listed, msg: &'static str| {
        let w = Waker::from(Arc::new(PanicOnDrop {
            list: Arc::clone(&list),
            msg,
            saw_locked: Arc::clone(&saw_locked),
            drops: Arc::clone(&drops),
        }));
        assert!(entry
            .poll_put_out(&mut Context::from_waker(&w))
            .is_pending());
    };

    let first = list.list(PART, 1, -50, Carried::default()).expect("first");
    arm(&first, "first waker");
    for _ in 0..(SHARDS - 1) {
        let filler = list.list(PART, 1, -50, Carried::default()).expect("filler");
        assert!(!list.ended(&filler));
    }
    let second = list.list(PART, 1, -50, Carried::default()).expect("second");
    arm(&second, "second waker");
    assert!(!list.ended(&first));
    assert!(!list.ended(&second));
    drop((first, second));

    for _ in 0..(SHARDS - 1) {
        let filler = list.list(PART, 1, -50, Carried::default()).expect("filler");
        assert!(!list.ended(&filler));
    }
    let err = catch_unwind(AssertUnwindSafe(|| {
        let _ = list.list(PART, 1, -50, Carried::default());
    }))
    .expect_err("first waker panic must propagate");
    assert_eq!(
        err.downcast_ref::<String>().map(String::as_str),
        Some("first waker")
    );
    assert!(
        !saw_locked.load(SeqCst),
        "shard.listed was held during panicking Waker::drop"
    );
    assert_eq!(
        drops.load(SeqCst),
        2,
        "both detached panicking wakers must drop in one pass"
    );
    assert!(
        list.is_quiescent(),
        "no TAKEN listing may be stranded after panic"
    );
    assert_eq!(
        list.held(),
        (SHARDS - 1, 0),
        "shard 0 must have no unpruned entries left"
    );

    for _ in 0..(SHARDS - 1) {
        let filler = list.list(PART, 1, -50, Carried::default()).expect("filler");
        assert!(!list.ended(&filler));
    }
    let after = list
        .list(PART, 1, -50, Carried::default())
        .expect("subsequent listing on shard 0 succeeds");
    assert_eq!(list.held().1, 1);
    assert!(!list.ended(&after));
    assert!(list.is_quiescent());
}

#[test]
fn list_as_prune_while_unwinding_contains_panicking_waker_without_abort() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::{AtomicBool, Ordering::SeqCst},
    };

    struct PanicOnDrop {
        list: Arc<List>,
        saw_locked: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop panics during an active unwind to verify containment"
    )]
    impl Wake for PanicOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            if any_shard_locked(&self.list) {
                self.saw_locked.store(true, SeqCst);
            }
            self.dropped.store(true, SeqCst);
            panic!("waker panic during unwind");
        }
    }

    struct ListOnUnwind(Arc<List>);
    impl Drop for ListOnUnwind {
        fn drop(&mut self) {
            let entry = self
                .0
                .list(PART, 1, -50, Carried::default())
                .expect("listing during unwind succeeds");
            assert!(!self.0.ended(&entry));
        }
    }

    let list: Arc<List> = Arc::from(list());
    let saw_locked = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));
    let first = list.list(PART, 1, -50, Carried::default()).expect("first");
    let w = Waker::from(Arc::new(PanicOnDrop {
        list: Arc::clone(&list),
        saw_locked: Arc::clone(&saw_locked),
        dropped: Arc::clone(&dropped),
    }));
    assert!(first
        .poll_put_out(&mut Context::from_waker(&w))
        .is_pending());
    drop(w);
    assert!(!list.ended(&first));
    drop(first);
    for _ in 0..(SHARDS - 1) {
        let filler = list.list(PART, 1, -50, Carried::default()).expect("filler");
        assert!(!list.ended(&filler));
    }

    let err = catch_unwind(AssertUnwindSafe(|| {
        let _guard = ListOnUnwind(Arc::clone(&list));
        panic!("outer unwind");
    }))
    .expect_err("outer panic propagates without double-panic abort");
    assert_eq!(err.downcast_ref::<&str>(), Some(&"outer unwind"));
    assert!(dropped.load(SeqCst));
    assert!(!saw_locked.load(SeqCst));
    assert!(list.is_quiescent());
}

#[test]
fn list_as_prune_removes_all_ended_entries_in_mixed_shard_so_put_out_finds_live_entries() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

    struct CheckUnlocked {
        list: Arc<List>,
        saw_locked: Arc<AtomicBool>,
        drops: Arc<AtomicUsize>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop counts pruned entries and checks shard.listed is unlocked"
    )]
    impl Wake for CheckUnlocked {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for CheckUnlocked {
        fn drop(&mut self) {
            if any_shard_locked(&self.list) {
                self.saw_locked.store(true, SeqCst);
            }
            self.drops.fetch_add(1, SeqCst);
        }
    }

    let list: Arc<List> = Arc::from(list());
    let saw_locked = Arc::new(AtomicBool::new(false));
    let drops = Arc::new(AtomicUsize::new(0));
    let survivor = list
        .list(PART, 1, -50, Carried::default())
        .expect("survivor");
    let mut dead = Vec::new();
    for _ in 0..3 {
        for _ in 0..(SHARDS - 1) {
            let filler = list.list(PART, 1, -50, Carried::default()).expect("filler");
            assert!(!list.ended(&filler));
        }
        let item = list.list(PART, 1, -50, Carried::default()).expect("item");
        let w = Waker::from(Arc::new(CheckUnlocked {
            list: Arc::clone(&list),
            saw_locked: Arc::clone(&saw_locked),
            drops: Arc::clone(&drops),
        }));
        assert!(item.poll_put_out(&mut Context::from_waker(&w)).is_pending());
        dead.push(item);
    }
    for item in dead {
        assert!(!list.ended(&item));
    }
    for _ in 0..(SHARDS - 1) {
        let filler = list.list(PART, 1, -50, Carried::default()).expect("filler");
        assert!(!list.ended(&filler));
    }
    let newest = list.list(PART, 1, -50, Carried::default()).expect("newest");
    assert_eq!(
        drops.load(SeqCst),
        3,
        "all three dead entries detached in one pass"
    );
    assert!(!saw_locked.load(SeqCst));
    assert_eq!(list.held(), (SHARDS - 1 + 2, 2));
    let out1 = list.put_out(100, 0, |_| true).expect("newest evicted");
    assert!(Arc::ptr_eq(&out1, &newest));
    let out2 = list.put_out(100, 0, |_| true).expect("survivor evicted");
    assert!(Arc::ptr_eq(&out2, &survivor));
    assert!(list.put_out(100, 0, |_| true).is_none());
}

#[test]
fn put_out_held_replaces_best_outside_shard_lock() {
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering::SeqCst},
            mpsc,
        },
        thread,
    };

    struct ReenterOnDrop {
        list: Arc<List>,
        saw_locked: Arc<AtomicBool>,
        reentered: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop re-enters shard locks when best is replaced across shards"
    )]
    impl Wake for ReenterOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for ReenterOnDrop {
        fn drop(&mut self) {
            if any_shard_locked(&self.list) {
                self.saw_locked.store(true, SeqCst);
            }
            let _ = self.list.held();
            self.reentered.store(true, SeqCst);
        }
    }

    let list: Arc<List> = Arc::from(list());
    let saw_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicBool::new(false));
    let victim_a = list
        .list(PART, 1, -50, Carried::default())
        .expect("shard 0");
    let waker = Waker::from(Arc::new(ReenterOnDrop {
        list: Arc::clone(&list),
        saw_locked: Arc::clone(&saw_locked),
        reentered: Arc::clone(&reentered),
    }));
    assert!(victim_a
        .poll_put_out(&mut Context::from_waker(&waker))
        .is_pending());
    drop(waker);
    let victim_b = list
        .list(PART, 1, -50, Carried::default())
        .expect("shard 1");

    let (tx, rx) = mpsc::channel();
    let bg = Arc::clone(&list);
    let handle = thread::spawn(move || {
        let holder = std::cell::RefCell::new(Some(victim_a));
        let out = bg
            .put_out(100, 0, |listed| {
                if std::ptr::eq(listed, &*victim_b) {
                    if let Some(a) = holder.borrow_mut().take() {
                        assert!(!bg.ended(&a));
                        drop(a);
                        // Turns 2..=15 hit shards 2..=15, turn 16 prunes shard 0 without locking shard 1.
                        for _ in 0..(SHARDS - 1) {
                            let filler = bg.list(PART, 1, -50, Carried::default()).expect("filler");
                            assert!(!bg.ended(&filler));
                        }
                    }
                }
                true
            })
            .expect("victim_b chosen");
        assert!(Arc::ptr_eq(&out, &victim_b));
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(5))
        .expect("replacing best in put_out_held must drop previous best outside shard.listed");
    handle.join().expect("thread finished");
    assert!(
        !saw_locked.load(SeqCst),
        "shard.listed was held when replacing best"
    );
    assert!(
        reentered.load(SeqCst),
        "previous best dropped and re-entered cleanly"
    );
}

#[test]
fn poll_put_out_clones_and_drops_wakers_outside_waker_lock_and_handles_reentrant_displacement() {
    use std::{
        sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
            mpsc,
        },
        task::{RawWaker, RawWakerVTable},
        thread,
    };

    type MarkCb = Option<Box<dyn FnMut(&Mark) + Send>>;
    type MarkHook = Mutex<MarkCb>;

    struct HookState {
        mark: Arc<Mark>,
        waker_refs: AtomicUsize,
        saw_locked: AtomicBool,
        on_clone: MarkHook,
        on_drop: MarkHook,
        woke: AtomicBool,
    }

    #[expect(
        unsafe_code,
        reason = "custom RawWaker vtable exercises Waker::clone and Waker::drop re-entry"
    )]
    fn hook_waker(state: Arc<HookState>) -> Waker {
        unsafe fn clone_raw(data: *const ()) -> RawWaker {
            let arc = Arc::from_raw(data.cast::<HookState>());
            let cloned = Arc::clone(&arc);
            let _ = Arc::into_raw(arc);
            cloned.waker_refs.fetch_add(1, SeqCst);
            if cloned.mark.waker.is_locked() {
                cloned.saw_locked.store(true, SeqCst);
            }
            let cb = cloned.on_clone.lock().take();
            if let Some(mut cb) = cb {
                cb(&cloned.mark);
            }
            RawWaker::new(Arc::into_raw(cloned).cast(), &VTABLE)
        }
        unsafe fn wake_raw(data: *const ()) {
            let arc = Arc::from_raw(data.cast::<HookState>());
            arc.waker_refs.fetch_sub(1, SeqCst);
            arc.woke.store(true, SeqCst);
        }
        unsafe fn wake_by_ref_raw(data: *const ()) {
            let arc = Arc::from_raw(data.cast::<HookState>());
            arc.woke.store(true, SeqCst);
            let _ = Arc::into_raw(arc);
        }
        unsafe fn drop_raw(data: *const ()) {
            let arc = Arc::from_raw(data.cast::<HookState>());
            if arc.mark.waker.is_locked() {
                arc.saw_locked.store(true, SeqCst);
            }
            if arc.waker_refs.fetch_sub(1, SeqCst) == 1 {
                let cb = arc.on_drop.lock().take();
                if let Some(mut cb) = cb {
                    cb(&arc.mark);
                }
            }
        }
        static VTABLE: RawWakerVTable =
            RawWakerVTable::new(clone_raw, wake_raw, wake_by_ref_raw, drop_raw);
        state.waker_refs.fetch_add(1, SeqCst);
        let raw = RawWaker::new(Arc::into_raw(state).cast(), &VTABLE);
        unsafe { Waker::from_raw(raw) }
    }

    let make_state = |mark: &Arc<Mark>, on_clone: MarkCb, on_drop: MarkCb| {
        Arc::new(HookState {
            mark: Arc::clone(mark),
            waker_refs: AtomicUsize::new(0),
            saw_locked: AtomicBool::new(false),
            on_clone: Mutex::new(on_clone),
            on_drop: Mutex::new(on_drop),
            woke: AtomicBool::new(false),
        })
    };

    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        // (a) Waker::clone re-enters poll_put_out without deadlocking on Mark::waker.
        let mark = Arc::new(Mark::new());
        let state = make_state(
            &mark,
            Some(Box::new(|m: &Mark| {
                let noop = Waker::from(Arc::new(Woken::default()));
                assert!(m.poll_put_out(&mut Context::from_waker(&noop)).is_pending());
            })),
            None,
        );
        let w = hook_waker(Arc::clone(&state));
        assert!(mark.poll_put_out(&mut Context::from_waker(&w)).is_pending());
        assert!(state.on_clone.lock().is_none(), "on_clone must have run");
        assert!(!state.saw_locked.load(SeqCst));
        drop(w);
        mark.wake();
        assert!(state.woke.load(SeqCst));

        // (b) Displaced Waker::drop re-polls with W3; outer caller still ends up registered.
        let mark = Arc::new(Mark::new());
        let w3_woken = Arc::new(Woken::default());
        let w3_clone = Arc::clone(&w3_woken);
        let old_state = make_state(
            &mark,
            None,
            Some(Box::new(move |m: &Mark| {
                let w3 = Waker::from(Arc::clone(&w3_clone));
                assert!(m.poll_put_out(&mut Context::from_waker(&w3)).is_pending());
            })),
        );
        let old_w = hook_waker(Arc::clone(&old_state));
        assert!(mark
            .poll_put_out(&mut Context::from_waker(&old_w))
            .is_pending());
        drop(old_w);
        let outer_woken = Arc::new(Woken::default());
        let outer_w = Waker::from(Arc::clone(&outer_woken));
        assert!(mark
            .poll_put_out(&mut Context::from_waker(&outer_w))
            .is_pending());
        assert!(old_state.on_drop.lock().is_none(), "on_drop must have run");
        assert!(!old_state.saw_locked.load(SeqCst));
        mark.wake();
        assert!(
            outer_woken.0.load(Relaxed),
            "outer caller waker must be registered"
        );
        assert!(
            !w3_woken.0.load(Relaxed),
            "displacing waker must not remain registered"
        );

        // (c) Displaced Waker::drop triggers eviction -> outer poll returns Ready(()).
        let mark = Arc::new(Mark::new());
        let evict_state = make_state(
            &mark,
            None,
            Some(Box::new(|m: &Mark| {
                assert!(m.take(PUT_OUT));
                m.wake();
            })),
        );
        let evict_w = hook_waker(Arc::clone(&evict_state));
        assert!(mark
            .poll_put_out(&mut Context::from_waker(&evict_w))
            .is_pending());
        drop(evict_w);
        let outer_w = Waker::from(Arc::new(Woken::default()));
        assert!(mark
            .poll_put_out(&mut Context::from_waker(&outer_w))
            .is_ready());
        assert!(
            evict_state.on_drop.lock().is_none(),
            "on_drop must have run"
        );
        assert!(!evict_state.saw_locked.load(SeqCst));

        // (d) Eviction inside Waker::clone -> Ready(()) and fresh waker dropped unlocked.
        let mark = Arc::new(Mark::new());
        let fresh_dropped = Arc::new(AtomicBool::new(false));
        let fresh_dropped_flag = Arc::clone(&fresh_dropped);
        let clone_evict = make_state(
            &mark,
            Some(Box::new(|m: &Mark| {
                assert!(m.take(PUT_OUT));
                m.wake();
            })),
            Some(Box::new(move |_| {
                fresh_dropped_flag.store(true, SeqCst);
            })),
        );
        let ce_w = hook_waker(Arc::clone(&clone_evict));
        assert!(mark
            .poll_put_out(&mut Context::from_waker(&ce_w))
            .is_ready());
        assert_eq!(
            clone_evict.waker_refs.load(SeqCst),
            1,
            "unused fresh waker dropped during poll"
        );
        assert!(!clone_evict.saw_locked.load(SeqCst));
        drop(ce_w);
        assert!(
            clone_evict.on_clone.lock().is_none(),
            "on_clone must have run"
        );
        assert!(fresh_dropped.load(SeqCst), "waker dropped cleanly");

        // (e) Terminal COMMITTED and ENDED marks store no waker.
        for terminal in [COMMITTED, ENDED] {
            let mark = Mark::new();
            assert!(mark.take(terminal));
            let w = Waker::from(Arc::new(Woken::default()));
            assert!(mark.poll_put_out(&mut Context::from_waker(&w)).is_pending());
            assert!(mark.waker.lock().is_none());
        }

        // (f) Non-will_wake cloning RawWaker replacing an existing waker terminates without looping.
        #[expect(
            unsafe_code,
            reason = "distinct-pointer RawWaker verifies epoch guard prevents infinite recheck loops"
        )]
        fn fresh_ptr_waker() -> Waker {
            unsafe fn clone_raw(_: *const ()) -> RawWaker {
                RawWaker::new(Box::into_raw(Box::new(1u8)).cast(), &VTABLE)
            }
            unsafe fn wake_raw(p: *const ()) {
                drop(Box::from_raw(p.cast_mut().cast::<u8>()));
            }
            unsafe fn wake_by_ref_raw(_: *const ()) {}
            unsafe fn drop_raw(p: *const ()) {
                drop(Box::from_raw(p.cast_mut().cast::<u8>()));
            }
            static VTABLE: RawWakerVTable =
                RawWakerVTable::new(clone_raw, wake_raw, wake_by_ref_raw, drop_raw);
            unsafe { Waker::from_raw(RawWaker::new(Box::into_raw(Box::new(1u8)).cast(), &VTABLE)) }
        }
        let mark = Mark::new();
        let w1 = Waker::from(Arc::new(Woken::default()));
        assert!(mark
            .poll_put_out(&mut Context::from_waker(&w1))
            .is_pending());
        let w2 = fresh_ptr_waker();
        assert!(mark
            .poll_put_out(&mut Context::from_waker(&w2))
            .is_pending());

        // (g) Panicking displaced waker during an active unwind is contained without SIGABRT.
        let mark = Arc::new(Mark::new());
        let panic_state = make_state(
            &mark,
            None,
            Some(Box::new(|_| panic!("displaced waker unwind panic"))),
        );
        let pw = hook_waker(Arc::clone(&panic_state));
        assert!(mark
            .poll_put_out(&mut Context::from_waker(&pw))
            .is_pending());
        drop(pw);
        struct PollOnUnwind(Arc<Mark>);
        impl Drop for PollOnUnwind {
            fn drop(&mut self) {
                let replacement = Waker::from(Arc::new(Woken::default()));
                assert!(self
                    .0
                    .poll_put_out(&mut Context::from_waker(&replacement))
                    .is_pending());
            }
        }
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = PollOnUnwind(Arc::clone(&mark));
            panic!("outer poll unwind");
        }))
        .expect_err("outer panic propagates without double-panic abort");
        assert_eq!(err.downcast_ref::<&str>(), Some(&"outer poll unwind"));
        assert!(
            panic_state.on_drop.lock().is_none(),
            "panicking on_drop must have run"
        );
        assert!(!panic_state.saw_locked.load(SeqCst));

        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(5))
        .expect("Mark::poll_put_out must clone and drop wakers outside Mark::waker");
    handle.join().expect("thread finished");
}

#[test]
fn shard_and_mark_sizes_stay_pinned_and_staging_buffer_bounds_burst_and_clears_on_sweep() {
    assert_eq!(size_of::<Mark>(), 32);
    assert_eq!(size_of::<Shard>(), 256);

    let list = list();
    // Steady 4-entry prune populates shard 0's staging buffer (within PRUNE_KEEP).
    let mut steady = Vec::new();
    for _ in 0..4 {
        steady.push(list.list(PART, 1, -50, Carried::default()).expect("listed"));
        for _ in 0..(SHARDS - 1) {
            let f = list.list(PART, 1, -50, Carried::default()).expect("listed");
            assert!(!list.ended(&f));
        }
    }
    for e in steady {
        assert!(!list.ended(&e));
    }
    let after = list.list(PART, 1, -50, Carried::default()).expect("listed");
    let cap = list.shards[0].listed.lock().pruned.capacity();
    assert!((1..=PRUNE_KEEP).contains(&cap), "cap={cap}");
    assert!(!list.ended(&after));

    // Sweep on empty shards releases the staging buffer.
    let mut drained = Vec::new();
    list.sweep(&mut drained);
    assert_eq!(list.shards[0].listed.lock().pruned.capacity(), 0);

    // Burst over PRUNE_KEEP drops excess staging capacity outside lock instead of pinning it.
    let mut burst = Vec::new();
    for _ in 0..(PRUNE_KEEP + 8) {
        burst.push(list.list(PART, 1, -50, Carried::default()).expect("listed"));
        for _ in 0..(SHARDS - 1) {
            let f = list.list(PART, 1, -50, Carried::default()).expect("listed");
            assert!(!list.ended(&f));
        }
    }
    for e in burst {
        assert!(!list.ended(&e));
    }
    let after_burst = list.list(PART, 1, -50, Carried::default()).expect("listed");
    let burst_shard = usize::from(after_burst.shard);
    assert_eq!(burst_shard, 1);
    let burst_classes = list.shards[burst_shard].listed.lock();
    assert_eq!(burst_classes.by_class[0].len(), 1);
    assert_eq!(burst_classes.pruned.capacity(), 0);
    drop(burst_classes);
    assert!(!list.ended(&after_burst));
}

#[test]
fn poll_put_out_concurrent_two_thread_polls_terminate_boundedly() {
    use std::{
        sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
            Condvar, Mutex as StdMutex,
        },
        task::{RawWaker, RawWakerVTable},
        thread,
    };

    const PROBE_CAP: usize = 20;

    struct Gate {
        state: StdMutex<(u8, bool)>,
        cv: Condvar,
        clones: [AtomicUsize; 2],
        woke: [AtomicBool; 2],
    }

    impl Gate {
        fn handoff(&self, my_id: u8) {
            let mut g = self.state.lock().expect("gate lock");
            if g.1 || self.clones[0].load(SeqCst) >= PROBE_CAP {
                g.1 = true;
                self.cv.notify_all();
                return;
            }
            g.0 = 1 - my_id;
            self.cv.notify_all();
            while !g.1 && g.0 != my_id && self.clones[0].load(SeqCst) < PROBE_CAP {
                g = self.cv.wait(g).expect("gate wait");
            }
        }

        fn wait_turn(&self, my_id: u8) {
            let mut g = self.state.lock().expect("gate lock");
            while !g.1 && g.0 != my_id {
                g = self.cv.wait(g).expect("gate wait");
            }
        }

        fn finish(&self) {
            let mut g = self.state.lock().expect("gate lock");
            g.1 = true;
            self.cv.notify_all();
        }
    }

    struct Done<'a>(&'a Gate);
    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.finish();
        }
    }

    struct Peer {
        gate: Arc<Gate>,
        owner: u8,
        dropper: u8,
    }

    #[expect(
        unsafe_code,
        reason = "distinct outer/cloned RawWaker vtables pace concurrent displacement deterministically"
    )]
    fn peer_waker(gate: Arc<Gate>, owner: u8, dropper: u8) -> Waker {
        unsafe fn clone_to_handed(data: *const ()) -> RawWaker {
            let arc = Arc::from_raw(data.cast::<Peer>());
            let cloned = Arc::clone(&arc);
            let _ = Arc::into_raw(arc);
            cloned.gate.clones[usize::from(cloned.owner)].fetch_add(1, SeqCst);
            RawWaker::new(Arc::into_raw(cloned).cast(), &HANDED_VTABLE)
        }
        unsafe fn wake_raw(data: *const ()) {
            let arc = Arc::from_raw(data.cast::<Peer>());
            arc.gate.woke[usize::from(arc.owner)].store(true, SeqCst);
        }
        unsafe fn wake_by_ref_raw(data: *const ()) {
            let arc = Arc::from_raw(data.cast::<Peer>());
            arc.gate.woke[usize::from(arc.owner)].store(true, SeqCst);
            let _ = Arc::into_raw(arc);
        }
        unsafe fn drop_outer(data: *const ()) {
            drop(Arc::from_raw(data.cast::<Peer>()));
        }
        unsafe fn drop_handed(data: *const ()) {
            let arc = Arc::from_raw(data.cast::<Peer>());
            arc.gate.handoff(arc.dropper);
        }
        static OUTER_VTABLE: RawWakerVTable =
            RawWakerVTable::new(clone_to_handed, wake_raw, wake_by_ref_raw, drop_outer);
        static HANDED_VTABLE: RawWakerVTable =
            RawWakerVTable::new(clone_to_handed, wake_raw, wake_by_ref_raw, drop_handed);
        let peer = Arc::new(Peer {
            gate,
            owner,
            dropper,
        });
        unsafe { Waker::from_raw(RawWaker::new(Arc::into_raw(peer).cast(), &OUTER_VTABLE)) }
    }

    let mark = Arc::new(Mark::new());
    let gate = Arc::new(Gate {
        state: StdMutex::new((0, false)),
        cv: Condvar::new(),
        clones: [AtomicUsize::new(0), AtomicUsize::new(0)],
        woke: [AtomicBool::new(false), AtomicBool::new(false)],
    });
    // Install initial waker W0; Thread A (dropper = 0) drops W0's clone and hands off to Thread B.
    let w0 = peer_waker(Arc::clone(&gate), 0, 0);
    assert!(mark
        .poll_put_out(&mut Context::from_waker(&w0))
        .is_pending());
    drop(w0);
    gate.clones[0].store(0, SeqCst);
    gate.clones[1].store(0, SeqCst);

    let mark_a = Arc::clone(&mark);
    let gate_a = Arc::clone(&gate);
    let t_a = thread::spawn(move || {
        let _done = Done(&gate_a);
        // W_A is owned by thread 0 and displaced/dropped by thread 1.
        let w_a = peer_waker(Arc::clone(&gate_a), 0, 1);
        assert!(mark_a
            .poll_put_out(&mut Context::from_waker(&w_a))
            .is_pending());
    });

    let mark_b = Arc::clone(&mark);
    let gate_b = Arc::clone(&gate);
    let t_b = thread::spawn(move || {
        let _done = Done(&gate_b);
        gate_b.wait_turn(1);
        // W_B is owned by thread 1 and displaced/dropped by thread 0.
        let w_b = peer_waker(Arc::clone(&gate_b), 1, 0);
        assert!(mark_b
            .poll_put_out(&mut Context::from_waker(&w_b))
            .is_pending());
    });

    t_a.join().expect("thread A finished");
    t_b.join().expect("thread B finished");
    let (clones_a, clones_b) = (gate.clones[0].load(SeqCst), gate.clones[1].load(SeqCst));
    let cap = usize::from(MAX_POLL_RETRIES);
    assert!(
        clones_a <= cap && clones_b <= cap,
        "concurrent poll_put_out must terminate within retry cap: clones_a={clones_a} clones_b={clones_b}"
    );
    let woke_on_cap = [
        gate.woke[0].swap(false, SeqCst),
        gate.woke[1].swap(false, SeqCst),
    ];
    assert!(
        woke_on_cap[0] ^ woke_on_cap[1],
        "displaced caller must wake itself on retry exhaustion: woke_on_cap={woke_on_cap:?}"
    );
    mark.wake();
    let woke_on_wake = [gate.woke[0].load(SeqCst), gate.woke[1].load(SeqCst)];
    assert!(
        woke_on_wake[0] ^ woke_on_wake[1],
        "one live caller waker must remain registered: woke_on_wake={woke_on_wake:?}"
    );
    assert_ne!(
        woke_on_cap, woke_on_wake,
        "registered survivor must be the caller that did not self-wake"
    );
}

#[test]
fn put_out_held_replacing_best_during_unwind_contains_panicking_waker() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::{AtomicBool, Ordering::SeqCst},
    };

    struct PanicOnDrop {
        list: Arc<List>,
        saw_locked: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop panics during an active unwind when put_out_held drops replaced best"
    )]
    impl Wake for PanicOnDrop {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            if any_shard_locked(&self.list) {
                self.saw_locked.store(true, SeqCst);
            }
            self.dropped.store(true, SeqCst);
            panic!("replaced best waker panic during unwind");
        }
    }

    let list: Arc<List> = Arc::from(list());
    let saw_locked = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));
    let victim_a = list
        .list(PART, 1, -50, Carried::default())
        .expect("shard 0");
    let waker = Waker::from(Arc::new(PanicOnDrop {
        list: Arc::clone(&list),
        saw_locked: Arc::clone(&saw_locked),
        dropped: Arc::clone(&dropped),
    }));
    assert!(victim_a
        .poll_put_out(&mut Context::from_waker(&waker))
        .is_pending());
    drop(waker);
    let victim_b = list
        .list(PART, 1, -50, Carried::default())
        .expect("shard 1");

    struct EvictOnUnwind {
        list: Arc<List>,
        victim_a: Option<Arc<Listed>>,
        victim_b: Arc<Listed>,
    }
    impl Drop for EvictOnUnwind {
        fn drop(&mut self) {
            let holder = std::cell::RefCell::new(self.victim_a.take());
            let out = self
                .list
                .put_out(100, 0, |listed| {
                    if std::ptr::eq(listed, &*self.victim_b) {
                        if let Some(a) = holder.borrow_mut().take() {
                            assert!(!self.list.ended(&a));
                            drop(a);
                            for _ in 0..(SHARDS - 1) {
                                let f = self
                                    .list
                                    .list(PART, 1, -50, Carried::default())
                                    .expect("filler");
                                assert!(!self.list.ended(&f));
                            }
                        }
                    }
                    true
                })
                .expect("victim_b chosen");
            assert!(Arc::ptr_eq(&out, &self.victim_b));
        }
    }

    let err = catch_unwind(AssertUnwindSafe(|| {
        let _guard = EvictOnUnwind {
            list: Arc::clone(&list),
            victim_a: Some(victim_a),
            victim_b,
        };
        panic!("outer unwind");
    }))
    .expect_err("outer panic propagates without double-panic abort");
    assert_eq!(err.downcast_ref::<&str>(), Some(&"outer unwind"));
    assert!(dropped.load(SeqCst));
    assert!(!saw_locked.load(SeqCst));
}

#[test]
fn poll_put_out_wakes_caller_when_retry_limit_exhausted_without_ownership() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::{AtomicUsize, Ordering::SeqCst},
    };

    struct OuterWaker {
        mark: Arc<Mark>,
        wakes: AtomicUsize,
        saw_locked: AtomicBool,
    }

    impl Wake for OuterWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            if self.mark.waker.is_locked() {
                self.saw_locked.store(true, SeqCst);
            }
            self.wakes.fetch_add(1, SeqCst);
        }
    }

    struct ChainWaker {
        mark: Arc<Mark>,
        remaining: usize,
        install_noop_at_end: bool,
        drops: Arc<AtomicUsize>,
        noop: Arc<Woken>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop re-polls Mark::poll_put_out to exhaust the retry limit"
    )]
    impl Wake for ChainWaker {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for ChainWaker {
        fn drop(&mut self) {
            self.drops.fetch_add(1, SeqCst);
            let next = if self.remaining > 1 {
                Waker::from(Arc::new(ChainWaker {
                    mark: Arc::clone(&self.mark),
                    remaining: self.remaining - 1,
                    install_noop_at_end: self.install_noop_at_end,
                    drops: Arc::clone(&self.drops),
                    noop: Arc::clone(&self.noop),
                }))
            } else if self.install_noop_at_end {
                Waker::from(Arc::clone(&self.noop))
            } else {
                return;
            };
            assert!(self
                .mark
                .poll_put_out(&mut Context::from_waker(&next))
                .is_pending());
        }
    }

    // (a) Four displacing destructors leaving a noop waker registered wake the outer caller
    // unlocked so it can re-poll instead of sleeping permanently.
    let mark = Arc::new(Mark::new());
    let drops = Arc::new(AtomicUsize::new(0));
    let noop = Arc::new(Woken::default());
    let first = Waker::from(Arc::new(ChainWaker {
        mark: Arc::clone(&mark),
        remaining: usize::from(MAX_POLL_RETRIES),
        install_noop_at_end: true,
        drops: Arc::clone(&drops),
        noop: Arc::clone(&noop),
    }));
    assert!(mark
        .poll_put_out(&mut Context::from_waker(&first))
        .is_pending());
    drop(first);

    let outer = Arc::new(OuterWaker {
        mark: Arc::clone(&mark),
        wakes: AtomicUsize::new(0),
        saw_locked: AtomicBool::new(false),
    });
    let outer_w = Waker::from(Arc::clone(&outer));
    assert!(mark
        .poll_put_out(&mut Context::from_waker(&outer_w))
        .is_pending());
    assert_eq!(drops.load(SeqCst), usize::from(MAX_POLL_RETRIES));
    assert_eq!(
        outer.wakes.load(SeqCst),
        1,
        "caller must be woken when retry exhaustion leaves another waker registered"
    );
    assert!(!outer.saw_locked.load(SeqCst));

    assert!(mark
        .poll_put_out(&mut Context::from_waker(&outer_w))
        .is_pending());
    mark.wake();
    assert_eq!(outer.wakes.load(SeqCst), 2);
    assert!(!noop.0.load(Relaxed));

    // (b) Reaching MAX_POLL_RETRIES while still owning the registration does not spuriously wake.
    let mark = Arc::new(Mark::new());
    let drops = Arc::new(AtomicUsize::new(0));
    let noop = Arc::new(Woken::default());
    let first = Waker::from(Arc::new(ChainWaker {
        mark: Arc::clone(&mark),
        remaining: usize::from(MAX_POLL_RETRIES),
        install_noop_at_end: false,
        drops: Arc::clone(&drops),
        noop: Arc::clone(&noop),
    }));
    assert!(mark
        .poll_put_out(&mut Context::from_waker(&first))
        .is_pending());
    drop(first);

    let outer = Arc::new(OuterWaker {
        mark: Arc::clone(&mark),
        wakes: AtomicUsize::new(0),
        saw_locked: AtomicBool::new(false),
    });
    let outer_w = Waker::from(Arc::clone(&outer));
    assert!(mark
        .poll_put_out(&mut Context::from_waker(&outer_w))
        .is_pending());
    assert_eq!(drops.load(SeqCst), usize::from(MAX_POLL_RETRIES));
    assert_eq!(
        outer.wakes.load(SeqCst),
        0,
        "caller still owns registration on final try and must not be spuriously woken"
    );
    mark.wake();
    assert_eq!(outer.wakes.load(SeqCst), 1);
    assert!(!outer.saw_locked.load(SeqCst));

    // (c) A panicking self-wake during an active unwind is contained without double-panic abort.
    struct PanicWake(AtomicBool);
    impl Wake for PanicWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.store(true, SeqCst);
            panic!("exhausted wake panic");
        }
    }
    struct PollExhaustedOnUnwind {
        mark: Arc<Mark>,
        waker: Waker,
    }
    impl Drop for PollExhaustedOnUnwind {
        fn drop(&mut self) {
            assert!(self
                .mark
                .poll_put_out(&mut Context::from_waker(&self.waker))
                .is_pending());
        }
    }
    let mark = Arc::new(Mark::new());
    let drops = Arc::new(AtomicUsize::new(0));
    let noop = Arc::new(Woken::default());
    let first = Waker::from(Arc::new(ChainWaker {
        mark: Arc::clone(&mark),
        remaining: usize::from(MAX_POLL_RETRIES),
        install_noop_at_end: true,
        drops: Arc::clone(&drops),
        noop: Arc::clone(&noop),
    }));
    assert!(mark
        .poll_put_out(&mut Context::from_waker(&first))
        .is_pending());
    drop(first);
    let panic_wake = Arc::new(PanicWake(AtomicBool::new(false)));
    let panic_w = Waker::from(Arc::clone(&panic_wake));
    let err = catch_unwind(AssertUnwindSafe(|| {
        let _guard = PollExhaustedOnUnwind {
            mark: Arc::clone(&mark),
            waker: panic_w,
        };
        panic!("outer unwind");
    }))
    .expect_err("outer panic propagates without double-panic abort");
    assert_eq!(err.downcast_ref::<&str>(), Some(&"outer unwind"));
    assert!(panic_wake.0.load(SeqCst));
}

#[test]
fn put_out_held_prev_panic_after_sweeping_best_contains_best_waker_panic() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::Ordering::SeqCst,
    };

    struct PanicBest {
        list: Arc<List>,
        saw_locked: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop panics when put_out_held drops best after prev's waker panics"
    )]
    impl Wake for PanicBest {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for PanicBest {
        fn drop(&mut self) {
            if any_shard_locked(&self.list) {
                self.saw_locked.store(true, SeqCst);
            }
            self.dropped.store(true, SeqCst);
            panic!("best waker panic");
        }
    }

    struct SweepBestAndPanic {
        list: Arc<List>,
        victim_b: Option<Arc<Listed>>,
        saw_locked: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
    }

    #[expect(
        clippy::manual_noop_waker,
        reason = "custom Drop sweeps victim_b so best holds its last Arc, then panics"
    )]
    impl Wake for SweepBestAndPanic {
        fn wake(self: Arc<Self>) {}
    }

    impl Drop for SweepBestAndPanic {
        fn drop(&mut self) {
            if any_shard_locked(&self.list) {
                self.saw_locked.store(true, SeqCst);
            }
            if let Some(b) = self.victim_b.take() {
                assert!(!self.list.ended(&b));
                let mut drained = Vec::new();
                self.list.sweep(&mut drained);
                drop(drained);
                assert_eq!(
                    Arc::strong_count(&b),
                    2,
                    "only this handle and put_out_held's best should hold victim_b"
                );
                drop(b);
            }
            self.dropped.store(true, SeqCst);
            panic!("prev waker panic");
        }
    }

    let list: Arc<List> = Arc::from(list());
    let saw_locked = Arc::new(AtomicBool::new(false));
    let prev_dropped = Arc::new(AtomicBool::new(false));
    let best_dropped = Arc::new(AtomicBool::new(false));

    let victim_a = list
        .list(PART, 1, -50, Carried::default())
        .expect("shard 0");
    let victim_b = list
        .list(PART, 1, -50, Carried::default())
        .expect("shard 1");
    let victim_b_turn = victim_b.turn;

    let wb = Waker::from(Arc::new(PanicBest {
        list: Arc::clone(&list),
        saw_locked: Arc::clone(&saw_locked),
        dropped: Arc::clone(&best_dropped),
    }));
    assert!(victim_b
        .poll_put_out(&mut Context::from_waker(&wb))
        .is_pending());
    drop(wb);

    let wa = Waker::from(Arc::new(SweepBestAndPanic {
        list: Arc::clone(&list),
        victim_b: Some(victim_b),
        saw_locked: Arc::clone(&saw_locked),
        dropped: Arc::clone(&prev_dropped),
    }));
    assert!(victim_a
        .poll_put_out(&mut Context::from_waker(&wa))
        .is_pending());
    drop(wa);

    let err = catch_unwind(AssertUnwindSafe(|| {
        let holder = std::cell::RefCell::new(Some(victim_a));
        let _ = list.put_out(100, 0, |listed| {
            if listed.turn == victim_b_turn {
                if let Some(a) = holder.borrow_mut().take() {
                    assert!(!list.ended(&a));
                    drop(a);
                    for _ in 0..(SHARDS - 1) {
                        let filler = list.list(PART, 1, -50, Carried::default()).expect("filler");
                        assert!(!list.ended(&filler));
                    }
                }
            }
            true
        });
    }))
    .expect_err("first panic from prev waker propagates without double-panic abort");

    assert_eq!(err.downcast_ref::<&str>(), Some(&"prev waker panic"));
    assert!(prev_dropped.load(SeqCst));
    assert!(best_dropped.load(SeqCst));
    assert!(!saw_locked.load(SeqCst));
    assert!(list.is_quiescent());
}

#[test]
fn list_placed_does_not_lock_list_live_for_in_flight_rules() {
    use std::{
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    use crate::{
        engine::{
            decision::Target,
            framework::admission::{
                booked::FIRST, Admitted, BandEntries, Hold, LoadLimitRule, Part,
            },
            records::{worker_id, DecisionClock},
        },
        stages::cost_terms::{Coefficients, CostTerm},
    };

    const MODEL: &str = "model-if";
    let rule = LoadLimitRule {
        role: "single",
        index: 0,
        pool: 0,
        terms: Coefficients::of(&[(CostTerm::InFlight, 1.0)]),
        request_terms: Default::default(),
        loads: false,
        bound: 1.0,
        rest: 100,
        reopen: 100,
        sent: None,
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
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("load limits");
    let workers: Arc<[Arc<dyn Worker>]> = [ready_worker("http://if-lock:8000", MODEL)].into();
    let id = worker_id(&*workers[0]);
    let clock = DecisionClock::new();
    admitted.staffed(
        &limits,
        0,
        (&workers, &[id], None),
        None,
        &clock,
        Instant::now(),
    );

    let live_guard = limits.put_out_list().expect("list").live.lock();
    let (tx, rx) = mpsc::channel();
    let admitted_bg = Arc::clone(&admitted);
    let limits_bg = Arc::clone(&limits);
    let handle = thread::spawn(move || {
        let target = Target {
            id,
            ..Target::default()
        };
        let listed = admitted_bg
            .list_placed(
                &limits_bg,
                (Part::default(), FIRST, -50),
                &target,
                Carried::default(),
            )
            .expect("listed");
        let _ = tx.send(listed);
    });
    let res = rx.recv_timeout(Duration::from_millis(200));
    drop(live_guard);
    handle.join().expect("thread finished");
    let listed = res.expect("list_placed must not lock List::live on candidate.in_flight listings");
    let _ = limits.put_out_list().expect("list").ended(&listed);
}
