use std::hint::black_box;

use super::*;

fn reference_unpin(entry: &mut Entry, workers: &[WorkerId]) -> bool {
    let before = entry.pins;
    let had_pin = entry.pins[0] != WorkerId(0);
    if matches!(
        entry.tie,
        ClaimTie::WithdrawnReturnsToFirstPin | ClaimTie::WithdrawnReturnsToSecondPin
    ) && (workers.contains(&entry.leased) || workers.contains(&entry.pins[0]))
    {
        entry.tie = ClaimTie::None;
    }
    if workers.contains(&entry.pins[1]) {
        entry.pins[1] = WorkerId(0);
    }
    if workers.contains(&entry.pins[0]) {
        entry.pins = [entry.pins[1], WorkerId(0)];
    }
    entry.hidden_reader |= entry.pins != before && entry.oldest_reader_micros == 0;
    !had_pin || entry.pins[0] != WorkerId(0)
}

#[test]
fn departed_uses_slice_up_to_threshold_and_hash_set_above_it() {
    for len in [0usize, 1, DEPARTED_SET_THRESHOLD] {
        let ids: Vec<WorkerId> = (1..=len as u64).map(WorkerId).collect();
        let dep = Departed::new(&ids);
        assert!(matches!(dep, Departed::Slice(_)), "len={len}");
        for &id in &ids {
            assert!(dep.contains(id));
        }
        assert!(!dep.contains(WorkerId(0)));
        assert!(!dep.contains(WorkerId(len as u64 + 1)));
    }
    for len in [DEPARTED_SET_THRESHOLD + 1, 16, 256] {
        let ids: Vec<WorkerId> = (1..=len as u64).map(WorkerId).collect();
        let dep = Departed::new(&ids);
        assert!(matches!(dep, Departed::Set(_)), "len={len}");
        for &id in &ids {
            assert!(dep.contains(id));
        }
        assert!(!dep.contains(WorkerId(0)));
        assert!(!dep.contains(WorkerId(len as u64 + 1)));
    }
}

#[test]
fn unpin_and_forget_workers_match_slice_reference_across_sizes_and_claim_ties() {
    let ties = [
        ClaimTie::None,
        ClaimTie::Replaced,
        ClaimTie::Own,
        ClaimTie::WithdrawnReturnsToFirstPin,
        ClaimTie::WithdrawnReturnsToSecondPin,
    ];
    let live_a = WorkerId(10_001);
    let live_b = WorkerId(10_002);

    for count in [0usize, 1, 8, 9, 256] {
        let workers: Vec<WorkerId> = (1..=count as u64).map(WorkerId).collect();
        let departed = Departed::new(&workers);
        let first = workers.first().copied().unwrap_or(WorkerId(99_001));
        let last = workers.last().copied().unwrap_or(WorkerId(99_002));
        let pin_pairs = [
            [WorkerId(0), WorkerId(0)],
            [first, WorkerId(0)],
            [live_a, WorkerId(0)],
            [first, live_a],
            [live_a, last],
            [first, last],
            [live_a, live_b],
        ];
        let leased_choices = [WorkerId(0), first, last, live_a];
        for &pins in &pin_pairs {
            for &tie in &ties {
                for &leased in &leased_choices {
                    for oldest in [0u64, 50] {
                        let base = Entry {
                            pins,
                            expires_at_micros: u64::MAX,
                            touched_at_micros: 100,
                            recovery: Recovery::Latest,
                            claim: WorkerId(0),
                            leased,
                            claimed_at: 0,
                            oldest_reader_micros: oldest,
                            tie,
                            hidden_reader: false,
                        };
                        let mut got = base;
                        let mut expected = base;
                        let got_keep = got.unpin(&departed);
                        let exp_keep = reference_unpin(&mut expected, &workers);
                        assert_eq!(
                            got_keep, exp_keep,
                            "count={count} pins={pins:?} tie={tie:?}"
                        );
                        assert_eq!(got.pins, expected.pins);
                        assert_eq!(got.tie, expected.tie);
                        assert_eq!(got.hidden_reader, expected.hidden_reader);
                    }
                }
            }
        }

        // Full SessionTable::forget_workers parity across pins[0], pins[1], and absent entries.
        let table = SessionTable::new(RULE.sweep_micros);
        let put_two = |key: u64, second: WorkerId, first_pin: WorkerId| {
            table.lookup(s(key), 10, &RULE);
            table.dispatched(s(key), SessionVerdict::Pinned, second, 0);
            table.lookup(s(key), 20, &RULE);
            table.dispatched(s(key), SessionVerdict::Pinned, first_pin, 0);
        };
        put_two(1, live_a, first);
        put_two(2, last, live_a);
        put_two(3, last, first);
        put_two(4, live_b, live_a);
        table.lookup(s(5), 10, &RULE);
        table.dispatched(s(5), SessionVerdict::Pinned, first, 0);

        // Seed absent list with departed workers and one surviving absent worker.
        for &w in workers.iter().take(12) {
            table.left(w);
        }
        table.left(live_b);
        let expected_absent_before = workers.len().min(12) + 1;
        assert_eq!(table.absent(), expected_absent_before);

        table.forget_workers(&workers);
        if count == 0 {
            assert_eq!(table.pins(s(1)), Some([first, live_a]));
            assert_eq!(table.pins(s(2)), Some([live_a, last]));
            assert_eq!(table.pins(s(3)), Some([first, last]));
            assert_eq!(table.pins(s(4)), Some([live_a, live_b]));
            assert_eq!(table.pins(s(5)), Some([first, WorkerId(0)]));
            assert_eq!(table.absent(), 1);
        } else {
            assert_eq!(table.pins(s(1)), Some([live_a, WorkerId(0)]));
            assert_eq!(table.pins(s(2)), Some([live_a, WorkerId(0)]));
            assert_eq!(table.pins(s(3)), None);
            assert_eq!(table.pins(s(4)), Some([live_a, live_b]));
            assert_eq!(table.pins(s(5)), None);
            assert_eq!(table.absent(), 1, "only live_b remains absent");
        }
    }

    // All-zero slice returns early without clearing absent entries; mixed zero + real IDs works.
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(1), 10, &RULE);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(5), 0);
    table.left(WorkerId(5));
    table.forget_workers(&[WorkerId(0); 12]);
    assert_eq!(table.pins(s(1)), Some([WorkerId(5), WorkerId(0)]));
    assert_eq!(table.absent(), 1);

    let mut mixed: Vec<WorkerId> = (1..=10).map(WorkerId).collect();
    mixed.push(WorkerId(0));
    mixed.push(WorkerId(5));
    table.forget_workers(&mixed);
    assert_eq!(table.pins(s(1)), None);
    assert_eq!(table.absent(), 0);
}

#[test]
fn sweep_ending_many_absences_unpins_departed_workers_and_keeps_live_ones() {
    let live_a = WorkerId(20_001);
    let live_b = WorkerId(20_002);
    let still_absent = WorkerId(20_003);

    for count in [0usize, 1, 8, 9, 256] {
        let table = SessionTable::new(RULE.sweep_micros).with_absence(300);
        let departed: Vec<WorkerId> = (1..=count as u64).map(WorkerId).collect();
        let first = departed.first().copied().unwrap_or(WorkerId(30_001));
        let last = departed.last().copied().unwrap_or(WorkerId(30_002));

        let put_two = |key: u64, second: WorkerId, first_pin: WorkerId, at: u64| {
            table.lookup(s(key), at, &RULE);
            table.dispatched(s(key), SessionVerdict::Pinned, second, 0);
            table.lookup(s(key), at, &RULE);
            table.dispatched(s(key), SessionVerdict::Pinned, first_pin, 0);
        };
        put_two(1, live_a, first, 10);
        put_two(2, last, live_a, 10);
        put_two(3, last, first, 10);
        put_two(4, live_b, live_a, 10);
        // Key 5 expires by idle TTL (1_100) at t = 1_100 while keys 1..=4 are renewed to 1_500.
        put_two(5, live_b, live_a, 10);

        for &w in &departed {
            table.left(w);
        }
        // Stamp absence end times at t = 100 (absence_micros = 300 -> ends at 400).
        table.sweep_due(100);
        assert_eq!(table.absent(), count);

        // Renew keys 1..=4 at t = 500 (expires_at = 1_500) so they survive idle sweep at t = 1_100.
        for key in 1..=4 {
            table.lookup(s(key), 500, &RULE);
        }
        table.left(still_absent);
        table.sweep_due(1_100);
        assert_eq!(table.absent(), 1, "departed ended, still_absent stamped");

        if count == 0 {
            assert_eq!(table.pins(s(1)), Some([first, live_a]));
            assert_eq!(table.pins(s(2)), Some([live_a, last]));
            assert_eq!(table.pins(s(3)), Some([first, last]));
        } else {
            assert_eq!(table.pins(s(1)), Some([live_a, WorkerId(0)]));
            assert_eq!(table.pins(s(2)), Some([live_a, WorkerId(0)]));
            assert_eq!(table.pins(s(3)), None);
        }
        assert_eq!(table.pins(s(4)), Some([live_a, live_b]));
        assert_eq!(table.pins(s(5)), None, "idle-expired session swept");
    }
}

#[test]
#[ignore = "a cost, not a check"]
fn bench_forget_workers_large_departure() {
    let sessions: u64 = std::env::var("BENCH_SESSIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(65_536);
    let departed_n: u64 = std::env::var("BENCH_WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let iters: usize = std::env::var("BENCH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);

    let table = SessionTable::new(RULE.sweep_micros).with_shards(16);
    for k in 1..=sessions {
        let w1 = WorkerId(10_000 + (k % 512));
        let w2 = WorkerId(20_000 + (k % 512));
        table.lookup(s(k), 10, &RULE);
        table.dispatched(s(k), SessionVerdict::Pinned, w1, 0);
        table.dispatched(s(k), SessionVerdict::Pinned, w2, 0);
    }
    let departed: Vec<WorkerId> = (1..=departed_n).map(WorkerId).collect();
    for _ in 0..iters {
        table.forget_workers(black_box(&departed));
    }
    assert_eq!(table.len(), sessions as usize);
}
