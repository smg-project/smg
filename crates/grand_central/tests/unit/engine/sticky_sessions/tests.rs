use super::*;

mod claims;
mod expiry;
mod membership;
mod shards;

impl SessionTable {
    /// How many workers the table holds as absent, for the cases.
    pub(crate) fn absent(&self) -> usize {
        self.absent.lock().len()
    }

    /// How many ids the table remembers workers had.
    fn renamed(&self) -> usize {
        self.renamed.read().len()
    }
}

/// A session of the table's own cases, by its value.
fn s(value: u64) -> Session {
    Session::from_raw(value)
}

const RULE: SessionRule = SessionRule {
    assignment: Assignment::Delegate,
    inflight_cap: 2,
    ttl_micros: Some(1_000),
    sweep_micros: 100,
    recovery: Recovery::Latest,
    rule_placed: RulePlaced::Told,
    sides: SessionSides::Any,
};

const ORIGINAL: SessionRule = SessionRule {
    recovery: Recovery::Original,
    ..RULE
};

#[test]
fn the_latest_dispatch_leads_and_the_one_before_it_is_the_failover() {
    let table = SessionTable::new(RULE.sweep_micros);
    assert_eq!(table.lookup(s(7), 10, &RULE), [WorkerId(0); 2]);
    table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(table.pins(s(7)), Some([WorkerId(1), WorkerId(0)]));
    // A hit on the preferred pin changes nothing.
    table.lookup(s(7), 20, &RULE);
    table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(table.pins(s(7)), Some([WorkerId(1), WorkerId(0)]));
    // A worker outside the pins (the pins were unroutable) leads.
    table.lookup(s(7), 30, &RULE);
    table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(2), 0);
    assert_eq!(table.pins(s(7)), Some([WorkerId(2), WorkerId(1)]));
    // The failover taken while the preferred one is unroutable keeps the
    // order; a respill to it makes it the preferred one.
    table.lookup(s(7), 40, &RULE);
    table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(table.pins(s(7)), Some([WorkerId(2), WorkerId(1)]));
    table.lookup(s(7), 50, &RULE);
    table.dispatched(s(7), SessionVerdict::Respill, WorkerId(1), 0);
    assert_eq!(table.pins(s(7)), Some([WorkerId(1), WorkerId(2)]));
}

#[test]
fn under_original_recovery_the_first_worker_keeps_the_lead() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(3), 10, &ORIGINAL);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(1), 0);
    table.lookup(s(3), 20, &ORIGINAL);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(2), 0);
    assert_eq!(table.pins(s(3)), Some([WorkerId(1), WorkerId(2)]));
    // A third worker evicts the oldest.
    table.lookup(s(3), 30, &ORIGINAL);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(3), 0);
    assert_eq!(table.pins(s(3)), Some([WorkerId(2), WorkerId(3)]));
}

#[test]
fn an_empty_key_or_target_writes_nothing() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.dispatched(s(0), SessionVerdict::Pinned, WorkerId(1), 0);
    table.dispatched(s(4), SessionVerdict::Pinned, WorkerId(0), 0);
    assert!(table.is_empty());
}

/// A respill's move, written ahead of its commit, fronts the worker
/// taken under either recovery, as the commit does. It makes no entry:
/// an empty key, an empty worker and a key the table holds no more
/// write nothing.
#[test]
fn a_respills_move_fronts_the_worker_taken_and_makes_no_entry() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(7), 10, &rule);
        table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(1), 0);
        table.respilled(s(7), WorkerId(2), 0);
        assert_eq!(table.pins(s(7)), Some([WorkerId(2), WorkerId(1)]));
        // The worker that leads already: nothing moves, and the commit
        // finds the pins in place.
        table.respilled(s(7), WorkerId(2), 0);
        table.dispatched(s(7), SessionVerdict::Respill, WorkerId(2), 0);
        assert_eq!(table.pins(s(7)), Some([WorkerId(2), WorkerId(1)]));
        table.respilled(s(0), WorkerId(3), 0);
        table.respilled(s(7), WorkerId(0), 0);
        table.respilled(s(8), WorkerId(3), 0);
        assert_eq!(table.pins(s(7)), Some([WorkerId(2), WorkerId(1)]));
        assert_eq!((table.pins(s(8)), table.len()), (None, 1));
    }
}

/// Two decisions read one pin at its cap, and each takes another
/// worker. Both front, the later one last, and their commits front in
/// their own order: the pins end where the two commits alone leave
/// them.
#[test]
fn two_respills_of_one_capped_pin_both_front_the_later_one_last() {
    let ends = [true, false].map(|moved| {
        let table = SessionTable::new(RULE.sweep_micros);
        table.lookup(s(7), 10, &RULE);
        table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(1), 0);
        // Both decisions read the pin ahead of either's move.
        let read = [20, 21].map(|now| table.lookup(s(7), now, &RULE));
        assert_eq!(read, [[WorkerId(1), WorkerId(0)]; 2]);
        if moved {
            table.respilled(s(7), WorkerId(2), 0);
            table.respilled(s(7), WorkerId(3), 0);
            assert_eq!(table.pins(s(7)), Some([WorkerId(3), WorkerId(2)]));
        }
        // The later decision's request is sent first.
        table.dispatched(s(7), SessionVerdict::Respill, WorkerId(3), 0);
        table.dispatched(s(7), SessionVerdict::Respill, WorkerId(2), 0);
        table.pins(s(7))
    });
    assert_eq!(ends, [Some([WorkerId(2), WorkerId(3)]); 2]);
}

/// A respill's move beside a claim no commit has confirmed leaves the
/// claim to its own commit. On the claimed worker that commit confirms
/// it, and elsewhere it withdraws it. Whichever of the two commits
/// comes first, under either recovery, the pins end where the two
/// commits alone leave them.
#[test]
fn a_respills_move_beside_an_open_claim_ends_where_the_commits_alone_end() {
    let (claimed, taken) = (WorkerId(1), WorkerId(2));
    for rule in [RULE, ORIGINAL] {
        for lands in [claimed, WorkerId(3)] {
            for claim_first in [true, false] {
                let ends = [true, false].map(|moved| {
                    let table = SessionTable::new(rule.sweep_micros);
                    let seen = table.lookup(s(1), 10, &rule);
                    assert_eq!(table.claim(s(1), seen, claimed, 0), Claim::Made(claimed));
                    if moved {
                        table.respilled(s(1), taken, 0);
                        assert_eq!(table.pins(s(1)), Some([taken, claimed]));
                    }
                    let claims = SessionVerdict::Claimed(claimed);
                    if claim_first {
                        table.dispatched(s(1), claims, lands, 0);
                    }
                    table.dispatched(s(1), SessionVerdict::Respill, taken, 0);
                    if !claim_first {
                        table.dispatched(s(1), claims, lands, 0);
                    }
                    table.pins(s(1))
                });
                assert_eq!(
                    ends[0], ends[1],
                    "{:?}: the claim's commit on {lands:?}, first: {claim_first}",
                    rule.recovery
                );
                assert_eq!(ends[0].map(|pins| pins.contains(&taken)), Some(true));
            }
        }
    }
}

/// Two decisions on one key interleave: A reads, B reads, A notes its
/// respill, B dispatches onto the failover pin (a hit, its instant is
/// not the note's), then A dispatches onto it (the respill). The note is
/// keyed by the decision instant and consumed by its own dispatch alone.
#[test]
fn a_respill_verdict_travels_with_its_decision_past_another_decisions_reading() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(9), 10, &RULE);
    table.dispatched(s(9), SessionVerdict::Pinned, WorkerId(1), 0);
    table.lookup(s(9), 20, &RULE);
    table.dispatched(s(9), SessionVerdict::Pinned, WorkerId(2), 0);
    assert_eq!(table.pins(s(9)), Some([WorkerId(2), WorkerId(1)]));
    // A decides a respill onto the failover, B reads the key and takes
    // the failover as a plain hit, B commits first: B's hit leaves the
    // pins, A's respill fronts the failover whatever came between.
    table.lookup(s(9), 30, &RULE);
    table.lookup(s(9), 31, &RULE);
    table.dispatched(s(9), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(
        table.pins(s(9)),
        Some([WorkerId(2), WorkerId(1)]),
        "B's dispatch onto the failover is a hit"
    );
    table.dispatched(s(9), SessionVerdict::Respill, WorkerId(1), 0);
    assert_eq!(
        table.pins(s(9)),
        Some([WorkerId(1), WorkerId(2)]),
        "A's dispatch is the respill"
    );
}

/// A session of the sizing cases: a counter mixed over every bit, as a
/// session's value is.
fn mixed(count: u64) -> Session {
    s(count.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
}

/// A read sweeps where a sweep is due until a pass of the table's host
/// has run. From the pass's first run a read walks no shard but its
/// key's, however long a sweep has been due: a key past its end reads
/// as no pins and is held until the pass, which drops it.
#[test]
fn a_read_leaves_every_sweep_to_the_hosts_pass_once_one_has_run() {
    let table = SessionTable::new(RULE.sweep_micros).with_shards(8);
    let pin = |key: u64, at: u64| {
        table.lookup(mixed(key), at, &RULE);
        table.dispatched(mixed(key), SessionVerdict::Pinned, WorkerId(key), 0);
    };
    // No pass has run: the read at 1 100 sweeps the key past its end.
    pin(1, 0);
    pin(2, 1_100);
    assert_eq!(table.pins(mixed(1)), None, "a read swept");
    assert_eq!(table.len(), 1);
    // The pass runs, with no sweep due. Every sweep is its own now.
    table.sweep_due(1_150);
    assert_eq!(table.len(), 1);
    // Far past the second key's end and many sweep intervals on: reads
    // of other keys sweep nothing, and the key's own read finds none.
    pin(3, 9_000);
    pin(4, 9_500);
    assert_eq!(table.pins_at(mixed(2), 9_500), [WorkerId(0); 2]);
    assert_eq!(table.len(), 3, "the key past its end is held for the pass");
    table.sweep_due(9_600);
    assert_eq!(table.pins(mixed(2)), None, "the pass dropped it");
    assert_eq!(table.len(), 2);
}

/// A rule without a TTL, on a table no pass sweeps.
const NO_TTL: SessionRule = SessionRule {
    ttl_micros: None,
    sweep_micros: 0,
    ..ORIGINAL
};

/// Under a rule without a TTL a key whose claim is withdrawn with no
/// target gives its room back, where the claim's decision alone read it.
/// Under a TTL the key stays to its end.
#[test]
fn a_withdrawn_claims_key_gives_its_room_back_under_no_ttl() {
    let table = SessionTable::new(0);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10),
        Claim::Made(WorkerId(1))
    );
    assert_eq!(table.len(), 1);
    table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
    assert_eq!(table.len(), 0, "the key of the withdrawn claim left");
    assert_eq!(table.pins(s(1)), None);

    let pins = table.lookup(s(2), 20, &RULE);
    assert_eq!(
        table.claim(s(2), pins, WorkerId(2), 20),
        Claim::Made(WorkerId(2))
    );
    table.move_claim(s(2), WorkerId(2), WorkerId(0), 20);
    assert_eq!(table.len(), 1, "under a TTL the key stays to its end");
}

/// A key whose decision named no worker gives its room back under a rule
/// without a TTL, where that decision alone read it. A key that holds a
/// claim or a pin stays, and so does every key under a TTL.
#[test]
fn a_key_no_worker_was_named_for_gives_its_room_back_under_no_ttl() {
    let table = SessionTable::new(0);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(table.len(), 1);
    table.unplaced(s(1), pins, 10);
    assert_eq!(table.len(), 0, "the key no worker was named for left");

    let pins = table.lookup(s(2), 20, &NO_TTL);
    assert_eq!(
        table.claim(s(2), pins, WorkerId(2), 20),
        Claim::Made(WorkerId(2))
    );
    table.unplaced(s(2), pins, 20);
    let pins = table.lookup(s(3), 20, &NO_TTL);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(3), 20);
    table.unplaced(s(3), pins, 20);
    let pins = table.lookup(s(4), 20, &RULE);
    table.unplaced(s(4), pins, 20);
    assert_eq!(table.len(), 3, "a claim, a pin and a TTL keep their keys");
    assert_eq!(table.pins(s(2)), Some([WorkerId(2), WorkerId(0)]));
    assert_eq!(table.pins(s(3)), Some([WorkerId(3), WorkerId(0)]));
}

/// A key a second request read stays behind the withdrawal of the first
/// request's claim: the second request followed that claim, and its
/// dispatch pins the key. The second request reads at a later instant,
/// or at the first one's own.
#[test]
fn a_request_sent_behind_a_withdrawn_claim_pins_its_key_under_no_ttl() {
    for second in [20, 10] {
        let table = SessionTable::new(0);
        let pins = table.lookup(s(1), 10, &NO_TTL);
        assert_eq!(
            table.claim(s(1), pins, WorkerId(1), 10),
            Claim::Made(WorkerId(1))
        );
        assert_eq!(
            table.lookup(s(1), second, &NO_TTL),
            [WorkerId(1), WorkerId(0)],
            "the second request follows the claim"
        );
        table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), second);
        assert_eq!(
            table.lookup(s(1), 30, &NO_TTL),
            [WorkerId(1), WorkerId(0)],
            "the key follows the worker its second request, read at {second}, was sent to"
        );
    }
}

/// A key a second request read stays where that request names no
/// worker: the first request's claim and dispatch pin the key. The
/// second request reads at a later instant, or at the first one's own.
#[test]
fn a_claim_behind_another_decisions_end_pins_its_key_under_no_ttl() {
    for second in [20, 10] {
        let table = SessionTable::new(0);
        let pins = table.lookup(s(1), 10, &NO_TTL);
        let read = table.lookup(s(1), second, &NO_TTL);
        table.unplaced(s(1), read, second);
        assert_eq!(
            table.claim(s(1), pins, WorkerId(1), 10),
            Claim::Made(WorkerId(1))
        );
        table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
        assert_eq!(
            table.lookup(s(1), 30, &NO_TTL),
            [WorkerId(1), WorkerId(0)],
            "the key follows the worker its first request claimed, beside a read at {second}"
        );
    }
}

/// A pair's decode call reads the key its first decision read, at a later
/// instant or at that decision's own, and is told under that decision's
/// lease. The key stays behind the withdrawal of the first decision's
/// claim, and the call's dispatch pins it.
#[test]
fn a_decode_call_behind_its_pairs_withdrawn_claim_pins_its_key_under_no_ttl() {
    for call in [20, 10] {
        let table = SessionTable::new(0);
        let pins = table.lookup(s(1), 10, &NO_TTL);
        assert_eq!(
            table.claim(s(1), pins, WorkerId(1), 10),
            Claim::Made(WorkerId(1))
        );
        assert_eq!(
            table.lookup(s(1), call, &NO_TTL),
            [WorkerId(1), WorkerId(0)],
            "the decode call follows its first decision's claim"
        );
        table.told_under(s(1), None, call, 10, WorkerId(1));
        table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
        assert_eq!(table.len(), 1, "the key its decode call read stays");
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), call);
        assert_eq!(
            table.lookup(s(1), 30, &NO_TTL),
            [WorkerId(1), WorkerId(0)],
            "the key follows the worker its decode call, read at {call}, was sent to"
        );
    }
}

/// A key whose last pin was a forgotten worker's leaves the table, and
/// the request that reads it next makes it again. A request that read the
/// pin before that follows the second request's claim by its own claim
/// call, at the same instant: the key stays behind the withdrawal of that
/// claim, and the follower's dispatch pins it.
#[test]
fn a_request_that_follows_a_claim_on_a_key_made_again_pins_its_key_under_no_ttl() {
    let table = SessionTable::new(0);
    table.lookup(s(1), 5, &NO_TTL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(9), 5);
    let read = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(read, [WorkerId(9), WorkerId(0)]);
    table.forget_workers(&[WorkerId(9)]);
    assert_eq!(table.len(), 0, "the key of the forgotten worker left");
    let pins = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10),
        Claim::Made(WorkerId(1))
    );
    assert_eq!(
        table.claim(s(1), read, WorkerId(2), 10),
        Claim::Standing(WorkerId(1), [WorkerId(1), WorkerId(0)]),
        "the request that read the forgotten pin follows the claim"
    );
    table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its first request was sent to"
    );
}

/// A request that read a forgotten worker's pin names no worker, beside a
/// second request that read the key made again at the same instant: the
/// key stays, and the second request's claim and dispatch pin it.
#[test]
fn a_claim_on_a_key_made_again_stands_behind_another_requests_end_under_no_ttl() {
    let table = SessionTable::new(0);
    table.lookup(s(1), 5, &NO_TTL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(9), 5);
    let read = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(read, [WorkerId(9), WorkerId(0)]);
    table.forget_workers(&[WorkerId(9)]);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    table.unplaced(s(1), read, 10);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its second request claimed"
    );
}

/// A request reads a key that holds no pin. Another request claims a
/// worker in that life, and the worker is forgotten: the key leaves the
/// table. A third request that reads the key at the first one's instant
/// begins a new life. The first request names no worker: its end leaves
/// the life it did not read, and the third request's claim and dispatch
/// pin the key.
#[test]
fn a_request_that_names_no_worker_leaves_a_life_begun_since_its_read_under_no_ttl() {
    let table = SessionTable::new(0);
    let read = table.lookup(s(1), 10, &NO_TTL);
    let other = table.lookup(s(1), 11, &NO_TTL);
    assert_eq!(
        table.claim(s(1), other, WorkerId(9), 11),
        Claim::Made(WorkerId(9))
    );
    table.forget_workers(&[WorkerId(9)]);
    assert_eq!(table.len(), 0, "the key of the forgotten worker left");
    let pins = table.lookup(s(1), 10, &NO_TTL);
    table.unplaced(s(1), read, 10);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its third request claimed"
    );
}

/// The same behind a pin: the request sent to the forgotten worker pinned
/// the key before the worker left.
#[test]
fn a_request_that_names_no_worker_leaves_a_life_begun_since_a_pin_left_under_no_ttl() {
    let table = SessionTable::new(0);
    let read = table.lookup(s(1), 10, &NO_TTL);
    let other = table.lookup(s(1), 11, &NO_TTL);
    assert_eq!(
        table.claim(s(1), other, WorkerId(9), 11),
        Claim::Made(WorkerId(9))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(9)), WorkerId(9), 11);
    table.forget_workers(&[WorkerId(9)]);
    assert_eq!(table.len(), 0, "the key of the forgotten worker left");
    let pins = table.lookup(s(1), 10, &NO_TTL);
    table.unplaced(s(1), read, 10);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its third request claimed"
    );
}

/// A request whose claim lands in a life begun since its read, at its own
/// instant, has its commit refused: the withdrawal leaves that life, and
/// the claim and dispatch of the request that began it pin the key.
#[test]
fn a_withdrawn_claim_leaves_a_life_begun_since_its_read_under_no_ttl() {
    let table = SessionTable::new(0);
    let read = table.lookup(s(1), 10, &NO_TTL);
    let other = table.lookup(s(1), 11, &NO_TTL);
    assert_eq!(
        table.claim(s(1), other, WorkerId(9), 11),
        Claim::Made(WorkerId(9))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(9)), WorkerId(9), 11);
    table.forget_workers(&[WorkerId(9)]);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(
        table.claim(s(1), read, WorkerId(2), 10),
        Claim::Made(WorkerId(2))
    );
    table.move_claim(s(1), WorkerId(2), WorkerId(0), 10);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its third request claimed"
    );
}

/// A request whose read a full table kept no row for names no worker.
/// Room came back meanwhile, and another request began the key's life at
/// the same instant: the first request's end leaves that life, and the
/// other's claim and dispatch pin the key.
#[test]
fn a_read_a_full_table_refused_leaves_a_life_begun_since_under_no_ttl() {
    let table = SessionTable::new(0);
    table.lookup(s(2), 5, &NO_TTL);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(9), 5);
    // The count stands for the keys no test inserts: the table is full.
    table.held.0.store(KEYS, Ordering::Relaxed);
    let read = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(read, [WorkerId(0); 2]);
    assert_eq!(
        table.pins(s(1)),
        None,
        "a full table keeps no row of the read"
    );
    // The forgotten worker's key leaves, and room is back.
    table.forget_workers(&[WorkerId(9)]);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    table.unplaced(s(1), read, 10);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its other request claimed"
    );
}
