use super::*;

mod claims;
mod expiry;
#[cfg(debug_assertions)]
mod invariants;
mod membership;
mod room_back;
mod shards;
mod vocabulary;

impl SessionTable {
    pub(crate) fn absent(&self) -> usize {
        self.absent.lock().len()
    }

    fn renamed(&self) -> usize {
        self.renamed.read().len()
    }
}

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
    table.lookup(s(7), 20, &RULE);
    table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(table.pins(s(7)), Some([WorkerId(1), WorkerId(0)]));
    // A worker outside the pins (the pins were unroutable) leads.
    table.lookup(s(7), 30, &RULE);
    table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(2), 0);
    assert_eq!(table.pins(s(7)), Some([WorkerId(2), WorkerId(1)]));
    // A failover hit leaves the unroutable pin first. A respill to that failover swaps the pins.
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

/// In either recovery mode a move fronts a nonzero target on an existing key before commit.
#[test]
fn a_respills_move_fronts_the_worker_taken_and_makes_no_entry() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(7), 10, &rule);
        table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(1), 0);
        table.respilled(s(7), WorkerId(2), 0);
        assert_eq!(table.pins(s(7)), Some([WorkerId(2), WorkerId(1)]));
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

/// Both reads precede either move. The final pins must match those from the two commits alone.
#[test]
fn two_respills_of_one_capped_pin_both_front_the_later_one_last() {
    let ends = [true, false].map(|moved| {
        let table = SessionTable::new(RULE.sweep_micros);
        table.lookup(s(7), 10, &RULE);
        table.dispatched(s(7), SessionVerdict::Pinned, WorkerId(1), 0);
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

/// The claim's own commit confirms it on the claimed worker or withdraws it elsewhere.
#[test]
fn a_respills_move_beside_an_open_claim_ends_where_the_commits_alone_end() {
    let (claimed, taken) = (WorkerId(1), WorkerId(2));
    for rule in [RULE, ORIGINAL] {
        for lands in [claimed, WorkerId(3)] {
            for claim_first in [true, false] {
                let ends = [true, false].map(|moved| {
                    let table = SessionTable::new(rule.sweep_micros);
                    let seen = table.lookup(s(1), 10, &rule);
                    assert_eq!(
                        table.claim(s(1), seen, claimed, 0, &rule),
                        Claim::Made(claimed)
                    );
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

/// B reads second but dispatches first. Its failover hit cannot consume A's respill verdict.
#[test]
fn a_respill_verdict_travels_with_its_decision_past_another_decisions_reading() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(9), 10, &RULE);
    table.dispatched(s(9), SessionVerdict::Pinned, WorkerId(1), 0);
    table.lookup(s(9), 20, &RULE);
    table.dispatched(s(9), SessionVerdict::Pinned, WorkerId(2), 0);
    assert_eq!(table.pins(s(9)), Some([WorkerId(2), WorkerId(1)]));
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

/// Mix the counter across the bits used to select a shard.
fn mixed(count: u64) -> Session {
    s(count.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
}

/// Even if no sweep is due, the first `sweep_due` confines later lookups to their key's shard.
#[test]
fn a_read_leaves_every_sweep_to_the_hosts_pass_once_one_has_run() {
    let table = SessionTable::new(RULE.sweep_micros).with_shards(8);
    let pin = |key: u64, at: u64| {
        table.lookup(mixed(key), at, &RULE);
        table.dispatched(mixed(key), SessionVerdict::Pinned, WorkerId(key), 0);
    };
    pin(1, 0);
    pin(2, 1_100);
    assert_eq!(table.pins(mixed(1)), None, "a read swept");
    assert_eq!(table.len(), 1);
    // The host must keep calling to reclaim expired keys that lookups skip.
    table.sweep_due(1_150);
    assert_eq!(table.len(), 1);
    pin(3, 9_000);
    pin(4, 9_500);
    assert_eq!(table.pins_at(mixed(2), 9_500), [WorkerId(0); 2]);
    assert_eq!(table.len(), 3, "the key past its end is held for the pass");
    table.sweep_due(9_600);
    assert_eq!(table.pins(mixed(2)), None, "the pass dropped it");
    assert_eq!(table.len(), 2);
}
