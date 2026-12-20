use super::*;

#[test]
fn an_older_requests_commit_on_the_owner_keeps_a_retrys_claim() {
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 0, &ORIGINAL);
    assert_eq!(
        table.claim(s(1), seen, WorkerId(1), 0, &ORIGINAL),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 0);
    let seen = table.lookup(s(1), 10, &ORIGINAL);
    assert_eq!(
        table.claim(s(1), seen, WorkerId(2), 0, &ORIGINAL),
        Claim::Made(WorkerId(2))
    );
    assert_eq!(table.pins(s(1)), Some([WorkerId(1), WorkerId(2)]));
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(
        table.pins(s(1)),
        Some([WorkerId(1), WorkerId(2)]),
        "the older request's commit on the owner leaves the claim standing"
    );
    assert_eq!(
        table.lookup(s(1), 20, &ORIGINAL),
        [WorkerId(1), WorkerId(2)]
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(2)), WorkerId(2), 0);
    assert_eq!(table.pins(s(1)), Some([WorkerId(1), WorkerId(2)]));
}

#[test]
fn the_first_claim_is_made_for_a_fresh_key_and_for_a_key_whose_pins_are_down() {
    let table = SessionTable::new(RULE.sweep_micros);
    let none = [WorkerId(0); 2];
    let seen = table.lookup(s(5), 10, &ORIGINAL);
    assert_eq!(
        table.claim(s(5), seen, WorkerId(3), 0, &ORIGINAL),
        Claim::Made(WorkerId(3)),
        "the first"
    );
    assert_eq!(
        table.claim(s(5), none, WorkerId(4), 0, &ORIGINAL),
        Claim::Standing(WorkerId(3), [WorkerId(3), WorkerId(0)]),
        "follows it"
    );
    assert_eq!(table.pins(s(5)), Some([WorkerId(3), WorkerId(0)]));
    table.dispatched(s(5), SessionVerdict::Claimed(WorkerId(3)), WorkerId(3), 0);
    table.dispatched(s(5), SessionVerdict::Pinned, WorkerId(4), 0);
    assert_eq!(
        table.pins(s(5)),
        Some([WorkerId(3), WorkerId(4)]),
        "a loser dispatched elsewhere is the failover"
    );
    let seen = table.lookup(s(5), 20, &ORIGINAL);
    assert_eq!(
        table.claim(s(5), seen, WorkerId(7), 0, &ORIGINAL),
        Claim::Made(WorkerId(7))
    );
    assert_eq!(table.pins(s(5)), Some([WorkerId(4), WorkerId(7)]));
    assert_eq!(
        table.claim(s(5), seen, WorkerId(8), 0, &ORIGINAL),
        Claim::Standing(WorkerId(7), [WorkerId(4), WorkerId(7)]),
        "the newcomer"
    );
    let seen = table.lookup(s(6), 30, &RULE);
    assert_eq!(
        table.claim(s(6), seen, WorkerId(1), 0, &RULE),
        Claim::Made(WorkerId(1))
    );
    assert_eq!(table.pins(s(6)), Some([WorkerId(1), WorkerId(0)]));
    assert_eq!(
        table.claim(s(0), none, WorkerId(9), 0, &RULE),
        Claim::Standing(WorkerId(9), none),
        "no key, no claim"
    );
    assert_eq!(table.len(), 2);
}

#[test]
fn a_claim_that_finds_no_new_pin_names_the_callers_own_worker() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(3), 10, &RULE);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(1), 0);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(2), 0);
    let seen = table.lookup(s(3), 20, &RULE);
    assert_eq!(seen, [WorkerId(2), WorkerId(1)]);
    table.dispatched(s(3), SessionVerdict::Respill, WorkerId(1), 0);
    let held = [WorkerId(1), WorkerId(2)];
    assert_eq!(
        table.claim(s(3), seen, WorkerId(7), 0, &RULE),
        Claim::Standing(WorkerId(7), held)
    );
    assert_eq!(table.pins(s(3)), Some(held), "nothing is recorded");
    assert_eq!(
        Claim::standing(&held, &seen, WorkerId(8)),
        Some(WorkerId(8))
    );
    assert_eq!(Claim::standing(&seen, &seen, WorkerId(8)), None);
}

#[test]
fn a_claim_whose_commit_landed_elsewhere_is_withdrawn_before_the_pins_move() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(1), 10, &ORIGINAL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    let seen = table.lookup(s(1), 20, &ORIGINAL);
    assert_eq!(
        table.claim(s(1), seen, WorkerId(2), 0, &ORIGINAL),
        Claim::Made(WorkerId(2))
    );
    assert_eq!(table.pins(s(1)), Some([WorkerId(1), WorkerId(2)]));
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(2)), WorkerId(3), 0);
    assert_eq!(
        table.pins(s(1)),
        Some([WorkerId(1), WorkerId(3)]),
        "the owner keeps the lead, the alternate is the failover"
    );
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(2), 10, &RULE);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(1), 0);
    let seen = table.lookup(s(2), 20, &RULE);
    assert_eq!(
        table.claim(s(2), seen, WorkerId(2), 0, &RULE),
        Claim::Made(WorkerId(2))
    );
    assert_eq!(table.pins(s(2)), Some([WorkerId(2), WorkerId(1)]));
    table.dispatched(s(2), SessionVerdict::Claimed(WorkerId(2)), WorkerId(3), 0);
    assert_eq!(table.pins(s(2)), Some([WorkerId(3), WorkerId(1)]));
    let seen = table.lookup(s(2), 30, &RULE);
    assert_eq!(
        table.claim(s(2), seen, WorkerId(4), 0, &RULE),
        Claim::Made(WorkerId(4))
    );
    table.dispatched(s(2), SessionVerdict::Claimed(WorkerId(4)), WorkerId(4), 0);
    assert_eq!(table.pins(s(2)), Some([WorkerId(4), WorkerId(3)]));
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(5), 0);
    assert_eq!(
        table.pins(s(2)),
        Some([WorkerId(5), WorkerId(4)]),
        "a confirmed claim served: the normal rule moves it"
    );
}

#[test]
fn a_pin_another_request_already_used_survives_the_claimants_commit_elsewhere() {
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 0, &ORIGINAL);
    assert_eq!(
        table.claim(s(1), seen, WorkerId(1), 0, &ORIGINAL),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(2), 0);
    assert_eq!(
        table.pins(s(1)),
        Some([WorkerId(1), WorkerId(2)]),
        "a pin another request already used survives the claimant's commit elsewhere"
    );
    assert_eq!(
        table.lookup(s(1), 10, &ORIGINAL),
        [WorkerId(1), WorkerId(2)]
    );
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(2), 0, &RULE);
    assert_eq!(
        table.claim(s(2), seen, WorkerId(1), 0, &RULE),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(1), 0);
    table.dispatched(s(2), SessionVerdict::Claimed(WorkerId(1)), WorkerId(2), 0);
    assert_eq!(table.pins(s(2)), Some([WorkerId(2), WorkerId(1)]));
}

#[test]
fn a_commit_elsewhere_by_another_request_leaves_the_claim_unconfirmed() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(1), 10, &ORIGINAL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    let seen = table.lookup(s(1), 20, &ORIGINAL);
    assert_eq!(
        table.claim(s(1), seen, WorkerId(2), 0, &ORIGINAL),
        Claim::Made(WorkerId(2))
    );
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(2)), WorkerId(3), 0);
    assert_eq!(
        table.pins(s(1)),
        Some([WorkerId(1), WorkerId(3)]),
        "a commit elsewhere by another request confirms nothing"
    );
}

#[test]
fn a_claim_moves_to_the_worker_its_decision_goes_to_while_it_is_unconfirmed() {
    let (id, pinned) = (WorkerId, SessionVerdict::Pinned);
    let cases = [
        (&RULE, [2, 1], [3, 1], [4, 1]),
        (&ORIGINAL, [1, 2], [1, 3], [1, 4]),
    ];
    for (rule, claimed, moved, committed) in cases {
        let table = SessionTable::new(RULE.sweep_micros);
        table.lookup(s(1), 10, rule);
        table.dispatched(s(1), pinned, id(1), 0);
        let seen = table.lookup(s(1), 20, rule);
        assert_eq!(table.claim(s(1), seen, id(2), 0, rule), Claim::Made(id(2)));
        assert_eq!(table.move_claim(s(1), id(9), id(3), 0), pinned);
        assert_eq!(table.pins(s(1)), Some(claimed.map(id)));
        let moved_to = SessionVerdict::Claimed(id(3));
        assert_eq!(table.move_claim(s(1), id(2), id(3), 0), moved_to);
        assert_eq!(table.pins(s(1)), Some(moved.map(id)));
        table.dispatched(s(1), SessionVerdict::Claimed(id(3)), id(4), 0);
        assert_eq!(table.pins(s(1)), Some(committed.map(id)));
        let seen = table.lookup(s(2), 10, rule);
        assert_eq!(table.claim(s(2), seen, id(2), 0, rule), Claim::Made(id(2)));
        assert_eq!(table.move_claim(s(2), id(2), id(0), 0), pinned);
        assert_eq!(table.pins(s(2)), Some([id(0); 2]));
        assert_eq!(table.claim(s(2), seen, id(5), 0, rule), Claim::Made(id(5)));
        table.dispatched(s(2), pinned, id(5), 0);
        assert_eq!(table.move_claim(s(2), id(5), id(6), 0), pinned);
        assert_eq!(table.pins(s(2)), Some([id(5), id(0)]));
        assert_eq!(table.move_claim(s(3), id(1), id(2), 0), pinned);
        assert_eq!(table.len(), 2);
    }
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &RULE);
    assert_eq!(table.claim(s(1), seen, id(2), 0, &RULE), Claim::Made(id(2)));
    table.dispatched(s(1), pinned, id(3), 0);
    assert_eq!(table.pins(s(1)), Some([id(3), id(2)]));
    assert_eq!(table.move_claim(s(1), id(2), id(3), 0), pinned);
    assert_eq!(table.pins(s(1)), Some([id(3), id(0)]));
    table.dispatched(s(1), SessionVerdict::Claimed(id(3)), id(9), 0);
    assert_eq!(table.pins(s(1)), Some([id(9), id(3)]));
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &ORIGINAL);
    assert_eq!(
        table.claim(s(1), seen, id(2), 0, &ORIGINAL),
        Claim::Made(id(2))
    );
    table.dispatched(s(1), pinned, id(3), 0);
    table.dispatched(s(1), pinned, id(4), 0);
    assert_eq!(table.pins(s(1)), Some([id(3), id(4)]));
    assert_eq!(table.move_claim(s(1), id(2), id(0), 0), pinned);
    assert_eq!(table.pins(s(1)), Some([id(3), id(4)]));
}

#[test]
fn a_word_of_an_older_lease_leaves_a_newer_claim_on_the_same_worker() {
    let (id, pinned) = (WorkerId, SessionVerdict::Pinned);
    for (rule, later) in [&RULE, &ORIGINAL]
        .into_iter()
        .flat_map(|rule| [(rule, 20), (rule, 1_200)])
    {
        let table = SessionTable::new(RULE.sweep_micros);
        let seen = table.lookup(s(1), 10, rule);
        assert_eq!(table.claim(s(1), seen, id(2), 10, rule), Claim::Made(id(2)));
        assert_eq!(table.move_claim(s(1), id(2), id(0), 10), pinned);
        let seen = table.lookup(s(1), later, rule);
        assert_eq!(seen, [id(0); 2]);
        assert_eq!(
            table.claim(s(1), seen, id(2), later, rule),
            Claim::Made(id(2))
        );
        assert_eq!(table.move_claim(s(1), id(2), id(0), 10), pinned);
        assert_eq!(table.pins(s(1)), Some([id(2), id(0)]));
        table.dispatched(s(1), SessionVerdict::Claimed(id(2)), id(3), 10);
        let (joined, left) = match (later, rule.recovery) {
            (20, Recovery::Latest) => ([id(3), id(2)], [id(3), id(0)]),
            (20, Recovery::Original) => ([id(2), id(3)], [id(3), id(0)]),
            _ => ([id(2), id(0)], [id(0); 2]),
        };
        assert_eq!(table.pins(s(1)), Some(joined), "{later}");
        assert_eq!(table.move_claim(s(1), id(2), id(0), later), pinned);
        assert_eq!(table.pins(s(1)), Some(left), "{later}");
    }
}

#[test]
fn a_word_that_states_no_instant_reaches_a_claim_by_its_worker() {
    let (id, pinned) = (WorkerId, SessionVerdict::Pinned);
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(2), 10, &RULE),
        Claim::Made(id(2))
    );
    assert_eq!(table.move_claim(s(1), id(2), id(0), 0), pinned);
    assert_eq!(table.pins(s(1)), Some([id(0); 2]));
    assert_eq!(
        table.claim(s(1), seen, id(2), 10, &RULE),
        Claim::Made(id(2))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(id(2)), id(3), 0);
    assert_eq!(table.pins(s(1)), Some([id(3), id(0)]));
    let seen = table.lookup(s(2), 10, &RULE);
    assert_eq!(table.claim(s(2), seen, id(2), 0, &RULE), Claim::Made(id(2)));
    assert_eq!(table.move_claim(s(2), id(2), id(0), 10), pinned);
    assert_eq!(table.pins(s(2)), Some([id(2), id(0)]));
    assert_eq!(table.move_claim(s(2), id(2), id(0), 0), pinned);
    assert_eq!(table.pins(s(2)), Some([id(0); 2]));
}

#[test]
fn a_moved_claim_keeps_the_instant_of_its_decisions_lease() {
    let (id, pinned) = (WorkerId, SessionVerdict::Pinned);
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(2), 10, &RULE),
        Claim::Made(id(2))
    );
    let moved = SessionVerdict::Claimed(id(3));
    assert_eq!(table.move_claim(s(1), id(2), id(3), 10), moved);
    assert_eq!(table.pins(s(1)), Some([id(3), id(0)]));
    assert_eq!(table.move_claim(s(1), id(3), id(0), 20), pinned);
    assert_eq!(table.pins(s(1)), Some([id(3), id(0)]), "another's");
    assert_eq!(table.move_claim(s(1), id(3), id(0), 10), pinned);
    assert_eq!(table.pins(s(1)), Some([id(0); 2]), "its own");
}

#[test]
fn a_withdrawn_claims_lease_told_again_moves_nothing() {
    let (id, pinned) = (WorkerId, SessionVerdict::Pinned);
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(2), 10, &RULE),
        Claim::Made(id(2))
    );
    assert_eq!(table.move_claim(s(1), id(2), id(0), 10), pinned);
    assert_eq!(table.pins(s(1)), Some([id(0); 2]));
    table.lookup(s(1), 20, &RULE);
    table.dispatched(s(1), pinned, id(3), 20);
    table.lookup(s(1), 30, &RULE);
    table.respilled(s(1), id(2), 30);
    assert_eq!(table.pins(s(1)), Some([id(2), id(3)]));
    assert_eq!(table.move_claim(s(1), id(2), id(0), 10), pinned);
    assert_eq!(table.pins(s(1)), Some([id(2), id(3)]), "the move's pin");
}

/// The claim's date is the low 32 bits of its lease's instant: the map's slot keeps its 72 bytes (8
/// key, 64 entry, fields 61). Two claims on one key and worker 2^32 microseconds apart read as one.
#[test]
fn a_claims_date_is_32_bits_and_the_maps_slot_keeps_its_size() {
    assert_eq!(size_of::<(u64, Entry)>(), 72);
    let (id, pinned) = (WorkerId, SessionVerdict::Pinned);
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(2), 10, &RULE),
        Claim::Made(id(2))
    );
    let later = 10 + (1_u64 << 32);
    let seen = table.lookup(s(1), later, &RULE);
    assert_eq!(seen, [id(0); 2], "the key started over");
    assert_eq!(
        table.claim(s(1), seen, id(2), later, &RULE),
        Claim::Made(id(2))
    );
    assert_eq!(table.move_claim(s(1), id(2), id(0), 10), pinned);
    assert_eq!(table.pins(s(1)), Some([id(0); 2]));
}

#[test]
fn a_decode_calls_claim_takes_the_date_of_its_pairs_lease() {
    let (id, pinned) = (WorkerId, SessionVerdict::Pinned);
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 40, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(2), 40, &RULE),
        Claim::Made(id(2))
    );
    table.told_under(s(1), Some(id(2)), 40, 0, id(0));
    assert_eq!(table.move_claim(s(1), id(2), id(0), 40), pinned);
    assert_eq!(table.pins(s(1)), Some([id(0); 2]), "the call's date");
    assert_eq!(
        table.claim(s(1), seen, id(2), 40, &RULE),
        Claim::Made(id(2))
    );
    table.told_under(s(1), Some(id(3)), 40, 10, id(0));
    assert_eq!(table.move_claim(s(1), id(2), id(0), 10), pinned);
    assert_eq!(table.pins(s(1)), Some([id(2), id(0)]), "dated by the call");
    table.told_under(s(1), Some(id(2)), 40, 10, id(0));
    assert_eq!(table.move_claim(s(1), id(2), id(0), 40), pinned);
    assert_eq!(
        table.pins(s(1)),
        Some([id(2), id(0)]),
        "by the call no more"
    );
    assert_eq!(table.move_claim(s(1), id(2), id(0), 10), pinned);
    assert_eq!(table.pins(s(1)), Some([id(0); 2]), "the lease's refusal");
    assert_eq!(
        table.claim(s(1), seen, id(2), 50, &RULE),
        Claim::Made(id(2))
    );
    table.told_under(s(1), Some(id(2)), 40, 10, id(0));
    assert_eq!(table.move_claim(s(1), id(2), id(0), 10), pinned);
    assert_eq!(table.pins(s(1)), Some([id(2), id(0)]), "another's claim");
    assert_eq!(table.move_claim(s(1), id(2), id(0), 50), pinned);
    assert_eq!(table.pins(s(1)), Some([id(0); 2]), "its own lease's");
    table.told_under(s(9), Some(id(2)), 40, 10, id(0));
    assert_eq!(table.len(), 1);
}

#[test]
fn a_dispatch_of_an_older_life_writes_nothing_into_the_keys_new_one() {
    let id = WorkerId;
    let verdicts = [
        SessionVerdict::Pinned,
        SessionVerdict::Respill,
        SessionVerdict::Claimed(id(1)),
        SessionVerdict::Claimed(id(2)),
    ];
    for rule in [RULE, ORIGINAL] {
        for verdict in verdicts {
            let table = SessionTable::new(rule.sweep_micros);
            let seen = table.lookup(s(7), 10, &rule);
            assert_eq!(
                table.claim(s(7), seen, id(1), 10, &rule),
                Claim::Made(id(1))
            );
            let seen = table.lookup(s(7), 5_000, &rule);
            assert_eq!(seen, [id(0); 2], "the key started over");
            assert_eq!(
                table.claim(s(7), seen, id(2), 5_000, &rule),
                Claim::Made(id(2))
            );
            for target in [id(1), id(2), id(3)] {
                table.dispatched(s(7), verdict, target, 10);
                let pins = table.pins(s(7));
                assert_eq!(pins, Some([id(2), id(0)]), "{verdict:?} {target:?}");
            }
            table.dispatched(s(7), SessionVerdict::Claimed(id(2)), id(4), 5_000);
            assert_eq!(table.pins(s(7)), Some([id(4), id(0)]), "{verdict:?}");
        }
    }
}

#[test]
fn a_dispatch_dated_at_its_lifes_first_instant_is_written() {
    let id = WorkerId;
    for (rule, behind) in [(RULE, [id(4), id(3)]), (ORIGINAL, [id(3), id(4)])] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(7), 10, &rule);
        let seen = table.lookup(s(7), 5_000, &rule);
        assert_eq!(
            table.claim(s(7), seen, id(2), 5_000, &rule),
            Claim::Made(id(2))
        );
        table.dispatched(s(7), SessionVerdict::Claimed(id(2)), id(3), 5_000);
        assert_eq!(table.pins(s(7)), Some([id(3), id(0)]));
        table.dispatched(s(7), SessionVerdict::Pinned, id(5), 4_999);
        assert_eq!(table.pins(s(7)), Some([id(3), id(0)]), "one before");
        table.dispatched(s(7), SessionVerdict::Pinned, id(4), 0);
        assert_eq!(table.pins(s(7)), Some(behind), "no instant");
    }
    // The compare is of whole instants. A word 71 minutes older, whose
    // low 32 bits stand above the life's, is an older life's all the same.
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(8), (1 << 32) + 5_000, &RULE);
    table.dispatched(s(8), SessionVerdict::Pinned, id(6), 10_000);
    assert_eq!(table.pins(s(8)), Some([id(0); 2]), "a whole instant");
}

#[test]
fn an_older_readers_dispatch_is_written_into_the_life_it_read() {
    let id = WorkerId;
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(7), 10, &RULE);
    assert_eq!(table.lookup(s(7), 5_200, &RULE), [id(0); 2]);
    let seen = table.lookup(s(7), 5_100, &RULE);
    assert_eq!(
        table.claim(s(7), seen, id(2), 5_100, &RULE),
        Claim::Made(id(2))
    );
    table.dispatched(s(7), SessionVerdict::Claimed(id(2)), id(3), 5_100);
    assert_eq!(table.pins(s(7)), Some([id(3), id(0)]), "the older reader");
    assert_eq!(table.pins_renewed(s(7), 5_050, &RULE), [id(3), id(0)]);
    table.dispatched(s(7), SessionVerdict::Pinned, id(4), 5_050);
    assert_eq!(table.pins(s(7)), Some([id(4), id(3)]), "a followed pin");
    table.lookup(s(7), 5_150, &RULE);
    table.dispatched(s(7), SessionVerdict::Pinned, id(5), 5_050);
    assert_eq!(table.pins(s(7)), Some([id(5), id(4)]), "a least");
    table.dispatched(s(7), SessionVerdict::Pinned, id(1), 5_049);
    assert_eq!(table.pins(s(7)), Some([id(5), id(4)]), "older than each");
    table.dispatched(s(7), SessionVerdict::Pinned, id(1), 10);
    assert_eq!(table.pins(s(7)), Some([id(5), id(4)]), "the older life");
}

#[test]
fn a_decode_calls_dispatch_is_written_under_its_pairs_lease() {
    let id = WorkerId;
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(7), 10, &RULE);
    let seen = table.lookup(s(7), 5_000, &RULE);
    assert_eq!(seen, [id(0); 2], "the key started over");
    assert_eq!(
        table.claim(s(7), seen, id(2), 5_000, &RULE),
        Claim::Made(id(2))
    );
    table.told_under(s(7), Some(id(2)), 5_000, 10, id(0));
    table.dispatched(s(7), SessionVerdict::Claimed(id(2)), id(3), 10);
    assert_eq!(table.pins(s(7)), Some([id(3), id(0)]), "with a claim");

    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(7), 10, &RULE);
    table.lookup(s(7), 4_000, &RULE);
    table.dispatched(s(7), SessionVerdict::Pinned, id(2), 4_000);
    assert_eq!(table.pins_renewed(s(7), 4_500, &RULE), [id(2), id(0)]);
    table.told_under(s(7), None, 4_500, 0, id(0));
    table.told_under(s(0), None, 4_500, 10, id(0));
    table.dispatched(s(7), SessionVerdict::Pinned, id(3), 10);
    assert_eq!(table.pins(s(7)), Some([id(2), id(0)]), "not told yet");
    table.told_under(s(7), None, 4_500, 10, id(0));
    table.dispatched(s(7), SessionVerdict::Pinned, id(3), 10);
    assert_eq!(table.pins(s(7)), Some([id(3), id(2)]), "with no claim");
    table.dispatched(s(7), SessionVerdict::Pinned, id(5), 9);
    assert_eq!(table.pins(s(7)), Some([id(3), id(2)]), "one before");
    table.told_under(s(7), None, 4_600, 3_000, id(0));
    table.dispatched(s(7), SessionVerdict::Pinned, id(4), 10);
    assert_eq!(table.pins(s(7)), Some([id(4), id(3)]), "never rises");
    assert_eq!(table.len(), 1);
}

#[test]
fn a_claim_call_reads_the_life_it_finds_and_its_dispatch_is_written() {
    let id = WorkerId;
    for (rule, behind) in [(RULE, [id(3), id(2)]), (ORIGINAL, [id(2), id(3)])] {
        let table = SessionTable::new(rule.sweep_micros);
        let seen = table.lookup(s(7), 10, &rule);
        assert_eq!(table.lookup(s(7), 5_000, &rule), [id(0); 2]);
        assert_eq!(
            table.claim(s(7), seen, id(1), 10, &rule),
            Claim::Made(id(1))
        );
        table.dispatched(s(7), SessionVerdict::Pinned, id(4), 9);
        assert_eq!(table.pins(s(7)), Some([id(1), id(0)]), "one before");
        table.dispatched(s(7), SessionVerdict::Claimed(id(1)), id(2), 10);
        assert_eq!(table.pins(s(7)), Some([id(2), id(0)]), "its claim goes");

        let table = SessionTable::new(rule.sweep_micros);
        let seen = table.lookup(s(7), 10, &rule);
        let newer = table.lookup(s(7), 5_000, &rule);
        assert_eq!(
            table.claim(s(7), newer, id(2), 5_000, &rule),
            Claim::Made(id(2))
        );
        let followed = Claim::Standing(id(2), [id(2), id(0)]);
        assert_eq!(table.claim(s(7), seen, id(1), 10, &rule), followed);
        table.dispatched(s(7), SessionVerdict::Pinned, id(2), 10);
        table.dispatched(s(7), SessionVerdict::Claimed(id(2)), id(3), 5_000);
        assert_eq!(table.pins(s(7)), Some(behind), "a claim it followed");

        let table = SessionTable::new(rule.sweep_micros);
        let seen = table.lookup(s(7), 10, &rule);
        assert_eq!(table.lookup(s(7), 5_000, &rule), [id(0); 2]);
        assert_eq!(table.claim(s(7), seen, id(1), 0, &rule), Claim::Made(id(1)));
        table.dispatched(s(7), SessionVerdict::Pinned, id(4), 10);
        assert_eq!(table.pins(s(7)), Some([id(1), id(0)]), "no instant");
    }
}

#[test]
fn a_move_at_the_cap_writes_nothing_into_a_life_its_decision_did_not_read() {
    let id = WorkerId;
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(7), 10, &rule);
        table.dispatched(s(7), SessionVerdict::Pinned, id(1), 10);
        assert_eq!(table.pins_renewed(s(7), 20, &rule), [id(1), id(0)]);
        let seen = table.lookup(s(7), 5_000, &rule);
        assert_eq!(
            table.claim(s(7), seen, id(5), 5_000, &rule),
            Claim::Made(id(5))
        );
        let kept = Some([id(5), id(0)]);
        table.respilled(s(7), id(2), 20);
        assert_eq!(table.pins(s(7)), kept, "no move");
        table.dispatched(s(7), SessionVerdict::Respill, id(3), 20);
        assert_eq!(table.pins(s(7)), kept, "no dispatch behind it");
        table.respilled(s(7), id(2), 5_000);
        assert_eq!(table.pins(s(7)), Some([id(2), id(5)]), "its reader's");
        table.respilled(s(7), id(4), 0);
        assert_eq!(table.pins(s(7)), Some([id(4), id(2)]), "no instant");
    }
}

#[test]
fn an_entry_a_claim_makes_again_takes_an_older_requests_dispatch() {
    let id = WorkerId;
    let table = SessionTable::new(RULE.sweep_micros);
    let first = table.lookup(s(7), 1_000, &RULE);
    let second = table.lookup(s(7), 1_010, &RULE);
    let third = table.lookup(s(7), 1_020, &RULE);
    assert_eq!(
        table.claim(s(7), first, id(1), 1_000, &RULE),
        Claim::Made(id(1))
    );
    table.lookup(s(8), 5_000, &RULE);
    assert_eq!(table.pins(s(7)), None, "swept");
    assert_eq!(
        table.claim(s(7), second, id(1), 1_010, &RULE),
        Claim::Made(id(1))
    );
    let ends = Some(([id(1), id(0)], SessionExpiry::At(2_100)));
    assert_eq!(table.held(s(7)), ends, "the end its claim gave");
    table.dispatched(s(7), SessionVerdict::Claimed(id(1)), id(1), 1_000);
    table.move_claim(s(7), id(1), id(0), 1_010);
    assert_eq!(table.pins(s(7)), Some([id(1), id(0)]), "nothing taken back");
    let followed = Claim::Standing(id(1), [id(1), id(0)]);
    assert_eq!(table.claim(s(7), third, id(2), 1_020, &RULE), followed);
}

#[test]
fn an_entry_a_claim_makes_again_takes_an_older_move_at_the_cap() {
    let id = WorkerId;
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(7), 1_000, &RULE);
    table.dispatched(s(7), SessionVerdict::Pinned, id(1), 1_000);
    assert_eq!(table.pins_renewed(s(7), 1_001, &RULE), [id(1), id(0)]);
    table.lookup(s(8), 3_000, &RULE);
    assert_eq!(table.pins(s(7)), None, "the first sweep");
    let first = table.lookup(s(7), 3_100, &RULE);
    let second = table.lookup(s(7), 3_200, &RULE);
    table.lookup(s(8), 6_000, &RULE);
    assert_eq!(table.pins(s(7)), None, "the second sweep");
    assert_eq!(
        table.claim(s(7), first, id(2), 3_100, &RULE),
        Claim::Made(id(2))
    );
    table.respilled(s(7), id(3), 1_001);
    let followed = Claim::Standing(id(3), [id(3), id(2)]);
    assert_eq!(table.claim(s(7), second, id(9), 3_200, &RULE), followed);
}

#[test]
fn an_entry_a_claim_makes_holds_its_pin_to_the_end_its_rule_gives() {
    let id = WorkerId;
    let (none, pinned) = ([id(0); 2], [id(1), id(0)]);
    let table = SessionTable::new(RULE.sweep_micros);
    assert_eq!(
        table.claim(s(7), none, id(1), 1_010, &RULE),
        Claim::Made(id(1))
    );
    let ends = |at| Some((pinned, SessionExpiry::At(at)));
    assert_eq!(table.held(s(7)), ends(2_100));
    assert_eq!(table.pins_at(s(7), 2_099), pinned);
    assert_eq!(table.pins_at(s(7), 2_100), none, "its end");
    table.sweep_due(1_500);
    assert_eq!(table.lookup(s(7), 1_550, &RULE), pinned);
    assert_eq!(table.held(s(7)), ends(2_600));
    let for_ever = SessionRule {
        ttl_micros: None,
        sweep_micros: 0,
        ..RULE
    };
    let made = table.claim(s(8), none, id(1), 1_010, &for_ever);
    assert_eq!(made, Claim::Made(id(1)));
    assert_eq!(table.held(s(8)), Some((pinned, SessionExpiry::Never)));
    table.dispatched(s(8), SessionVerdict::Pinned, id(2), 1_011);
    assert_eq!(table.pins(s(8)), Some([id(2), id(1)]));
    assert_eq!(table.claim(s(9), none, id(1), 0, &RULE), Claim::Made(id(1)));
    assert_eq!(table.held(s(9)), ends(1_000));
}

#[test]
fn a_claim_call_that_takes_no_claim_makes_an_entry_its_dispatch_pins() {
    let id = WorkerId;
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(7), 1_000, &RULE);
    table.dispatched(s(7), SessionVerdict::Pinned, id(9), 1_000);
    let read = table.lookup(s(7), 1_100, &RULE);
    assert_eq!(read, [id(9), id(0)]);
    table.forget_workers(&[id(9)]);
    assert_eq!(
        table.pins(s(7)),
        None,
        "the key of the forgotten worker left"
    );
    let own = Claim::Standing(id(2), [id(0); 2]);
    assert_eq!(table.claim(s(7), read, id(2), 1_100, &RULE), own);
    table.dispatched(s(7), SessionVerdict::Pinned, id(2), 1_100);
    assert_eq!(table.lookup(s(7), 1_200, &RULE), [id(2), id(0)]);
}

#[test]
fn a_decode_calls_date_is_written_into_no_life_the_call_did_not_read() {
    let id = WorkerId;
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(7), 10, &RULE);
    table.lookup(s(7), 20, &RULE);
    let seen = table.lookup(s(7), 5_000, &RULE);
    assert_eq!(
        table.claim(s(7), seen, id(2), 5_000, &RULE),
        Claim::Made(id(2))
    );
    table.told_under(s(7), None, 20, 10, id(0));
    table.dispatched(s(7), SessionVerdict::Pinned, id(3), 10);
    assert_eq!(table.pins(s(7)), Some([id(2), id(0)]), "not its life");
    table.told_under(s(7), None, 5_000, 10, id(0));
    table.dispatched(s(7), SessionVerdict::Pinned, id(3), 10);
    assert_eq!(table.pins(s(7)), Some([id(3), id(2)]), "its life");
}

#[test]
fn a_decode_calls_dispatch_takes_the_keys_pin_with_it_from_its_leases_first_claim() {
    let (id, claimed) = (WorkerId, SessionVerdict::Claimed);
    let called = |first: WorkerId| {
        let table = SessionTable::new(RULE.sweep_micros);
        let seen = table.lookup(s(1), 10, &RULE);
        assert_eq!(
            table.claim(s(1), seen, id(2), 10, &RULE),
            Claim::Made(id(2))
        );
        let seen = table.lookup(s(1), 40, &RULE);
        assert_eq!(
            table.claim(s(1), seen, id(3), 40, &RULE),
            Claim::Made(id(3))
        );
        table.told_under(s(1), Some(id(3)), 40, 10, first);
        assert_eq!(table.pins(s(1)), Some([id(3), id(2)]), "behind the call");
        table
    };
    let table = called(id(2));
    table.dispatched(s(1), claimed(id(3)), id(3), 10);
    assert_eq!(table.pins(s(1)), Some([id(3), id(0)]), "the call's worker");
    let table = called(id(0));
    table.dispatched(s(1), claimed(id(3)), id(3), 10);
    assert_eq!(table.pins(s(1)), Some([id(3), id(2)]), "no first claim");
    let table = called(id(2));
    table.dispatched(s(1), SessionVerdict::Pinned, id(2), 20);
    table.dispatched(s(1), claimed(id(3)), id(3), 10);
    assert_eq!(
        table.pins(s(1)),
        Some([id(3), id(2)]),
        "served on the first"
    );
    let table = called(id(2));
    table.dispatched(s(1), claimed(id(2)), id(2), 10);
    assert_eq!(table.pins(s(1)), Some([id(2), id(0)]), "the first worker");
    let table = called(id(2));
    table.dispatched(s(1), SessionVerdict::Pinned, id(2), 10);
    assert_eq!(
        table.pins(s(1)),
        Some([id(3), id(2)]),
        "another request of the instant"
    );
    let sent = [
        (10, id(0), "the lease's instant"),
        (10 + (1 << 32), id(0), "an instant alike in its low 32 bits"),
        (0, id(0), "no instant"),
        (20, id(2), "another instant"),
    ];
    for (at, first, site) in sent {
        let table = called(id(2));
        table.dispatched(s(1), SessionVerdict::Pinned, id(3), at);
        assert_eq!(table.pins(s(1)), Some([id(3), first]), "{site}");
    }
    let table = called(id(2));
    table.dispatched(s(1), claimed(id(3)), id(4), 10);
    assert_eq!(table.pins(s(1)), Some([id(4), id(2)]), "another target");
    let table = called(id(2));
    table.respilled(s(1), id(4), 0);
    table.dispatched(s(1), claimed(id(3)), id(3), 10);
    assert_eq!(table.pins(s(1)), Some([id(4), id(3)]), "behind a move");
    let table = called(id(2));
    assert_eq!(
        table.move_claim(s(1), id(3), id(0), 10),
        SessionVerdict::Pinned
    );
    assert_eq!(table.pins(s(1)), Some([id(2), id(0)]), "the refusal");
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(2), 10, &RULE),
        Claim::Made(id(2))
    );
    let seen = table.lookup(s(1), 40, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(3), 40, &RULE),
        Claim::Made(id(3))
    );
    table.dispatched(s(1), SessionVerdict::Pinned, id(2), 20);
    table.told_under(s(1), Some(id(3)), 40, 10, id(2));
    table.dispatched(s(1), claimed(id(3)), id(3), 10);
    assert_eq!(
        table.pins(s(1)),
        Some([id(3), id(2)]),
        "served ahead of the dating"
    );
}

#[test]
fn a_move_onto_the_leading_worker_keeps_both_pins_behind_the_leases_dispatch() {
    let (id, claimed) = (WorkerId, SessionVerdict::Claimed);
    for (rule, both) in [(&RULE, [id(3), id(2)]), (&ORIGINAL, [id(2), id(3)])] {
        let claims = || {
            let table = SessionTable::new(rule.sweep_micros);
            let seen = table.lookup(s(1), 10, rule);
            assert_eq!(table.claim(s(1), seen, id(2), 10, rule), Claim::Made(id(2)));
            let seen = table.lookup(s(1), 40, rule);
            assert_eq!(table.claim(s(1), seen, id(3), 40, rule), Claim::Made(id(3)));
            table
        };
        let called = || {
            let table = claims();
            table.told_under(s(1), Some(id(3)), 40, 10, id(2));
            assert_eq!(table.pins(s(1)), Some(both), "behind the call");
            table
        };
        let table = called();
        table.respilled(s(1), both[0], 20);
        table.dispatched(s(1), claimed(id(3)), id(3), 10);
        assert_eq!(table.pins(s(1)), Some(both), "the call's worker");
        let table = called();
        table.respilled(s(1), both[0], 20);
        table.dispatched(s(1), claimed(id(2)), id(2), 10);
        assert_eq!(table.pins(s(1)), Some(both), "the first worker");
        let table = claims();
        table.respilled(s(1), both[0], 20);
        table.told_under(s(1), Some(id(3)), 40, 10, id(2));
        table.dispatched(s(1), claimed(id(3)), id(3), 10);
        assert_eq!(table.pins(s(1)), Some(both), "ahead of the dating");
    }
}

#[test]
fn a_decode_calls_dispatch_leaves_the_pin_of_a_request_that_followed_the_first_claim() {
    let (id, claimed) = (WorkerId, SessionVerdict::Claimed);
    let (pinned, respill) = (SessionVerdict::Pinned, SessionVerdict::Respill);
    let sent = |rule: &SessionRule| {
        let table = SessionTable::new(rule.sweep_micros);
        let seen = table.lookup(s(1), 10, rule);
        assert_eq!(table.claim(s(1), seen, id(2), 10, rule), Claim::Made(id(2)));
        let seen = table.lookup(s(1), 40, rule);
        assert_eq!(table.claim(s(1), seen, id(3), 40, rule), Claim::Made(id(3)));
        table.told_under(s(1), Some(id(3)), 40, 10, id(2));
        table.dispatched(s(1), claimed(id(3)), id(3), 10);
        assert_eq!(table.pins(s(1)), Some([id(3), id(0)]), "the call's worker");
        table
    };
    for (rule, both) in [(&RULE, [id(3), id(2)]), (&ORIGINAL, [id(2), id(3)])] {
        let table = sent(rule);
        table.dispatched(s(1), pinned, id(2), 20);
        assert_eq!(table.pins(s(1)), Some(both), "where it stood");
        let table = sent(rule);
        table.dispatched(s(1), pinned, id(4), 30);
        table.dispatched(s(1), pinned, id(2), 20);
        let joined = match rule.recovery {
            Recovery::Latest => [id(2), id(4)],
            Recovery::Original => [id(4), id(2)],
        };
        assert_eq!(table.pins(s(1)), Some(joined), "behind a third worker");
        let table = sent(rule);
        table.dispatched(s(1), respill, id(3), 30);
        table.dispatched(s(1), pinned, id(2), 20);
        assert_eq!(
            table.pins(s(1)),
            Some([id(3), id(2)]),
            "behind a respill on the call's worker"
        );
        let table = sent(rule);
        table.respilled(s(1), id(3), 0);
        table.dispatched(s(1), pinned, id(2), 20);
        assert_eq!(
            table.pins(s(1)),
            Some([id(3), id(2)]),
            "behind a move onto the call's worker"
        );
        let table = sent(rule);
        table.rename_worker(id(2), id(5));
        table.dispatched(s(1), pinned, id(2), 20);
        let renamed = both.map(|pin| if pin == id(2) { id(5) } else { pin });
        assert_eq!(table.pins(s(1)), Some(renamed), "under the id that stands");
        let table = sent(rule);
        table.forget_workers(&[id(2)]);
        table.dispatched(s(1), pinned, id(2), 20);
        let forgotten = match rule.recovery {
            Recovery::Latest => [id(2), id(3)],
            Recovery::Original => [id(3), id(2)],
        };
        assert_eq!(table.pins(s(1)), Some(forgotten), "behind a forget");
    }
}

#[test]
fn a_decode_calls_tie_to_its_leases_first_claim_reads_no_instant_a_rename_and_a_forget() {
    let (id, claimed) = (WorkerId, SessionVerdict::Claimed);
    let undated = || {
        let table = SessionTable::new(RULE.sweep_micros);
        let seen = table.lookup(s(1), 10, &RULE);
        assert_eq!(table.claim(s(1), seen, id(2), 0, &RULE), Claim::Made(id(2)));
        let seen = table.lookup(s(1), 40, &RULE);
        assert_eq!(
            table.claim(s(1), seen, id(3), 40, &RULE),
            Claim::Made(id(3))
        );
        table.told_under(s(1), Some(id(3)), 40, 0, id(2));
        assert_eq!(table.pins(s(1)), Some([id(3), id(2)]), "behind the call");
        table
    };
    let table = undated();
    table.dispatched(s(1), claimed(id(3)), id(3), 0);
    assert_eq!(table.pins(s(1)), Some([id(3), id(0)]), "by the id alone");
    let table = undated();
    table.dispatched(s(1), claimed(id(2)), id(2), 0);
    assert_eq!(
        table.pins(s(1)),
        Some([id(3), id(2)]),
        "no instant, no take-back"
    );
    let called = || {
        let table = SessionTable::new(RULE.sweep_micros);
        let seen = table.lookup(s(1), 10, &RULE);
        assert_eq!(
            table.claim(s(1), seen, id(2), 10, &RULE),
            Claim::Made(id(2))
        );
        let seen = table.lookup(s(1), 40, &RULE);
        assert_eq!(
            table.claim(s(1), seen, id(3), 40, &RULE),
            Claim::Made(id(3))
        );
        table.told_under(s(1), Some(id(3)), 40, 10, id(2));
        table
    };
    let table = called();
    table.rename_worker(id(2), id(5));
    assert_eq!(table.pins(s(1)), Some([id(3), id(5)]), "renamed");
    table.dispatched(s(1), claimed(id(3)), id(3), 10);
    assert_eq!(table.pins(s(1)), Some([id(3), id(0)]), "the tie follows");
    let table = called();
    table.forget_workers(&[id(2)]);
    assert_eq!(table.pins(s(1)), Some([id(3), id(0)]), "forgotten");
    table.dispatched(s(1), claimed(id(3)), id(3), 10);
    assert_eq!(table.pins(s(1)), Some([id(3), id(0)]), "nothing more");
}

#[test]
fn a_tied_dispatch_on_the_id_a_worker_had_withdraws_the_calls_claim() {
    let (id, claimed) = (WorkerId, SessionVerdict::Claimed);
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(2), 10, &RULE),
        Claim::Made(id(2))
    );
    let seen = table.lookup(s(1), 40, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(3), 40, &RULE),
        Claim::Made(id(3))
    );
    table.told_under(s(1), Some(id(3)), 40, 10, id(2));
    table.rename_worker(id(2), id(5));
    assert_eq!(table.pins(s(1)), Some([id(3), id(5)]), "renamed");
    table.dispatched(s(1), claimed(id(2)), id(2), 10);
    assert_eq!(table.pins(s(1)), Some([id(5), id(0)]), "the first worker");
    let verdict = table.move_claim(s(1), id(3), id(7), 10);
    assert_eq!(verdict, SessionVerdict::Pinned, "no claim to move");
    assert_eq!(table.pins(s(1)), Some([id(5), id(0)]), "nothing moved");
}

#[test]
fn a_decode_calls_dispatch_leaves_a_claim_that_is_not_its_leases_first() {
    let (id, claimed) = (WorkerId, SessionVerdict::Claimed);
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(2), 10, &RULE),
        Claim::Made(id(2))
    );
    let seen = table.lookup(s(1), 5_000, &RULE);
    assert_eq!(seen, [id(0); 2], "the key starts over");
    assert_eq!(
        table.claim(s(1), seen, id(2), 5_000, &RULE),
        Claim::Made(id(2))
    );
    let seen = table.lookup(s(1), 5_040, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(3), 5_040, &RULE),
        Claim::Made(id(3))
    );
    table.told_under(s(1), Some(id(3)), 5_040, 10, id(2));
    table.dispatched(s(1), claimed(id(3)), id(3), 10);
    assert_eq!(table.pins(s(1)), Some([id(3), id(2)]), "a later claim");
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(2), 10, &RULE),
        Claim::Made(id(2))
    );
    let seen = table.lookup(s(2), 20, &RULE);
    assert_eq!(
        table.claim(s(2), seen, id(5), 20, &RULE),
        Claim::Made(id(5))
    );
    let seen = table.lookup(s(1), 40, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(3), 40, &RULE),
        Claim::Made(id(3))
    );
    let seen = table.lookup(s(2), 41, &RULE);
    assert_eq!(
        table.claim(s(2), seen, id(6), 41, &RULE),
        Claim::Made(id(6))
    );
    table.told_under(s(1), Some(id(3)), 40, 10, id(2));
    table.dispatched(s(1), claimed(id(3)), id(3), 10);
    assert_eq!(table.pins(s(1)), Some([id(3), id(2)]), "the word taken");
}

#[test]
fn a_claim_on_pins_that_moved_follows_their_first_newcomer_past_its_own_pick() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(5), 0);
        let read = [WorkerId(5), WorkerId(0)];
        assert_eq!(table.lookup(s(1), 20, &rule), read);
        let commits = match rule.recovery {
            Recovery::Latest => [7, 9],
            Recovery::Original => [9, 7],
        };
        for worker in commits {
            table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(worker), 0);
        }
        let held = [WorkerId(9), WorkerId(7)];
        assert_eq!(table.pins(s(1)), Some(held));
        let claim = table.claim(s(1), read, WorkerId(7), 0, &rule);
        assert_eq!(claim, Claim::Standing(WorkerId(9), held));
        assert_eq!(table.pins(s(1)), Some(held), "nothing is written");
    }
}

#[test]
fn a_claim_of_a_pin_its_decision_read_is_no_claim() {
    for rule in [RULE, ORIGINAL] {
        let claimed = || {
            let table = SessionTable::new(rule.sweep_micros);
            table.lookup(s(1), 10, &rule);
            table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(5), 0);
            table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
            let read = table.lookup(s(1), 20, &rule);
            let pick = read[1];
            let claim = table.claim(s(1), read, pick, 0, &rule);
            assert_eq!(claim, Claim::Standing(pick, read));
            assert_eq!(table.pins(s(1)), Some(read), "nothing is written");
            (table, read, pick)
        };
        let (table, read, pick) = claimed();
        table.dispatched(s(1), SessionVerdict::Pinned, pick, 0);
        assert_eq!(table.pins(s(1)), Some(read), "the pins stay as read");
        let (table, read, pick) = claimed();
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(9), 0);
        let moved = match rule.recovery {
            Recovery::Latest => [WorkerId(9), read[0]],
            Recovery::Original => [pick, WorkerId(9)],
        };
        assert_eq!(table.pins(s(1)), Some(moved), "as a pin's alternate");
    }
}

#[test]
fn a_claim_of_a_keys_one_pin_leaves_it_behind_a_commit_elsewhere() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(5), 0);
        let read = table.lookup(s(1), 20, &rule);
        assert_eq!(read, [WorkerId(5), WorkerId(0)]);
        let claim = table.claim(s(1), read, WorkerId(5), 0, &rule);
        assert_eq!(claim, Claim::Standing(WorkerId(5), read));
        assert_eq!(table.pins(s(1)), Some(read), "nothing is written");
        table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(5)), WorkerId(9), 0);
        let kept = match rule.recovery {
            Recovery::Latest => [WorkerId(9), WorkerId(5)],
            Recovery::Original => [WorkerId(5), WorkerId(9)],
        };
        assert_eq!(table.pins(s(1)), Some(kept), "the served pin stays");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_settled_keys_pins_are_read_and_renewed_for_a_follow_with_no_lease() {
    let id = WorkerId;
    let tables = [0, 1].map(|_| {
        let table = SessionTable::new(RULE.sweep_micros);
        let seen = table.lookup(s(7), 10, &RULE);
        assert_eq!(
            table.claim(s(7), seen, id(2), 10, &RULE),
            Claim::Made(id(2))
        );
        table
    });
    let [table, twin] = &tables;
    assert_eq!(table.pins_settled(s(7)), [id(0); 2], "a claim stands");
    assert!(!table.renew_followed(s(7), 20, &RULE, [id(2), id(0)]));
    assert_eq!(table.held(s(7)), twin.held(s(7)), "nothing is written");
    for table in &tables {
        table.dispatched(s(7), SessionVerdict::Claimed(id(2)), id(2), 10);
    }
    let pins = table.pins_settled(s(7));
    assert_eq!(
        pins,
        [id(2), id(0)],
        "the claim confirmed, the key is settled"
    );
    assert_eq!(table.held(s(7)), twin.held(s(7)), "the read writes nothing");
    let before = table.held(s(7));
    table.dispatched(s(7), SessionVerdict::Pinned, id(2), 20);
    assert_eq!(table.held(s(7)), before, "the dispatch writes nothing");
    assert_eq!(twin.pins_renewed(s(7), 300, &RULE), pins);
    assert!(table.renew_followed(s(7), 300, &RULE, pins));
    assert_eq!(table.held(s(7)), twin.held(s(7)), "one renewal");
    assert_ne!(table.held(s(7)), before, "the key's end moved");
    let renewed = table.held(s(7));
    assert!(!table.renew_followed(s(7), 400, &RULE, [id(3), id(0)]));
    assert_eq!(table.held(s(7)), renewed, "other pins: nothing is written");
    assert_eq!(table.pins_settled(s(7)), pins, "the read asks no instant");
    assert!(!table.renew_followed(s(7), u64::MAX - 1, &RULE, pins));
    assert_eq!(
        table.held(s(7)),
        renewed,
        "past its end: nothing is written"
    );
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(7), 10, &RULE);
    assert_eq!(
        table.claim(s(7), seen, id(2), 10, &RULE),
        Claim::Made(id(2))
    );
    let seen = table.lookup(s(7), 40, &RULE);
    assert_eq!(
        table.claim(s(7), seen, id(3), 40, &RULE),
        Claim::Made(id(3))
    );
    let back = table.move_claim(s(7), id(3), id(0), 40);
    assert_eq!(back, SessionVerdict::Pinned);
    assert_eq!(table.pins(s(7)), Some([id(2), id(0)]), "the first pin");
    assert_eq!(table.pins_settled(s(7)), [id(0); 2], "tied yet");
    table.dispatched(s(7), SessionVerdict::Pinned, id(2), 50);
    assert_eq!(table.pins_settled(s(7)), [id(2), id(0)], "served");
    assert_eq!(table.lookup(s(8), 10, &RULE), [id(0); 2]);
    assert!(!table.renew_followed(s(8), 20, &RULE, [id(0); 2]), "no pin");
}
