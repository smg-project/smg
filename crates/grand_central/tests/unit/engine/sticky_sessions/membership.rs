use super::*;

#[test]
fn a_forgotten_worker_leaves_every_pin_and_a_key_with_no_pin_left_leaves_the_table() {
    let table = SessionTable::new(RULE.sweep_micros);
    for (key, first, second) in [(1, 1, 2), (2, 2, 0), (3, 2, 1), (4, 3, 0)] {
        table.lookup(s(key), 10, &ORIGINAL);
        table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(first), 0);
        if second != 0 {
            table.lookup(s(key), 20, &ORIGINAL);
            table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(second), 0);
        }
    }
    assert_eq!(table.pins(s(3)), Some([WorkerId(2), WorkerId(1)]));
    table.forget_workers(&[WorkerId(2)]);
    assert_eq!(
        table.pins(s(1)),
        Some([WorkerId(1), WorkerId(0)]),
        "the failover slot went"
    );
    assert_eq!(table.pins(s(2)), None, "its only pin went");
    assert_eq!(
        table.pins(s(3)),
        Some([WorkerId(1), WorkerId(0)]),
        "the failover is the owner"
    );
    assert_eq!(
        table.pins(s(4)),
        Some([WorkerId(3), WorkerId(0)]),
        "untouched"
    );
    assert_eq!(table.len(), 3);
    table.forget_workers(&[WorkerId(0)]);
    assert_eq!(table.len(), 3, "the empty id is never a pin");
}

#[test]
fn a_forgotten_workers_walk_keeps_a_key_read_and_not_yet_claimed() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(1), 10, &RULE);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(4), 0);
    table.forget_workers(&[WorkerId(0)]);
    table.forget_workers(&[WorkerId(4)]);
    assert_eq!(table.pins(s(1)), Some([WorkerId(0); 2]));
    assert_eq!(table.pins(s(2)), None);
}

#[test]
fn a_claim_renamed_with_its_worker_is_confirmed_or_withdrawn_by_its_lease() {
    let table = SessionTable::new(ORIGINAL.sweep_micros);
    for key in [7, 8] {
        assert_eq!(table.lookup(s(key), 10, &ORIGINAL), [WorkerId(0); 2]);
        let claim = table.claim(s(key), [WorkerId(0); 2], WorkerId(1), 0, &ORIGINAL);
        assert_eq!(claim, Claim::Made(WorkerId(1)));
    }
    table.rename_worker(WorkerId(1), WorkerId(11));
    let renamed = Some([WorkerId(11), WorkerId(0)]);
    assert_eq!((table.pins(s(7)), table.pins(s(8))), (renamed, renamed));
    table.dispatched(s(7), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 0);
    assert_eq!(table.pins(s(7)), renamed);
    table.dispatched(s(7), SessionVerdict::Claimed(WorkerId(1)), WorkerId(2), 0);
    assert_eq!(table.pins(s(7)), Some([WorkerId(11), WorkerId(2)]));
    table.dispatched(s(8), SessionVerdict::Claimed(WorkerId(1)), WorkerId(2), 0);
    assert_eq!(table.pins(s(8)), Some([WorkerId(2), WorkerId(0)]));
}

#[test]
fn a_dispatch_on_the_id_a_worker_had_moves_the_pins_under_the_current_id() {
    let table = SessionTable::new(RULE.sweep_micros);
    for (key, worker) in [(1, 1), (2, 2)] {
        table.lookup(s(key), 10, &RULE);
        table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(worker), 0);
    }
    table.rename_worker(WorkerId(1), WorkerId(11));
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(table.pins(s(1)), Some([WorkerId(11), WorkerId(0)]));
    table.dispatched(s(2), SessionVerdict::Respill, WorkerId(1), 0);
    assert_eq!(table.pins(s(2)), Some([WorkerId(11), WorkerId(2)]));
    table.rename_worker(WorkerId(11), WorkerId(21));
    table.dispatched(s(1), SessionVerdict::Respill, WorkerId(1), 0);
    assert_eq!(table.pins(s(1)), Some([WorkerId(21), WorkerId(0)]));
    table.rename_worker(WorkerId(21), WorkerId(1));
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(11), 0);
    assert_eq!(table.pins(s(2)), Some([WorkerId(1), WorkerId(2)]));
    assert_eq!(table.renamed(), 2, "the two ids it left behind");
}

#[test]
fn a_respills_move_on_the_id_a_worker_had_fronts_the_current_id() {
    let table = SessionTable::new(RULE.sweep_micros);
    for key in [1, 2, 4] {
        table.lookup(s(key), 10, &RULE);
        table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(2), 0);
    }
    table.lookup(s(3), 10, &RULE);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(4), 0);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(2), 0);
    assert_eq!(table.pins(s(3)), Some([WorkerId(2), WorkerId(4)]));
    table.rename_worker(WorkerId(1), WorkerId(11));
    table.respilled(s(1), WorkerId(1), 0);
    assert_eq!(table.pins(s(1)), Some([WorkerId(11), WorkerId(2)]));
    table.remember(WorkerId(3), WorkerId(13));
    table.respilled(s(2), WorkerId(3), 0);
    assert_eq!(table.pins(s(2)), Some([WorkerId(13), WorkerId(2)]));
    table.remember(WorkerId(4), WorkerId(14));
    table.respilled(s(3), WorkerId(4), 0);
    assert_eq!(table.pins(s(3)), Some([WorkerId(4), WorkerId(2)]));
    table.respilled(s(4), WorkerId(5), 0);
    assert_eq!(table.pins(s(4)), Some([WorkerId(5), WorkerId(2)]));
    for (had, current) in [(3, 13), (4, 14), (5, 15)] {
        table.rename_worker(WorkerId(had), WorkerId(current));
    }
    for (key, had, current) in [(1, 1, 11), (2, 3, 13), (3, 4, 14), (4, 5, 15)] {
        let led = Some([WorkerId(current), WorkerId(2)]);
        assert_eq!(table.pins(s(key)), led, "key {key} behind the renames");
        table.dispatched(s(key), SessionVerdict::Respill, WorkerId(had), 0);
        assert_eq!(table.pins(s(key)), led, "key {key} behind its dispatch");
    }
}

#[test]
fn a_claim_on_the_id_a_worker_had_pins_the_current_id() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.rename_worker(WorkerId(1), WorkerId(11));
        table.remember(WorkerId(3), WorkerId(13));
        let claims = [(1, 1, 11), (2, 1, 11), (3, 3, 13), (4, 3, 13)];
        for (key, had, current) in claims {
            assert_eq!(table.lookup(s(key), 10, &rule), [WorkerId(0); 2]);
            let claim = table.claim(s(key), [WorkerId(0); 2], WorkerId(had), 0, &rule);
            assert_eq!(
                claim,
                Claim::Made(WorkerId(had)),
                "the id the decision read"
            );
            let led = Some([WorkerId(current), WorkerId(0)]);
            assert_eq!(
                table.pins(s(key)),
                led,
                "key {key} claims the id that stands"
            );
        }
        table.rename_worker(WorkerId(3), WorkerId(13));
        for (key, had, current) in claims {
            let claimed = SessionVerdict::Claimed(WorkerId(had));
            if key % 2 == 1 {
                table.dispatched(s(key), claimed, WorkerId(had), 0);
                let led = Some([WorkerId(current), WorkerId(0)]);
                assert_eq!(table.pins(s(key)), led, "key {key} is confirmed");
                table.dispatched(s(key), claimed, WorkerId(2), 0);
                let both = match rule.recovery {
                    Recovery::Latest => [WorkerId(2), WorkerId(current)],
                    Recovery::Original => [WorkerId(current), WorkerId(2)],
                };
                assert_eq!(table.pins(s(key)), Some(both), "key {key} keeps its pin");
            } else {
                table.dispatched(s(key), claimed, WorkerId(2), 0);
                let alone = Some([WorkerId(2), WorkerId(0)]);
                assert_eq!(table.pins(s(key)), alone, "key {key} is withdrawn");
            }
        }
    }
}

#[test]
fn a_claim_on_a_worker_pinned_under_the_current_id_writes_nothing() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
        table.rename_worker(WorkerId(1), WorkerId(11));
        let pins = [WorkerId(11), WorkerId(0)];
        assert_eq!(table.lookup(s(1), 20, &rule), pins);
        let claim = table.claim(s(1), pins, WorkerId(1), 0, &rule);
        assert_eq!(claim, Claim::Standing(WorkerId(1), pins));
        assert_eq!(table.pins(s(1)), Some(pins), "nothing is written");
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
        assert_eq!(table.pins(s(1)), Some(pins));
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(2), 0);
        let both = match rule.recovery {
            Recovery::Latest => [WorkerId(2), WorkerId(11)],
            Recovery::Original => [WorkerId(11), WorkerId(2)],
        };
        assert_eq!(table.pins(s(1)), Some(both));
    }
}

#[test]
fn a_moved_claim_on_the_id_a_worker_had_pins_the_current_id() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        for key in [1, 2, 3] {
            table.lookup(s(key), 10, &rule);
            let claim = table.claim(s(key), [WorkerId(0); 2], WorkerId(5), 0, &rule);
            assert_eq!(claim, Claim::Made(WorkerId(5)));
        }
        table.rename_worker(WorkerId(1), WorkerId(11));
        table.remember(WorkerId(3), WorkerId(13));
        for (key, had, current) in [(1, 1, 11), (2, 1, 11), (3, 3, 13)] {
            let verdict = table.move_claim(s(key), WorkerId(5), WorkerId(had), 0);
            let claimed = SessionVerdict::Claimed(WorkerId(had));
            assert_eq!(verdict, claimed, "the id the decision read");
            let led = Some([WorkerId(current), WorkerId(0)]);
            assert_eq!(
                table.pins(s(key)),
                led,
                "key {key} claims the id that stands"
            );
        }
        table.rename_worker(WorkerId(3), WorkerId(13));
        for (key, had, current) in [(1, 1, 11), (3, 3, 13)] {
            table.dispatched(
                s(key),
                SessionVerdict::Claimed(WorkerId(had)),
                WorkerId(had),
                0,
            );
            let led = Some([WorkerId(current), WorkerId(0)]);
            assert_eq!(table.pins(s(key)), led, "key {key} is confirmed");
        }
        table.dispatched(s(2), SessionVerdict::Claimed(WorkerId(1)), WorkerId(2), 0);
        assert_eq!(
            table.pins(s(2)),
            Some([WorkerId(2), WorkerId(0)]),
            "withdrawn"
        );
        table.lookup(s(4), 10, &rule);
        table.dispatched(s(4), SessionVerdict::Pinned, WorkerId(11), 0);
        let pins = [WorkerId(11), WorkerId(0)];
        assert_eq!(
            table.claim(s(4), pins, WorkerId(5), 0, &rule),
            Claim::Made(WorkerId(5))
        );
        let verdict = table.move_claim(s(4), WorkerId(5), WorkerId(1), 0);
        assert_eq!(verdict, SessionVerdict::Pinned);
        assert_eq!(
            table.pins(s(4)),
            Some(pins),
            "the pin stands alone, and no claim"
        );
        table.dispatched(s(4), SessionVerdict::Pinned, WorkerId(1), 0);
        assert_eq!(table.pins(s(4)), Some(pins));
    }
}

#[test]
fn a_claim_behind_the_rename_of_the_keys_own_pin_answers_the_renamed_pin() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(5), 0);
        let seen = table.lookup(s(1), 20, &rule);
        assert_eq!(seen, [WorkerId(5), WorkerId(0)]);
        table.rename_worker(WorkerId(5), WorkerId(15));
        let renamed = [WorkerId(15), WorkerId(0)];
        let claim = table.claim(s(1), seen, WorkerId(2), 0, &rule);
        assert_eq!(claim, Claim::Standing(WorkerId(15), renamed));
        assert_eq!(table.pins(s(1)), Some(renamed), "nothing is claimed");
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(2), 0);
        let moved = match rule.recovery {
            Recovery::Latest => [WorkerId(2), WorkerId(15)],
            Recovery::Original => [WorkerId(15), WorkerId(2)],
        };
        assert_eq!(table.pins(s(1)), Some(moved));
    }
}

#[test]
fn a_claim_beside_a_pin_the_renames_walk_has_yet_to_reach_takes_the_walks_step() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        for (key, worker) in [(1, 1), (2, 3)] {
            table.lookup(s(key), 10, &rule);
            table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(worker), 0);
        }
        table.rename_worker(WorkerId(1), WorkerId(11));
        table.remember(WorkerId(11), WorkerId(21));
        table.remember(WorkerId(3), WorkerId(13));
        let orders = [(1, 11, 1, 21), (2, 3, 13, 13)];
        for (key, held, read, current) in orders {
            let pins = [WorkerId(held), WorkerId(0)];
            assert_eq!(table.lookup(s(key), 20, &rule), pins);
            let claim = table.claim(s(key), pins, WorkerId(read), 0, &rule);
            let led = [WorkerId(current), WorkerId(0)];
            assert_eq!(claim, Claim::Standing(WorkerId(read), led), "key {key}");
            assert_eq!(table.pins(s(key)), Some(led), "key {key}: the step alone");
        }
        table.rename_worker(WorkerId(11), WorkerId(21));
        table.rename_worker(WorkerId(3), WorkerId(13));
        for (key, _, read, current) in orders {
            let led = [WorkerId(current), WorkerId(0)];
            assert_eq!(table.pins(s(key)), Some(led), "key {key} behind the walk");
            table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(read), 0);
            assert_eq!(table.pins(s(key)), Some(led), "key {key} on its pick");
            table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(2), 0);
            let both = match rule.recovery {
                Recovery::Latest => [WorkerId(2), WorkerId(current)],
                Recovery::Original => [WorkerId(current), WorkerId(2)],
            };
            assert_eq!(table.pins(s(key)), Some(both), "key {key} keeps its pin");
        }
    }
}

#[test]
fn a_moved_claim_beside_a_pin_the_renames_walk_has_yet_to_reach_takes_the_walks_step() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
        table.rename_worker(WorkerId(1), WorkerId(11));
        let pins = [WorkerId(11), WorkerId(0)];
        let claim = table.claim(s(1), pins, WorkerId(5), 0, &rule);
        assert_eq!(claim, Claim::Made(WorkerId(5)));
        table.remember(WorkerId(11), WorkerId(21));
        let verdict = table.move_claim(s(1), WorkerId(5), WorkerId(1), 0);
        assert_eq!(verdict, SessionVerdict::Pinned);
        let led = [WorkerId(21), WorkerId(0)];
        assert_eq!(table.pins(s(1)), Some(led), "the pin alone, no claim");
        table.rename_worker(WorkerId(11), WorkerId(21));
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(2), 0);
        let both = match rule.recovery {
            Recovery::Latest => [WorkerId(2), WorkerId(21)],
            Recovery::Original => [WorkerId(21), WorkerId(2)],
        };
        assert_eq!(table.pins(s(1)), Some(both));
    }
}

#[test]
fn a_refusal_on_a_key_with_a_slot_free_takes_no_renames_step() {
    let (id, pinned) = (WorkerId, SessionVerdict::Pinned);
    let table = SessionTable::new(RULE.sweep_micros);
    let seen = table.lookup(s(1), 10, &RULE);
    assert_eq!(
        table.claim(s(1), seen, id(9), 10, &RULE),
        Claim::Made(id(9))
    );
    assert_eq!(table.move_claim(s(1), id(9), id(0), 10), pinned);
    table.lookup(s(1), 20, &RULE);
    table.dispatched(s(1), pinned, id(1), 20);
    table.remember(id(1), id(11));
    assert_eq!(table.move_claim(s(1), id(9), id(0), 10), pinned);
    assert_eq!(table.pins(s(1)), Some([id(1), id(0)]), "as written");
    table.rename_worker(id(1), id(11));
    assert_eq!(table.pins(s(1)), Some([id(11), id(0)]));
}

#[test]
fn a_commit_and_a_move_beside_a_pin_the_walk_has_yet_to_reach_pin_the_worker_once() {
    let table = SessionTable::new(RULE.sweep_micros);
    for key in [1, 2] {
        table.lookup(s(key), 10, &RULE);
        table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(1), 0);
        table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(4), 0);
    }
    table.rename_worker(WorkerId(1), WorkerId(11));
    table.remember(WorkerId(11), WorkerId(21));
    assert_eq!(table.pins(s(1)), Some([WorkerId(4), WorkerId(11)]));
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    let taken = Some([WorkerId(4), WorkerId(21)]);
    assert_eq!(table.pins(s(1)), taken, "the pins keep their order");
    table.respilled(s(2), WorkerId(1), 0);
    let fronted = Some([WorkerId(21), WorkerId(4)]);
    assert_eq!(table.pins(s(2)), fronted);
    table.rename_worker(WorkerId(11), WorkerId(21));
    assert_eq!(table.pins(s(1)), taken);
    assert_eq!(table.pins(s(2)), fronted);
    table.lookup(s(3), 10, &RULE);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(4), 0);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(5), 0);
    table.remember(WorkerId(5), WorkerId(15));
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(15), 0);
    let pins = Some([WorkerId(15), WorkerId(4)]);
    assert_eq!(table.pins(s(3)), pins, "the failover stays");
    table.rename_worker(WorkerId(5), WorkerId(15));
    assert_eq!(table.pins(s(3)), pins);
}

#[test]
fn a_key_that_holds_one_worker_twice_is_walked_by_its_first_write_that_asks() {
    for rule in [RULE, ORIGINAL] {
        for dispatch in [true, false] {
            let said = (rule.recovery, dispatch);
            let table = SessionTable::new(rule.sweep_micros);
            table.lookup(s(1), 10, &rule);
            table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
            table.rename_worker(WorkerId(1), WorkerId(11));
            let served = [WorkerId(11), WorkerId(0)];
            let claim = table.claim(s(1), served, WorkerId(21), 0, &rule);
            assert_eq!(claim, Claim::Made(WorkerId(21)), "{said:?}");
            table.remember(WorkerId(11), WorkerId(21));
            if dispatch {
                table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
                let one = [WorkerId(21), WorkerId(0)];
                assert_eq!(table.pins(s(1)), Some(one), "{said:?}: one pin");
            }
            table.respilled(s(1), WorkerId(2), 0);
            let moved = [WorkerId(2), WorkerId(21)];
            assert_eq!(table.pins(s(1)), Some(moved), "{said:?}: the move");
            table.rename_worker(WorkerId(11), WorkerId(21));
            let claimed = SessionVerdict::Claimed(WorkerId(21));
            table.dispatched(s(1), claimed, WorkerId(2), 0);
            assert_eq!(table.pins(s(1)), Some(moved), "{said:?}: the pin stands");
        }
    }
}

#[test]
fn a_mark_whose_pin_a_respill_dropped_goes_where_a_rename_brings_a_pin_under_it() {
    let table = SessionTable::new(ORIGINAL.sweep_micros);
    table.lookup(s(1), 10, &ORIGINAL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    let served = [WorkerId(1), WorkerId(0)];
    let claim = table.claim(s(1), served, WorkerId(11), 0, &ORIGINAL);
    assert_eq!(claim, Claim::Made(WorkerId(11)));
    table.respilled(s(1), WorkerId(2), 0);
    assert_eq!(table.pins(s(1)), Some([WorkerId(2), WorkerId(1)]));
    table.rename_worker(WorkerId(1), WorkerId(11));
    let moved = [WorkerId(2), WorkerId(11)];
    assert_eq!(table.pins(s(1)), Some(moved));
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(11)), WorkerId(2), 0);
    assert_eq!(table.pins(s(1)), Some(moved), "the served pin stands");
}

#[test]
fn a_respill_ahead_of_the_tables_word_drops_the_served_pin_under_latest() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(1), 10, &RULE);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    let served = [WorkerId(1), WorkerId(0)];
    let claim = table.claim(s(1), served, WorkerId(11), 0, &RULE);
    assert_eq!(claim, Claim::Made(WorkerId(11)));
    table.respilled(s(1), WorkerId(2), 0);
    assert_eq!(table.pins(s(1)), Some([WorkerId(2), WorkerId(11)]));
    table.rename_worker(WorkerId(1), WorkerId(11));
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(11)), WorkerId(2), 0);
    assert_eq!(table.pins(s(1)), Some([WorkerId(2), WorkerId(0)]));
}

#[test]
fn a_moved_claim_of_a_key_that_holds_one_worker_twice_is_read_on_the_walked_entry() {
    for rule in [RULE, ORIGINAL] {
        for paired in [5, 0] {
            let said = (rule.recovery, paired);
            let table = SessionTable::new(rule.sweep_micros);
            table.lookup(s(1), 10, &rule);
            table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
            table.rename_worker(WorkerId(1), WorkerId(11));
            let served = [WorkerId(11), WorkerId(0)];
            let claim = table.claim(s(1), served, WorkerId(21), 0, &rule);
            assert_eq!(claim, Claim::Made(WorkerId(21)), "{said:?}");
            table.remember(WorkerId(11), WorkerId(21));
            let verdict = table.move_claim(s(1), WorkerId(21), WorkerId(paired), 0);
            assert_eq!(verdict, SessionVerdict::Pinned, "{said:?}");
            let one = [WorkerId(21), WorkerId(0)];
            assert_eq!(table.pins(s(1)), Some(one), "{said:?}: one pin");
            table.rename_worker(WorkerId(11), WorkerId(21));
            assert_eq!(table.pins(s(1)), Some(one), "{said:?}");
            table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(5), 0);
            let both = match rule.recovery {
                Recovery::Latest => [WorkerId(5), WorkerId(21)],
                Recovery::Original => [WorkerId(21), WorkerId(5)],
            };
            assert_eq!(table.pins(s(1)), Some(both), "{said:?}");
        }
    }
}

#[test]
fn a_dispatch_on_a_claims_lease_meets_the_keys_pin_of_its_worker_inside_the_walk() {
    let table = SessionTable::new(ORIGINAL.sweep_micros);
    table.lookup(s(1), 10, &ORIGINAL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    let served = [WorkerId(1), WorkerId(0)];
    let claim = table.claim(s(1), served, WorkerId(11), 0, &ORIGINAL);
    assert_eq!(claim, Claim::Made(WorkerId(11)));
    table.respilled(s(1), WorkerId(2), 0);
    assert_eq!(table.pins(s(1)), Some([WorkerId(2), WorkerId(1)]));
    table.remember(WorkerId(1), WorkerId(11));
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(11)), WorkerId(11), 0);
    let taken = [WorkerId(2), WorkerId(11)];
    assert_eq!(table.pins(s(1)), Some(taken), "the failover taken");
    table.rename_worker(WorkerId(1), WorkerId(11));
    assert_eq!(table.pins(s(1)), Some(taken));
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(11)), WorkerId(2), 0);
    assert_eq!(table.pins(s(1)), Some(taken));
}

#[test]
fn a_claim_whose_step_renames_a_pin_answers_the_renamed_pin() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
        table.remember(WorkerId(1), WorkerId(11));
        let read = [WorkerId(1), WorkerId(0)];
        assert_eq!(table.lookup(s(1), 20, &rule), read);
        let claim = table.claim(s(1), read, WorkerId(2), 0, &rule);
        let led = [WorkerId(11), WorkerId(0)];
        assert_eq!(claim, Claim::Standing(WorkerId(11), led));
        assert_eq!(table.pins(s(1)), Some(led), "nothing is claimed");
        table.rename_worker(WorkerId(1), WorkerId(11));
        assert_eq!(table.pins(s(1)), Some(led));
    }
}

#[test]
fn a_claim_whose_step_makes_two_pins_one_answers_its_own_pick() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
        let served = [WorkerId(1), WorkerId(0)];
        let claim = table.claim(s(1), served, WorkerId(11), 0, &rule);
        assert_eq!(claim, Claim::Made(WorkerId(11)));
        let read = table.lookup(s(1), 20, &rule);
        assert!(read.contains(&WorkerId(1)) && read.contains(&WorkerId(11)));
        table.remember(WorkerId(1), WorkerId(11));
        let claim = table.claim(s(1), read, WorkerId(2), 0, &rule);
        let one = [WorkerId(11), WorkerId(0)];
        assert_eq!(claim, Claim::Standing(WorkerId(2), one));
        assert_eq!(table.pins(s(1)), Some(one), "nothing is claimed");
    }
}

#[test]
fn a_claim_on_pins_that_moved_names_the_newcomer_by_the_current_id() {
    for rule in [RULE, ORIGINAL] {
        let latest = rule.recovery == Recovery::Latest;
        let table = SessionTable::new(rule.sweep_micros);
        let keys: [(u64, &[u64], [u64; 2]); 2] = [
            (1, &[1], if latest { [11, 5] } else { [5, 11] }),
            (2, if latest { &[2, 1] } else { &[1, 2] }, [11, 2]),
        ];
        let read = [WorkerId(5), WorkerId(0)];
        for (key, commits, _) in keys {
            table.lookup(s(key), 10, &rule);
            table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(5), 0);
            assert_eq!(table.lookup(s(key), 20, &rule), read);
            for worker in commits {
                table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(*worker), 0);
            }
        }
        table.remember(WorkerId(1), WorkerId(11));
        for (key, _, walked) in keys {
            let walked = walked.map(WorkerId);
            assert_ne!(table.pins(s(key)), Some(walked), "key {key} is not walked");
            let claim = table.claim(s(key), read, WorkerId(2), 0, &rule);
            assert_eq!(claim, Claim::Standing(WorkerId(11), walked), "key {key}");
            assert_eq!(
                table.pins(s(key)),
                Some(walked),
                "key {key}: the step alone"
            );
        }
        table.rename_worker(WorkerId(1), WorkerId(11));
        for (key, _, walked) in keys {
            let walked = walked.map(WorkerId);
            assert_eq!(
                table.pins(s(key)),
                Some(walked),
                "key {key} behind the walk"
            );
        }
    }
}

#[test]
fn a_claim_on_pins_the_step_makes_the_ones_read_again_meets_its_workers_pin() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.rename_worker(WorkerId(3), WorkerId(1));
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(5), 0);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
        let read = table.lookup(s(1), 20, &rule);
        let served = match rule.recovery {
            Recovery::Latest => [WorkerId(1), WorkerId(5)],
            Recovery::Original => [WorkerId(5), WorkerId(1)],
        };
        assert_eq!(read, served);
        table.rename_worker(WorkerId(1), WorkerId(11));
        assert_ne!(table.pins(s(1)), Some(read), "the walk renamed the pin");
        table.remember(WorkerId(11), WorkerId(1));
        let claim = table.claim(s(1), read, WorkerId(3), 0, &rule);
        assert_eq!(claim, Claim::Standing(WorkerId(3), read));
        assert_eq!(table.pins(s(1)), Some(read), "the step alone");
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(2), 0);
        let both = match rule.recovery {
            Recovery::Latest => [WorkerId(2), WorkerId(1)],
            Recovery::Original => [WorkerId(1), WorkerId(2)],
        };
        assert_eq!(table.pins(s(1)), Some(both), "the key keeps its pin");
    }
}

#[test]
fn a_claim_on_pins_the_step_makes_the_ones_read_again_is_taken_for_a_new_worker() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(5), 0);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
        let read = table.lookup(s(1), 20, &rule);
        assert!(read.contains(&WorkerId(1)) && read.contains(&WorkerId(5)));
        table.rename_worker(WorkerId(1), WorkerId(11));
        assert_ne!(table.pins(s(1)), Some(read), "the walk renamed the pin");
        table.remember(WorkerId(11), WorkerId(1));
        let claim = table.claim(s(1), read, WorkerId(2), 0, &rule);
        assert_eq!(claim, Claim::Made(WorkerId(2)));
        let claimed = match rule.recovery {
            Recovery::Latest => [WorkerId(2), WorkerId(1)],
            Recovery::Original => [WorkerId(1), WorkerId(2)],
        };
        assert_eq!(table.pins(s(1)), Some(claimed), "on the walked pins");
        table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(2)), WorkerId(7), 0);
        let withdrawn = match rule.recovery {
            Recovery::Latest => [WorkerId(7), WorkerId(1)],
            Recovery::Original => [WorkerId(1), WorkerId(7)],
        };
        assert_eq!(table.pins(s(1)), Some(withdrawn), "the claim is withdrawn");
    }
}

#[test]
fn a_claim_of_a_pin_read_under_an_id_its_worker_had_is_no_claim() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
        let read = table.lookup(s(1), 20, &rule);
        assert_eq!(read, [WorkerId(1), WorkerId(0)]);
        table.remember(WorkerId(1), WorkerId(11));
        let claim = table.claim(s(1), read, WorkerId(1), 0, &rule);
        assert_eq!(claim, Claim::Standing(WorkerId(1), read));
        assert_eq!(table.pins(s(1)), Some(read), "no step and no write");
        table.rename_worker(WorkerId(1), WorkerId(11));
        assert_eq!(table.pins(s(1)), Some([WorkerId(11), WorkerId(0)]));
        table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(9), 0);
        let kept = match rule.recovery {
            Recovery::Latest => [WorkerId(9), WorkerId(11)],
            Recovery::Original => [WorkerId(11), WorkerId(9)],
        };
        assert_eq!(table.pins(s(1)), Some(kept), "the worker's pin stays");
    }
}

#[test]
fn a_claim_of_a_pin_its_decision_read_is_no_claim_behind_a_renames_step() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(5), 0);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
        let read = table.lookup(s(1), 20, &rule);
        assert!(read.contains(&WorkerId(1)) && read.contains(&WorkerId(5)));
        table.rename_worker(WorkerId(1), WorkerId(11));
        assert_ne!(table.pins(s(1)), Some(read), "the walk renamed the pin");
        table.remember(WorkerId(11), WorkerId(1));
        let claim = table.claim(s(1), read, WorkerId(1), 0, &rule);
        assert_eq!(claim, Claim::Standing(WorkerId(1), read));
        assert_eq!(table.pins(s(1)), Some(read), "the step alone");
        table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(9), 0);
        let kept = match rule.recovery {
            Recovery::Latest => [WorkerId(9), WorkerId(1)],
            Recovery::Original => [WorkerId(1), WorkerId(9)],
        };
        assert_eq!(table.pins(s(1)), Some(kept), "the worker's pin stays");
    }
}

#[test]
fn a_claim_made_one_with_the_keys_pin_by_a_rename_is_confirmed() {
    for rule in [RULE, ORIGINAL] {
        let table = SessionTable::new(rule.sweep_micros);
        table.lookup(s(1), 10, &rule);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
        let served = [WorkerId(1), WorkerId(0)];
        let claim = table.claim(s(1), served, WorkerId(11), 0, &rule);
        assert_eq!(claim, Claim::Made(WorkerId(11)));
        table.lookup(s(2), 10, &rule);
        let claim = table.claim(s(2), [WorkerId(0); 2], WorkerId(1), 0, &rule);
        assert_eq!(claim, Claim::Made(WorkerId(1)));
        table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(11), 0);
        table.rename_worker(WorkerId(1), WorkerId(11));
        for (key, leased) in [(1, 11), (2, 1)] {
            let led = [WorkerId(11), WorkerId(0)];
            assert_eq!(table.pins(s(key)), Some(led), "key {key} holds one pin");
            let claimed = SessionVerdict::Claimed(WorkerId(leased));
            table.dispatched(s(key), claimed, WorkerId(2), 0);
            let both = match rule.recovery {
                Recovery::Latest => [WorkerId(2), WorkerId(11)],
                Recovery::Original => [WorkerId(11), WorkerId(2)],
            };
            assert_eq!(table.pins(s(key)), Some(both), "key {key} keeps its pin");
        }
    }
}

#[test]
fn a_claims_commit_elsewhere_inside_the_renames_walk_withdraws_it() {
    let table = SessionTable::new(ORIGINAL.sweep_micros);
    table.lookup(s(9), 10, &ORIGINAL);
    let claim = table.claim(s(9), [WorkerId(0); 2], WorkerId(1), 0, &ORIGINAL);
    assert_eq!(claim, Claim::Made(WorkerId(1)));
    table.remember(WorkerId(1), WorkerId(11));
    table.dispatched(s(9), SessionVerdict::Claimed(WorkerId(1)), WorkerId(2), 0);
    table.rename_worker(WorkerId(1), WorkerId(11));
    assert_eq!(table.pins(s(9)), Some([WorkerId(2), WorkerId(0)]));
}

#[test]
fn a_claim_renamed_ahead_of_the_bound_is_withdrawn_by_its_commit() {
    let table = SessionTable::new(ORIGINAL.sweep_micros);
    table.lookup(s(9), 10, &ORIGINAL);
    let claim = table.claim(s(9), [WorkerId(0); 2], WorkerId(1), 0, &ORIGINAL);
    assert_eq!(claim, Claim::Made(WorkerId(1)));
    table.rename_worker(WorkerId(1), WorkerId(11));
    let bound = RENAMED_WORKERS as u64;
    for life in 0..bound {
        table.rename_worker(WorkerId(100_000 + life), WorkerId(200_000 + life));
    }
    assert_eq!(table.renamed(), 1, "the list started over");
    table.dispatched(s(9), SessionVerdict::Claimed(WorkerId(1)), WorkerId(2), 0);
    assert_eq!(table.pins(s(9)), Some([WorkerId(2), WorkerId(0)]));
}

#[test]
fn a_claim_renamed_ahead_of_the_bound_is_confirmed_by_its_dispatch() {
    let table = SessionTable::new(ORIGINAL.sweep_micros);
    table.lookup(s(9), 10, &ORIGINAL);
    let claim = table.claim(s(9), [WorkerId(0); 2], WorkerId(1), 0, &ORIGINAL);
    assert_eq!(claim, Claim::Made(WorkerId(1)));
    table.rename_worker(WorkerId(1), WorkerId(11));
    let bound = RENAMED_WORKERS as u64;
    for life in 0..bound {
        table.rename_worker(WorkerId(100_000 + life), WorkerId(200_000 + life));
    }
    assert_eq!(table.renamed(), 1, "the list started over");
    table.dispatched(s(9), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 0);
    let led = [WorkerId(11), WorkerId(0)];
    assert_eq!(table.pins(s(9)), Some(led));
    let verdict = table.move_claim(s(9), WorkerId(1), WorkerId(0), 0);
    assert_eq!(verdict, SessionVerdict::Pinned);
    assert_eq!(table.pins(s(9)), Some(led));
}

#[test]
fn the_renames_the_table_remembers_are_bounded() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(1), 10, &RULE);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    let bound = RENAMED_WORKERS as u64;
    for life in 1..=bound {
        table.rename_worker(WorkerId(life), WorkerId(life + 1));
    }
    assert_eq!(table.renamed(), RENAMED_WORKERS);
    table.rename_worker(WorkerId(bound + 1), WorkerId(bound + 2));
    assert_eq!(table.renamed(), 1);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(bound + 1), 0);
    assert_eq!(table.pins(s(1)), Some([WorkerId(bound + 2), WorkerId(0)]));
}

#[test]
fn a_worker_that_left_keeps_its_pins_and_takes_them_back_under_its_new_id() {
    let table = SessionTable::new(RULE.sweep_micros);
    for (key, worker) in [(1, 1), (2, 2)] {
        table.lookup(s(key), 10, &ORIGINAL);
        table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(worker), 0);
    }
    table.left(WorkerId(1));
    assert_eq!(table.pins(s(1)), Some([WorkerId(1), WorkerId(0)]));
    table.lookup(s(1), 20, &ORIGINAL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(2), 0);
    assert_eq!(table.pins(s(1)), Some([WorkerId(1), WorkerId(2)]));
    table.rename_worker(WorkerId(1), WorkerId(11));
    assert_eq!(table.pins(s(1)), Some([WorkerId(11), WorkerId(2)]));
    assert_eq!(table.pins(s(2)), Some([WorkerId(2), WorkerId(0)]));
}

#[test]
fn under_latest_recovery_a_worker_registered_again_is_the_failover() {
    let table = SessionTable::new(RULE.sweep_micros);
    table.lookup(s(1), 10, &RULE);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    table.left(WorkerId(1));
    table.lookup(s(1), 20, &RULE);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(2), 0);
    table.rename_worker(WorkerId(1), WorkerId(11));
    assert_eq!(table.pins(s(1)), Some([WorkerId(2), WorkerId(11)]));
}

#[test]
fn a_worker_that_stays_away_is_forgotten_at_the_absences_end() {
    for sweep in [RULE.sweep_micros, 0] {
        let rule = SessionRule {
            ttl_micros: None,
            sweep_micros: sweep,
            ..ORIGINAL
        };
        let table = SessionTable::new(sweep).with_absence(500);
        for (key, worker) in [(1, 1), (2, 2)] {
            table.lookup(s(key), 10, &rule);
            table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(worker), 0);
        }
        table.left(WorkerId(1));
        table.lookup(s(2), 100, &rule);
        table.lookup(s(2), 599, &rule);
        let kept = Some([WorkerId(1), WorkerId(0)]);
        assert_eq!(table.pins(s(1)), kept, "inside its time, sweep {sweep}");
        table.lookup(s(2), 600, &rule);
        assert_eq!(table.pins(s(1)), None, "its only pin went, sweep {sweep}");
        assert_eq!(table.pins(s(2)), Some([WorkerId(2), WorkerId(0)]));
    }
}

#[test]
fn a_worker_registered_again_in_time_is_not_forgotten_at_the_absences_end() {
    let rule = SessionRule {
        ttl_micros: None,
        sweep_micros: 0,
        ..ORIGINAL
    };
    let table = SessionTable::new(0).with_absence(500);
    table.lookup(s(1), 10, &rule);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    table.left(WorkerId(1));
    table.lookup(s(1), 100, &rule);
    table.rename_worker(WorkerId(1), WorkerId(11));
    table.lookup(s(1), 10_000, &rule);
    assert_eq!(table.pins(s(1)), Some([WorkerId(11), WorkerId(0)]));
    table.left(WorkerId(11));
    table.rename_worker(WorkerId(11), WorkerId(11));
    table.lookup(s(1), 20_000, &rule);
    assert_eq!(table.pins(s(1)), Some([WorkerId(11), WorkerId(0)]));
}

#[test]
fn a_join_under_the_id_that_left_ends_its_absence() {
    let rule = SessionRule {
        ttl_micros: None,
        sweep_micros: 0,
        ..ORIGINAL
    };
    let table = SessionTable::new(0).with_absence(500);
    for (key, worker) in [(1, 1), (2, 2)] {
        table.lookup(s(key), 10, &rule);
        table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(worker), 0);
    }
    table.left(WorkerId(1));
    table.returned(WorkerId(1));
    assert_eq!(table.absent(), 0);
    table.lookup(s(2), 100, &rule);
    table.lookup(s(2), 10_000, &rule);
    assert_eq!(table.pins(s(1)), Some([WorkerId(1), WorkerId(0)]));
    table.left(WorkerId(1));
    table.left(WorkerId(2));
    table.returned_all(&[WorkerId(2)]);
    assert_eq!(table.absent(), 1, "the one the snapshot does not list");
    table.lookup(s(2), 20_000, &rule);
    table.lookup(s(2), 30_000, &rule);
    assert_eq!(table.pins(s(2)), Some([WorkerId(2), WorkerId(0)]));
    assert_eq!(table.pins(s(1)), None, "the worker that stayed away");
}

#[test]
fn a_leave_walks_no_idle_key_before_their_pass_is_due() {
    let rule = SessionRule {
        ttl_micros: Some(100),
        sweep_micros: 1_000,
        ..ORIGINAL
    };
    let table = SessionTable::new(rule.sweep_micros).with_absence(5_000);
    for (key, worker) in [(1, 1), (2, 2)] {
        table.lookup(s(key), 10, &rule);
        table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(worker), 0);
    }
    table.left(WorkerId(9));
    table.lookup(s(2), 1_005, &rule);
    assert_eq!(table.absent(), 1, "the leave is stamped");
    assert!(table.pins(s(1)).is_some(), "no pass before 1,010");
    table.lookup(s(2), 1_010, &rule);
    assert_eq!(table.pins(s(1)), None, "the pass at its own instant");
}

#[test]
fn a_table_that_holds_no_key_files_no_absence() {
    let table = SessionTable::new(0).with_absence(500);
    table.left(WorkerId(1));
    assert_eq!(table.absent(), 0);
    table.lookup(s(1), 10, &ORIGINAL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(2), 0);
    table.left(WorkerId(1));
    assert_eq!(table.absent(), 1);
}

#[test]
fn at_the_bound_of_absent_workers_the_first_to_leave_is_forgotten() {
    let rule = SessionRule {
        ttl_micros: None,
        sweep_micros: 0,
        ..ORIGINAL
    };
    let table = SessionTable::new(0).with_absence(500);
    for (key, worker) in [(1, 1), (2, 9_999)] {
        table.lookup(s(key), 10, &rule);
        table.dispatched(s(key), SessionVerdict::Pinned, WorkerId(worker), 0);
    }
    let bound = ABSENT_WORKERS as u64;
    for worker in 1..=bound {
        table.left(WorkerId(worker));
    }
    assert_eq!(table.absent(), ABSENT_WORKERS);
    assert_eq!(table.pins(s(1)), Some([WorkerId(1), WorkerId(0)]));
    table.left(WorkerId(bound + 1));
    assert_eq!(table.absent(), ABSENT_WORKERS);
    assert_eq!(table.pins(s(1)), None, "the first to leave");
    assert_eq!(table.pins(s(2)), Some([WorkerId(9_999), WorkerId(0)]));
}
