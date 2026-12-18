//! At issue, a worker gets a booking in each model that indexes it. Kept places are unindexed.

use super::*;

/// Workers and loads in listing order, ranges keyed by place in that order, and the window total.
type Listing = (Vec<(WorkerId, u64)>, Vec<(u32, u32, u32)>, u64);

fn listing_of(scorer: &Bucket, model: &str) -> Listing {
    let partition = of(scorer, model);
    let held = partition.lock();
    let order = in_order(&held);
    let members = order
        .iter()
        .map(|&member| (held.members[member].id, held.members[member].load))
        .collect();
    let ranges = held
        .ranges
        .iter()
        .map(|range| {
            let place = order
                .iter()
                .position(|&member| member == range.member as usize)
                .expect("a range names a member");
            (place as u32, range.lower, range.upper)
        })
        .collect();
    (members, ranges, held.total)
}

#[test]
fn a_row_the_partition_never_listed_splits_the_span_again_and_keeps_the_loads() {
    let (scorer, two) = booked(NEVER, 1.5, &[100, 40]);
    led(&scorer, &two, 0, 6 * SECOND);
    assert_eq!(ranges(&scorer), [(0, 0, 40), (1, 41, u32::MAX)], "learned");
    // The even split forces the next cut with a nonempty window even if the share is unchanged.
    let three = pool(3);
    assert_eq!(led(&scorer, &three, 3_000, 7 * SECOND), Some(2));
    assert_eq!(
        ranges(&scorer),
        [(0, 0, 1_364), (1, 1_365, 2_729), (2, 2_730, u32::MAX)]
    );
    assert_eq!(loads(&scorer), (vec![100, 40, 0], 140));
    assert_eq!(of(&scorer, "m").lock().cut_for, 0);
    // Membership events prune the listing. A smaller view alone leaves it intact.
    assert_eq!(
        led(&scorer, &two, 3_000, 8 * SECOND),
        Some(1),
        "the nearest below"
    );
    assert_eq!(ranges(&scorer).len(), 3);
    // Listing precedes a cut due at the same decision, so the cut includes the new row.
    let (scorer, _) = booked(NEVER, 1.5, &[100, 40]);
    assert_eq!(led(&scorer, &three, 3_000, 6 * SECOND), Some(2));
    assert_eq!(
        ranges(&scorer),
        [(0, 0, 40), (1, 41, 100), (2, 101, u32::MAX)]
    );
}

#[test]
fn a_removed_worker_s_range_goes_to_the_range_below_and_the_first_s_to_the_one_above() {
    let (scorer, pool) = three_classes();
    led(&scorer, &pool, 0, 15 * SECOND);
    scorer.on_membership(&Membership::Removed(pool[1].id));
    assert_eq!(ranges(&scorer), [(0, 0, 400), (1, 401, u32::MAX)]);
    // Its bookings stay in the window and count toward nobody's load.
    assert_eq!(loads(&scorer), (vec![1_000, 3_000], 6_000));
    assert_eq!(of(&scorer, "m").lock().cut_for, 0, "the next cut is made");
    let left = [
        pool[0],
        Candidate {
            position: 1,
            ..pool[2]
        },
    ];
    assert_eq!(
        led_by(&scorer, &prefill("m", 300, 16 * SECOND), &left, &[0, 1]),
        Some(0)
    );
    // The bookings of the removed worker leave with their interval.
    book(&scorer, &left, 1, 5, 17 * SECOND);
    assert_eq!(loads(&scorer), (vec![0, 5], 5));

    let (scorer, pool) = three_classes();
    led(&scorer, &pool, 0, 15 * SECOND);
    scorer.on_membership(&Membership::Removed(pool[0].id));
    assert_eq!(ranges(&scorer), [(0, 0, 400), (1, 401, u32::MAX)]);
    assert_eq!(loads(&scorer), (vec![2_000, 3_000], 6_000));
    scorer.on_membership(&Membership::Removed(pool[1].id));
    assert_eq!(
        ranges(&scorer),
        [(0, 0, u32::MAX)],
        "the last owns every size"
    );
    scorer.on_membership(&Membership::Removed(WorkerId(7)));
    assert_eq!(loads(&scorer), (vec![3_000], 6_000));
}

/// `Left` keeps the worker's place without fencing it, even if the model loses its last worker.
#[test]
fn a_worker_a_registration_took_off_a_model_is_unlisted_under_that_model_alone() {
    let scorer = scorer(NEVER, 1.5, 5);
    let (pool_a, pool_b) = (pool(2), pool(4));
    for (model, pool) in [("a", &pool_a), ("b", &pool_b)] {
        led_by(&scorer, &prefill(model, 3_000, SECOND), pool, &all(pool));
    }
    let moved = pool_a[1].id;
    book(&scorer, &pool_a, 1, 30, SECOND);
    let listing = |model: &str| listing_of(&scorer, model);
    let (a, b) = (listing("a"), listing("b"));
    assert_eq!(a.0, [(pool_a[0].id, 0), (moved, 30)]);
    for word in [
        Membership::Added(moved),
        Membership::Relabelled(moved),
        Membership::Resized(moved),
    ] {
        scorer.on_membership(&word);
    }
    assert_eq!((listing("a"), listing("b")), (a.clone(), b.clone()));
    assert_eq!(listed_under(&scorer, moved), 2);
    // Model c has no partition. After `Left`, only b indexes the worker for bookings.
    scorer.on_membership(&Membership::Left {
        id: moved,
        models: &["a".into(), "c".into()],
    });
    assert_eq!(listing("a"), a, "its place, its range and its load");
    assert_eq!(kept_of(&scorer, "a"), [moved]);
    assert_eq!(listed_under(&scorer, moved), 1);
    assert_eq!(listing("b"), b, "a model the word does not name moved");
    assert!(kept_of(&scorer, "b").is_empty());
    book(&scorer, &pool_b, 1, 5, SECOND);
    assert_eq!(listing("a"), a, "booked under the model it left");
    assert_eq!(listing("b").0[1], (moved, 35));
    let held = of(&scorer, "a");
    scorer.on_membership(&Membership::Left {
        id: pool_a[0].id,
        models: &["a".into()],
    });
    assert!(Arc::ptr_eq(&of(&scorer, "a"), &held));
    assert!(!held.lock().has_left());
    assert_eq!(kept_of(&scorer, "a"), [pool_a[0].id, moved]);
    assert_eq!(listed_under(&scorer, pool_a[0].id), 1);
    assert_eq!(listing("b").0.len(), 4);
    led_by(
        &scorer,
        &prefill("d", 3_000, SECOND),
        &pool_a,
        &all(&pool_a),
    );
    assert_eq!(listing("d").0.len(), 2);
}

/// `Replaced` fences the old handle before `Left` names the models the new handle lost.
#[test]
fn a_new_incarnation_off_a_model_takes_its_predecessor_s_place_under_the_rest() {
    let scorer = scorer(NEVER, 1.5, 5);
    let (pool_a, pool_b) = (pool(2), pool(4));
    for (model, pool) in [("a", &pool_a), ("b", &pool_b)] {
        led_by(&scorer, &prefill(model, 3_000, SECOND), pool, &all(pool));
    }
    let (old, new) = (pool_a[1].id, WorkerId(900));
    book(&scorer, &pool_a, 1, 30, SECOND);
    let b = listing_of(&scorer, "b");
    assert_eq!(b.0[1], (old, 30));
    // While fenced, the old handle cannot rejoin from a stale view between or after the events.
    let older = |at| led_by(&scorer, &prefill("a", 3_000, at), &pool_a, &all(&pool_a));
    scorer.on_membership(&Membership::Replaced { old, new });
    older(2 * SECOND);
    let between = listing_of(&scorer, "a").0;
    assert!(between.iter().all(|&(id, _)| id != old), "{between:?}");
    scorer.on_membership(&Membership::Left {
        id: new,
        models: &["a".into()],
    });
    older(3 * SECOND);
    assert_eq!(
        listing_of(&scorer, "a").0,
        [(pool_a[0].id, 0), (new, 30)],
        "the place stands under the new handle"
    );
    assert_eq!(kept_of(&scorer, "a"), [new]);
    assert_eq!(
        (listed_under(&scorer, old), listed_under(&scorer, new)),
        (0, 1)
    );
    let after = listing_of(&scorer, "b");
    assert_eq!(after.0[1], (new, 30), "its predecessor's place and load");
    assert_eq!((after.0.len(), after.1, after.2), (4, b.1, b.2));
}

/// On a role change, `Left` names every previous model so no active place crosses roles.
#[test]
fn a_new_incarnation_under_another_role_takes_no_place_of_its_predecessor() {
    let scorer = scorer(NEVER, 1.5, 5);
    let (pool_a, pool_b) = (pool(2), pool(4));
    for (model, pool) in [("a", &pool_a), ("b", &pool_b)] {
        led_by(&scorer, &prefill(model, 3_000, SECOND), pool, &all(pool));
    }
    let (old, new) = (pool_a[1].id, WorkerId(900));
    book(&scorer, &pool_a, 1, 30, SECOND);
    // Each partition keeps the new handle's place for a view of its own pool.
    scorer.on_membership(&Membership::Replaced { old, new });
    scorer.on_membership(&Membership::Left {
        id: new,
        models: &["a".into(), "b".into()],
    });
    assert_eq!(
        (listed_under(&scorer, old), listed_under(&scorer, new)),
        (0, 0)
    );
    assert_eq!(kept_of(&scorer, "a"), [new]);
    assert_eq!(kept_of(&scorer, "b"), [new]);
    let (a, b) = (listing_of(&scorer, "a"), listing_of(&scorer, "b"));
    let renamed = [
        pool_a[0],
        Candidate {
            id: new,
            ..pool_a[1]
        },
    ];
    book(&scorer, &renamed, 1, 7, SECOND);
    assert_eq!((listing_of(&scorer, "a"), listing_of(&scorer, "b")), (a, b));
}

#[test]
fn a_row_off_its_member_s_place_is_found_by_its_worker_s_id() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(3);
    led(&scorer, &pool, 0, SECOND);
    let turned: Vec<Candidate> = [2, 0, 1]
        .iter()
        .enumerate()
        .map(|(position, &row)| Candidate {
            position: position as u32,
            ..pool[row]
        })
        .collect();
    assert_eq!(led(&scorer, &turned, 3_000, SECOND), Some(0));
    assert_eq!(led(&scorer, &turned, 100, SECOND), Some(1));
    book(&scorer, &turned, 0, 50, SECOND);
    assert_eq!(loads(&scorer), (vec![0, 0, 50], 50));
    assert_eq!(ranges(&scorer).len(), 3, "no newcomer, no split");
    // Two rows of one worker are one member.
    let scorer = self::scorer(NEVER, 1.5, 5);
    let twice = [
        pool[0],
        Candidate {
            position: 1,
            dp_rank: 1,
            ..pool[0]
        },
        Candidate {
            position: 2,
            ..pool[1]
        },
    ];
    led(&scorer, &twice, 0, SECOND);
    assert_eq!(loads(&scorer), (vec![0, 0], 0));
}

#[test]
fn a_replaced_handle_keeps_its_place_and_a_snapshot_keeps_the_workers_it_names() {
    let (scorer, pool) = three_classes();
    led(&scorer, &pool, 0, 15 * SECOND);
    let cut = [(0, 0, 100), (1, 101, 400), (2, 401, u32::MAX)];
    let fresh = WorkerId(900);
    scorer.on_membership(&Membership::Replaced {
        old: pool[1].id,
        new: fresh,
    });
    assert_eq!(ranges(&scorer), cut);
    assert_eq!(loads(&scorer), (vec![1_000, 2_000, 3_000], 6_000));
    let mut view = pool.clone();
    view[1].id = fresh;
    assert_eq!(led(&scorer, &view, 300, 16 * SECOND), Some(1));
    assert_eq!(ranges(&scorer), cut, "no newcomer, no split");
    book(&scorer, &view, 1, 5, 16 * SECOND);
    book(&scorer, &pool, 1, 7, 16 * SECOND);
    assert_eq!(loads(&scorer), (vec![1_000, 2_005, 3_000], 6_005));
    for change in [
        Membership::Added(WorkerId(901)),
        Membership::Relabelled(pool[0].id),
        Membership::Resized(pool[0].id),
    ] {
        scorer.on_membership(&change);
    }
    assert_eq!(ranges(&scorer), cut);
    // Snapshots span all pools. They prune missing workers without adding unrelated ones.
    scorer.on_membership(&Membership::Snapshot(&[
        pool[0].id,
        pool[2].id,
        WorkerId(77),
    ]));
    assert_eq!(ranges(&scorer), [(0, 0, 400), (1, 401, u32::MAX)]);
    assert_eq!(loads(&scorer), (vec![1_000, 3_000], 6_005));
    assert_eq!(scorer.listed.load().len(), 2, "the index names the two");
}

#[test]
fn each_model_has_a_partition_of_its_own() {
    let scorer = scorer(NEVER, 1.5, 5);
    let (pool_a, pool_b) = (pool(2), pool(4));
    let over = |model, tokens, pool: &[Candidate]| {
        led_by(&scorer, &prefill(model, tokens, SECOND), pool, &all(pool))
    };
    assert_eq!(over("a", 3_000, &pool_a), Some(1));
    assert_eq!(over("b", 3_000, &pool_b), Some(2));
    assert_eq!(
        over("a", 3_000, &pool_a),
        Some(1),
        "the other model listed nothing here"
    );
    book(&scorer, &pool_a, 1, 30, SECOND);
    book(&scorer, &pool_b, 3, 9, SECOND);
    let booked = |model: &str| {
        let partition = of(&scorer, model);
        let held = partition.lock();
        let loads: Vec<u64> = held.members.iter().map(|member| member.load).collect();
        (loads, held.total)
    };
    assert_eq!(booked("a"), (vec![0, 30], 30));
    assert_eq!(booked("b"), (vec![0, 30, 0, 9], 39));
    let partitions = scorer.partitions.load();
    let mut listed: Vec<(&str, usize)> = partitions
        .iter()
        .map(|(model, partition)| (&**model, partition.lock().members.len()))
        .collect();
    listed.sort_unstable();
    assert_eq!(listed, [("a", 2), ("b", 4)]);
}

#[test]
fn a_handle_a_view_listed_before_the_word_of_its_replacement_stands_once() {
    let (scorer, pool) = booked(NEVER, 1.5, &[100, 40]);
    // Until the replacement arrives the new handle looks like a third worker.
    let fresh = WorkerId(900);
    let mut view = pool.clone();
    view[1].id = fresh;
    led(&scorer, &view, 0, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![100, 40, 0], 140));
    // Move bookings to the place the view gave the new handle before removing the old member.
    scorer.on_membership(&Membership::Replaced {
        old: pool[1].id,
        new: fresh,
    });
    assert_eq!(loads(&scorer), (vec![100, 40], 140));
    assert_eq!(ranges(&scorer), [(0, 0, 2_729), (1, 2_730, u32::MAX)]);
    assert_eq!(scorer.listed.load().len(), 2, "the index names the two");
    book(&scorer, &view, 1, 70, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![100, 110], 210));
    scorer.on_membership(&Membership::Replaced {
        old: fresh,
        new: fresh,
    });
    assert_eq!(loads(&scorer), (vec![100, 110], 210));
    assert_eq!(ranges(&scorer), [(0, 0, 2_729), (1, 2_730, u32::MAX)]);
    // Transferred bookings age off the surviving handle.
    book(&scorer, &view, 0, 1, 20 * SECOND);
    assert_eq!(loads(&scorer), (vec![1, 0], 1));
}
