//! `Left` keeps a listed worker's place, range and load for that model. While kept, the place
//! takes no new bookings. The nearest seated owner below covers its range, else the nearest above.

use super::*;

fn view(pool: &[Candidate], rows: &[usize]) -> Vec<Candidate> {
    rows.iter()
        .enumerate()
        .map(|(position, &row)| Candidate {
            position: position as u32,
            ..pool[row]
        })
        .collect()
}

fn left(scorer: &Bucket, id: WorkerId) {
    scorer.on_membership(&Membership::Left {
        id,
        models: &["m".into()],
    });
}

fn leader(scorer: &Bucket, view: &[Candidate], tokens: u32, now_micros: u64) -> Option<WorkerId> {
    led(scorer, view, tokens, now_micros).map(|row| view[row as usize].id)
}

/// Model `m` in listing order, including workers with kept places.
fn members(scorer: &Bucket) -> Vec<WorkerId> {
    let partition = of(scorer, "m");
    let pool = partition.lock();
    in_order(&pool)
        .into_iter()
        .map(|member| pool.members[member].id)
        .collect()
}

#[test]
fn a_worker_back_at_its_model_takes_its_place_its_range_and_its_load_again() {
    let (scorer, pool) = three_classes();
    led(&scorer, &pool, 0, 15 * SECOND);
    let learned = vec![(0, 0, 100), (1, 101, 400), (2, 401, u32::MAX)];
    let booked = (vec![1_000, 2_000, 3_000], 6_000);
    assert_eq!(
        (ranges(&scorer), loads(&scorer)),
        (learned.clone(), booked.clone())
    );
    left(&scorer, pool[0].id);
    let rest = view(&pool, &[1, 2]);
    assert_eq!(leader(&scorer, &rest, 50, 15 * SECOND), Some(pool[1].id));
    assert_eq!(leader(&scorer, &rest, 300, 15 * SECOND), Some(pool[1].id));
    assert_eq!(leader(&scorer, &rest, 3_000, 15 * SECOND), Some(pool[2].id));
    assert_eq!(kept_of(&scorer, "m"), [pool[0].id]);
    book(&scorer, &pool, 0, 77, 15 * SECOND);
    assert_eq!(
        (ranges(&scorer), loads(&scorer)),
        (learned.clone(), booked.clone())
    );
    // No share changed and keeping a place does not itself trigger a cut.
    assert_eq!(leader(&scorer, &rest, 300, 20 * SECOND), Some(pool[1].id));
    assert_eq!(
        (ranges(&scorer), loads(&scorer)),
        (learned.clone(), booked.clone())
    );
    let back = view(&pool, &[1, 2, 0]);
    assert_eq!(leader(&scorer, &back, 50, 20 * SECOND), Some(pool[0].id));
    assert_eq!(leader(&scorer, &back, 300, 20 * SECOND), Some(pool[1].id));
    assert!(kept_of(&scorer, "m").is_empty());
    assert_eq!((ranges(&scorer), loads(&scorer)), (learned, booked));
    book(&scorer, &back, 2, 77, 20 * SECOND);
    assert_eq!(loads(&scorer), (vec![77, 0, 0], 77));
}

/// Moving kept members last avoids ID lookups for one row per active worker in listing order.
#[test]
fn a_kept_place_moves_no_other_worker_off_its_rows_position() {
    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30, 40]);
    let quarters = [
        (0, 0, 1_023),
        (1, 1_024, 2_047),
        (2, 2_048, 3_071),
        (3, 3_072, u32::MAX),
    ];
    let listed = [pool[0].id, pool[1].id, pool[2].id, pool[3].id];
    let at_its_row = |view: &[Candidate]| {
        let partition = of(&scorer, "m");
        let listing = partition.lock();
        view.iter()
            .all(|row| listing.worker(row.position as usize) == Some(row.id))
    };
    assert!(at_its_row(&pool));
    left(&scorer, pool[1].id);
    assert!(at_its_row(&view(&pool, &[0, 2, 3])));
    assert_eq!(members(&scorer), listed);
    assert_eq!(
        (ranges(&scorer), loads(&scorer)),
        (quarters.to_vec(), (vec![10, 20, 30, 40], 100))
    );
    left(&scorer, pool[0].id);
    let rest = view(&pool, &[2, 3]);
    assert!(at_its_row(&rest));
    assert_eq!(kept_of(&scorer, "m"), [pool[0].id, pool[1].id]);
    assert_eq!(
        leader(&scorer, &rest, 0, SECOND),
        Some(pool[2].id),
        "the owner above"
    );
    let back = view(&pool, &[0, 2, 3]);
    assert_eq!(leader(&scorer, &back, 0, SECOND), Some(pool[0].id));
    assert!(at_its_row(&back));
    assert_eq!(kept_of(&scorer, "m"), [pool[1].id]);
    assert_eq!(leader(&scorer, &pool, 1_500, SECOND), Some(pool[1].id));
    assert!(at_its_row(&pool));
    assert!(kept_of(&scorer, "m").is_empty());
    assert_eq!(members(&scorer), listed);
    assert_eq!(
        (ranges(&scorer), loads(&scorer)),
        (quarters.to_vec(), (vec![10, 20, 30, 40], 100))
    );
}

#[test]
fn a_worker_back_at_its_own_position_takes_its_place_again() {
    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30]);
    left(&scorer, pool[2].id);
    assert_eq!(
        leader(&scorer, &pool[..2], 4_000, SECOND),
        Some(pool[1].id),
        "the owner below"
    );
    assert_eq!(kept_of(&scorer, "m"), [pool[2].id]);
    assert_eq!(listed_under(&scorer, pool[2].id), 0);
    assert_eq!(leader(&scorer, &pool, 4_000, SECOND), Some(pool[2].id));
    assert!(kept_of(&scorer, "m").is_empty());
    assert_eq!(listed_under(&scorer, pool[2].id), 1);
    book(&scorer, &pool, 2, 5, SECOND);
    assert_eq!(loads(&scorer), (vec![10, 20, 35], 65));
}

/// A join anywhere flags partitions with kept places for their next prefill view with survivors.
#[test]
fn the_word_of_a_join_settles_the_kept_places_by_the_next_view() {
    let thirds = [(0, 0, 1_364), (1, 1_365, 2_729), (2, 2_730, u32::MAX)];
    let halves = [(0, 0, 2_047), (1, 2_048, u32::MAX)];
    let quarters = [
        (0, 0, 1_023),
        (1, 1_024, 2_047),
        (2, 2_048, 3_071),
        (3, 3_072, u32::MAX),
    ];
    let newcomer = Candidate {
        id: WorkerId(900),
        ..pool(1)[0]
    };

    // No join: the place stands.
    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30]);
    left(&scorer, pool[0].id);
    let rest = view(&pool, &[1, 2]);
    for _ in 0..2 {
        assert_eq!(leader(&scorer, &rest, 100, SECOND), Some(pool[1].id));
        assert_eq!(kept_of(&scorer, "m"), [pool[0].id]);
    }
    // On settlement, absent workers lose their kept places. The rest then split the span evenly.
    scorer.on_membership(&Membership::Added(newcomer.id));
    assert_eq!(kept_of(&scorer, "m"), [pool[0].id], "a view settles it");
    assert_eq!(leader(&scorer, &rest, 100, SECOND), Some(pool[1].id));
    assert!(kept_of(&scorer, "m").is_empty());
    assert_eq!(members(&scorer), [pool[1].id, pool[2].id]);
    assert_eq!(ranges(&scorer), halves);
    assert_eq!(loads(&scorer), (vec![20, 30], 60));

    // Only the newcomer triggers a split. The returning worker keeps its original place.
    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30]);
    left(&scorer, pool[0].id);
    scorer.on_membership(&Membership::Added(newcomer.id));
    let mut joined = view(&pool, &[1, 2, 0]);
    joined.push(Candidate {
        position: 3,
        ..newcomer
    });
    assert_eq!(leader(&scorer, &joined, 100, SECOND), Some(pool[0].id));
    assert_eq!(
        members(&scorer),
        [pool[0].id, pool[1].id, pool[2].id, newcomer.id]
    );
    assert_eq!(ranges(&scorer), quarters);
    assert_eq!(loads(&scorer), (vec![10, 20, 30, 0], 60));
    assert!(kept_of(&scorer, "m").is_empty());

    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30]);
    left(&scorer, pool[0].id);
    scorer.on_membership(&Membership::Added(newcomer.id));
    let back = view(&pool, &[1, 2, 0]);
    assert_eq!(leader(&scorer, &back, 100, SECOND), Some(pool[0].id));
    assert_eq!(ranges(&scorer), thirds);
    assert_eq!(listed_under(&scorer, pool[0].id), 1);
    assert!(kept_of(&scorer, "m").is_empty());
}

/// Removal or omission from a snapshot drops a kept place. A fresh replacement ID inherits it.
#[test]
fn a_kept_place_leaves_with_its_worker_and_follows_its_handle() {
    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30]);
    left(&scorer, pool[0].id);
    left(&scorer, pool[2].id);
    assert_eq!(kept_of(&scorer, "m"), [pool[0].id, pool[2].id]);
    // Later kept places shift down by one without changing owners.
    scorer.on_membership(&Membership::Removed(pool[0].id));
    assert_eq!(members(&scorer), [pool[1].id, pool[2].id]);
    assert_eq!(kept_of(&scorer, "m"), [pool[2].id]);
    assert_eq!(ranges(&scorer), [(0, 0, 2_729), (1, 2_730, u32::MAX)]);
    assert_eq!(
        leader(&scorer, &view(&pool, &[1]), 4_000, SECOND),
        Some(pool[1].id),
        "the owner below"
    );
    let new = WorkerId(900);
    scorer.on_membership(&Membership::Replaced {
        old: pool[2].id,
        new,
    });
    assert_eq!(kept_of(&scorer, "m"), [new]);
    let renamed = [
        Candidate {
            position: 0,
            ..pool[1]
        },
        Candidate {
            position: 1,
            id: new,
            ..pool[2]
        },
    ];
    assert_eq!(leader(&scorer, &renamed, 4_000, SECOND), Some(new));
    assert!(kept_of(&scorer, "m").is_empty());
    assert_eq!(loads(&scorer), (vec![20, 30], 60));
    left(&scorer, new);
    scorer.on_membership(&Membership::Snapshot(&[pool[1].id]));
    assert_eq!(members(&scorer), [pool[1].id]);
    assert!(kept_of(&scorer, "m").is_empty());
}

/// Cuts include kept places so a returning worker gets the range cut for it.
#[test]
fn a_cut_counts_a_kept_place_and_its_sizes_go_to_the_owner_below() {
    let (scorer, pool) = three_classes();
    left(&scorer, pool[1].id);
    let rest = view(&pool, &[0, 2]);
    assert_eq!(
        leader(&scorer, &rest, 300, 15 * SECOND),
        Some(pool[0].id),
        "the owner below"
    );
    assert_eq!(
        ranges(&scorer),
        [(0, 0, 100), (1, 101, 400), (2, 401, u32::MAX)]
    );
    assert_eq!(leader(&scorer, &rest, 3_000, 15 * SECOND), Some(pool[2].id));
    let back = view(&pool, &[0, 2, 1]);
    assert_eq!(leader(&scorer, &back, 300, 15 * SECOND), Some(pool[1].id));
}

/// Balance counts each seated worker once and excludes kept places from both extremes and spill.
#[test]
fn the_balance_rule_weighs_no_kept_place() {
    let (scorer, pool) = booked(64, 1.5, &[0, 500, 100]);
    left(&scorer, pool[0].id);
    let rest = view(&pool, &[1, 2]);
    assert_eq!(leader(&scorer, &rest, 2_000, SECOND), Some(pool[2].id));
    let twice = [
        rest[0],
        Candidate {
            position: 1,
            dp_rank: 1,
            ..rest[0]
        },
        Candidate {
            position: 2,
            ..rest[1]
        },
    ];
    assert_eq!(leader(&scorer, &twice, 2_000, SECOND), Some(pool[2].id));
    assert_eq!(kept_of(&scorer, "m"), [pool[0].id]);
    book(&scorer, &rest, 1, 400, SECOND);
    assert_eq!(leader(&scorer, &rest, 2_000, SECOND), Some(pool[1].id));
}

#[test]
fn two_kept_places_side_by_side_hand_their_sizes_to_one_worker() {
    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30, 40]);
    left(&scorer, pool[1].id);
    left(&scorer, pool[2].id);
    assert_eq!(kept_of(&scorer, "m"), [pool[1].id, pool[2].id]);
    let rest = view(&pool, &[0, 3]);
    // The second and the third quarter of the span are the kept places'.
    for tokens in [1_500, 2_500] {
        assert_eq!(leader(&scorer, &rest, tokens, SECOND), Some(pool[0].id));
    }
    assert_eq!(leader(&scorer, &rest, 3_500, SECOND), Some(pool[3].id));
    let above_alone = led_by(&scorer, &prefill("m", 1_500, SECOND), &rest, &[1]);
    assert_eq!(above_alone, Some(1), "the worker below is no survivor");
    assert_eq!(kept_of(&scorer, "m"), [pool[1].id, pool[2].id]);
}
