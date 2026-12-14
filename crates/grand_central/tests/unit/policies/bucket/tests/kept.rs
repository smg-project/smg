//! The place a partition keeps for a worker that left its model. Its
//! cases cover the worker's return, where its member stands meanwhile,
//! the word of a join, a cut and the balance rule beside a kept place,
//! and what takes a kept place out.

use super::*;

/// A view of `rows` of `pool` in that order, each at its own position.
fn view(pool: &[Candidate], rows: &[usize]) -> Vec<Candidate> {
    rows.iter()
        .enumerate()
        .map(|(position, &row)| Candidate {
            position: position as u32,
            ..pool[row]
        })
        .collect()
}

/// The word that model `m` left the worker `id`.
fn left(scorer: &Bucket, id: WorkerId) {
    scorer.on_membership(&Membership::Left {
        id,
        models: &["m".into()],
    });
}

/// The worker a prefill request of `tokens` is led by over the whole of
/// `view`.
fn leader(scorer: &Bucket, view: &[Candidate], tokens: u32, now_micros: u64) -> Option<WorkerId> {
    led(scorer, view, tokens, now_micros).map(|row| view[row as usize].id)
}

/// The workers of model `m`'s listing in its order, those a place is
/// kept for among them.
fn members(scorer: &Bucket) -> Vec<WorkerId> {
    let partition = of(scorer, "m");
    let pool = partition.lock();
    in_order(&pool)
        .into_iter()
        .map(|member| pool.members[member].id)
        .collect()
}

/// A worker its model left keeps its place, its range and its load: its
/// sizes go to the seated owner above it or below it meanwhile, no
/// booking lands on it, and nothing of the partition moves. When a view
/// shows it again, behind the others, it owns its range again with the
/// load it left with, and its next booking lands.
#[test]
fn a_worker_back_at_its_model_takes_its_place_its_range_and_its_load_again() {
    let (scorer, pool) = three_classes();
    // The cut of fifteen seconds learns the ranges.
    led(&scorer, &pool, 0, 15 * SECOND);
    let learned = vec![(0, 0, 100), (1, 101, 400), (2, 401, u32::MAX)];
    let booked = (vec![1_000, 2_000, 3_000], 6_000);
    assert_eq!(
        (ranges(&scorer), loads(&scorer)),
        (learned.clone(), booked.clone())
    );
    // The model leaves the first worker.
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
    // The next interval's end cuts nothing while it is away: no share
    // moved, and the word asked for no cut.
    assert_eq!(leader(&scorer, &rest, 300, 20 * SECOND), Some(pool[1].id));
    assert_eq!(
        (ranges(&scorer), loads(&scorer)),
        (learned.clone(), booked.clone())
    );
    // It serves the model again and stands last in the view.
    let back = view(&pool, &[1, 2, 0]);
    assert_eq!(leader(&scorer, &back, 50, 20 * SECOND), Some(pool[0].id));
    assert_eq!(leader(&scorer, &back, 300, 20 * SECOND), Some(pool[1].id));
    assert!(kept_of(&scorer, "m").is_empty());
    assert_eq!((ranges(&scorer), loads(&scorer)), (learned, booked));
    // Its next booking lands, and ends the bookings the window passed.
    book(&scorer, &back, 2, 77, 20 * SECOND);
    assert_eq!(loads(&scorer), (vec![77, 0, 0], 77));
}

/// A kept place moves no other worker off its row's position: the worker
/// it is kept for stands behind the members a row can take, so a view of
/// the workers left finds each where its row stands and looks no id up.
/// The listing's order stands through it, and a worker that is back
/// stands where it was listed.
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
    // A second one, ahead of the first in the listing.
    left(&scorer, pool[0].id);
    let rest = view(&pool, &[2, 3]);
    assert!(at_its_row(&rest));
    assert_eq!(kept_of(&scorer, "m"), [pool[0].id, pool[1].id]);
    assert_eq!(
        leader(&scorer, &rest, 0, SECOND),
        Some(pool[2].id),
        "the owner above"
    );
    // The second is back: it stands where it was listed, ahead of the two.
    let back = view(&pool, &[0, 2, 3]);
    assert_eq!(leader(&scorer, &back, 0, SECOND), Some(pool[0].id));
    assert!(at_its_row(&back));
    assert_eq!(kept_of(&scorer, "m"), [pool[1].id]);
    // Then the first, between them.
    assert_eq!(leader(&scorer, &pool, 1_500, SECOND), Some(pool[1].id));
    assert!(at_its_row(&pool));
    assert!(kept_of(&scorer, "m").is_empty());
    assert_eq!(members(&scorer), listed);
    assert_eq!(
        (ranges(&scorer), loads(&scorer)),
        (quarters.to_vec(), (vec![10, 20, 30, 40], 100))
    );
}

/// A worker that stands in the view at the place the listing keeps for
/// it takes that place again as any other does: the index follows, and
/// its next booking lands.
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
    // The view shows it at the place it left.
    assert_eq!(leader(&scorer, &pool, 4_000, SECOND), Some(pool[2].id));
    assert!(kept_of(&scorer, "m").is_empty());
    assert_eq!(listed_under(&scorer, pool[2].id), 1);
    book(&scorer, &pool, 2, 5, SECOND);
    assert_eq!(loads(&scorer), (vec![10, 20, 35], 65));
}

/// The word of a join settles the kept places at the partition's next
/// decision, by its view. A worker the view shows takes its place again
/// and nothing is split for it. Any other loses its place as a removed
/// worker does, and the span is split evenly among the rest. With no
/// join a kept place stands, decision after decision.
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
    // A join somewhere, and a view that does not show the worker: its
    // place leaves, its bookings count toward no load, and the two that
    // stay split the span.
    scorer.on_membership(&Membership::Added(newcomer.id));
    assert_eq!(kept_of(&scorer, "m"), [pool[0].id], "a view settles it");
    assert_eq!(leader(&scorer, &rest, 100, SECOND), Some(pool[1].id));
    assert!(kept_of(&scorer, "m").is_empty());
    assert_eq!(members(&scorer), [pool[1].id, pool[2].id]);
    assert_eq!(ranges(&scorer), halves);
    assert_eq!(loads(&scorer), (vec![20, 30], 60));

    // A join, and a view that shows the worker behind the others and the
    // newcomer last: its place again, and the newcomer's row splits the
    // span among the four.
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

    // A join, and the worker back with no new row: its place again, and
    // no split.
    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30]);
    left(&scorer, pool[0].id);
    scorer.on_membership(&Membership::Added(newcomer.id));
    let back = view(&pool, &[1, 2, 0]);
    assert_eq!(leader(&scorer, &back, 100, SECOND), Some(pool[0].id));
    assert_eq!(ranges(&scorer), thirds);
    assert_eq!(listed_under(&scorer, pool[0].id), 1);
    assert!(kept_of(&scorer, "m").is_empty());
}

/// A kept place leaves with its worker: at the word of its removal, and
/// under a snapshot that does not name it. The kept places above it
/// stand a place lower. The word of a replacement moves a kept place to
/// the new handle, whose row takes it again.
#[test]
fn a_kept_place_leaves_with_its_worker_and_follows_its_handle() {
    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30]);
    left(&scorer, pool[0].id);
    left(&scorer, pool[2].id);
    assert_eq!(kept_of(&scorer, "m"), [pool[0].id, pool[2].id]);
    // The first is removed: the other's place stands one lower, under
    // its own worker.
    scorer.on_membership(&Membership::Removed(pool[0].id));
    assert_eq!(members(&scorer), [pool[1].id, pool[2].id]);
    assert_eq!(kept_of(&scorer, "m"), [pool[2].id]);
    assert_eq!(ranges(&scorer), [(0, 0, 2_729), (1, 2_730, u32::MAX)]);
    assert_eq!(
        leader(&scorer, &view(&pool, &[1]), 4_000, SECOND),
        Some(pool[1].id),
        "the owner below"
    );
    // A replacement's word: the place is the new handle's, and its row
    // takes it.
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
    // A snapshot that does not name a kept worker takes its place too.
    left(&scorer, new);
    scorer.on_membership(&Membership::Snapshot(&[pool[1].id]));
    assert_eq!(members(&scorer), [pool[1].id]);
    assert!(kept_of(&scorer, "m").is_empty());
}

/// A cut is made over every place of the listing, a kept one among
/// them: the worker's share of the sizes is cut for it, goes to the
/// seated owner below while it is away, and is its own when it is back.
#[test]
fn a_cut_counts_a_kept_place_and_its_sizes_go_to_the_owner_below() {
    let (scorer, pool) = three_classes();
    left(&scorer, pool[1].id);
    let rest = view(&pool, &[0, 2]);
    // The cut of fifteen seconds, over the three places.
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

/// The balance rule reads the workers a decision seats. A kept place,
/// whatever its load, is neither the most nor the least booked, and no
/// spill goes to it. Two rows of one worker seat it once beside a kept
/// place, as anywhere.
#[test]
fn the_balance_rule_weighs_no_kept_place() {
    let (scorer, pool) = booked(64, 1.5, &[0, 500, 100]);
    left(&scorer, pool[0].id);
    let rest = view(&pool, &[1, 2]);
    // 500 against 100 spills to the lighter of the two, and not to the
    // kept place, which holds nothing.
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
    // The two level: no spill, and the size's owner leads.
    book(&scorer, &rest, 1, 400, SECOND);
    assert_eq!(leader(&scorer, &rest, 2_000, SECOND), Some(pool[1].id));
}

/// The sizes of two kept places side by side go to one worker: the
/// nearest below them that the decision seats, and the nearest above
/// where the one below is no survivor.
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
