use std::sync::atomic::{self, AtomicU32};

pub(crate) use super::lent_ring::tests::InOrder;
use super::*;
use crate::{
    engine::{
        view,
        view::{fold_block, Health, Identity},
    },
    stages::retired_workers::RETIRED_WORKER_TTL,
    tracking::prefix_predictor,
};

fn ids(n: u64) -> Vec<WorkerId> {
    (0..n).map(|i| WorkerId(1_000 + i)).collect()
}

fn key_of(id: WorkerId) -> u32 {
    id.0 as u32
}

fn ring_of(n: u64) -> Ring {
    let mut ring = Ring::new();
    for id in ids(n) {
        assert!(ring.add(id, key_of(id)));
    }
    ring
}

fn owner_of(ring: &Ring, key: u64) -> Option<WorkerId> {
    ring.walk(key, |member| {
        WalkStep::Take(ring.member_id(member).expect("a walk names a member"))
    })
}

fn owner(ring: &Ring, key: u64) -> WorkerId {
    owner_of(ring, key).expect("a member owns every key")
}

#[test]
fn a_member_that_leaves_moves_its_keys_alone_and_a_replacement_takes_new_positions() {
    let mut ring = ring_of(8);
    assert_eq!(ring.len(), 8);
    assert!(!ring.add(WorkerId(1_000), 1_000), "a member is added once");
    let keys: Vec<u64> = (1..=2_000).collect();
    let before: Vec<WorkerId> = keys.iter().map(|&k| owner(&ring, k)).collect();
    let gone = WorkerId(1_003);
    let owned = before.iter().filter(|&&o| o == gone).count();
    assert!(owned > 100 && owned < 400, "an even share: {owned} of 2000");
    let now = Instant::now();
    assert!(ring.remove(gone, now));
    assert!(!ring.remove(gone, now));
    assert_eq!(ring.len(), 7);
    assert!(!ring.contains(gone));
    let (mut moved, mut kept) = (0, 0);
    for (key, was) in keys.iter().zip(&before) {
        let now = owner(&ring, *key);
        if *was == gone {
            moved += 1;
            assert_ne!(now, gone);
        } else {
            kept += 1;
            assert_eq!(now, *was, "key {key} left a member that stayed");
        }
    }
    assert_eq!(moved, owned);
    assert_eq!(kept, 2_000 - owned);
    let fresh = WorkerId(77);
    assert!(ring.add(fresh, key_of(fresh)));
    let taken = keys.iter().filter(|&&k| owner(&ring, k) == fresh).count();
    assert!(taken > 100 && taken < 400, "{taken} of 2000");
    for (key, was) in keys.iter().zip(&before) {
        if *was != gone {
            let now = owner(&ring, *key);
            assert!(now == *was || now == fresh, "key {key}: {was:?} -> {now:?}");
        }
    }
}

#[test]
fn a_snapshot_keeps_its_ids_only_and_the_indices_stay_dense() {
    let mut ring = ring_of(5);
    let now = Instant::now();
    ring.remove(WorkerId(1_004), now);
    assert!(ring.is_retired(WorkerId(1_004), now));
    let snapshot = [WorkerId(1_001), WorkerId(1_004), WorkerId(42)];
    ring.retain_only(&snapshot, now);
    let mut members = ring.members.clone();
    members.sort();
    assert_eq!(
        members,
        [WorkerId(1_001)],
        "the unnamed leave; the named wait for the view, which carries their keys"
    );
    assert!(ring.is_retired(WorkerId(1_000), now) && ring.is_retired(WorkerId(1_003), now));
    assert!(
        !ring.is_retired(WorkerId(42), now),
        "a named id is not fenced"
    );
    assert!(
        !ring.is_retired(WorkerId(1_004), now),
        "naming a pruned id admits it"
    );
    assert_eq!(
        ring.learn(
            [
                (WorkerId(42), 42),
                (WorkerId(1_004), key_of(WorkerId(1_004)))
            ],
            now
        ),
        2,
        "the view brings both"
    );
    let mut members = ring.members.clone();
    members.sort();
    assert_eq!(members, [WorkerId(42), WorkerId(1_001), WorkerId(1_004)]);
    for (i, &member) in ring.members.iter().enumerate() {
        assert_eq!(ring.member_index(member), Some(i as u32));
    }
    assert!(ring.entries.iter().all(|&(_, m)| (m as usize) < ring.len()));
    assert_eq!(ring.entries.len(), 3 * VIRTUAL_NODES as usize);
    assert!(ring.entries.windows(2).all(|w| w[0] <= w[1]), "sorted");
}

fn stands_in_order(ring: &Ring, standing: &[u64]) {
    let mut ids: Vec<WorkerId> = standing.iter().map(|&id| WorkerId(id)).collect();
    ids.sort();
    assert_eq!(ring.members, ids);
    for (at, &id) in ids.iter().enumerate() {
        assert_eq!(ring.member_index(id), Some(at as u32), "{id:?}");
    }
    assert_eq!(ring.entries.len(), ids.len() * VIRTUAL_NODES as usize);
    assert!(ring.entries.windows(2).all(|pair| pair[0] <= pair[1]));
    let mut at_once = Ring::new();
    at_once.add_many(ids.iter().map(|&id| (id, key_of(id))));
    for key in 1..=500 {
        assert_eq!(owner_of(ring, key), owner_of(&at_once, key), "key {key}");
    }
}

#[test]
fn the_members_stand_in_the_order_of_their_ids_through_joins_and_removals() {
    let now = Instant::now();
    let mut ring = Ring::new();
    let joiners = |ids: &[u64]| -> Vec<(WorkerId, u32)> {
        ids.iter()
            .map(|&id| (WorkerId(id), key_of(WorkerId(id))))
            .collect()
    };
    assert_eq!(ring.add_many(joiners(&[1_004, 1_002, 1_006, 1_002])), 3);
    stands_in_order(&ring, &[1_002, 1_004, 1_006]);
    assert!(ring.add(WorkerId(1_003), 1_003));
    stands_in_order(&ring, &[1_002, 1_003, 1_004, 1_006]);
    assert_eq!(ring.add_many(joiners(&[1_007, 1_001])), 2);
    stands_in_order(&ring, &[1_001, 1_002, 1_003, 1_004, 1_006, 1_007]);
    for (gone, left) in [
        (1_004, &[1_001, 1_002, 1_003, 1_006, 1_007][..]),
        (1_001, &[1_002, 1_003, 1_006, 1_007][..]),
        (1_007, &[1_002, 1_003, 1_006][..]),
    ] {
        assert!(ring.remove(WorkerId(gone), now));
        stands_in_order(&ring, left);
    }
    ring.retain_only(&[WorkerId(1_003)], now);
    stands_in_order(&ring, &[1_003]);
}

#[test]
fn an_id_named_twice_joins_under_the_key_named_first() {
    let mut twice = Ring::new();
    assert_eq!(twice.add_many([(WorkerId(9), 1), (WorkerId(9), 2)]), 1);
    let mut once = Ring::new();
    assert_eq!(once.add_many([(WorkerId(9), 1)]), 1);
    assert_eq!(twice.entries, once.entries);
}

#[test]
fn a_mark_follows_its_member_when_a_joiner_takes_a_place_ahead_of_it() {
    let now = Instant::now();
    let mut ring = Ring::new();
    let rows = |ids: &[u64]| -> Vec<(WorkerId, u32)> {
        ids.iter()
            .map(|&id| (WorkerId(id), key_of(WorkerId(id))))
            .collect()
    };
    let pools = [rows(&[1_002, 1_004]), rows(&[1_001, 1_003])];
    for (number, pool) in pools.iter().enumerate() {
        ring.show(1, number as u32, true, pool.iter().copied(), now);
    }
    let (marks, many) = ring.marks();
    assert!(!many, "no member is a row of both pools");
    for (number, pool) in pools.iter().enumerate() {
        for &(id, _) in pool {
            let member = ring.member_index(id).expect("a member");
            assert_eq!(marks[member as usize], number as u32, "{id:?}");
        }
    }
}

#[test]
fn an_empty_ring_owns_nothing() {
    let ring = Ring::new();
    assert!(ring.is_empty());
    assert_eq!(owner_of(&ring, 7), None);
}

#[test]
fn the_first_entry_must_name_the_owner() {
    let mut ring = ring_of(2);
    let key = 7;
    for (first, next, expected) in [
        (1, 0, Ok(Some(WorkerId(1_001)))),
        (0, 2, Ok(Some(WorkerId(1_000)))),
        (2, 0, Err(())),
        (u32::MAX, 2, Err(())),
    ] {
        ring.entries = vec![(key_position(key), first), (u64::MAX, next)];
        let found = std::panic::catch_unwind(|| owner_of(&ring, key)).map_err(|_| ());
        assert_eq!(found, expected, "first {first}, next {next}");
    }
}

fn candidate(position: u32, in_flight: u32) -> Candidate {
    Candidate {
        position,
        id: WorkerId(1_000 + u64::from(position)),
        key: 1_000 + position,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        in_flight,
        ..Candidate::default()
    }
}

fn keyed(key: u64) -> RequestFacts<'static> {
    RequestFacts {
        model: "m",
        session_key: Identity::hashed(key),
        ..RequestFacts::default()
    }
}

fn scored(scorer: &ConsistentHash, facts: &RequestFacts<'_>, pool: &[Candidate]) -> Vec<f32> {
    let kept: Vec<u32> = (0..pool.len() as u32).collect();
    scored_among(scorer, facts, pool, &kept)
}

/// The scores of the rows `kept` names, as a profile's filters leave a pool: one score a kept row.
fn scored_among(
    scorer: &ConsistentHash,
    facts: &RequestFacts<'_>,
    pool: &[Candidate],
    kept: &[u32],
) -> Vec<f32> {
    let mut out = vec![0.0; kept.len()];
    scorer.score(facts, pool, kept, &mut out);
    out
}

fn leader(scores: &[f32]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .expect("a score")
}

#[test]
fn the_scorer_learns_the_survivors_and_ranks_the_owner_then_the_ring_order() {
    let scorer = ConsistentHash::new(None);
    let pool: Vec<Candidate> = (0..8).map(|i| candidate(i, 0)).collect();
    assert!(scorer.ring().is_empty());
    let scores = scored(&scorer, &keyed(11), &pool);
    assert_eq!(scorer.ring().len(), 8, "every survivor joined");
    let owner = leader(&scores);
    assert_eq!(scores[owner], 1.0);
    let mut ranked: Vec<f32> = scores.iter().copied().filter(|&s| s > 0.0).collect();
    ranked.sort_by(f32::total_cmp);
    assert_eq!(
        ranked,
        [0.25, 0.5, 0.75, 1.0],
        "the owner and three successors"
    );
    let expected = owner_of(&scorer.ring(), 11).expect("an owner");
    assert_eq!(pool[owner].id, expected);
    assert_eq!(leader(&scored(&scorer, &keyed(11), &pool)), owner);
    let reversed: Vec<Candidate> = pool.iter().rev().copied().collect();
    assert_eq!(
        scored(&scorer, &keyed(11), &reversed),
        scores.iter().rev().copied().collect::<Vec<_>>()
    );
    let rest: Vec<Candidate> = pool
        .iter()
        .copied()
        .filter(|c| c.position != owner as u32)
        .collect();
    let successor = pool
        .iter()
        .position(|c| scores[c.position as usize] == 0.75)
        .expect("the successor");
    let kept: Vec<u32> = (0..rest.len() as u32).collect();
    let mut out = vec![0.0; rest.len()];
    scorer.score(&keyed(11), &rest, &kept, &mut out);
    assert_eq!(rest[leader(&out)].id, pool[successor].id);
}

#[test]
fn keys_spread_over_the_members_and_a_keyless_decision_scores_them_equal() {
    let scorer = ConsistentHash::new(None);
    let pool: Vec<Candidate> = (0..4).map(|i| candidate(i, 0)).collect();
    let mut owners = [0u32; 4];
    for key in 1..=400u64 {
        owners[leader(&scored(&scorer, &keyed(key), &pool))] += 1;
    }
    assert!(owners.iter().all(|&n| n > 40), "{owners:?}");
    let equal = scored(&scorer, &RequestFacts::default(), &pool);
    assert!(equal.iter().all(|&s| s == 0.0), "{equal:?}");
}

#[test]
fn a_removed_member_passes_its_keys_to_its_successor_and_the_others_keep_theirs() {
    let scorer = ConsistentHash::new(None);
    let pool: Vec<Candidate> = (0..6).map(|i| candidate(i, 0)).collect();
    let before: Vec<usize> = (1..=300u64)
        .map(|key| leader(&scored(&scorer, &keyed(key), &pool)))
        .collect();
    let gone = 2usize;
    scorer.on_membership(&Membership::Removed(pool[gone].id));
    assert!(!scorer.ring().contains(pool[gone].id));
    let rest: Vec<Candidate> = pool
        .iter()
        .copied()
        .filter(|c| c.position != gone as u32)
        .collect();
    for (key, was) in (1..=300u64).zip(&before) {
        let kept: Vec<u32> = (0..rest.len() as u32).collect();
        let mut out = vec![0.0; rest.len()];
        scorer.score(&keyed(key), &rest, &kept, &mut out);
        let now = rest[leader(&out)].position as usize;
        if *was != gone {
            assert_eq!(now, *was, "key {key}");
        }
    }
    let live = pool[4];
    let replacement = WorkerId(9_999);
    scorer.on_membership(&Membership::Replaced {
        old: live.id,
        new: replacement,
    });
    assert!(!scorer.ring().contains(live.id), "the replaced member left");
    assert!(
        !scorer.ring().contains(replacement),
        "the new handle joins from the view, which carries its key"
    );
    assert_eq!(scorer.ring().len(), 4);
    let mut renewed = rest.clone();
    let slot = renewed
        .iter()
        .position(|c| c.id == live.id)
        .expect("the replaced member is in the stale pool");
    renewed[slot].id = replacement;
    for (key, was) in (1..=300u64).zip(&before) {
        let kept: Vec<u32> = (0..renewed.len() as u32).collect();
        let mut out = vec![0.0; renewed.len()];
        scorer.score(&keyed(key), &renewed, &kept, &mut out);
        let now = renewed[leader(&out)].position as usize;
        if *was != gone {
            assert_eq!(
                now, *was,
                "key {key}: the replacement keeps its predecessor's keys"
            );
        }
    }
    assert!(scorer.ring().contains(replacement));
    assert_eq!(scorer.ring().len(), 5);
}

#[test]
fn two_rings_over_the_same_keys_from_different_handles_agree_on_every_owner() {
    let mut a = Ring::new();
    let mut b = Ring::new();
    for i in 0..16u64 {
        let key = 7_000 + i as u32;
        assert!(a.add(WorkerId(1_000 + i), key));
        assert!(b.add(WorkerId(5_000 + i), key));
    }
    for key in 1..=500u64 {
        let owner_a = owner(&a, key);
        let owner_b = owner(&b, key);
        assert_eq!(
            key_of(owner_a) - 1_000,
            key_of(owner_b) - 5_000,
            "key {key}"
        );
    }
}

#[test]
fn a_pruned_id_is_fenced_from_a_stale_view_until_the_feed_names_it() {
    let scorer = ConsistentHash::new(None);
    let pool: Vec<Candidate> = (0..4).map(|i| candidate(i, 0)).collect();
    let kept: Vec<u32> = (0..4).collect();
    let mut out = vec![0.0; 4];
    scorer.score(&keyed(3), &pool, &kept, &mut out);
    assert_eq!(scorer.ring().len(), 4);
    let gone = pool[1].id;
    scorer.on_membership(&Membership::Removed(gone));
    assert!(!scorer.ring().contains(gone));
    assert!(scorer.ring().is_retired(gone, Instant::now()));
    scorer.score(&keyed(3), &pool, &kept, &mut out);
    assert!(
        !scorer.ring().contains(gone),
        "a stale view relearns nothing"
    );
    assert_eq!(scorer.ring().len(), 3);
    scorer.on_membership(&Membership::Added(gone));
    assert!(
        !scorer.ring().is_retired(gone, Instant::now()),
        "the feed naming it lifts the fence"
    );
    scorer.score(&keyed(3), &pool, &kept, &mut out);
    assert!(
        scorer.ring().contains(gone),
        "and the next view brings it back"
    );
    assert_eq!(scorer.ring().len(), 4);
    let before = out.clone();
    scorer.on_membership(&Membership::Added(gone));
    scorer.score(&keyed(3), &pool, &kept, &mut out);
    assert_eq!((scorer.ring().len(), &out), (4, &before), "told twice");
    scorer.on_membership(&Membership::Replaced {
        old: gone,
        new: gone,
    });
    assert!(!scorer.ring().contains(gone));
    assert!(!scorer.ring().is_retired(gone, Instant::now()));
    scorer.score(&keyed(3), &pool, &kept, &mut out);
    assert!(scorer.ring().contains(gone));
}

#[test]
fn the_fence_lapses_after_its_window_and_a_reused_id_joins_from_the_view() {
    let mut ring = ring_of(4);
    let t0 = Instant::now();
    let id = WorkerId(1_002);
    assert!(ring.remove(id, t0));
    let soon = t0 + RETIRED_WORKER_TTL / 2;
    assert!(ring.is_retired(id, soon));
    assert_eq!(
        ring.learn([(id, key_of(id))], soon),
        0,
        "fenced within the window"
    );
    let later = t0 + RETIRED_WORKER_TTL;
    assert!(!ring.is_retired(id, later), "the fence has lapsed");
    assert_eq!(
        ring.learn([(id, key_of(id))], later),
        1,
        "the reused id joins"
    );
    assert!(ring.contains(id));
    assert!(ring.remove(id, later));
    assert!(ring.is_retired(id, later + RETIRED_WORKER_TTL / 2));
    assert!(!ring.is_retired(id, later + RETIRED_WORKER_TTL));
}

#[test]
fn an_id_retired_twice_stays_fenced_until_its_last_retirement_lapses() {
    let mut ring = ring_of(4);
    let t0 = Instant::now();
    let id = WorkerId(1_002);
    assert!(ring.remove(id, t0));
    let again = t0 + RETIRED_WORKER_TTL / 2;
    assert!(!ring.remove(id, again));
    let first_lapsed = t0 + RETIRED_WORKER_TTL;
    assert_eq!(
        ring.learn([(id, key_of(id))], first_lapsed),
        0,
        "the later retirement stands"
    );
    assert!(ring.is_retired(id, first_lapsed));
    let both_lapsed = again + RETIRED_WORKER_TTL;
    assert_eq!(ring.learn([(id, key_of(id))], both_lapsed), 1);
    assert!(ring.contains(id));
    let many: Vec<WorkerId> = (2_000..2_512).map(WorkerId).collect();
    for &gone in &many {
        ring.remove(gone, both_lapsed);
    }
    let pool = many.iter().map(|&gone| (gone, key_of(gone)));
    assert_eq!(
        ring.learn(pool.clone(), both_lapsed + RETIRED_WORKER_TTL / 2),
        0
    );
    assert_eq!(
        ring.learn(pool, both_lapsed + RETIRED_WORKER_TTL),
        many.len()
    );
}

#[test]
fn an_id_named_and_pruned_again_stays_fenced_until_the_later_retirement_lapses() {
    let mut ring = ring_of(4);
    let t0 = Instant::now();
    let id = WorkerId(1_001);
    assert!(ring.remove(id, t0));
    ring.admit(id);
    assert!(!ring.is_retired(id, t0), "named again");
    assert_eq!(ring.learn([(id, key_of(id))], t0), 1);
    let again = t0 + RETIRED_WORKER_TTL / 2;
    assert!(ring.remove(id, again));
    let first_lapsed = t0 + RETIRED_WORKER_TTL;
    assert_eq!(ring.learn([(id, key_of(id))], first_lapsed), 0);
    assert!(ring.is_retired(id, first_lapsed));
    assert_eq!(
        ring.learn([(id, key_of(id))], again + RETIRED_WORKER_TTL),
        1
    );
}

#[test]
fn the_later_of_two_retirements_told_out_of_order_holds_the_fence() {
    let mut ring = ring_of(4);
    let t0 = Instant::now();
    let id = WorkerId(1_002);
    let later = t0 + RETIRED_WORKER_TTL / 2;
    assert!(ring.remove(id, later));
    assert!(!ring.remove(id, t0));
    assert!(
        ring.is_retired(id, t0 + RETIRED_WORKER_TTL),
        "the earlier instant won"
    );
    assert_eq!(ring.learn([(id, key_of(id))], t0 + RETIRED_WORKER_TTL), 0);
    assert_eq!(
        ring.learn([(id, key_of(id))], later + RETIRED_WORKER_TTL),
        1
    );
}

#[test]
fn a_retirement_told_behind_a_later_one_lapses_at_its_own_instant() {
    let t0 = Instant::now();
    let (late, early) = (WorkerId(1), WorkerId(2));
    let mut fence = RetiredWorkers::default();
    fence.retire(late, t0 + RETIRED_WORKER_TTL / 2);
    fence.retire(early, t0);
    for now in [
        t0 + RETIRED_WORKER_TTL / 2,
        t0 + RETIRED_WORKER_TTL,
        t0 + RETIRED_WORKER_TTL + RETIRED_WORKER_TTL / 4,
        t0 + RETIRED_WORKER_TTL + RETIRED_WORKER_TTL / 2,
    ] {
        fence.expire(now);
        for id in [late, early] {
            assert_eq!(
                fence.holds(id),
                fence.is_retired(id, now),
                "{id:?} {:?} after the first clock read",
                now - t0
            );
        }
    }
    assert!(fence.is_empty());
}

#[test]
fn the_members_are_the_ids_in_id_order_and_no_other_list() {
    let ring = ring_of(3);
    assert!(ring.members_are(ids(3).into_iter()));
    assert!(!ring.members_are(ids(2).into_iter()), "a list short of one");
    assert!(!ring.members_are(ids(4).into_iter()), "a list longer");
    assert!(!ring.members_are(ids(3).into_iter().rev()), "out of order");
    assert!(Ring::new().members_are(iter::empty()));
}

#[test]
fn a_member_index_names_the_id_it_was_given_for() {
    let ring = ring_of(4);
    for id in ids(4) {
        let index = ring.member_index(id).expect("a member");
        assert_eq!(ring.member_id(index), Some(id));
    }
    assert_eq!(ring.member_id(4), None, "past the members");
}

#[test]
fn a_snapshot_prunes_several_members_as_a_removal_apiece_would() {
    let now = Instant::now();
    let all = ids(12);
    let stays = |id: &WorkerId| id.0.is_multiple_of(3);
    let kept: Vec<WorkerId> = all.iter().copied().filter(stays).collect();
    let mut apiece = ring_of(12);
    for &id in all.iter().filter(|&id| !stays(id)) {
        assert!(apiece.remove(id, now));
    }
    let mut at_once = ring_of(12);
    at_once.retain_only(&kept, now);
    assert_eq!(at_once.members, kept, "the members keep their order");
    for key in 0..2_000 {
        assert_eq!(owner(&at_once, key), owner(&apiece, key), "key {key}");
    }
    for (i, &member) in at_once.members.iter().enumerate() {
        assert_eq!(at_once.member_index(member), Some(i as u32));
    }
    assert_eq!(at_once.index.len(), kept.len());
    assert_eq!(at_once.entries, {
        let mut alone = Ring::new();
        alone.add_many(kept.iter().map(|&id| (id, key_of(id))));
        alone.entries
    });
    for &id in &all {
        assert_eq!(at_once.contains(id), stays(&id), "{id:?}");
        assert_eq!(at_once.is_retired(id, now), !stays(&id), "{id:?}");
    }
    let pool = all.iter().map(|&id| (id, key_of(id)));
    assert_eq!(at_once.learn(pool.clone(), now + RETIRED_WORKER_TTL / 2), 0);
    assert_eq!(at_once.learn(pool, now + RETIRED_WORKER_TTL), 8);
    let mut one = ring_of(3);
    one.retain_only(&[WorkerId(1_000), WorkerId(1_002)], now);
    assert_eq!(one.members, [WorkerId(1_000), WorkerId(1_002)]);
    assert!(one.is_retired(WorkerId(1_001), now));
}

#[test]
fn a_snapshot_told_to_a_ring_with_no_member_still_lifts_a_fence() {
    let now = Instant::now();
    let named = ids(4);
    let mut ring = Ring::new();
    ring.retain_only(&named, now);
    assert!(ring.is_empty());
    assert!(named.iter().all(|&id| !ring.is_retired(id, now)));
    assert_eq!(ring.learn(named.iter().map(|&id| (id, key_of(id))), now), 4);

    let mut ring = ring_of(1);
    assert!(ring.remove(WorkerId(1_000), now));
    assert!(ring.is_empty() && ring.is_retired(WorkerId(1_000), now));
    ring.retain_only(&named, now);
    assert!(!ring.is_retired(WorkerId(1_000), now), "named and fenced");
    assert_eq!(ring.learn([(WorkerId(1_000), 1_000)], now), 1);
}

#[test]
fn learning_many_at_once_builds_the_ring_one_add_at_a_time_would() {
    let one_by_one = ring_of(12);
    let mut at_once = Ring::new();
    let now = Instant::now();
    let joined = at_once.learn(ids(12).into_iter().map(|id| (id, key_of(id))), now);
    assert_eq!(joined, 12);
    assert_eq!(at_once.members, one_by_one.members);
    for key in 1..=200u64 {
        assert_eq!(owner(&at_once, key), owner(&one_by_one, key), "key {key}");
    }
    assert_eq!(
        at_once.learn(ids(12).into_iter().map(|id| (id, key_of(id))), now),
        0
    );
}

#[test]
fn the_scorer_declares_the_ring_need() {
    assert!(ConsistentHash::new(None).needs().ring);
    assert!(!ConsistentHash::new(None).needs().loads);
}

fn hashed(hashes: &[u64]) -> RequestFacts<'_> {
    RequestFacts {
        model: "m",
        block_hashes: hashes,
        prompt_tokens: 16 * hashes.len() as u32,
        ..RequestFacts::default()
    }
}

fn through(hashes: &[u64]) -> u64 {
    hashes.iter().fold(0, |key, &hash| fold_block(key, hash))
}

fn prefixed(tokens: u32) -> ConsistentHash {
    ConsistentHash::new(None).keyed_by_prefix(tokens, Gates::default(), &[])
}

#[test]
fn the_prefix_key_folds_the_blocks_through_the_last_whole_one_under_the_depth() {
    let hashes = [11, 22, 33, 44, 55, 66];
    let gates = Gates::default();
    let key = |tokens: u32| prefix_key(tokens, gates, &hashed(&hashes));
    assert_eq!(key(64), through(&hashes[..4]));
    assert_eq!(key(79), through(&hashes[..4]));
    assert_eq!(key(80), through(&hashes[..5]));
    assert_eq!(key(256), through(&hashes));
    assert_eq!(prefix_key(256, gates, &hashed(&[])), 0);
    assert_eq!(prefix_key(15, gates, &hashed(&hashes)), 0);
    let learned = RequestFacts {
        block_size: 32,
        ..hashed(&hashes)
    };
    assert_eq!(prefix_key(64, gates, &learned), through(&hashes[..2]));
    let windows: Vec<u64> = (1..=20).collect();
    let text = RequestFacts {
        hash_kind: view::HashKind::Text,
        ..hashed(&windows)
    };
    assert_eq!(prefix_key(64, gates, &text), through(&windows[..16]));
}

#[test]
fn requests_that_differ_in_their_first_block_alone_take_two_keys() {
    let one = [11, 22, 33, 44, 55];
    let other = [12, 22, 33, 44, 55];
    let tailed = [11, 22, 33, 44, 99, 77];
    let gates = Gates::default();
    let at_depth = |hashes: &[u64]| prefix_key(64, gates, &hashed(hashes));
    assert_ne!(at_depth(&one), at_depth(&other));
    assert_eq!(at_depth(&one), at_depth(&tailed));
    let scorer = levelled(None);
    let at_boundary = |hashes: &[u64]| keys_of(&scorer, &hashed(hashes));
    assert_ne!(at_boundary(&one), at_boundary(&other));
    assert_eq!(at_boundary(&one), at_boundary(&tailed));
    let apart = RequestFacts {
        namespace_seed: 9,
        ..hashed(&one)
    };
    assert_ne!(prefix_key(64, gates, &apart), at_depth(&one));
    assert_ne!(keys_of(&scorer, &apart), at_boundary(&one));
}

#[test]
fn a_prefix_has_one_key_on_the_ring_and_in_the_predictor() {
    let hashes = [11, 22, 33, 44, 55, 66];
    let facts = RequestFacts {
        namespace_seed: 9,
        ..hashed(&hashes)
    };
    let mut keys = Vec::new();
    prefix_predictor::PrefixPredictor::fold_into(&mut keys, facts.namespace_seed, &hashes);
    assert_eq!(prefix_key(64, Gates::default(), &facts), keys[3]);
    assert_eq!(keys_of(&levelled(None), &facts), [keys[3]]);
}

#[test]
fn under_the_prefix_form_requests_that_share_a_prefix_share_an_owner() {
    let scorer = prefixed(64);
    let pool: Vec<Candidate> = (0..8).map(|i| candidate(i, 0)).collect();
    let one = [11, 22, 33, 44, 55];
    let other = [11, 22, 33, 44, 99, 77];
    let scores = scored(&scorer, &hashed(&one), &pool);
    let owner = leader(&scores);
    assert_eq!(scores[owner], 1.0);
    assert_eq!(leader(&scored(&scorer, &hashed(&other), &pool)), owner);
    let plain = ConsistentHash::new(None);
    let key = through(&one[..4]);
    assert_eq!(leader(&scored(&plain, &keyed(key), &pool)), owner);
}

#[test]
fn a_routing_key_leads_the_prefix_and_the_plain_form_reads_no_prefix() {
    let pool: Vec<Candidate> = (0..8).map(|i| candidate(i, 0)).collect();
    let hashes = [11, 22, 33, 44];
    let plain = ConsistentHash::new(None);
    let by_prefix = leader(&scored(&prefixed(64), &hashed(&hashes), &pool));
    let (key, by_key) = (1..)
        .map(|key| (key, leader(&scored(&plain, &keyed(key), &pool))))
        .find(|&(_, owner)| owner != by_prefix)
        .expect("a key with another owner");
    let both = RequestFacts {
        session_key: Identity::hashed(key),
        ..hashed(&hashes)
    };
    assert_eq!(leader(&scored(&prefixed(64), &both, &pool)), by_key);
    for scores in [
        scored(&plain, &hashed(&hashes), &pool),
        scored(&prefixed(64), &hashed(&[]), &pool),
    ] {
        assert!(scores.iter().all(|&score| score == 0.0), "{scores:?}");
    }
}

#[test]
fn a_key_the_requests_own_id_handed_leads_no_prefix_and_the_plain_form_places_by_it() {
    let pool: Vec<Candidate> = (0..8).map(|i| candidate(i, 0)).collect();
    let hashes = [11, 22, 33, 44];
    let plain = ConsistentHash::new(None);
    let unkeyed = scored(&prefixed(64), &hashed(&hashes), &pool);
    let by_prefix = leader(&unkeyed);
    let (key, by_key) = (1..)
        .map(|key| (key, leader(&scored(&plain, &keyed(key), &pool))))
        .find(|&(_, owner)| owner != by_prefix)
        .expect("a key with another owner");
    let by_header = RequestFacts {
        session_key: Identity::hashed(key),
        ..hashed(&hashes)
    };
    assert_eq!(leader(&scored(&prefixed(64), &by_header, &pool)), by_key);
    assert_eq!(keys_of(&levelled(None), &by_header), [key]);
    assert_eq!(prefixed(64).own_key(&by_header), key);
    let by_id = RequestFacts {
        session_key_from_rid: true,
        ..by_header
    };
    assert_eq!(scored(&prefixed(64), &by_id, &pool), unkeyed);
    assert_eq!(
        keys_of(&levelled(None), &by_id),
        keys_of(&levelled(None), &hashed(&hashes))
    );
    assert_eq!(prefixed(64).own_key(&by_id), 0);
    assert_eq!(leader(&scored(&plain, &by_id, &pool)), by_key);
    assert_eq!(plain.own_key(&by_id), key);
}

fn bounded(factor: f64, abs_margin: u32) -> ConsistentHash {
    ConsistentHash::new(Some(&BoundedLoadParams {
        factor: Some(factor),
        abs_margin: Some(abs_margin),
    }))
}

fn keeps(rule: &ConsistentHash, loads: &[u32]) -> bool {
    let plain = ConsistentHash::new(None);
    let mut pool: Vec<Candidate> = (0..loads.len() as u32).map(|i| candidate(i, 0)).collect();
    let ranks = scored(&plain, &keyed(5), &pool);
    let mut order: Vec<usize> = (0..pool.len()).collect();
    order.sort_by(|&a, &b| ranks[b].total_cmp(&ranks[a]));
    for (&place, &load) in order.iter().zip(loads) {
        pool[place].in_flight = load;
    }
    let scores = scored(rule, &keyed(5), &pool);
    let kept = scores[order[0]] == 1.0;
    assert!(
        if kept {
            scores == ranks
        } else {
            scores.iter().all(|&score| score == 0.0)
        },
        "{loads:?}: {scores:?}"
    );
    kept
}

#[test]
fn an_owner_past_both_margins_of_the_bounded_load_rule_is_passed_over() {
    let rule = bounded(1.25, 10);
    assert!(keeps(&rule, &[12, 1, 2, 0]), "the relative margin alone");
    assert!(
        keeps(&rule, &[130, 100, 110, 90]),
        "the absolute margin alone"
    );
    assert!(!keeps(&rule, &[140, 100, 110, 90]), "both margins");
    assert!(keeps(&rule, &[14, 1, 0, 0]));
    assert!(!keeps(&rule, &[15, 1, 0, 2]));
    assert!(!keeps(&bounded(2.0, 4), &[14, 3, 4, 5]));
    assert!(keeps(&rule, &[14, 3, 4, 5]));
    let defaults = ConsistentHash::new(Some(&BoundedLoadParams::default()));
    assert!(keeps(&defaults, &[14, 1, 0, 0]));
    assert!(!keeps(&defaults, &[15, 1, 0, 2]));
    assert!(keeps(&bounded(1.0, 0), &[0, 0, 0, 0]));
}

#[test]
fn the_bounded_load_rule_counts_the_request_being_placed_in_the_mean() {
    let rule = bounded(1.25, 10);
    assert!(keeps(&rule, &[21, 0]));
    assert!(!keeps(&rule, &[22, 0]));
}

#[test]
fn the_bounded_load_rule_reads_its_factor_at_the_spec_s_width() {
    let rule = bounded(1.3, 10);
    assert!(keeps(&rule, &[52, 27]));
    assert!(!keeps(&rule, &[53, 27]));
    assert!(!keeps(&bounded(1.2, 2), &[14, 9, 11]));
}

fn taught(key: u64) -> (ConsistentHash, Vec<usize>) {
    let rule = bounded(1.25, 10);
    let idle: Vec<Candidate> = (0..4).map(|i| candidate(i, 0)).collect();
    let ranks = scored(&rule, &keyed(key), &idle);
    let mut order: Vec<usize> = (0..4).collect();
    order.sort_by(|&a, &b| ranks[b].total_cmp(&ranks[a]));
    (rule, order)
}

fn passes_over(rule: &ConsistentHash, key: u64, loads: [u32; 4], filtered: usize) -> bool {
    let pool: Vec<Candidate> = (0..4).map(|i| candidate(i, loads[i as usize])).collect();
    let kept: Vec<u32> = (0..4).filter(|&i| i as usize != filtered).collect();
    let scores = scored_among(rule, &keyed(key), &pool, &kept);
    scores.iter().all(|&score| score == 0.0)
}

#[test]
fn the_bounded_load_rule_reads_the_owner_s_own_row_behind_a_filtered_worker() {
    let key = (1..)
        .find(|&key| taught(key).1[0] != 0)
        .expect("a key that worker 0 does not own");
    let (rule, order) = taught(key);
    let mut loads = [0; 4];
    loads[order[0]] = 100;
    assert!(passes_over(&rule, key, loads, 0));
}

#[test]
fn the_bounded_load_rule_holds_the_owner_among_the_survivors_to_the_bound() {
    let (rule, order) = taught(5);
    let mut loads = [0; 4];
    loads[order[1]] = 100;
    assert!(passes_over(&rule, 5, loads, order[0]));
}

#[test]
fn the_bounded_load_rule_takes_its_mean_over_the_survivors_alone() {
    let (rule, order) = taught(5);
    let last = order[3];
    let mut loads = [0; 4];
    (loads[order[0]], loads[last]) = (30, 1_000);
    assert!(passes_over(&rule, 5, loads, last));
    loads[order[0]] = 15;
    assert!(!passes_over(&rule, 5, loads, last));
}

#[test]
fn a_request_hashed_as_deep_as_its_generation_reads_keeps_its_key() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::view::HashKind,
    };
    let mut document = PolicySpec::preset("prefix_hash").expect("a preset of this build");
    document.generation = 1;
    let applied = AppliedSpec::validate(&document).expect("the preset validates");
    let gates = Gates::default();
    let hashes: Vec<u64> = (1..=300).collect();
    for (hash_kind, block_size) in [
        (HashKind::Token, 0),
        (HashKind::Token, 8),
        (HashKind::Token, 64),
        (HashKind::Text, 0),
        (HashKind::Text, 8),
        (HashKind::Text, 64),
    ] {
        let read = applied.block_hashes_read(hash_kind, block_size);
        let handed = |count: usize| RequestFacts {
            block_hashes: &hashes[..count],
            hash_kind,
            block_size,
            ..RequestFacts::default()
        };
        let key = prefix_key(256, gates, &handed(hashes.len()));
        let told = prefix_key(256, gates, &handed(read));
        let short = prefix_key(256, gates, &handed(read - 1));
        assert_eq!(told, key, "{hash_kind:?} by {block_size}");
        assert_ne!(short, key, "{hash_kind:?} by {block_size}");
    }
}

#[test]
fn the_prefix_form_declares_the_request_s_hashes() {
    let needs = prefixed(256).needs();
    assert!(needs.ring && needs.token_hashes && needs.text_hashes && !needs.text);
    let plain = ConsistentHash::new(None).needs();
    assert!(plain.ring && !plain.token_hashes && !plain.text && !plain.text_hashes);
}

fn levelled(rule: Option<&BoundedLoadParams>) -> ConsistentHash {
    ConsistentHash::new(rule).keyed_by_prefix(128, Gates::default(), &[64, 256])
}

fn keys_of(scorer: &ConsistentHash, facts: &RequestFacts<'_>) -> Vec<u64> {
    scorer.keys(facts).collect()
}

#[test]
fn a_request_hashed_as_deep_as_its_generation_reads_keeps_its_boundary_keys() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::view::HashKind,
    };
    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","view":{"boundaries":[64,256]},"profiles":{"p":{"score":[{"consistent-hash":{"prefix_tokens":128}}],"pick":"best"}}}"#,
    )
    .expect("a well-formed document");
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    let scorer = levelled(None);
    let hashes: Vec<u64> = (1..=300).collect();
    for (hash_kind, block_size) in [
        (HashKind::Token, 0),
        (HashKind::Token, 8),
        (HashKind::Token, 64),
        (HashKind::Text, 0),
        (HashKind::Text, 64),
    ] {
        let read = applied.block_hashes_read(hash_kind, block_size);
        let handed = |count: usize| RequestFacts {
            block_hashes: &hashes[..count],
            hash_kind,
            block_size,
            ..RequestFacts::default()
        };
        let keys = keys_of(&scorer, &handed(hashes.len()));
        assert_eq!(keys.len(), 2, "{hash_kind:?} by {block_size}");
        assert_eq!(
            keys_of(&scorer, &handed(read)),
            keys,
            "{hash_kind:?} by {block_size}"
        );
        assert_ne!(
            keys_of(&scorer, &handed(read - 1)),
            keys,
            "{hash_kind:?} by {block_size}"
        );
    }
}

#[test]
fn under_boundaries_a_prefix_is_keyed_at_each_one_it_reaches_the_deepest_first() {
    let hashes: Vec<u64> = (1..=20).collect();
    let scorer = levelled(None);
    let (deep, shallow) = (through(&hashes[..16]), through(&hashes[..4]));
    assert_eq!(keys_of(&scorer, &hashed(&hashes)), [deep, shallow]);
    assert_eq!(keys_of(&scorer, &hashed(&hashes[..15])), [shallow]);
    assert_eq!(keys_of(&scorer, &hashed(&hashes[..4])), [shallow]);
    assert_eq!(
        keys_of(&scorer, &hashed(&hashes[..3])),
        [through(&hashes[..3])]
    );
    assert!(keys_of(&scorer, &hashed(&[])).is_empty());
    let thin = ConsistentHash::new(None).keyed_by_prefix(128, Gates::default(), &[8, 64]);
    assert_eq!(keys_of(&thin, &hashed(&hashes)), [shallow]);
    let routed = RequestFacts {
        block_hashes: &hashes,
        ..keyed(5)
    };
    assert_eq!(keys_of(&scorer, &routed), [routed.session_key.hash]);
    assert!(keys_of(&ConsistentHash::new(None), &hashed(&hashes)).is_empty());
    let text = RequestFacts {
        hash_kind: view::HashKind::Text,
        ..hashed(&hashes)
    };
    assert_eq!(keys_of(&scorer, &text), [deep]);
}

#[test]
fn an_owner_passed_over_hands_the_key_to_the_next_boundary_down_and_then_to_nobody() {
    let pool: Vec<Candidate> = (0..4).map(|i| candidate(i, 0)).collect();
    let plain = ConsistentHash::new(None);
    let ranks = |key: u64| scored(&plain, &keyed(key), &pool);
    let blocks = |last: u64| {
        let mut hashes = [100u64; 16];
        hashes[15] = last;
        hashes
    };
    let shallow = through(&blocks(0)[..4]);
    let hashes = (1..)
        .map(blocks)
        .find(|hashes| leader(&ranks(through(hashes))) != leader(&ranks(shallow)))
        .expect("a sixteenth block that hands the deep key to another worker");
    let deep = through(&hashes);
    let (deep_owner, shallow_owner) = (leader(&ranks(deep)), leader(&ranks(shallow)));
    let under = |scorer: &ConsistentHash, deep_load: u32, shallow_load: u32| {
        let mut pool = pool.clone();
        pool[deep_owner].in_flight = deep_load;
        pool[shallow_owner].in_flight = shallow_load;
        scored(scorer, &hashed(&hashes), &pool)
    };
    let rule = BoundedLoadParams {
        factor: Some(1.25),
        abs_margin: Some(10),
    };
    let bounded = levelled(Some(&rule));
    assert_eq!(under(&bounded, 0, 0), ranks(deep));
    assert_eq!(under(&bounded, 13, 0), ranks(deep));
    assert_eq!(under(&bounded, 14, 0), ranks(shallow));
    let nobody = under(&bounded, 30, 30);
    assert!(nobody.iter().all(|&score| score == 0.0), "{nobody:?}");
    assert_eq!(under(&levelled(None), 30, 30), ranks(deep));
}

#[test]
fn a_ring_keeps_the_pools_it_was_shown_by_number_while_their_epoch_stands() {
    let mut ring = Ring::new();
    let now = Instant::now();
    assert_eq!(ring.shown(3, 0), None);
    for pool in 0..9 {
        let member = (WorkerId(u64::from(pool) + 1), pool);
        ring.show(3, pool, pool != 4, [member].into_iter(), now);
    }
    for pool in 0..9 {
        assert_eq!(ring.shown(3, pool), Some(pool != 4), "pool {pool}");
    }
    assert_eq!(ring.shown(3, 9), None, "a pool not shown");
    assert_eq!(ring.len(), 9);
    assert_eq!(ring.shown(4, 0), None);
    ring.show(4, 0, true, [].into_iter(), now);
    assert_eq!(ring.shown(4, 0), Some(true));
    assert_eq!(ring.shown(4, 1), None);
    assert_eq!(ring.shown(3, 1), Some(false), "an epoch behind");
    ring.show(3, 7, true, [(WorkerId(77), 77)].into_iter(), now);
    assert!(ring.contains(WorkerId(77)));
    assert_eq!(ring.shown(3, 7), Some(false));
    assert_eq!(ring.shown(4, 7), None);
    let row = [(WorkerId(1), 0)];
    ring.remove(WorkerId(1), now);
    assert_eq!(ring.shown(4, 0), None, "a tell drops the notes");
    ring.show(4, 0, true, row.into_iter(), now);
    assert!(!ring.contains(WorkerId(1)));
    assert_eq!(ring.shown(4, 0), Some(false), "a row left out");
    ring.admit(WorkerId(1));
    assert_eq!(ring.shown(4, 0), None);
    ring.show(4, 0, true, row.into_iter(), now);
    assert_eq!(ring.shown(4, 0), Some(true));
    ring.retain_only(&[WorkerId(1)], now);
    assert_eq!(ring.shown(4, 0), None, "a snapshot drops the notes");
}

#[test]
fn a_ring_marks_each_member_with_the_pool_that_showed_it_while_its_notes_stand() {
    let now = Instant::now();
    let rows = |ids: std::ops::Range<u64>| ids.map(|n| (WorkerId(n), n as u32));
    let by = |ring: &Ring, n: u64| {
        let member = ring.member_index(WorkerId(n)).expect("a member");
        let mark = ring.marks().0.get(member as usize);
        mark.copied().unwrap_or(NO_POOL)
    };
    let mut ring = Ring::new();
    ring.show(1, 0, true, rows(0..4), now);
    assert!(!ring.marks().1, "no member of two pools yet");
    ring.show(1, 3, true, rows(2..6), now);
    assert!(ring.marks().1, "two members of two pools");
    assert_eq!([by(&ring, 0), by(&ring, 1)], [0, 0]);
    assert_eq!([by(&ring, 2), by(&ring, 3)], [MANY_POOLS; 2], "of both");
    assert_eq!([by(&ring, 4), by(&ring, 5)], [3, 3]);
    ring.show(1, 7, false, rows(6..8), now);
    ring.show(1, 0, true, rows(0..4), now);
    assert_eq!([by(&ring, 6), by(&ring, 0)], [NO_POOL, 0]);
    let drops: [fn(&mut Ring, Instant); 4] = [
        |ring, now| ring.show(2, 9, true, [(WorkerId(8), 8)].into_iter(), now),
        |ring, _| ring.admit(WorkerId(100)),
        |ring, now| {
            ring.remove(WorkerId(5), now);
        },
        |ring, now| ring.retain_only(&[WorkerId(0), WorkerId(8)], now),
    ];
    for (epoch, dropped) in (1..).zip(drops) {
        ring.show(epoch, 0, true, rows(0..1), now);
        assert_eq!(by(&ring, 0), 0);
        dropped(&mut ring, now);
        assert_eq!(by(&ring, 0), NO_POOL, "drop {epoch}");
        assert!(!ring.marks().1, "drop {epoch}");
    }
    assert_eq!(by(&ring, 8), NO_POOL, "a member the snapshot kept");
}

fn reaches(places: &[u32]) -> InOrder {
    InOrder(places.iter().map(|place| format!("w{place}")).collect())
}

fn addressed(count: u32) -> Vec<Candidate> {
    (0..count)
        .map(|place| Candidate {
            id: WorkerId::from_address(&format!("w{place}")),
            ..candidate(place, 0)
        })
        .collect()
}

fn lent<'a>(ring: &'a InOrder, positions: &'a [u64]) -> RequestFacts<'a> {
    RequestFacts {
        ring: Some(ring),
        ring_positions: positions,
        ..keyed(7)
    }
}

fn ranked(ring: &InOrder, at: u64, rows: &[Candidate], kept: &[u32]) -> Vec<u32> {
    let scorer = ConsistentHash::new(None);
    let scores = scored_among(&scorer, &lent(ring, &[at]), rows, kept);
    assert!(scorer.ring().is_empty(), "its own ring learned a row");
    let mut ranked: Vec<(f32, u32)> = scores.into_iter().zip(kept.iter().copied()).collect();
    ranked.retain(|&(score, _)| score > 0.0);
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    ranked.into_iter().map(|(_, row)| row).collect()
}

#[test]
fn a_lent_ring_ranks_the_survivors_its_walk_reaches_in_the_rings_order() {
    let mut rows = addressed(8);
    let ring = reaches(&[5, 9, 2, 0, 7, 3, 1, 6, 4]);
    let all = [0, 1, 2, 3, 4, 5, 6, 7];
    assert_eq!(ranked(&ring, 0, &rows, &all), [5, 2, 0, 7]);
    assert_eq!(ranked(&ring, 5, &rows, &all), [3, 1, 6, 4]);
    assert_eq!(ranked(&ring, 0, &rows, &[0, 1, 3, 4, 6, 7]), [0, 7, 3, 1]);
    assert_eq!(ranked(&ring, 0, &rows, &[4, 6]), [6, 4]);
    let scorer = ConsistentHash::new(None);
    let client = RequestFacts {
        session_key: Identity::NONE,
        client_key: 9,
        ..lent(&ring, &[0])
    };
    let scores = scored(&scorer, &client, &rows);
    let steps = (scores[5], scores[2], scores[0], scores[7]);
    assert_eq!(steps, (1.0, 0.75, 0.5, 0.25));
    let (places, ends): (Vec<u32>, Vec<u32>) = ((0..8).collect(), (1..=8).collect());
    let pool = PoolFacts {
        membership_epoch: 3,
        engines: view::Engines::new(1, &places, &ends),
        ..PoolFacts::default()
    };
    let keep = &mut |_: &Candidate| true;
    assert!(!scorer.own(&lent(&ring, &[3]), &pool, &rows, keep, &mut Vec::new()));
    assert!(scorer.ring().is_empty(), "no member learned");
    let unruled = ConsistentHash::new(None).keyed_by_prefix(64, Gates::default(), &[]);
    assert!(!unruled.own(&lent(&ring, &[3]), &pool, &rows, keep, &mut Vec::new()));
    assert!(unruled.ring().is_empty(), "no member learned");
    let own = ConsistentHash::new(None);
    scored(&own, &lent(&ring, &[]), &rows);
    assert_eq!(own.ring().len(), 8);
    for own in [bounded(1.25, 10), prefixed(64)] {
        scored(&own, &lent(&ring, &[3]), &rows);
        assert!(own.ring().is_empty(), "its own ring learned a row");
    }
    rows.push(Candidate {
        position: 8,
        ..rows[4]
    });
    assert_eq!(ranked(&ring, 0, &rows, &[4, 6, 8]), [6, 8]);
}

#[test]
fn a_lent_ring_that_reaches_no_survivor_places_by_the_position_modulo_the_survivors() {
    let rows = addressed(8);
    let scorer = ConsistentHash::new(None);
    for ring in [reaches(&[]), reaches(&[20, 21]), reaches(&[3])] {
        for (position, kept) in [
            (13_u64, vec![0, 1, 2, 4, 5, 6, 7]),
            (13, vec![1, 4, 6]),
            (u64::MAX, vec![2, 5]),
        ] {
            let at = [position];
            let scores = scored_among(&scorer, &lent(&ring, &at), &rows, &kept);
            let owner = (position % kept.len() as u64) as usize;
            let alone: Vec<f32> = (0..kept.len())
                .map(|slot| f32::from(u8::from(slot == owner)))
                .collect();
            assert_eq!(scores, alone, "{ring:?} at {position} over {kept:?}");
        }
    }
    assert!(scorer.ring().is_empty(), "no member learned");
}

#[derive(Debug)]
struct Counted(InOrder, AtomicU32);

impl LentRing for Counted {
    fn position(&self, key: &str) -> u64 {
        self.0.position(key)
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.0.walk(position, &mut |address| {
            self.1.fetch_add(1, atomic::Ordering::Relaxed);
            take(address)
        });
    }
}

#[test]
fn a_lent_rings_walk_ends_where_its_answer_stands() {
    let rows = addressed(8);
    let ring = Counted(reaches(&[5, 9, 2, 0, 7, 3, 1, 6, 4]), AtomicU32::new(0));
    let named_under = |scorer: &ConsistentHash, kept: &[u32]| {
        ring.1.store(0, atomic::Ordering::Relaxed);
        let facts = RequestFacts {
            ring: Some(&ring),
            ring_positions: &[0],
            ..keyed(7)
        };
        scored_among(scorer, &facts, &rows, kept);
        ring.1.load(atomic::Ordering::Relaxed)
    };
    let named = |kept: &[u32]| named_under(&ConsistentHash::new(None), kept);
    assert_eq!(named(&[0, 1, 2, 3, 4, 5, 6, 7]), 5);
    assert_eq!(named(&[2, 5]), 3);
    assert_eq!(named(&[4, 6]), 9);
    assert_eq!(named(&[]), 1, "nobody to rank");
    let rule = bounded(1.25, 10);
    assert_eq!(named_under(&rule, &[0, 1, 2, 3, 4, 5, 6, 7]), 5);
}

#[test]
fn a_stage_that_placed_by_its_own_ring_places_by_a_lent_one() {
    let rows = addressed(8);
    let scorer = ConsistentHash::new(None);
    scored(&scorer, &keyed(7), &rows);
    assert_eq!(scorer.ring().len(), 8, "its own ring holds the rows");
    let ring = reaches(&[5, 9, 2, 0, 7, 3, 1, 6, 4]);
    let scores = scored(&scorer, &lent(&ring, &[0]), &rows);
    let steps = (scores[5], scores[2], scores[0], scores[7]);
    assert_eq!(steps, (1.0, 0.75, 0.5, 0.25));
}

#[test]
fn a_lent_rings_places_are_tried_in_order_under_the_bounded_load_rule() {
    let mut rows = addressed(8);
    rows[5].in_flight = 40;
    rows[2].in_flight = 30;
    let ring = reaches(&[5, 2, 0, 7, 3, 1, 6, 4]);
    let all = [0, 1, 2, 3, 4, 5, 6, 7];
    let tried_on = |ring: &InOrder, scorer: &ConsistentHash, at: &[u64], kept: &[u32]| {
        let scores = scored_among(scorer, &lent(ring, at), &rows, kept);
        assert!(scorer.ring().is_empty(), "its own ring learned a row");
        let mut ranked: Vec<(f32, u32)> = scores.into_iter().zip(kept.iter().copied()).collect();
        ranked.retain(|&(score, _)| score > 0.0);
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        ranked.into_iter().map(|(_, row)| row).collect::<Vec<u32>>()
    };
    let tried =
        |scorer: &ConsistentHash, at: &[u64], kept: &[u32]| tried_on(&ring, scorer, at, kept);
    let rule = bounded(1.25, 10);
    assert_eq!(tried(&rule, &[0, 1, 2], &all), [0, 7, 3, 1]);
    assert_eq!(tried(&rule, &[2, 0], &all), [0, 7, 3, 1]);
    assert!(tried(&rule, &[0, 1], &all).is_empty());
    assert_eq!(tried(&rule, &[0, 2, 3], &all), [0, 7, 3, 1]);
    assert_eq!(tried(&rule, &[0, 3, 2], &all), [7, 3, 1, 6]);
    assert_eq!(tried(&rule, &[0, 3], &[0, 1, 2, 3, 4, 6, 7]), [7, 3, 1, 6]);
    assert_eq!(
        tried(&ConsistentHash::new(None), &[0, 1, 2], &all),
        [5, 2, 0, 7]
    );
    let gates = Gates::default();
    let prefix = bounded(1.25, 10).keyed_by_prefix(64, gates, &[]);
    assert_eq!(tried(&prefix, &[0, 1, 2], &all), [0, 7, 3, 1]);
    assert_eq!(tried(&prefix, &[0], &[1, 3]), [3, 1]);
    let elsewhere = reaches(&[20, 21]);
    assert!(tried_on(&elsewhere, &prefix, &[13, 14], &all).is_empty());
    assert!(tried_on(&elsewhere, &rule, &[13], &all).is_empty());
    assert_eq!(tried_on(&elsewhere, &rule, &[13, 14], &all), [6]);
    let plain = ConsistentHash::new(None);
    assert_eq!(tried_on(&elsewhere, &plain, &[13, 14], &all), [5]);
}

fn walked(facts: &RequestFacts<'_>, rows: u32, refused: &[u32]) -> (Vec<u32>, usize) {
    let ids: Vec<WorkerId> = addressed(rows).iter().map(|row| row.id).collect();
    let place_of = |id: WorkerId| ids.iter().position(|&own| own == id).map(|at| at as u32);
    let (mut kept, mut asked) = (Vec::new(), Vec::new());
    let handed =
        ConsistentHash::new(None).own_by_place(facts, rows as usize, &place_of, &mut |place| {
            assert!(!asked.contains(&place), "place {place} asked twice");
            asked.push(place);
            let keep = !refused.contains(&place);
            if keep {
                kept.push(place);
            }
            keep
        });
    (kept, handed)
}

#[test]
fn a_lent_ring_walked_by_place_hands_out_the_rows_the_whole_pass_ranks() {
    let ring = reaches(&[5, 9, 2, 0, 7, 3, 1, 1, 6, 4]);
    let facts = lent(&ring, &[0]);
    let rows = addressed(8);
    for refused in [&[][..], &[5, 2], &[5, 2, 0, 7, 3], &[6, 4, 1]] {
        let kept: Vec<u32> = (0..8).filter(|row| !refused.contains(row)).collect();
        let (places, handed) = walked(&facts, 8, refused);
        assert_eq!(places, ranked(&ring, 0, &rows, &kept), "{refused:?}");
        assert_eq!(handed, places.len(), "{refused:?}");
    }
    let long = reaches(&(0..20).collect::<Vec<u32>>());
    let facts = lent(&long, &[0]);
    assert_eq!(walked(&facts, 20, &[0, 1, 2, 3, 4, 5, 6, 7]).1, 0);
    let kept = (vec![7, 8, 9, 10], MAX_TARGETS);
    assert_eq!(walked(&facts, 20, &[0, 1, 2, 3, 4, 5, 6]), kept);
    let nine = reaches(&(0..9).collect::<Vec<u32>>());
    let refused = [1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(walked(&lent(&nine, &[0]), 9, &refused), (vec![0], 1));
    let again = reaches(&[0, 1, 1, 2]);
    assert_eq!(walked(&lent(&again, &[0]), 3, &[1]), (vec![0, 2], 2));
    let short = reaches(&[2, 0]);
    assert_eq!(walked(&lent(&short, &[0]), 3, &[]), (vec![2, 0], 0));
    assert_eq!(walked(&lent(&short, &[0]), 3, &[1]), (vec![2, 0], 0));
    for facts in [lent(&ring, &[]), keyed(7)] {
        assert_eq!(walked(&facts, 8, &[]), (vec![], 0));
    }
    let asks: &mut dyn FnMut(u32) -> bool = &mut |_| panic!("a row was asked");
    for scorer in [bounded(1.25, 10), prefixed(64)] {
        assert_eq!(
            scorer.own_by_place(&lent(&ring, &[0]), 8, &|_| Some(0), asks),
            0
        );
    }
}

fn walked_to(
    facts: &RequestFacts<'_>,
    rows: u32,
    most: usize,
    refused: &[u32],
) -> (Vec<u32>, usize, Vec<u32>) {
    let ids: Vec<WorkerId> = addressed(rows).iter().map(|row| row.id).collect();
    let place_of = |id: WorkerId| ids.iter().position(|&own| own == id).map(|at| at as u32);
    let (mut kept, mut asked) = (Vec::new(), Vec::new());
    let handed = ConsistentHash::new(None).own_by_place_most(
        facts,
        rows as usize,
        most,
        &place_of,
        &mut |place| {
            assert!(!asked.contains(&place), "place {place} asked twice");
            asked.push(place);
            let keep = !refused.contains(&place);
            if keep {
                kept.push(place);
            }
            keep
        },
    );
    (kept, handed, asked)
}

#[test]
fn a_lent_ring_walked_to_its_most_hands_out_the_first_rows_of_one_walk() {
    let ring = reaches(&[5, 9, 2, 0, 7, 3, 1, 1, 6, 4]);
    let facts = lent(&ring, &[0]);
    for refused in [&[][..], &[5, 2], &[5, 2, 0, 7, 3], &[6, 4, 1]] {
        let (four, handed) = walked(&facts, 8, refused);
        assert_eq!(handed, four.len(), "{refused:?}");
        assert_eq!(walked_to(&facts, 8, MAX_TARGETS, refused).0, four);
        for most in [1, 2, MAX_TARGETS] {
            let (places, handed, asked) = walked_to(&facts, 8, most, refused);
            let first = &four[..most.min(four.len())];
            assert_eq!(places, first, "{refused:?} at {most}");
            assert_eq!(handed, places.len(), "{refused:?} at {most}");
            if places.len() == most {
                assert_eq!(asked.last(), places.last(), "{refused:?} at {most}");
            }
        }
        assert_eq!(walked_to(&facts, 8, 0, refused).0, four[..1]);
        assert_eq!(walked_to(&facts, 8, 9, refused).0, four);
    }
    assert_eq!(walked_to(&facts, 8, 1, &[]).2, [5]);
    assert_eq!(walked_to(&facts, 8, MAX_TARGETS, &[]).2.len(), MAX_TARGETS);
    let long = reaches(&(0..20).collect::<Vec<u32>>());
    let facts = lent(&long, &[0]);
    for most in [1, 2, MAX_TARGETS] {
        let (_, handed, asked) = walked_to(&facts, 20, most, &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!((handed, asked.len()), (0, 8), "at {most}");
        let (places, handed, _) = walked_to(&facts, 20, most, &[0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(places, (7..7 + most as u32).collect::<Vec<u32>>());
        assert_eq!(handed, most, "at {most}");
    }
    let short = reaches(&[2, 0]);
    let facts = lent(&short, &[0]);
    assert_eq!(
        walked_to(&facts, 3, MAX_TARGETS, &[]),
        (vec![2, 0], 0, vec![2, 0])
    );
    assert_eq!(walked_to(&facts, 3, 2, &[2]), (vec![0], 0, vec![2, 0]));
    assert_eq!(walked_to(&facts, 3, 2, &[]), (vec![2, 0], 2, vec![2, 0]));
    assert_eq!(walked_to(&facts, 3, 1, &[]), (vec![2], 1, vec![2]));
    assert_eq!(walked_to(&facts, 3, 1, &[2]), (vec![0], 1, vec![2, 0]));
}

#[test]
fn the_bucket_directory_matches_binary_search_across_sizes_and_mutations() {
    let assert_exact = |ring: &Ring, label: &str| {
        if ring.entries.is_empty() {
            assert!(
                ring.buckets.is_empty(),
                "{label}: empty ring keeps no buckets"
            );
            assert_eq!(ring.start_of(0), 0);
            assert_eq!(ring.start_of(u64::MAX), 0);
            return;
        }
        assert_eq!(
            ring.buckets.last().copied(),
            Some(ring.entries.len() as u32),
            "{label}: sentinel equals entries.len()"
        );
        for &(p, _) in &[
            ring.entries[0],
            ring.entries[ring.entries.len() / 2],
            *ring.entries.last().expect("non-empty"),
        ] {
            for at in [p.saturating_sub(1), p, p.saturating_add(1)] {
                let expected = ring.entries.partition_point(|&(e, _)| e < at);
                assert_eq!(ring.start_of(at), expected, "{label}: at={at}");
            }
        }
        for at in [0u64, 1, u64::MAX - 1, u64::MAX] {
            let expected = ring.entries.partition_point(|&(e, _)| e < at);
            assert_eq!(ring.start_of(at), expected, "{label}: edge at={at}");
        }
        for key in 1..=256u64 {
            let at = key_position(key);
            let expected = ring.entries.partition_point(|&(e, _)| e < at);
            assert_eq!(ring.start_of(at), expected, "{label}: key={key}");
        }
    };

    assert_exact(&Ring::new(), "empty");
    let now = Instant::now();
    for &n in &[1u64, 8, 64, 512] {
        let mut ring = Ring::new();
        ring.add_many(ids(n).into_iter().map(|id| (id, key_of(id))));
        assert_exact(&ring, &format!("learn({n})"));
        assert!(ring.remove(WorkerId(1_000), now));
        assert_exact(&ring, &format!("remove({n})"));
        if n >= 8 {
            let keep: Vec<WorkerId> = ids(n).into_iter().step_by(2).collect();
            ring.retain_only(&keep, now);
            assert_exact(&ring, &format!("retain_only({n})"));
        }
    }

    let mut ring = ring_of(1);
    ring.entries = (0..16u64).map(|i| (i, 0)).collect();
    ring.rebuild_buckets();
    for at in 0..=17u64 {
        let expected = ring.entries.partition_point(|&(e, _)| e < at);
        assert_eq!(ring.start_of(at), expected, "oversized bucket at={at}");
    }
    ring.entries = vec![(10, 0), (u64::MAX, 0)];
    for at in [0u64, 10, 11, u64::MAX] {
        let expected = ring.entries.partition_point(|&(e, _)| e < at);
        assert_eq!(
            ring.start_of(at),
            expected,
            "direct entries override at={at}"
        );
    }
    for entries in [
        vec![(0, 0)],
        vec![(u64::MAX, 0)],
        vec![(10, 0), (10, 1), (u64::MAX, 0), (u64::MAX, 1)],
    ] {
        ring.entries = entries;
        ring.rebuild_buckets();
        assert_exact(&ring, "edge-and-duplicate");
    }
    let mut tied = Ring::new();
    tied.add_many(ids(MAX_SCAN as u64 + 1).into_iter().map(|id| (id, 7)));
    let b = (key_position(7) >> tied.bucket_shift) as usize;
    assert!(
        (tied.buckets[b + 1] - tied.buckets[b]) as usize > MAX_SCAN,
        "tied entries past MAX_SCAN must hit the binary-search branch"
    );
    assert_eq!(owner(&tied, 7), WorkerId(1_000));
    assert_exact(&tied, "tied-oversized-bucket");
}

#[test]
fn ordered_pool_beside_shared_pools_walks_past_draw_bound_foreign_misses() {
    let make = |range: std::ops::RangeInclusive<u32>| -> (Vec<Candidate>, Vec<u32>, Vec<u32>) {
        let rows: Vec<Candidate> = range
            .enumerate()
            .map(|(position, id)| Candidate {
                position: position as u32,
                id: WorkerId(u64::from(id)),
                key: id,
                health: Health {
                    healthy: true,
                    ..Health::default()
                },
                ..Candidate::default()
            })
            .collect();
        let n = rows.len() as u32;
        (rows, (0..n).collect(), (1..=n).collect())
    };
    let scorer = ConsistentHash::new(None);
    let (shared, rs, es) = make(1..=1024);
    for number in [1u32, 2] {
        let pool = PoolFacts {
            pool_size: shared.len() as u32,
            membership_epoch: 1,
            engines: view::Engines::new(number, &rs, &es),
            ..PoolFacts::default()
        };
        assert!(scorer.own(&keyed(1), &pool, &shared, &mut |_| true, &mut Vec::new()));
    }
    let (third, r3, e3) = make(1025..=2048);
    let pool3 = PoolFacts {
        pool_size: third.len() as u32,
        membership_epoch: 1,
        engines: view::Engines::new(3, &r3, &e3),
        ..PoolFacts::default()
    };
    let mut kept = Vec::new();
    assert!(
        scorer.own(&keyed(3292), &pool3, &third, &mut |_| true, &mut kept),
        "key 3292: healthy ordered pool must walk past DRAW_BOUND foreign MANY_POOLS misses"
    );
    {
        let ring = scorer.ring();
        let (marks, _) = ring.marks();
        assert!(
            ring.around(3292)
                .take(DRAW_BOUND as usize)
                .all(|member| marks[member as usize] == MANY_POOLS),
            "key 3292 must meet DRAW_BOUND foreign members before pool 3's first"
        );
    }
    let plain = ConsistentHash::new(None);
    let mut expected: Vec<(f32, u32)> = scored(&plain, &keyed(3292), &third)
        .into_iter()
        .enumerate()
        .filter(|&(_, s)| s > 0.0)
        .map(|(i, s)| (s, i as u32))
        .collect();
    expected.sort_by(|a, b| b.0.total_cmp(&a.0));
    let expected: Vec<u32> = expected.into_iter().map(|(_, i)| i).collect();
    assert_eq!(kept, expected);
}

fn ch_engine(spec_json: &str) -> crate::engine::Engine {
    use crate::document::spec::PolicySpec;
    let spec: PolicySpec = serde_json::from_str(spec_json).expect("valid policy spec");
    spec.validate().expect("spec validates")
}

fn preset_ch_engine() -> crate::engine::Engine {
    use crate::document::spec::PolicySpec;
    PolicySpec::preset("consistent_hashing")
        .expect("preset exists")
        .validate()
        .expect("preset validates")
}

fn target_ids(decision: &crate::engine::Decision) -> Vec<WorkerId> {
    match decision {
        crate::engine::Decision::Pick(pick) => pick.targets.iter().map(|t| t.id).collect(),
        other => panic!("expected Pick, got {other:?}"),
    }
}

#[test]
fn a_retired_worker_in_a_stale_list_is_never_returned_as_primary_or_alternate() {
    use crate::engine::{Constraints, Decision, Scratch, ShedReason};

    let engine = preset_ch_engine();
    let rows = vec![candidate(0, 0), candidate(1, 0)];
    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let req = keyed(7);

    let initial = target_ids(&engine.decide(&req, &pool, &rows, &cx, &mut scratch));
    assert_eq!(initial.len(), 2);
    let (gone, live) = (initial[0], initial[1]);

    engine.on_membership(&Membership::Removed(gone));
    let after = target_ids(&engine.decide(&req, &pool, &rows, &cx, &mut scratch));
    assert_eq!(after, vec![live], "retired worker must not be an alternate");

    // Retiring every worker in the stale list must shed rather than return a retired worker.
    engine.on_membership(&Membership::Removed(live));
    match engine.decide(&req, &pool, &rows, &cx, &mut scratch) {
        Decision::Shed(shed) => {
            assert_eq!(shed.reason, ShedReason::NoEndpoints);
            assert_eq!(shed.emptied_by, "consistent-hash");
        }
        other => panic!("expected NoEndpoints shed when all workers retired, got {other:?}"),
    }

    // Re-registering one worker makes it immediately eligible again while the other stays fenced.
    engine.on_membership(&Membership::Added(gone));
    let re_added = target_ids(&engine.decide(&req, &pool, &rows, &cx, &mut scratch));
    assert_eq!(re_added, vec![gone]);

    // Re-registering the second restores both workers with zero regression.
    engine.on_membership(&Membership::Added(live));
    let restored = target_ids(&engine.decide(&req, &pool, &rows, &cx, &mut scratch));
    assert_eq!(restored, initial);
}

#[test]
fn overload_and_all_overloaded_fallback_exclude_retired_workers() {
    use crate::engine::{Constraints, Decision, LiftedVeto, Scratch};

    // Profile without session_key_keeps_overloaded_owner so overload lift runs through vetoed::emptied.
    let no_keep = ch_engine(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"filter":["healthy","not-overloaded","not-tried"],"score":[{"consistent-hash":{"session_key_keeps_overloaded_owner":false}}],"pick":"best"}}}"#,
    );
    for (label, engine) in [("plain-ch", no_keep), ("preset-ch", preset_ch_engine())] {
        let mut rows = vec![candidate(0, 0), candidate(1, 0)];
        let pool = PoolFacts {
            pool_size: rows.len() as u32,
            generation: 1,
            ..PoolFacts::default()
        };
        let cx = Constraints::default();
        let mut scratch = Scratch::new();
        let req = keyed(11);

        let initial = target_ids(&engine.decide(&req, &pool, &rows, &cx, &mut scratch));
        let (gone, live) = (initial[0], initial[1]);
        engine.on_membership(&Membership::Removed(gone));

        // Live worker is overloaded while retired worker is idle: must drop retired and lift overload.
        for row in &mut rows {
            row.health.overloaded = row.id == live;
        }
        let decision = engine.decide(&req, &pool, &rows, &cx, &mut scratch);
        let Decision::Pick(pick) = &decision else {
            panic!("{label}: expected overload-lifted Pick, got {decision:?}");
        };
        assert_eq!(
            target_ids(&decision),
            vec![live],
            "{label}: retired idle worker must not block overload lift or be returned"
        );
        assert_eq!(
            pick.trace.lifted,
            LiftedVeto::Overload,
            "{label}: overload lift must be recorded"
        );

        // Both workers overloaded (all-overloaded fallback): must still exclude retired worker.
        for row in &mut rows {
            row.health.overloaded = true;
        }
        let decision = engine.decide(&req, &pool, &rows, &cx, &mut scratch);
        let Decision::Pick(pick) = &decision else {
            panic!("{label}: expected all-overloaded Pick, got {decision:?}");
        };
        assert_eq!(
            target_ids(&decision),
            vec![live],
            "{label}: all-overloaded fallback must exclude retired worker"
        );
        assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    }
}

#[test]
fn bounded_load_spillover_skips_retired_peers_and_keeps_live_bound() {
    use crate::engine::{Constraints, Scratch};

    let engine = ch_engine(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"filter":["healthy","not-overloaded","not-tried"],"score":[{"consistent-hash":{"bounded_load":{"factor":1.25,"abs_margin":10}}}],"pick":"best"}}}"#,
    );
    let mut rows = vec![candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let req = keyed(19);

    let initial = target_ids(&engine.decide(&req, &pool, &rows, &cx, &mut scratch));
    assert_eq!(initial.len(), 3);
    let (owner, retired, peer) = (initial[0], initial[1], initial[2]);
    engine.on_membership(&Membership::Removed(retired));

    // Owner over bound: spillover must skip the retired peer across seeds.
    for row in &mut rows {
        row.in_flight = if row.id == owner { 100 } else { 0 };
    }
    for seed in 1..=32u64 {
        let req = RequestFacts { seed, ..keyed(19) };
        let decision = engine.decide(&req, &pool, &rows, &cx, &mut scratch);
        let ids = target_ids(&decision);
        assert_eq!(ids.len(), 2, "seed {seed}: {ids:?}");
        assert!(!ids.contains(&retired), "seed {seed}: retired peer picked");
        assert!(ids.contains(&owner) && ids.contains(&peer));
        if seed == 1 {
            let trace = decision.trace();
            let top = &trace.top[..usize::from(trace.top_len)];
            assert_eq!(top.len(), 2);
            assert!(
                top.iter().all(|&(_, score)| score == 0.0),
                "over-bound scores must be zero, got {top:?}"
            );
        }
    }

    // Retired idle worker must not lower the live mean and falsely push owner past bound.
    // Live [22, 10] -> mean 16.5, bound max(20.625, 26.5) = 26.5 (22 <= 26.5, owner kept).
    // Stale [22, 0, 10] -> mean 11.0, bound max(13.75, 21.0) = 21.0 (22 > 21.0, owner passed over).
    for row in &mut rows {
        row.in_flight = if row.id == owner {
            22
        } else if row.id == peer {
            10
        } else {
            0
        };
    }
    let under_bound = engine.decide(&req, &pool, &rows, &cx, &mut scratch);
    assert_eq!(target_ids(&under_bound), vec![owner, peer]);
    let trace = under_bound.trace();
    assert_eq!(
        trace.top[0],
        (owner, 1.0),
        "owner must keep score 1.0 under live bound, got {:?}",
        &trace.top[..usize::from(trace.top_len)]
    );
}

#[test]
fn lent_ring_keyed_shortcut_and_fallback_exclude_retired_workers() {
    use crate::engine::{Constraints, PoolRows, Scratch};

    struct SliceRows<'a>(&'a [Candidate]);
    impl PoolRows for SliceRows<'_> {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn read(&self, place: u32) -> Option<Candidate> {
            self.0.get(place as usize).copied()
        }
        fn place_of(&self, id: WorkerId) -> Option<u32> {
            self.0.iter().position(|c| c.id == id).map(|i| i as u32)
        }
        fn generation(&self) -> u64 {
            1
        }
    }

    let engine = preset_ch_engine();
    let rows = addressed(2);
    let ring = reaches(&[0, 1]);
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(7),
        ring: Some(&ring),
        ring_positions: &[0],
        ..RequestFacts::default()
    };
    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();

    // Unfenced: lent-ring keyed shortcut succeeds with both live workers.
    let fast = engine
        .decide_keyed(&facts, &SliceRows(&rows), &cx)
        .expect("unfenced keyed shortcut must succeed");
    assert_eq!(target_ids(&fast), vec![rows[0].id, rows[1].id]);

    // Retire worker 0: keyed shortcut defers and full pass returns only worker 1.
    engine.on_membership(&Membership::Removed(rows[0].id));
    assert!(
        engine
            .decide_keyed(&facts, &SliceRows(&rows), &cx)
            .is_none(),
        "fenced keyed shortcut must defer to full pass"
    );
    let fallback = engine.decide(&facts, &pool, &rows, &cx, &mut scratch);
    assert_eq!(target_ids(&fallback), vec![rows[1].id]);

    // Re-admit worker 0: keyed shortcut resumes with both workers.
    engine.on_membership(&Membership::Added(rows[0].id));
    let restored = engine
        .decide_keyed(&facts, &SliceRows(&rows), &cx)
        .expect("re-admitted keyed shortcut must succeed");
    assert_eq!(target_ids(&restored), vec![rows[0].id, rows[1].id]);
}

#[test]
fn keyed_session_pin_shortcut_skips_retired_pinned_owner() {
    use crate::engine::{Constraints, PoolRows, Scratch};

    struct SliceRows<'a>(&'a [Candidate]);
    impl PoolRows for SliceRows<'_> {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn read(&self, place: u32) -> Option<Candidate> {
            self.0.get(place as usize).copied()
        }
        fn place_of(&self, id: WorkerId) -> Option<u32> {
            self.0.iter().position(|c| c.id == id).map(|i| i as u32)
        }
        fn generation(&self) -> u64 {
            1
        }
    }

    let engine = ch_engine(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-session-id"],"routing_key":{"sources":[{"header":"x-session-id"}]}},"profiles":{"p":{"filter":["healthy","not-overloaded"],"score":["consistent-hash"],"pick":"best"}},"sessions":{"sticky":{"ttl_s":60}},"bindings":[{"match":{"model":"*"},"profile":"p","sessions":"sticky"}]}"#,
    );
    let rows = vec![candidate(0, 0), candidate(1, 0)];
    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let req = RequestFacts {
        now_micros: 1_000,
        ..keyed(23)
    };

    let pinned = target_ids(&engine.decide(&req, &pool, &rows, &cx, &mut scratch))[0];
    let live = rows.iter().find(|r| r.id != pinned).expect("live peer").id;
    let fast = engine
        .decide_keyed(&req, &SliceRows(&rows), &cx)
        .expect("unfenced pin shortcut succeeds");
    assert_eq!(target_ids(&fast), vec![pinned]);

    engine.on_membership(&Membership::Removed(pinned));
    assert!(
        engine.decide_keyed(&req, &SliceRows(&rows), &cx).is_none(),
        "fenced pin shortcut must not return retired worker"
    );
    let after = target_ids(&engine.decide(&req, &pool, &rows, &cx, &mut scratch));
    assert_eq!(after, vec![live]);
}

#[test]
fn sessions_rule_without_healthy_filter_drops_retired_pinned_worker() {
    use crate::engine::{Constraints, Scratch};

    // The profile lists no `healthy` filter: the sessions rule then checks health ahead of it.
    let engine = ch_engine(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-session-id"],"routing_key":{"sources":[{"header":"x-session-id"}]}},"profiles":{"p":{"filter":["not-overloaded"],"score":["consistent-hash"],"pick":"best"}},"sessions":{"sticky":{"ttl_s":60}},"bindings":[{"match":{"model":"*"},"profile":"p","sessions":"sticky"}]}"#,
    );
    let rows = vec![candidate(0, 0), candidate(1, 0)];
    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let req = RequestFacts {
        now_micros: 1_000,
        ..keyed(23)
    };

    let retired = target_ids(&engine.decide(&req, &pool, &rows, &cx, &mut scratch))[0];
    let live = rows.iter().find(|r| r.id != retired).expect("live peer").id;

    engine.on_membership(&Membership::Removed(retired));
    let after = target_ids(&engine.decide(&req, &pool, &rows, &cx, &mut scratch));
    assert_eq!(
        after,
        vec![live],
        "the session pinned to retired {retired:?} must move to live {live:?}"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_kept_profile_still_fences_a_retired_worker_across_reload() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{Constraints, Scratch},
    };

    let mut doc1 = PolicySpec::preset("consistent_hashing").expect("preset exists");
    doc1.generation = 1;
    let spec1 = AppliedSpec::validate(&doc1).expect("gen 1 validates");
    let rows = vec![candidate(0, 0), candidate(1, 0)];
    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let req = keyed(31);

    let initial = target_ids(&spec1.engine().decide(&req, &pool, &rows, &cx, &mut scratch));
    let (gone, live) = (initial[0], initial[1]);
    spec1.engine().on_membership(&Membership::Removed(gone));

    let mut doc2 = PolicySpec::preset("consistent_hashing").expect("preset exists");
    doc2.generation = 2;
    let mut spec2 = AppliedSpec::validate(&doc2).expect("gen 2 validates");
    spec2.keep_from(&spec1);

    let after = target_ids(&spec2.engine().decide(&req, &pool, &rows, &cx, &mut scratch));
    assert_eq!(after, vec![live]);
}

#[test]
fn lent_ring_snapshot_shortcut_and_fallback_exclude_retired_workers() {
    use crate::engine::{Constraints, PoolRows, Scratch};

    struct SliceRows<'a>(&'a [Candidate]);
    impl PoolRows for SliceRows<'_> {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn read(&self, place: u32) -> Option<Candidate> {
            self.0.get(place as usize).copied()
        }
        fn place_of(&self, id: WorkerId) -> Option<u32> {
            self.0.iter().position(|c| c.id == id).map(|i| i as u32)
        }
        fn generation(&self) -> u64 {
            1
        }
    }

    let engine = preset_ch_engine();
    let rows = addressed(2);
    let ring = reaches(&[0, 1]);
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(7),
        ring: Some(&ring),
        ring_positions: &[0],
        ..RequestFacts::default()
    };
    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();

    engine.on_membership(&Membership::Snapshot(&[rows[0].id, rows[1].id]));
    let fast = engine
        .decide_keyed(&facts, &SliceRows(&rows), &cx)
        .expect("initial snapshot must leave keyed shortcut open");
    assert_eq!(target_ids(&fast), vec![rows[0].id, rows[1].id]);

    engine.on_membership(&Membership::Snapshot(&[rows[1].id]));
    assert!(
        engine
            .decide_keyed(&facts, &SliceRows(&rows), &cx)
            .is_none(),
        "snapshot departure must defer lent-ring keyed shortcut"
    );
    let fallback = engine.decide(&facts, &pool, &rows, &cx, &mut scratch);
    assert_eq!(target_ids(&fallback), vec![rows[1].id]);

    engine.on_membership(&Membership::Snapshot(&[rows[0].id, rows[1].id]));
    let restored = engine
        .decide_keyed(&facts, &SliceRows(&rows), &cx)
        .expect("snapshot re-admit must restore keyed shortcut");
    assert_eq!(target_ids(&restored), vec![rows[0].id, rows[1].id]);
}

#[test]
fn pair_fallback_does_not_wait_on_retired_prefill() {
    use crate::{
        document::spec::PolicySpec,
        engine::{framework::PairPools, view::Role, Constraints, Decision, Scratch, ShedReason},
    };

    let mut spec =
        PolicySpec::pair_presets("consistent_hashing", "consistent_hashing").expect("pair presets");
    spec.profiles
        .get_mut("prefill")
        .expect("prefill")
        .filter
        .push("has-capacity".into());
    let engine = spec.validate().expect("pair spec validates");

    let prefills = [Candidate {
        pair_class: 1,
        has_capacity: true,
        key: 1_000,
        ..Candidate::ready(0, WorkerId(1_000), Role::Prefill)
    }];
    let decodes = [Candidate {
        pair_class: 1,
        key: 2_000,
        ..Candidate::ready(0, WorkerId(2_000), Role::Decode)
    }];
    let pool = PoolFacts {
        pool_size: 1,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let req = keyed(41);

    let init = engine.decide_pair(
        &req,
        &pool,
        PairPools::of(&prefills, &decodes),
        &cx,
        &cx,
        &mut scratch,
    );
    assert!(init.pick().is_some(), "initial pair picks: {init:?}");

    engine.on_membership(&Membership::Removed(prefills[0].id));
    let idle_wait = engine.decide_pair(
        &req,
        &pool,
        PairPools::of(&prefills, &decodes),
        &cx,
        &cx,
        &mut scratch,
    );
    match idle_wait {
        Decision::Shed(shed) => {
            assert_eq!(shed.reason, ShedReason::NoEndpoints);
            assert_eq!(shed.emptied_by, "consistent-hash");
        }
        other => panic!("retired idle prefill must shed NoEndpoints, got {other:?}"),
    }
}

#[test]
fn pair_overload_lift_excludes_retired_prefill_and_decode() {
    use crate::{
        document::spec::PolicySpec,
        engine::{
            framework::PairPools, view::Role, Constraints, Decision, LiftedVeto, Scratch,
            ShedReason,
        },
    };

    let spec =
        PolicySpec::pair_presets("consistent_hashing", "consistent_hashing").expect("pair presets");
    let engine = spec.validate().expect("pair spec validates");

    let mut prefills = vec![Candidate {
        pair_class: 1,
        has_capacity: true,
        key: 1_000,
        ..Candidate::ready(0, WorkerId(1_000), Role::Prefill)
    }];
    let mut decodes = vec![
        Candidate {
            pair_class: 1,
            key: 2_000,
            ..Candidate::ready(0, WorkerId(2_000), Role::Decode)
        },
        Candidate {
            pair_class: 1,
            key: 2_001,
            ..Candidate::ready(1, WorkerId(2_001), Role::Decode)
        },
    ];
    let pool = PoolFacts {
        pool_size: 1,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let req = keyed(41);

    let init = engine.decide_pair(
        &req,
        &pool,
        PairPools::of(&prefills, &decodes),
        &cx,
        &cx,
        &mut scratch,
    );
    assert!(init.pick().is_some(), "initial pair picks: {init:?}");

    // Case 1: sole prefill retired and overloaded must not be selected when overload lifts.
    engine.on_membership(&Membership::Removed(prefills[0].id));
    prefills[0].health.overloaded = true;
    decodes[0].health.overloaded = true;
    decodes[1].health.overloaded = true;
    let over_prefill = engine.decide_pair(
        &req,
        &pool,
        PairPools::of(&prefills, &decodes),
        &cx,
        &cx,
        &mut scratch,
    );

    // Case 2: prefill live & overloaded, decode has one idle retired and one overloaded live.
    engine.on_membership(&Membership::Added(prefills[0].id));
    let retired_decode = decodes[0].id;
    let live_decode = decodes[1].id;
    engine.on_membership(&Membership::Removed(retired_decode));
    decodes[0].health.overloaded = false;
    decodes[1].health.overloaded = true;
    let decode_lift = engine.decide_pair(
        &req,
        &pool,
        PairPools::of(&prefills, &decodes),
        &cx,
        &cx,
        &mut scratch,
    );

    assert!(
        matches!(
            over_prefill,
            Decision::Shed(s) if s.reason == ShedReason::NoEndpoints
        ),
        "retired overloaded prefill must not be picked on lift, got {over_prefill:?}; decode_lift={decode_lift:?}"
    );
    let pick = decode_lift
        .pick()
        .expect("pair default must lift overload onto live decode");
    let first = pick.targets.first().expect("paired target");
    assert_eq!(first.id, prefills[0].id);
    assert_eq!(
        first.pair.expect("decode partner").decode_id,
        live_decode,
        "retired idle decode must not be chosen over overloaded live decode"
    );
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
}

#[test]
fn pair_overload_lift_skips_prefills_whose_only_partner_is_a_retired_decode() {
    use crate::{
        document::spec::PolicySpec,
        engine::{framework::PairPools, view::Role, Constraints, Decision, LiftedVeto, Scratch},
    };

    let spec = PolicySpec::pair_presets("passthrough", "consistent_hashing").expect("pair presets");
    let engine = spec.validate().expect("pair spec validates");

    // The prefill side hands out its first `MAX_TARGETS` rows: each pairs with the retiring decode
    // and no other, and only the row behind them pairs with the live decode.
    let ahead = MAX_TARGETS as u32;
    let prefills: Vec<Candidate> = (0..=ahead)
        .map(|at| Candidate {
            pair_class: if at < ahead { 1 } else { 2 },
            ..Candidate::ready(at, WorkerId(1_000 + u64::from(at)), Role::Prefill)
        })
        .collect();
    let mut decodes = [
        Candidate {
            pair_class: 1,
            key: 2_000,
            ..Candidate::ready(0, WorkerId(2_000), Role::Decode)
        },
        Candidate {
            pair_class: 2,
            key: 2_001,
            ..Candidate::ready(1, WorkerId(2_001), Role::Decode)
        },
    ];
    let (retired, live) = (decodes[0].id, decodes[1].id);
    let pool = PoolFacts {
        pool_size: prefills.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let req = keyed(59);
    let pair_of = |decision: &Decision| {
        let first = decision.pick().and_then(|pick| pick.targets.first());
        first.map(|target| (target.id, target.pair.map(|pair| pair.decode_id)))
    };

    let init = engine.decide_pair(
        &req,
        &pool,
        PairPools::of(&prefills, &decodes),
        &cx,
        &cx,
        &mut scratch,
    );
    assert_eq!(pair_of(&init), Some((prefills[0].id, Some(retired))));

    engine.on_membership(&Membership::Removed(retired));
    decodes[1].health.overloaded = true;
    let lifted = engine.decide_pair(
        &req,
        &pool,
        PairPools::of(&prefills, &decodes),
        &cx,
        &cx,
        &mut scratch,
    );
    assert_eq!(
        pair_of(&lifted),
        Some((prefills[MAX_TARGETS].id, Some(live))),
        "retired decode {retired:?} must open no prefill ahead of live decode {live:?}: {lifted:?}"
    );
    assert_eq!(lifted.trace().lifted, LiftedVeto::Overload);
}

#[cfg(feature = "in-process")]
#[test]
fn pair_kept_turn_retry_excludes_retired_decode() {
    use crate::{
        document::spec::PolicySpec,
        engine::{
            framework::{DecodeTurn, Lent, PairPools},
            view::Role,
            Constraints, Scratch,
        },
    };

    let mut spec =
        PolicySpec::pair_presets("consistent_hashing", "consistent_hashing").expect("pair presets");
    let decode = spec.profiles.get_mut("decode").expect("decode");
    decode.score = vec!["consistent-hash".into()];
    decode.pick = "round-robin".into();
    let engine = spec.validate().expect("pair spec validates");

    let prefills = [Candidate {
        pair_class: 1,
        key: 1_000,
        ..Candidate::ready(0, WorkerId(1_000), Role::Prefill)
    }];
    let decodes = [
        Candidate {
            pair_class: 1,
            key: 2_000,
            ..Candidate::ready(0, WorkerId(2_000), Role::Decode)
        },
        Candidate {
            pair_class: 1,
            key: 2_001,
            ..Candidate::ready(1, WorkerId(2_001), Role::Decode)
        },
    ];
    let pool = PoolFacts {
        pool_size: 1,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let req = keyed(43);
    let mut scratch = Scratch::new();
    let pools = PairPools::of(&prefills, &decodes);

    let init = engine.decide_pair(&req, &pool, pools, &cx, &cx, &mut scratch);
    let first_pair = init
        .pick()
        .expect("initial pick")
        .targets
        .first()
        .expect("target")
        .pair
        .expect("decode");
    let origin = scratch.decode_turn().expect("decode turn recorded");
    let retired = first_pair.decode_id;
    let live = decodes
        .iter()
        .find(|d| d.id != retired)
        .expect("live decode")
        .id;

    engine.on_membership(&Membership::Removed(retired));
    let missed = [WorkerId(9_999)];
    let again = Constraints {
        excluded: &missed,
        ..cx
    };
    let _lent = Lent::of(
        Some(DecodeTurn {
            place: first_pair.decode_position,
            profile: origin.profile,
            partners_id: 1,
        }),
        &missed,
    );
    let retry = engine.decide_pair(&req, &pool, pools, &again, &again, &mut scratch);
    let picked = retry
        .pick()
        .expect("retry picks live decode")
        .targets
        .first()
        .expect("target")
        .pair
        .expect("decode")
        .decode_id;
    assert_eq!(
        picked, live,
        "kept-turn retry must not return retired decode"
    );
}

#[test]
fn pair_preferred_decode_skips_retired_partner_on_initial_and_retry() {
    use crate::{
        document::spec::PolicySpec,
        engine::{
            framework::{FirstPartners, PairPools, PairTable},
            view::Role,
            Constraints, Scratch,
        },
    };

    let spec =
        PolicySpec::pair_presets("consistent_hashing", "consistent_hashing").expect("pair presets");
    let engine = spec.validate().expect("pair spec validates");

    let prefills = [Candidate {
        pair_class: 1,
        key: 1_000,
        ..Candidate::ready(0, WorkerId(1_000), Role::Prefill)
    }];
    let decodes = [
        Candidate {
            pair_class: 1,
            key: 2_000,
            ..Candidate::ready(0, WorkerId(2_000), Role::Decode)
        },
        Candidate {
            pair_class: 2,
            key: 2_001,
            ..Candidate::ready(1, WorkerId(2_001), Role::Decode)
        },
    ];
    let ends = [2];
    let table_classes = [1, 2];
    let first_ends = [1];
    let first_classes = [1];
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        table: PairTable::new(&ends, &table_classes),
        first: FirstPartners::new(&first_ends, &first_classes),
        ..PairPools::default()
    };
    let pool = PoolFacts {
        pool_size: 1,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let req = keyed(53);
    let mut scratch = Scratch::new();

    // Unfenced: preferred class-1 decode is chosen.
    let before = engine.decide_pair(&req, &pool, pools, &cx, &cx, &mut scratch);
    let chosen = before
        .pick()
        .expect("initial pick")
        .targets
        .first()
        .expect("target")
        .pair
        .expect("decode")
        .decode_id;
    assert_eq!(chosen, decodes[0].id);

    // Retire the sole preferred decode: both initial pair and decode retry fall back to class 2.
    engine.on_membership(&Membership::Removed(decodes[0].id));
    let initial = engine.decide_pair(&req, &pool, pools, &cx, &cx, &mut scratch);
    let retry = engine.decide_decode(
        &req,
        &pool,
        pools,
        (prefills[0].id, prefills[0].position),
        None,
        &cx,
        &mut scratch,
    );
    let decode_of = |d: &crate::engine::Decision| {
        d.pick()
            .and_then(|p| p.targets.first())
            .and_then(|t| t.pair)
            .map(|p| p.decode_id)
    };
    assert_eq!(
        (decode_of(&initial), decode_of(&retry)),
        (Some(decodes[1].id), Some(decodes[1].id)),
        "initial={initial:?}, retry={retry:?}"
    );
}

#[test]
fn multi_profile_consistent_hash_fences_only_the_affected_profile() {
    use crate::engine::{view::Role, Constraints, Scratch};

    let engine = ch_engine(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"a":{"filter":["healthy","not-overloaded"],"score":["consistent-hash"],"pick":"best"},"b":{"filter":["healthy","not-overloaded"],"score":["consistent-hash"],"pick":"best"},"c":{"filter":["healthy","not-overloaded"],"score":[],"pick":"round-robin"}},"bindings":[{"match":{"model":"ma"},"profile":"a"},{"match":{"model":"mb"},"profile":"b"},{"match":{"model":"mc"},"profile":"c"}]}"#,
    );
    let idx = |name: &str| {
        engine
            .profiles()
            .iter()
            .position(|p| p.name == name)
            .expect("profile exists") as u16
    };
    let (pa, pb, pc) = (idx("a"), idx("b"), idx("c"));
    let row = |pos, id: u64| Candidate {
        key: id as u32,
        ..Candidate::ready(pos, WorkerId(id), Role::Single)
    };
    let rows_a = [row(0, 1_000), row(1, 1_001)];
    let rows_b = [row(0, 2_000), row(1, 2_001)];
    let pool = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let req_a = RequestFacts {
        model: "ma",
        ..keyed(7)
    };
    let req_b = RequestFacts {
        model: "mb",
        ..keyed(7)
    };

    assert_eq!(
        target_ids(&engine.decide(&req_a, &pool, &rows_a, &cx, &mut scratch)).len(),
        2
    );
    assert_eq!(
        target_ids(&engine.decide(&req_b, &pool, &rows_b, &cx, &mut scratch)).len(),
        2
    );
    assert!(!engine.has_retired(pa));
    assert!(!engine.has_retired(pb));
    assert!(!engine.has_retired(pc));

    // Retiring a worker from pool A must fence only profile A, leaving pool B and C unfenced.
    engine.on_membership(&Membership::Removed(rows_a[0].id));
    assert!(engine.has_retired(pa));
    assert!(
        !engine.has_retired(pb),
        "unrelated pool B must not be fenced by pool A's retirement"
    );
    assert!(!engine.has_retired(pc));
    assert_eq!(
        target_ids(&engine.decide(&req_a, &pool, &rows_a, &cx, &mut scratch)),
        vec![rows_a[1].id]
    );
    assert_eq!(
        target_ids(&engine.decide(&req_b, &pool, &rows_b, &cx, &mut scratch)).len(),
        2
    );
}
