use std::sync::atomic::{self, AtomicU32};

pub(crate) use super::lent_ring::tests::InOrder;
use super::*;
use crate::{
    document::spec::{AppliedSpec, Assignment, PolicySpec},
    engine::{
        decision::{Decision, LiftedVeto},
        framework::PoolRows,
        view,
        view::{fold_block, Constraints, Health, Identity},
        Engine, Scratch,
    },
    stages::retired_workers::{RetiredWorkers, RETIRED_WORKER_TTL},
    tracking::{
        lease::{Lease, Side},
        prefix_predictor,
    },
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

fn preset_applied(name: &str) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a preset of this build");
    document.generation = 1;
    AppliedSpec::validate(&document).expect("the preset validates")
}

fn target_ids(decision: &Decision) -> Vec<WorkerId> {
    decision
        .pick()
        .map(|pick| pick.targets.iter().map(|t| t.id).collect())
        .unwrap_or_default()
}

fn decide_pool(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    rows: &[Candidate],
    engines: view::Engines<'_>,
    epoch: u64,
) -> Decision {
    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        membership_epoch: epoch,
        engines,
        ..PoolFacts::default()
    };
    engine.decide(
        facts,
        &pool,
        rows,
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

struct SliceRows<'a>(&'a [Candidate]);

impl PoolRows for SliceRows<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn read(&self, place: u32) -> Option<Candidate> {
        self.0.get(place as usize).copied()
    }

    fn place_of(&self, id: WorkerId) -> Option<u32> {
        self.0
            .iter()
            .position(|row| row.id == id)
            .map(|at| at as u32)
    }

    fn generation(&self) -> u64 {
        1
    }
}

#[test]
fn a_retired_worker_in_a_stale_list_is_never_returned_as_primary_or_alternate() {
    let applied = preset_applied("consistent_hashing");
    let engine = applied.engine();
    let rows: Vec<Candidate> = (0..2).map(|i| candidate(i, 0)).collect();
    let initial = decide_pool(engine, &keyed(7), &rows, view::Engines::default(), 1);
    let initial_ids = target_ids(&initial);
    assert_eq!(initial_ids.len(), 2);
    let retired = initial_ids[0];
    let live = initial_ids[1];

    engine.on_membership(&Membership::Removed(retired));
    for key in 1..=32u64 {
        let decision = decide_pool(engine, &keyed(key), &rows, view::Engines::default(), 1);
        assert_eq!(
            target_ids(&decision),
            [live],
            "key {key}: retired {retired:?} must not appear as primary or alternate"
        );
    }

    let mut overloaded = rows.clone();
    let live_at = overloaded
        .iter()
        .position(|row| row.id == live)
        .expect("live worker");
    overloaded[live_at].health.overloaded = true;
    let keyless = RequestFacts {
        model: "m",
        seed: 3,
        ..RequestFacts::default()
    };
    let steered = decide_pool(engine, &keyless, &overloaded, view::Engines::default(), 1);
    let pick = steered.pick().expect("live worker survives overload lift");
    assert_eq!(target_ids(&steered), [live]);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    let keyed_over = decide_pool(engine, &keyed(7), &overloaded, view::Engines::default(), 1);
    let keyed_pick = keyed_over.pick().expect("keyed request picks live worker");
    assert_eq!(target_ids(&keyed_over), [live]);
    assert_eq!(keyed_pick.trace.lifted, LiftedVeto::Overload);

    engine.on_membership(&Membership::Removed(live));
    for slice in [&rows[..], &rows[..1]] {
        let shed = decide_pool(engine, &keyed(7), slice, view::Engines::default(), 1);
        assert!(
            shed.pick().is_none(),
            "all-retired stale list must shed, got {:?}",
            target_ids(&shed)
        );
    }

    engine.on_membership(&Membership::Added(retired));
    engine.on_membership(&Membership::Added(live));
    let restored = decide_pool(engine, &keyed(7), &rows, view::Engines::default(), 1);
    assert_eq!(target_ids(&restored), initial_ids);

    engine.on_membership(&Membership::Snapshot(&[live]));
    let after_snapshot = decide_pool(engine, &keyed(7), &rows, view::Engines::default(), 1);
    assert_eq!(target_ids(&after_snapshot), [live]);

    engine.on_membership(&Membership::Added(retired));
    engine.on_membership(&Membership::Replaced {
        old: retired,
        new: WorkerId(9_999),
    });
    let after_replace = decide_pool(engine, &keyed(7), &rows, view::Engines::default(), 1);
    assert_eq!(target_ids(&after_replace), [live]);

    let prefixed = preset_applied("prefix_hash");
    let hashes = [11u64, 22, 33, 44];
    let before = decide_pool(
        prefixed.engine(),
        &hashed(&hashes),
        &rows,
        view::Engines::default(),
        1,
    );
    let prefix_retired = target_ids(&before)[0];
    let prefix_live = target_ids(&before)[1];
    prefixed
        .engine()
        .on_membership(&Membership::Removed(prefix_retired));
    let after_prefix = decide_pool(
        prefixed.engine(),
        &hashed(&hashes),
        &rows,
        view::Engines::default(),
        1,
    );
    assert_eq!(target_ids(&after_prefix), [prefix_live]);
}

#[test]
fn a_retired_worker_is_excluded_across_pool_scoped_and_shared_ring_paths() {
    let applied = preset_applied("consistent_hashing");
    let engine = applied.engine();
    let pool_a: Vec<Candidate> = (0..2).map(|i| candidate(i, 0)).collect();
    let pool_b: Vec<Candidate> = (0..2)
        .map(|i| Candidate {
            position: i,
            id: WorkerId(2_000 + u64::from(i)),
            key: 2_000 + i,
            ..candidate(i, 0)
        })
        .collect();
    let places = [0u32, 1];
    let ends = [1u32, 2];
    let eng_a = view::Engines::new(0, &places, &ends);
    let eng_b = view::Engines::new(1, &places, &ends);
    let eng_c = view::Engines::new(2, &places, &ends);

    let owner_a = target_ids(&decide_pool(engine, &keyed(11), &pool_a, eng_a, 1))[0];
    let live_a = pool_a
        .iter()
        .find(|row| row.id != owner_a)
        .expect("live in pool A")
        .id;
    let owner_row = pool_a
        .iter()
        .copied()
        .find(|row| row.id == owner_a)
        .expect("owner in pool A");
    let overlap_c = vec![
        Candidate {
            position: 0,
            ..owner_row
        },
        Candidate {
            position: 1,
            id: WorkerId(3_000),
            key: 3_000,
            ..candidate(1, 0)
        },
    ];
    let _ = decide_pool(engine, &keyed(11), &pool_b, eng_b, 1);
    let _ = decide_pool(engine, &keyed(11), &overlap_c, eng_c, 1);

    engine.on_membership(&Membership::Removed(owner_a));

    for key in 1..=32u64 {
        let scoped = decide_pool(engine, &keyed(key), &pool_a, eng_a, 1);
        let fallback = decide_pool(engine, &keyed(key), &pool_a, view::Engines::default(), 1);
        assert_eq!(target_ids(&scoped), [live_a], "pool-scoped key {key}");
        assert_eq!(target_ids(&fallback), [live_a], "fallback key {key}");

        let disjoint = decide_pool(engine, &keyed(key), &pool_b, eng_b, 1);
        let disjoint_ids = target_ids(&disjoint);
        assert_eq!(disjoint_ids.len(), 2, "pool B key {key}");
        assert!(disjoint_ids
            .iter()
            .all(|id| pool_b.iter().any(|row| row.id == *id)));
    }

    let shared = decide_pool(engine, &keyed(11), &overlap_c, eng_c, 1);
    assert_eq!(target_ids(&shared), [overlap_c[1].id]);
    let three: Vec<Candidate> = (0..3).map(|i| candidate(i, 0)).collect();
    let (p3, e3) = ([0u32, 1, 2], [1u32, 2, 3]);
    let eng3 = view::Engines::new(3, &p3, &e3);
    let scoped3 = decide_pool(engine, &keyed(19), &three, eng3, 2);
    let fallback3 = decide_pool(engine, &keyed(19), &three, view::Engines::default(), 2);
    let ids3 = target_ids(&scoped3);
    assert_eq!(ids3, target_ids(&fallback3));
    assert_eq!(ids3.len(), 2);
    assert!(!ids3.contains(&owner_a));
}

#[test]
fn a_retired_worker_is_excluded_on_lent_ring_and_keyed_paths() {
    let applied = preset_applied("consistent_hashing");
    let engine = applied.engine();
    let rows = addressed(2);
    let full_ring = reaches(&[0, 1]);
    let shrunk_ring = reaches(&[1]);
    let empty_ring = reaches(&[]);
    let retired = rows[0].id;
    let live = rows[1].id;

    engine.on_membership(&Membership::Removed(retired));
    let slice = SliceRows(&rows);
    for ring in [&full_ring, &shrunk_ring, &empty_ring] {
        for pos in [0u64, 1, 7] {
            let at = [pos];
            let facts = lent(ring, &at);
            if let Some(keyed_decision) =
                engine.decide_keyed(&facts, &slice, &Constraints::default())
            {
                assert_eq!(target_ids(&keyed_decision), [live]);
            }
            let decision = decide_pool(engine, &facts, &rows, view::Engines::default(), 1);
            assert_eq!(
                target_ids(&decision),
                [live],
                "{ring:?} at {pos}: retired {retired:?} must not be returned"
            );
        }
    }
}

#[test]
fn retired_fence_live_entries_and_lock_free_expiry_clear_after_ttl() {
    let t0 = Instant::now();
    let view = RetiredFence::default();
    assert!(!view.is_active());
    view.edit(true, |w| {
        w.retire(WorkerId(1), t0);
        w.retire(WorkerId(2), t0 + RETIRED_WORKER_TTL / 2);
    });
    view.edit(false, |w| w.expire(t0 + RETIRED_WORKER_TTL));
    assert!(view.is_active());
    let live = view.load_live().expect("newer entry live");
    assert!(!live.contains(WorkerId(1)));
    assert!(live.contains(WorkerId(2)));
    view.edit(false, |w| w.admit(WorkerId(2)));
    assert!(!view.is_active());

    let scorer = ConsistentHash::new(None);
    assert!(Arc::ptr_eq(&scorer.fence, &scorer.ring().fence));
    let rows: Vec<Candidate> = (0..2).map(|i| candidate(i, 0)).collect();
    scorer.on_membership(&Membership::Removed(rows[0].id));
    assert!(scorer.fence.is_active());
    let live = scorer.fence.load_live().expect("active fence");
    assert!(live.contains(rows[0].id));
    assert!(!live.contains(rows[1].id));

    let expired = Instant::now().checked_sub(RETIRED_WORKER_TTL * 2);
    if let Some(past) = expired {
        let fresh = RetiredFence::default();
        fresh.edit(true, |w| w.retire(rows[0].id, past));
        assert!(fresh.is_active());
        assert!(fresh.load_live().is_none());
        assert!(!fresh.is_active());
    }
}

#[test]
fn retired_fence_renewal_across_expiry_never_drops_continuously_retired_worker() {
    use std::{cell::Cell, time::Duration};

    let t0 = Instant::now();
    let w = WorkerId(42);

    // Case 1: renewal arrives between snapshot load and expiry CAS at the original deadline.
    let fence = RetiredFence::default();
    fence.edit(true, |r| r.retire(w, t0));
    let renewed = Cell::new(false);
    let live = fence
        .load_live_with(
            || {
                if !renewed.replace(true) {
                    fence.edit(true, |r| r.retire(w, t0 + RETIRED_WORKER_TTL / 2));
                }
            },
            || t0 + RETIRED_WORKER_TTL,
        )
        .expect("renewed fence must not return None when generation changes");
    assert!(renewed.get());
    assert!(
        live.contains(w),
        "continuously retired worker must remain fenced across renewal"
    );

    // Case 2: clock is sampled before snapshot load, so time advancing after load cannot drop W.
    let fence2 = RetiredFence::default();
    fence2.edit(true, |r| r.retire(w, t0));
    let clock_now = Cell::new(t0 + RETIRED_WORKER_TTL - Duration::from_millis(1));
    let stepped = Cell::new(false);
    let live2 = fence2
        .load_live_with(
            || {
                if !stepped.replace(true) {
                    fence2.edit(true, |r| r.retire(w, t0 + RETIRED_WORKER_TTL / 2));
                    clock_now.set(t0 + RETIRED_WORKER_TTL + Duration::from_secs(1));
                }
            },
            || clock_now.get(),
        )
        .expect("clock sampled before load keeps original snapshot live");
    assert!(stepped.get());
    assert!(live2.contains(w));
}

#[cfg(feature = "in-process")]
#[test]
fn a_kept_profile_still_fences_a_retired_worker() {
    let standing = preset_applied("consistent_hashing");
    let mut next = preset_applied("consistent_hashing");
    next.keep_from(&standing);
    let rows: Vec<Candidate> = (0..2).map(|i| candidate(i, 0)).collect();
    let none = view::Engines::default();
    let ids = target_ids(&decide_pool(next.engine(), &keyed(7), &rows, none, 1));
    standing
        .engine()
        .on_membership(&Membership::Removed(ids[0]));
    let after = decide_pool(next.engine(), &keyed(7), &rows, none, 1);
    assert_eq!(target_ids(&after), [ids[1]]);
}

#[test]
fn disjoint_pool_keeps_lent_ring_shortcut_while_another_worker_is_retired() {
    let applied = preset_applied("consistent_hashing");
    let engine = applied.engine();
    let pool_a = addressed(2);
    let pool_b: Vec<Candidate> = (2..4)
        .map(|i| Candidate {
            position: i - 2,
            id: WorkerId::from_address(&format!("w{i}")),
            key: 100 + i,
            ..candidate(i - 2, 0)
        })
        .collect();
    let ring_a = reaches(&[0, 1]);
    let ring_b = reaches(&[2, 3]);
    let retired_a = pool_a[0].id;
    let live_a = pool_a[1].id;
    engine.on_membership(&Membership::Removed(retired_a));

    let at = [0u64];
    let disjoint_keyed = engine
        .decide_keyed(
            &lent(&ring_b, &at),
            &SliceRows(&pool_b),
            &Constraints::default(),
        )
        .expect("disjoint pool keeps lent-ring shortcut while another worker is retired");
    assert_eq!(target_ids(&disjoint_keyed), [pool_b[0].id, pool_b[1].id]);

    let affected_keyed = engine
        .decide_keyed(
            &lent(&ring_a, &at),
            &SliceRows(&pool_a),
            &Constraints::default(),
        )
        .expect("stale lent ring skips retired member in O(1) without falling back");
    assert_eq!(target_ids(&affected_keyed), [live_a]);

    let mut over_a = pool_a.clone();
    over_a[1].health.overloaded = true;
    let shrunk_a = reaches(&[1]);
    let first_only = engine.decide_keyed_among(
        &lent(&shrunk_a, &at),
        &SliceRows(&over_a),
        &Constraints::default(),
        true,
        || true,
    );
    assert!(
        first_only.is_none(),
        "retired neighbor must not clear overload-lift defer on first_alone walk"
    );
}

#[test]
fn keyed_session_shortcut_excludes_retired_pinned_owner() {
    let mut document = PolicySpec::preset("consistent_hashing").expect("consistent_hashing");
    document.generation = 1;
    let manual = PolicySpec::preset("manual").expect("manual");
    let mut rule = manual.rule(0).cloned().expect("manual session rule");
    rule.assignment = Assignment::Delegate;
    document.set_rule(0, Some(rule));
    let applied = AppliedSpec::validate(&document).expect("ruled ring validates");
    let engine = applied.engine();

    let rows: Vec<Candidate> = (0..2).map(|i| candidate(i, 0)).collect();
    let pool_b: Vec<Candidate> = (0..2)
        .map(|i| Candidate {
            position: i,
            id: WorkerId(5_000 + u64::from(i)),
            key: 5_000 + i,
            ..candidate(i, 0)
        })
        .collect();
    let cx = Constraints::default();
    let key_a = RequestFacts {
        now_micros: 10,
        ..keyed(7)
    };
    let placed_a = decide_pool(engine, &key_a, &rows, view::Engines::default(), 1);
    let pick_a = placed_a.pick().expect("initial pick");
    let retired = pick_a.targets.as_slice()[0].id;
    let live = rows.iter().find(|r| r.id != retired).expect("live").id;
    engine.on_dispatched(
        &Lease {
            session: key_a.session(),
            session_verdict: pick_a.session_verdict,
            issued_micros: 10,
            ..Lease::default()
        },
        &pick_a.targets.as_slice()[0],
        Side::Single,
        0,
    );
    let held_before = engine.sessions().held(key_a.session()).expect("pin held");

    let key_b = RequestFacts {
        now_micros: 10,
        ..keyed(99)
    };
    let placed_b = decide_pool(engine, &key_b, &pool_b, view::Engines::default(), 1);
    let pick_b = placed_b.pick().expect("pool b pick");
    let owner_b = pick_b.targets.as_slice()[0].id;
    engine.on_dispatched(
        &Lease {
            session: key_b.session(),
            session_verdict: pick_b.session_verdict,
            issued_micros: 10,
            ..Lease::default()
        },
        &pick_b.targets.as_slice()[0],
        Side::Single,
        0,
    );

    engine.on_membership(&Membership::Removed(retired));

    let later_a = RequestFacts {
        now_micros: 3_600_000_000,
        ..key_a
    };
    assert!(
        engine
            .decide_keyed(&later_a, &SliceRows(&rows), &cx)
            .is_none(),
        "decide_keyed must not follow a retired pinned owner"
    );
    #[cfg(feature = "in-process")]
    assert!(
        engine
            .decide_pin_among(&later_a, &SliceRows(&rows), &cx)
            .is_none(),
        "decide_pin_among must not follow a retired pinned owner"
    );
    let held_after = engine.sessions().held(key_a.session()).expect("pin stands");
    assert_eq!(
        held_after.1, held_before.1,
        "retired pin must not be renewed by follow_pin"
    );

    let full = decide_pool(engine, &later_a, &rows, view::Engines::default(), 1);
    assert_eq!(target_ids(&full), [live]);

    let later_b = RequestFacts {
        now_micros: 3_600_000_000,
        ..key_b
    };
    let followed_b = engine
        .decide_keyed(&later_b, &SliceRows(&pool_b), &cx)
        .expect("live pin on disjoint pool still follows shortcut");
    assert_eq!(target_ids(&followed_b), [owner_b]);
}

#[test]
fn keyed_walk_uses_single_retirement_snapshot_across_mid_walk_replacement() {
    use std::cell::Cell;

    struct RacingRows<'a> {
        engine: &'a Engine,
        rows: &'a [Candidate],
        old: WorkerId,
        new: WorkerId,
        fired: Cell<bool>,
    }

    impl PoolRows for RacingRows<'_> {
        fn len(&self) -> usize {
            if !self.fired.replace(true) {
                self.engine.on_membership(&Membership::Replaced {
                    old: self.old,
                    new: self.new,
                });
            }
            self.rows.len()
        }

        fn read(&self, place: u32) -> Option<Candidate> {
            self.rows.get(place as usize).copied()
        }

        fn place_of(&self, id: WorkerId) -> Option<u32> {
            self.rows
                .iter()
                .position(|row| row.id == id)
                .map(|at| at as u32)
        }

        fn generation(&self) -> u64 {
            1
        }
    }

    let applied = preset_applied("consistent_hashing");
    let engine = applied.engine();
    let rows = addressed(3);
    let (a, b, c) = (rows[0].id, rows[1].id, rows[2].id);
    let ring = reaches(&[0, 1, 2]);
    let at = [0u64];
    engine.on_membership(&Membership::Removed(a));

    let racing = RacingRows {
        engine,
        rows: &rows,
        old: b,
        new: a,
        fired: Cell::new(false),
    };
    let decision = engine
        .decide_keyed(&lent(&ring, &at), &racing, &Constraints::default())
        .expect("keyed walk decides under one snapshot");
    assert!(racing.fired.get(), "replacement fired mid-walk");
    let ids = target_ids(&decision);
    assert_eq!(
        ids[0], b,
        "walk must keep pre-replacement owner B instead of skipping both A and B to pick C ({c:?}), got {ids:?}"
    );
    assert!(!ids.contains(&a), "pre-replacement snapshot excludes A");

    let applied_first = preset_applied("consistent_hashing");
    let engine_first = applied_first.engine();
    let mut over = addressed(3);
    over[1].health.overloaded = true;
    over[2].health.overloaded = true;
    engine_first.on_membership(&Membership::Removed(over[0].id));
    let racing_first = RacingRows {
        engine: engine_first,
        rows: &over,
        old: over[1].id,
        new: over[0].id,
        fired: Cell::new(false),
    };
    let first_only = engine_first.decide_keyed_among(
        &lent(&ring, &at),
        &racing_first,
        &Constraints::default(),
        true,
        || true,
    );
    assert!(racing_first.fired.get(), "replacement fired on first walk");
    assert!(
        first_only.is_none(),
        "retired neighbor A must stay excluded across BESIDE probes under the same snapshot, got {first_only:?}"
    );
}

#[test]
fn snapshot_batches_retire_and_admit_without_all_fenced_window_or_redundant_publishes() {
    use std::{
        sync::atomic::{AtomicBool, Ordering},
        time::Duration,
    };

    use crate::{
        document::spec::Needs,
        engine::framework::{Binding, Plan, Profile, WeightedScorer},
        stages::{filters::Healthy, pickers::Best, retired_workers::tests::snap_gen},
    };

    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(1);
    let (a, b) = (WorkerId(1), WorkerId(2));

    let mut ring = Ring::new();
    ring.remove(a, t0);
    assert_eq!(ring.learn([(b, key_of(b))], t0), 1);
    let (gen_before, _) = snap_gen(&ring.fence);
    ring.retain_only(&[a], t1);
    let (gen_after, _) = snap_gen(&ring.fence);
    assert_eq!(
        gen_after.wrapping_sub(gen_before),
        1,
        "Snapshot([A]) must retire B and admit A in a single publish"
    );
    assert!(!ring.is_retired(a, t1) && ring.is_retired(b, t1));

    let mut bulk = Ring::new();
    for id in 1..=4u64 {
        bulk.remove(WorkerId(id), t0);
    }
    assert_eq!(
        bulk.learn((10..26u64).map(|id| (WorkerId(id), id as u32)), t0),
        16
    );
    let (bulk_before, _) = snap_gen(&bulk.fence);
    let named = [
        WorkerId(1),
        WorkerId(2),
        WorkerId(3),
        WorkerId(4),
        WorkerId(10),
    ];
    bulk.retain_only(&named, t1);
    let (bulk_after, _) = snap_gen(&bulk.fence);
    assert_eq!(
        bulk_after.wrapping_sub(bulk_before),
        1,
        "bulk prune and admit in retain_only must publish once"
    );
    for id in named {
        assert!(!bulk.is_retired(id, t1), "named {id:?} must be admitted");
    }
    for id in 11..26u64 {
        assert!(
            bulk.is_retired(WorkerId(id), t1),
            "pruned {id} must be fenced"
        );
    }

    let fence = Arc::new(RetiredFence::default());
    let scorer = ConsistentHash::new(None).with_fence(Arc::clone(&fence));
    let profile = Profile {
        name: "consistent_hashing".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(scorer),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let engine = Engine::new(
        vec![profile],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );
    let rows = addressed(2);
    let (wa, wb) = (rows[0].id, rows[1].id);
    engine.on_membership(&Membership::Removed(wa));
    let init = decide_pool(&engine, &keyed(7), &rows, view::Engines::default(), 1);
    assert_eq!(target_ids(&init), [wb]);

    use std::sync::{atomic::AtomicUsize, Barrier};

    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let done = AtomicBool::new(false);
    let reads = AtomicUsize::new(0);
    let barrier = Barrier::new(2);
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut scratch = Scratch::new();
            let pool = PoolFacts {
                pool_size: rows.len() as u32,
                generation: 1,
                ..PoolFacts::default()
            };
            let req = keyed(7);
            let cx = Constraints::default();
            barrier.wait();
            loop {
                if let Some(live) = fence.live() {
                    assert!(
                        !(live.contains(wa) && live.contains(wb)),
                        "concurrent reader observed both A and B fenced during Snapshot"
                    );
                }
                let decision = engine.decide(&req, &pool, &rows, &cx, &mut scratch);
                assert!(
                    decision.pick().is_some(),
                    "stale [A, B] view must never shed across Snapshot([A]) / Snapshot([B]): {decision:?}"
                );
                reads.fetch_add(1, Ordering::Relaxed);
                if done.load(Ordering::Acquire) {
                    break;
                }
            }
        });
        let _stop = Stop(&done);
        barrier.wait();
        for round in 0..200 {
            let live_id = if round % 2 == 0 { wa } else { wb };
            engine.on_membership(&Membership::Snapshot(&[live_id]));
            let picked = decide_pool(&engine, &keyed(7), &rows, view::Engines::default(), 1);
            assert_eq!(target_ids(&picked), [live_id]);
        }
    });
    assert!(
        reads.load(Ordering::Acquire) > 0,
        "concurrent reader must observe at least one iteration"
    );
}

#[test]
fn ring_learn_uses_time_aware_snapshot_without_cloning_or_republishing_on_partial_expiry() {
    use crate::stages::retired_workers::tests::snap_gen;

    let t0 = Instant::now();
    let (early, late) = (WorkerId(10), WorkerId(20));
    let mut ring = Ring::new();
    ring.remove(early, t0);
    ring.remove(late, t0 + RETIRED_WORKER_TTL / 2);
    let before = snap_gen(&ring.fence);
    let at = t0 + RETIRED_WORKER_TTL;
    let learned = ring.learn([(early, key_of(early)), (late, key_of(late))], at);
    assert_eq!(learned, 1, "expired worker joins while newer stays fenced");
    assert!(ring.contains(early) && !ring.contains(late));
    assert_eq!(
        snap_gen(&ring.fence),
        before,
        "Ring::learn must not clone or republish the retirement map on partial expiry"
    );
}

#[test]
fn plain_full_pass_uses_places_index_for_single_removal_and_keeps_folding_on_miss() {
    use crate::stages::retired_workers::{tests::take_probes, PoolPlaces};

    let engine = PolicySpec::preset("consistent_hashing")
        .expect("consistent_hashing preset")
        .validate()
        .expect("validates");
    let rows = addressed(64);
    let places = PoolPlaces::of_candidates(&rows);
    engine.register_pool(&places);
    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        places: Some(&places),
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    let req = RequestFacts {
        model: "m",
        seed: 7,
        ..RequestFacts::default()
    };
    let cx = Constraints::default();

    // Disjoint pool (single unrelated removal): index miss skips per-candidate probes and keeps folding.
    engine.on_membership(&Membership::Removed(WorkerId(999_999)));
    let _ = take_probes();
    let decision = engine.decide(&req, &pool, &rows, &cx, &mut scratch);
    let pick = decision.pick().expect("disjoint pool picks normally");
    assert_eq!(
        take_probes(),
        0,
        "disjoint indexed pool must not probe retirement fence per candidate"
    );
    assert!(rows
        .iter()
        .any(|r| r.id == pick.targets.first().expect("target").id));

    // Same pool (single removal present in stale slice): index hit omits the row with zero map probes.
    let engine_hit = PolicySpec::preset("consistent_hashing")
        .expect("consistent_hashing preset")
        .validate()
        .expect("validates");
    engine_hit.register_pool(&places);
    let retired_id = rows[0].id;
    engine_hit.on_membership(&Membership::Removed(retired_id));
    let _ = take_probes();
    let decision = engine_hit.decide(&req, &pool, &rows, &cx, &mut scratch);
    let pick = decision.pick().expect("remaining 63 workers still pick");
    assert_eq!(
        take_probes(),
        0,
        "single-removal indexed pool must omit the retired row without per-candidate fence probes"
    );
    assert!(
        pick.targets.iter().all(|t| t.id != retired_id),
        "retired worker must be omitted from targets"
    );

    // Sole retired worker on indexed plain pass still sheds with consistent-hash.
    let sole = &rows[..1];
    let sole_places = PoolPlaces::of_candidates(sole);
    engine_hit.register_pool(&sole_places);
    let sole_pool = PoolFacts {
        pool_size: 1,
        generation: 1,
        places: Some(&sole_places),
        ..PoolFacts::default()
    };
    let Decision::Shed(shed) = engine_hit.decide(&req, &sole_pool, sole, &cx, &mut scratch) else {
        panic!("sole retired worker on indexed plain pass must shed");
    };
    assert_eq!(shed.emptied_by, "consistent-hash");

    // Unindexed caller keeps the defensive scan.
    let unindexed = PoolFacts {
        pool_size: 1,
        generation: 1,
        ..PoolFacts::default()
    };
    let Decision::Shed(shed) = engine_hit.decide(&req, &unindexed, sole, &cx, &mut scratch) else {
        panic!("unindexed sole retired worker must still shed");
    };
    assert_eq!(shed.emptied_by, "consistent-hash");
}

#[test]
fn pair_snapshot_publishes_union_of_retirements_and_admissions_once_per_shared_fence() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Barrier,
    };

    use crate::{
        engine::{
            framework::PairPools,
            view::{Candidate, Role},
        },
        stages::retired_workers::tests::snap_gen,
    };

    let engine = PolicySpec::pair_presets("consistent_hashing", "consistent_hashing")
        .expect("pair presets")
        .validate()
        .expect("pair validates");
    let fence = engine
        .profiles()
        .iter()
        .flat_map(|p| p.scorers.iter())
        .find_map(|w| w.scorer.retirement_fence())
        .expect("shared pair fence");

    let mut p = Candidate::ready(0, WorkerId(101), Role::Prefill);
    p.pair_class = 1;
    p.key = 101;
    let mut d = Candidate::ready(0, WorkerId(201), Role::Decode);
    d.pair_class = 1;
    d.key = 201;
    let mut p_seed = Candidate::ready(1, WorkerId(102), Role::Prefill);
    p_seed.pair_class = 1;
    p_seed.key = 102;
    let mut d_seed = Candidate::ready(1, WorkerId(202), Role::Decode);
    d_seed.pair_class = 1;
    d_seed.key = 202;

    // Fence D and learn P into the prefill ring via a keyed decision.
    engine.on_membership(&Membership::Removed(d.id));
    let mut scratch = Scratch::new();
    let req = keyed(7);
    let picked = engine.decide_pair(
        &req,
        &PoolFacts::default(),
        PairPools::of(std::slice::from_ref(&p), &[d, d_seed]),
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    assert!(
        picked.pick().is_some(),
        "seed pair pick learns P into prefill ring"
    );

    // Snapshot([D]) must retire P and admit D in ONE single atomic publish across both rings.
    let (gen_before, _) = snap_gen(&fence);
    engine.on_membership(&Membership::Snapshot(&[d.id]));
    let (gen_after, _) = snap_gen(&fence);
    assert_eq!(
        gen_after.wrapping_sub(gen_before),
        1,
        "Snapshot([D]) with P in prefill ring must publish union of retirements and admissions once"
    );
    let live = fence.live().expect("P must now be fenced");
    assert!(live.contains(p.id) && !live.contains(d.id));

    // Seed D into the decode ring before alternating Snapshot([P]) / Snapshot([D]).
    let mut p_seed0 = p_seed;
    p_seed0.position = 0;
    let seeded_d = engine.decide_pair(
        &req,
        &PoolFacts::default(),
        PairPools::of(&[p_seed0], std::slice::from_ref(&d)),
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    assert!(
        seeded_d.pick().is_some(),
        "seed pair pick learns D into decode ring"
    );

    // Concurrent keyless pair reader over stale [P], [D] must never observe both unfenced or pick (P, D).
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let prefills = [p];
    let decodes = [d];
    let mut d_seed0 = d_seed;
    d_seed0.position = 0;
    let done = AtomicBool::new(false);
    let reads = AtomicUsize::new(0);
    let barrier = Barrier::new(2);
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut scratch = Scratch::new();
            let keyless = RequestFacts {
                model: "m",
                seed: 7,
                ..RequestFacts::default()
            };
            let pool = PoolFacts::default();
            let cx = Constraints::default();
            barrier.wait();
            loop {
                let both_live = match fence.live() {
                    None => true,
                    Some(l) => !l.contains(p.id) && !l.contains(d.id),
                };
                assert!(
                    !both_live,
                    "concurrent reader observed both P and D unfenced during Snapshot"
                );
                let decision = engine.decide_pair(
                    &keyless,
                    &pool,
                    PairPools::of(&prefills, &decodes),
                    &cx,
                    &cx,
                    &mut scratch,
                );
                assert!(
                    decision.pick().is_none(),
                    "stale [P]/[D] pair must never pick across Snapshot([D])/Snapshot([P]): {decision:?}"
                );
                reads.fetch_add(1, Ordering::Relaxed);
                if done.load(Ordering::Acquire) {
                    break;
                }
            }
        });
        let _stop = Stop(&done);
        barrier.wait();
        for round in 0..200 {
            let seed_req = keyed(7);
            if round % 2 == 0 {
                engine.on_membership(&Membership::Snapshot(&[p.id, d_seed0.id]));
                let _ = engine.decide_pair(
                    &seed_req,
                    &PoolFacts::default(),
                    PairPools::of(&prefills, std::slice::from_ref(&d_seed0)),
                    &Constraints::default(),
                    &Constraints::default(),
                    &mut scratch,
                );
            } else {
                engine.on_membership(&Membership::Snapshot(&[d.id, p_seed0.id]));
                let _ = engine.decide_pair(
                    &seed_req,
                    &PoolFacts::default(),
                    PairPools::of(std::slice::from_ref(&p_seed0), &decodes),
                    &Constraints::default(),
                    &Constraints::default(),
                    &mut scratch,
                );
            }
        }
    });
    assert!(reads.load(Ordering::Acquire) > 0);
}

#[test]
fn owned_walk_excludes_retired_fallback_against_one_snapshot() {
    use crate::{
        engine::{Binding, Plan, Profile, WeightedScorer},
        stages::{Best, Healthy},
    };

    let fence = Arc::new(RetiredFence::default());
    let scorer = ConsistentHash::new(None).with_fence(Arc::clone(&fence));
    let profile = Profile {
        name: "consistent_hashing".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(scorer),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let engine = Engine::new(
        vec![profile],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );

    let mut rows = addressed(2);
    rows.sort_by_key(|r| r.id);
    for (i, r) in rows.iter_mut().enumerate() {
        r.position = i as u32;
    }
    let (wa, wb) = (rows[0].id, rows[1].id);
    let engines_one = view::Engines::new(1, &[0], &[1]);
    let engines_two = view::Engines::new(1, &[0, 1], &[2]);

    // Fence A and learn B into the ring at epoch 1.
    engine.on_membership(&Membership::Removed(wa));
    let mut only_b = rows[1];
    only_b.position = 0;
    let seeded = decide_pool(&engine, &keyed(7), &[only_b], engines_one, 1);
    assert_eq!(target_ids(&seeded), [wb]);

    // Publish B's retirement and A's readmission while B still remains indexed in the ring
    // (the Snapshot window between fence publish and ring prune).
    let now = Instant::now();
    fence.edit(true, |w| {
        w.retire(wb, now);
        w.admit(wa);
    });

    // Owned walk at a new epoch over sorted [A, B] learns A, sees both indexed, and must
    // validate bounded walk candidates against the retirement snapshot so retired B is excluded.
    let decision = decide_pool(&engine, &keyed(7), &rows, engines_two, 2);
    assert_eq!(
        target_ids(&decision),
        [wa],
        "owned walk must not return retired fallback worker B during resync"
    );
}

#[test]
fn single_scorer_snapshot_synchronizes_learning_and_publishes_once() {
    use crate::{
        engine::{Binding, Plan, Profile, WeightedScorer},
        stages::{retired_workers::tests::snap_gen, Best, Healthy},
    };

    let fence = Arc::new(RetiredFence::default());
    let scorer = ConsistentHash::new(None).with_fence(Arc::clone(&fence));
    let profile = Profile {
        name: "consistent_hashing".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(scorer),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let engine = Engine::new(
        vec![profile],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );

    let rows = addressed(2);
    let (wa, wb) = (rows[0].id, rows[1].id);
    engine.on_membership(&Membership::Removed(wa));

    let ch = engine.profiles()[0].scorers[0]
        .scorer
        .consistent_hash()
        .expect("consistent hash scorer");
    let (gen_before, _) = snap_gen(&fence);
    let mut learned_during_snapshot = false;
    engine.membership_snapshot_with(&[wa], || {
        if let Some(mut ring) = ch.ring.try_write() {
            learned_during_snapshot = ring.learn([(wb, rows[1].key)], Instant::now()) > 0;
        }
    });
    let (gen_after, _) = snap_gen(&fence);
    assert!(
        !learned_during_snapshot,
        "concurrent Ring::learn must be serialized against Snapshot collection and publication"
    );
    assert_eq!(
        gen_after.wrapping_sub(gen_before),
        1,
        "Snapshot([A]) must never split into two visible fence updates"
    );

    // Concurrent decide trying to learn B across Snapshot([A]) must never deadlock or split updates.
    use std::sync::Barrier;
    engine.on_membership(&Membership::Removed(wa));
    let (gen_before, _) = snap_gen(&fence);
    let barrier = Barrier::new(2);
    let row_b = rows[1];
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut scratch = Scratch::new();
            let pool = PoolFacts {
                pool_size: 1,
                generation: 1,
                ..PoolFacts::default()
            };
            barrier.wait();
            let _ = engine.decide(
                &keyed(7),
                &pool,
                &[Candidate {
                    position: 0,
                    ..row_b
                }],
                &Constraints::default(),
                &mut scratch,
            );
        });
        engine.membership_snapshot_with(&[wa], || {
            barrier.wait();
        });
    });
    let (gen_after, _) = snap_gen(&fence);
    assert_eq!(
        gen_after.wrapping_sub(gen_before),
        1,
        "concurrent decide learning B during Snapshot([A]) must still publish once"
    );
}

#[test]
fn indexed_resolution_avoids_unbounded_places_lookups_with_63_unrelated_retirements() {
    use crate::stages::retired_workers::{tests::take_probes, PoolPlaces, ResolveOutcome};

    let engine = PolicySpec::preset("consistent_hashing")
        .expect("consistent_hashing preset")
        .validate()
        .expect("validates");
    let rows = addressed(64);
    let places = PoolPlaces::of_candidates(&rows);
    engine.register_pool(&places);
    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        places: Some(&places),
        ..PoolFacts::default()
    };
    let req = RequestFacts {
        model: "m",
        seed: 7,
        ..RequestFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();

    // 63 unrelated retirements against 64 registered indexed rows.
    for i in 0..63u64 {
        engine.on_membership(&Membership::Removed(WorkerId(999_000 + i)));
    }
    let _ = take_probes();
    let decision = engine.decide(&req, &pool, &rows, &cx, &mut scratch);
    assert!(decision.pick().is_some(), "64 live rows must still pick");
    let probes = take_probes();
    assert_eq!(
        probes, 0,
        "63 unrelated retirements against 64 indexed rows must not run O(min(retirements, rows)) lookups"
    );

    // 16 in-pool retirements (> INDEX_CAP) switch to the precomputed bitmask with zero probes.
    let retired_ids: FxHashSet<WorkerId> = rows[..16].iter().map(|r| r.id).collect();
    for &id in &retired_ids {
        engine.on_membership(&Membership::Removed(id));
    }
    let _ = take_probes();
    let decision = engine.decide(&req, &pool, &rows, &cx, &mut scratch);
    let pick = decision.pick().expect("48 live rows must still pick");
    assert_eq!(
        take_probes(),
        0,
        "16 in-pool retirements must resolve via precomputed bitmask without map probes"
    );
    assert!(
        pick.targets.iter().all(|t| !retired_ids.contains(&t.id)),
        "all 16 retired workers must be excluded"
    );

    // Unregistered pool with 63+ retirements never performs 63 places.get lookups in resolve_into.
    let fence = engine
        .profiles()
        .iter()
        .flat_map(|p| p.scorers.iter())
        .find_map(|w| w.scorer.retirement_fence())
        .expect("fence");
    let unregistered = PoolPlaces::of_candidates(&rows);
    let live = fence.live().expect("active fence");
    let mut hits = [0u32; 8];
    let mut count = 0usize;
    let _ = take_probes();
    let outcome = live.resolve_into(&unregistered, &rows, &mut hits, &mut count);
    assert!(matches!(outcome, ResolveOutcome::Scan));
    assert_eq!(
        take_probes(),
        0,
        "unregistered resolve_into must bail before scanning 63+ fenced ids"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn in_process_pool_records_precompute_masks_across_63_unrelated_retirements() {
    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    use crate::{
        engine::records::{DecisionClock, Live, PoolRecords},
        stages::retired_workers::tests::take_probes,
    };

    let spec = preset_applied("consistent_hashing");
    let clock = DecisionClock::new();
    let workers: Vec<Arc<dyn Worker>> = (0..64)
        .map(|i| ready_worker(&format!("http://10.0.0.{i}:8000"), "m"))
        .collect();
    let records = PoolRecords::new(&workers, &spec, &clock);
    for i in 0..63u64 {
        spec.engine()
            .on_membership(&Membership::Removed(WorkerId(999_000 + i)));
    }
    let mut buf = Vec::new();
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let (rows, pool_facts) = records.write(&workers, &live, &mut buf);
    let req = RequestFacts {
        model: "m",
        seed: 7,
        ..RequestFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let _ = take_probes();
    let decision = spec
        .engine()
        .decide(&req, &pool_facts, rows, &cx, &mut scratch);
    assert!(decision.pick().is_some());
    assert_eq!(
        take_probes(),
        0,
        "PoolRecords built under AppliedSpec must resolve 63 unrelated retirements with zero probes"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn mixed_retained_and_rebuilt_pair_fences_both_sides_with_zero_probes() {
    use crate::{
        engine::{framework::PairPools, view::Role},
        stages::retired_workers::{tests::take_probes, PoolPlaces},
    };

    let mut spec1 =
        PolicySpec::pair_presets("consistent_hashing", "consistent_hashing").expect("pair presets");
    spec1.generation = 1;
    let standing = AppliedSpec::validate(&spec1).expect("standing validates");

    // Partial reload: keep prefill identical, change decode so decode rebuilds with a fresh fence.
    let mut spec2 = spec1.clone();
    spec2.generation = 2;
    spec2
        .profiles
        .get_mut("decode")
        .expect("decode profile")
        .filter
        .retain(|entry| entry.name() != "healthy");
    let mut next = AppliedSpec::validate(&spec2).expect("next validates");
    next.keep_from(&standing);

    let fences: Vec<Arc<RetiredFence>> = next
        .engine()
        .profiles()
        .iter()
        .flat_map(|p| p.scorers.iter())
        .filter_map(|w| w.scorer.retirement_fence())
        .collect();
    assert_eq!(fences.len(), 2);
    assert!(
        !Arc::ptr_eq(&fences[0], &fences[1]),
        "mixed retained/rebuilt pair must hold distinct fences across sides"
    );

    let prefills: Vec<Candidate> = (0..8)
        .map(|i| {
            let mut c = Candidate::ready(i, WorkerId(10_000 + u64::from(i)), Role::Prefill);
            c.pair_class = 1;
            c.key = 10_000 + i;
            c
        })
        .collect();
    let decodes: Vec<Candidate> = (0..8)
        .map(|i| {
            let mut c = Candidate::ready(i, WorkerId(20_000 + u64::from(i)), Role::Decode);
            c.pair_class = 1;
            c.key = 20_000 + i;
            c
        })
        .collect();
    let prefill_places = PoolPlaces::of_candidates(&prefills);
    let decode_places = PoolPlaces::of_candidates(&decodes);
    next.engine().register_pool(&prefill_places);
    next.engine().register_pool(&decode_places);

    next.engine()
        .on_membership(&Membership::Removed(WorkerId(999_999)));
    let mut pools = PairPools::of(&prefills, &decodes);
    pools.prefill_places = Some(&prefill_places);
    pools.decode_places = Some(&decode_places);
    let mut scratch = Scratch::new();
    let req = RequestFacts {
        model: "m",
        seed: 7,
        ..RequestFacts::default()
    };
    let _ = take_probes();
    let decision = next.engine().decide_pair(
        &req,
        &PoolFacts::default(),
        pools,
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    assert!(decision.pick().is_some());
    assert_eq!(
        take_probes(),
        0,
        "mixed retained/rebuilt pair with registered pools must resolve distinct fences with zero probes"
    );
}

#[test]
fn mixed_age_bits_mask_resolves_retired_workers_with_zero_probes() {
    use std::time::Duration;

    use crate::{
        engine::{framework::PairPools, view::Role},
        stages::retired_workers::{
            tests::{take_probes, take_time_reads, take_window_builds},
            PoolPlaces, ResolveOutcome,
        },
    };

    let engine = PolicySpec::preset("consistent_hashing")
        .expect("consistent_hashing preset")
        .validate()
        .expect("validates");
    let rows = addressed(16);
    let places = PoolPlaces::of_candidates(&rows);
    engine.register_pool(&places);
    let fence = engine
        .profiles()
        .iter()
        .flat_map(|p| p.scorers.iter())
        .find_map(|w| w.scorer.retirement_fence())
        .expect("fence");

    // 12 staggered retirements (> INDEX_CAP): oldest 6 expire while newest 6 stay live.
    let t0 = Instant::now();
    let t1 = t0 + RETIRED_WORKER_TTL / 2;
    fence.edit(true, |w| {
        for r in &rows[..6] {
            w.retire(r.id, t0);
        }
        for r in &rows[6..12] {
            w.retire(r.id, t1);
        }
    });

    let mid = t0 + RETIRED_WORKER_TTL;
    let live = fence
        .load_live_with(|| {}, || mid)
        .expect("newest 6 retirements must keep fence live");
    let mut hits = [0u32; 8];
    let mut count = 0usize;
    let _ = take_probes();
    let outcome = live.resolve_into(&places, &rows, &mut hits, &mut count);
    assert_eq!(
        take_probes(),
        0,
        "mixed-age PoolMask::Bits must resolve with zero probes"
    );
    let ResolveOutcome::Bits(mask) = outcome else {
        panic!("mixed-age PoolMask::Bits must not fall back to RetiredRows::Scan");
    };
    for i in 0..16u32 {
        assert_eq!(
            mask.contains(i),
            (6..12).contains(&i),
            "row {i}: expired [0..6] and unretired [12..16] admitted, live [6..12] excluded"
        );
    }
    assert_eq!(take_probes(), 0);

    // All-live window takes the untimed fast path; all-expired with a newer unrelated fence
    // resolves to zero hits (RetiredRows::None).
    let all_live = fence
        .load_live_with(|| {}, || t1 + Duration::from_secs(1))
        .expect("all 12 live");
    let _ = take_probes();
    let ResolveOutcome::Bits(all_mask) =
        all_live.resolve_into(&places, &rows, &mut hits, &mut count)
    else {
        panic!("all-live PoolMask::Bits must return Bits");
    };
    for i in 0..16u32 {
        assert_eq!(all_mask.contains(i), i < 12);
    }
    assert_eq!(take_probes(), 0);

    let t2 = t1 + RETIRED_WORKER_TTL / 4;
    fence.edit(true, |w| {
        w.retire(WorkerId(999_999), t2);
    });
    let still_bits = fence
        .load_live_with(|| {}, || t2)
        .expect("all 12 pool retirements stay live at t2");
    count = 0;
    let _ = take_probes();
    assert!(matches!(
        still_bits.resolve_into(&places, &rows, &mut hits, &mut count),
        ResolveOutcome::Bits(_)
    ));
    assert_eq!(take_probes(), 0);
    let pool_expired = fence
        .load_live_with(|| {}, || t1 + RETIRED_WORKER_TTL)
        .expect("unrelated t2 retirement keeps fence live");
    count = 0;
    let _ = take_probes();
    let outcome = pool_expired.resolve_into(&places, &rows, &mut hits, &mut count);
    assert!(matches!(outcome, ResolveOutcome::Hits) && count == 0);
    assert_eq!(take_probes(), 0);

    // End-to-end decision checks: expired workers admitted, still-live workers excluded, zero probes.
    let Some(past_t0) = Instant::now().checked_sub(RETIRED_WORKER_TTL + Duration::from_millis(500))
    else {
        return;
    };
    let past_t1 = past_t0 + (RETIRED_WORKER_TTL - Duration::from_millis(500));

    let engine = PolicySpec::preset("consistent_hashing")
        .expect("consistent_hashing preset")
        .validate()
        .expect("validates");
    let places = PoolPlaces::of_candidates(&rows);
    engine.register_pool(&places);
    let rows12 = addressed(12);
    let places12 = PoolPlaces::of_candidates(&rows12);
    engine.register_pool(&places12);
    let fence = engine
        .profiles()
        .iter()
        .flat_map(|p| p.scorers.iter())
        .find_map(|w| w.scorer.retirement_fence())
        .expect("fence");
    fence.edit(true, |w| {
        for r in &rows[..6] {
            w.retire(r.id, past_t0);
        }
        for r in &rows[6..12] {
            w.retire(r.id, past_t1);
        }
    });
    engine.sweep_retired(Instant::now());

    let pool = PoolFacts {
        pool_size: rows.len() as u32,
        generation: 1,
        places: Some(&places),
        ..PoolFacts::default()
    };
    let pool12 = PoolFacts {
        pool_size: rows12.len() as u32,
        generation: 1,
        places: Some(&places12),
        ..PoolFacts::default()
    };
    let expired_retired: FxHashSet<WorkerId> = rows[..6].iter().map(|r| r.id).collect();
    let mut scratch = Scratch::new();

    // Plain full pass (seed_plain) over a 12-row pool holding only the 6 expired + 6 live rows.
    for seed in 1..=16u64 {
        let req = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let _ = (take_probes(), take_window_builds(), take_time_reads());
        let decision = engine.decide(
            &req,
            &pool12,
            &rows12,
            &Constraints::default(),
            &mut scratch,
        );
        assert_eq!(
            take_probes(),
            0,
            "mixed-age Bits seed_plain must make zero fenced.get probes"
        );
        assert_eq!(
            take_time_reads(),
            0,
            "mixed-age Bits seed_plain must not scan per-row timestamps"
        );
        assert_eq!(
            take_window_builds(),
            0,
            "mixed-age Bits seed_plain must reuse externally published active mask even on first decision"
        );
        let pick = decision
            .pick()
            .expect("expired retired workers must be pickable");
        let id = pick.targets.first().expect("target").id;
        assert!(
            expired_retired.contains(&id),
            "plain pass must admit expired workers and exclude live retired workers (got {id:?})"
        );
    }

    // Targeted pass (prune) across all 16 rows: expired [0..6] and unretired [12..16] admitted,
    // still-live [6..12] excluded, all with zero probes.
    let req = RequestFacts {
        model: "m",
        seed: 7,
        ..RequestFacts::default()
    };
    for i in 0..16u32 {
        let only = [i];
        let cx = Constraints {
            places: Some(&only),
            ..Constraints::default()
        };
        let _ = (take_probes(), take_window_builds());
        let decision = engine.decide(&req, &pool, &rows, &cx, &mut scratch);
        assert_eq!(
            take_probes(),
            0,
            "mixed-age Bits prune on row {i} must make zero fenced.get probes"
        );
        assert_eq!(
            take_window_builds(),
            0,
            "single-worker bounded Bits prune on row {i} must not rebuild active mask"
        );
        if (6..12).contains(&i) {
            assert!(
                decision.pick().is_none(),
                "still-live retired worker at row {i} must remain excluded"
            );
        } else {
            let pick = decision
                .pick()
                .expect("expired or unretired row must be admitted");
            assert_eq!(
                pick.targets.first().expect("target").id,
                rows[i as usize].id
            );
        }
    }

    // Pair pass (contains_row / contains_at) with 12 staggered retirements on each side.
    let pair_engine = PolicySpec::pair_presets("consistent_hashing", "consistent_hashing")
        .expect("pair presets")
        .validate()
        .expect("validates");
    let prefills: Vec<Candidate> = (0..16)
        .map(|i| {
            let mut c = Candidate::ready(i, WorkerId(30_000 + u64::from(i)), Role::Prefill);
            c.pair_class = 1;
            c.key = 30_000 + i;
            c
        })
        .collect();
    let decodes: Vec<Candidate> = (0..16)
        .map(|i| {
            let mut c = Candidate::ready(i, WorkerId(40_000 + u64::from(i)), Role::Decode);
            c.pair_class = 1;
            c.key = 40_000 + i;
            c
        })
        .collect();
    let prefill_places = PoolPlaces::of_candidates(&prefills);
    let decode_places = PoolPlaces::of_candidates(&decodes);
    pair_engine.register_pool(&prefill_places);
    pair_engine.register_pool(&decode_places);
    let pair_fence = pair_engine
        .profiles()
        .iter()
        .flat_map(|p| p.scorers.iter())
        .find_map(|w| w.scorer.retirement_fence())
        .expect("pair fence");
    pair_fence.edit(true, |w| {
        for r in &prefills[..6] {
            w.retire(r.id, past_t0);
        }
        for r in &prefills[6..12] {
            w.retire(r.id, past_t1);
        }
        for r in &decodes[..6] {
            w.retire(r.id, past_t0);
        }
        for r in &decodes[6..12] {
            w.retire(r.id, past_t1);
        }
    });
    let mut pools = PairPools::of(&prefills, &decodes);
    pools.prefill_places = Some(&prefill_places);
    pools.decode_places = Some(&decode_places);
    let live_pair_prefills: FxHashSet<WorkerId> = prefills[6..12].iter().map(|r| r.id).collect();
    let live_pair_decodes: FxHashSet<WorkerId> = decodes[6..12].iter().map(|r| r.id).collect();
    let _ = take_probes();
    let pair = pair_engine.decide_pair(
        &req,
        &PoolFacts::default(),
        pools,
        &Constraints::default(),
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(
        take_probes(),
        0,
        "mixed-age Bits pair pass must make zero fenced.get probes"
    );
    let picked_pair = pair
        .pick()
        .expect("pair pass must pick live/expired workers");
    let first = picked_pair.targets.first().expect("pair target");
    let decode_id = first.pair.expect("paired decode").decode_id;
    assert!(
        !live_pair_prefills.contains(&first.id) && !live_pair_decodes.contains(&decode_id),
        "pair pass must exclude still-live retired workers"
    );
    let exp_only = [0u32];
    let exp_cx = Constraints {
        places: Some(&exp_only),
        ..Constraints::default()
    };
    let _ = take_probes();
    let exp_pair = pair_engine.decide_pair(
        &req,
        &PoolFacts::default(),
        pools,
        &exp_cx,
        &exp_cx,
        &mut scratch,
    );
    assert_eq!(take_probes(), 0);
    let exp_first = exp_pair
        .pick()
        .expect("expired pair admitted")
        .targets
        .first()
        .copied()
        .expect("pair target");
    assert_eq!(
        [
            exp_first.id,
            exp_first.pair.expect("paired decode").decode_id
        ],
        [prefills[0].id, decodes[0].id]
    );
    let live_only = [6u32];
    let live_cx = Constraints {
        places: Some(&live_only),
        ..Constraints::default()
    };
    let _ = take_probes();
    assert!(pair_engine
        .decide_pair(
            &req,
            &PoolFacts::default(),
            pools,
            &live_cx,
            &exp_cx,
            &mut scratch,
        )
        .pick()
        .is_none());
    assert_eq!(take_probes(), 0);
    let _ = take_probes();
    assert!(pair_engine
        .decide_pair(
            &req,
            &PoolFacts::default(),
            pools,
            &exp_cx,
            &live_cx,
            &mut scratch,
        )
        .pick()
        .is_none());
    assert_eq!(take_probes(), 0);
}
