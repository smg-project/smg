use std::{sync::mpsc, thread, time::Duration};

use super::*;
use crate::engine::view::{Health, Identity};

#[derive(Debug)]
struct IdRing(Vec<WorkerId>);

impl LentRing for IdRing {
    fn position(&self, _key: &str) -> u64 {
        0
    }

    fn walk(&self, _position: u64, _take: &mut dyn FnMut(&str) -> bool) {}

    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        if self.0.is_empty() {
            return;
        }
        let start = position as usize % self.0.len();
        let (before, behind) = self.0.split_at(start);
        let _ = behind.iter().chain(before).any(|&id| take(id));
    }
}

fn candidate_with(position: u32, id: u64, in_flight: u32) -> Candidate {
    Candidate {
        position,
        id: WorkerId(id),
        key: id as u32,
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

fn rposition_ref(id: WorkerId, candidates: &[Candidate], kept: &[u32]) -> Option<usize> {
    kept.iter()
        .rposition(|&row| candidates[row as usize].id == id)
}

/// Independent reference of `ConsistentHash::rank_lent` using `rposition`.
fn reference_rank_lent(
    scorer: &ConsistentHash,
    facts: &RequestFacts<'_>,
    ring: &IdRing,
    positions: &[u64],
    candidates: &[Candidate],
    kept: &[u32],
) -> Vec<f32> {
    let mut out = vec![0.0; kept.len()];
    if kept.is_empty() {
        return out;
    }
    let Some((&first, behind)) = positions.split_first() else {
        return out;
    };
    let (bound, behind) = match scorer.bounded {
        Some(_) => (scorer.bound(facts, candidates, kept), behind),
        None => (None, &[][..]),
    };
    let most = MAX_TARGETS.min(kept.len());
    for position in iter::once(first).chain(behind.iter().copied()) {
        let mut ranked = [usize::MAX; MAX_TARGETS];
        let mut found = 0usize;
        ring.walk_ids(position, &mut |id| {
            if found == most {
                return true;
            }
            match rposition_ref(id, candidates, kept) {
                Some(slot) if !ranked[..found].contains(&slot) => {
                    ranked[found] = slot;
                    found += 1;
                    found == most
                }
                _ => false,
            }
        });
        if found == 0 && scorer.prefix.is_none() {
            if let Some(at) = position.checked_rem(kept.len() as u64) {
                ranked[0] = at as usize;
                found = 1;
            }
        }
        let Some(&owner) = ranked[..found].first() else {
            continue;
        };
        if bound.is_some_and(|b| f64::from(facts.in_flight(&candidates[kept[owner] as usize])) > b)
        {
            continue;
        }
        for (rank, &slot) in ranked[..found].iter().enumerate() {
            out[slot] = 1.0 - rank as f32 / MAX_TARGETS as f32;
        }
        return out;
    }
    out
}

#[test]
fn fenced_worker_scores_under_read_guard_without_taking_write_lock() {
    let scorer = ConsistentHash::new(None);
    let pool: Vec<Candidate> = (0..8)
        .map(|i| candidate_with(i, 1_000 + u64::from(i), 0))
        .collect();
    let kept: Vec<u32> = (0..8).collect();
    let mut seed_out = vec![0.0; kept.len()];
    scorer.score(&keyed(11), &pool, &kept, &mut seed_out);
    assert_eq!(scorer.ring().len(), 8);

    // Fence two workers so stale candidate slices miss them while both stay within RETIRED_WORKER_TTL.
    scorer.on_membership(&Membership::Removed(WorkerId(1_003)));
    scorer.on_membership(&Membership::Removed(WorkerId(1_006)));
    assert_eq!(scorer.ring().len(), 6);

    // Reference scores on a clean scorer containing only the 6 surviving workers.
    let live_kept: Vec<u32> = kept.iter().copied().filter(|&k| k != 3 && k != 6).collect();
    let reference = ConsistentHash::new(None);
    let mut expected_live = vec![0.0; live_kept.len()];
    reference.score(&keyed(42), &pool, &live_kept, &mut expected_live);

    // Hold a read guard on the main thread: any spurious `ring.write()` in `score` deadlocks here.
    let result = thread::scope(|scope| {
        let guard = scorer.ring();
        let (tx, rx) = mpsc::channel();
        let scorer_ref = &scorer;
        let pool_ref = &pool;
        let kept_ref = &kept;
        scope.spawn(move || {
            let mut out = vec![0.0; kept_ref.len()];
            scorer_ref.score(&keyed(42), pool_ref, kept_ref, &mut out);
            // Also verify scoring when every survivor in `kept` is fenced.
            let mut only_fenced = vec![0.0; 2];
            scorer_ref.score(&keyed(42), pool_ref, &[3, 6], &mut only_fenced);
            let _ = tx.send((out, only_fenced));
        });
        let recv = rx.recv_timeout(Duration::from_secs(5));
        // Release the read guard before returning so a failing mutant's thread unblocks and joins.
        drop(guard);
        recv
    });

    let (actual, only_fenced) = result.expect(
        "score with only fenced missing workers must complete under an active ring read guard",
    );
    assert_eq!(actual[3], 0.0, "fenced worker 3 gets no score");
    assert_eq!(actual[6], 0.0, "fenced worker 6 gets no score");
    for (slot, &expected) in live_kept.iter().zip(&expected_live) {
        assert_eq!(actual[*slot as usize], expected, "live slot {slot} parity");
    }
    assert_eq!(only_fenced, vec![0.0, 0.0]);
    assert_eq!(scorer.ring().len(), 6);
}

#[test]
fn unretired_missing_worker_beside_fenced_worker_learns_and_readmitted_worker_relearns() {
    for new_first in [true, false] {
        let scorer = ConsistentHash::new(None);
        let base: Vec<Candidate> = (0..4)
            .map(|i| candidate_with(i, 2_000 + u64::from(i), 0))
            .collect();
        let mut out = vec![0.0; 4];
        scorer.score(&keyed(7), &base, &[0, 1, 2, 3], &mut out);
        scorer.on_membership(&Membership::Removed(WorkerId(2_001)));

        let new_cand = candidate_with(4, 2_099, 0);
        let fenced_cand = candidate_with(5, 2_001, 0);
        let mut cands = base.clone();
        if new_first {
            cands.push(new_cand);
            cands.push(fenced_cand);
        } else {
            cands.push(fenced_cand);
            cands.push(new_cand);
        }
        let kept = [0, 2, 3, 4, 5];
        let mut scores = vec![0.0; kept.len()];
        scorer.score(&keyed(19), &cands, &kept, &mut scores);

        let ring = scorer.ring();
        assert!(
            ring.contains(WorkerId(2_099)),
            "new_first={new_first}: unretired missing worker must be learned"
        );
        assert!(
            !ring.contains(WorkerId(2_001)),
            "new_first={new_first}: fenced worker must stay out of ring"
        );
        assert_eq!(ring.len(), 4);
    }

    // Lifting the fence via Membership::Added lets score() take the write lock and re-learn it.
    let scorer = ConsistentHash::new(None);
    let pool: Vec<Candidate> = (0..4)
        .map(|i| candidate_with(i, 3_000 + u64::from(i), 0))
        .collect();
    let mut out = vec![0.0; 4];
    scorer.score(&keyed(3), &pool, &[0, 1, 2, 3], &mut out);
    scorer.on_membership(&Membership::Removed(WorkerId(3_002)));
    assert!(!scorer.ring().contains(WorkerId(3_002)));
    scorer.on_membership(&Membership::Added(WorkerId(3_002)));
    scorer.score(&keyed(3), &pool, &[0, 1, 2, 3], &mut out);
    assert!(
        scorer.ring().contains(WorkerId(3_002)),
        "readmitted worker with lifted fence must be re-learned by score"
    );
}

#[test]
fn kept_is_sorted_and_survivor_at_match_rposition_across_all_shapes() {
    let make = |ids: &[u64]| -> (Vec<Candidate>, Vec<u32>) {
        let cands = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| candidate_with(i as u32, id, 0))
            .collect();
        let kept = (0..ids.len() as u32).collect();
        (cands, kept)
    };

    let cases: &[(&str, &[u64], bool)] = &[
        ("empty", &[], true),
        ("single", &[42], true),
        ("strict_asc", &[10, 20, 30, 40, 50], true),
        ("asc_with_dups", &[10, 20, 20, 20, 35, 50, 50], true),
        ("all_equal", &[7, 7, 7], true),
        ("descending", &[50, 30, 10], false),
        ("unsorted_with_dups", &[30, 10, 20, 10, 30], false),
        ("late_inversion", &[10, 20, 30, 25], false),
    ];

    for &(label, ids, expected_sorted) in cases {
        let (cands, kept) = make(ids);
        let sorted = kept_is_sorted(&cands, &kept);
        assert_eq!(sorted, expected_sorted, "{label}: kept_is_sorted");
        for probe in [0u64, 7, 9, 10, 15, 20, 25, 30, 35, 40, 42, 50, 51, 99] {
            let id = WorkerId(probe);
            assert_eq!(
                survivor_at(id, &cands, &kept, sorted),
                rposition_ref(id, &cands, &kept),
                "{label}: probe={probe}"
            );
        }
    }

    // Unsorted `candidates` with `kept` selecting rows in ascending ID order (including duplicates).
    let raw_cands: Vec<Candidate> = [40u64, 10, 20, 20, 30]
        .iter()
        .enumerate()
        .map(|(i, &id)| candidate_with(i as u32, id, 0))
        .collect();
    let asc_kept = [1u32, 2, 3, 4, 0];
    assert!(kept_is_sorted(&raw_cands, &asc_kept));
    for probe in [5u64, 10, 20, 25, 30, 40, 50] {
        let id = WorkerId(probe);
        assert_eq!(
            survivor_at(id, &raw_cands, &asc_kept, true),
            rposition_ref(id, &raw_cands, &asc_kept),
            "indirect ascending probe={probe}"
        );
    }

    // Sorted `candidates` with `kept` selecting rows in unsorted order.
    let sorted_cands: Vec<Candidate> = [10u64, 20, 30, 40]
        .iter()
        .enumerate()
        .map(|(i, &id)| candidate_with(i as u32, id, 0))
        .collect();
    let unsort_kept = [2u32, 0, 3, 1];
    assert!(!kept_is_sorted(&sorted_cands, &unsort_kept));
    for probe in [5u64, 10, 20, 30, 40, 50] {
        let id = WorkerId(probe);
        assert_eq!(
            survivor_at(id, &sorted_cands, &unsort_kept, false),
            rposition_ref(id, &sorted_cands, &unsort_kept),
            "indirect unsorted probe={probe}"
        );
    }
}

#[test]
fn rank_lent_matches_rposition_reference_across_sorted_unsorted_and_duplicate_id_slices() {
    let bounded_params = BoundedLoadParams {
        factor: Some(1.25),
        abs_margin: Some(1),
    };
    let scorers = [
        ConsistentHash::new(None),
        ConsistentHash::new(Some(&bounded_params)),
    ];

    // Large sorted fleet + multi-rank duplicates + shuffled + single + empty.
    let large_ids: Vec<u64> = (0..64).map(|i| 100 + i * 3).collect();
    let large_cands: Vec<Candidate> = large_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| candidate_with(i as u32, id, if i % 5 == 0 { 50 } else { 1 }))
        .collect();
    let large_kept: Vec<u32> = (0..64).collect();
    // Ring includes missing IDs (not in candidates) interleaved with present IDs.
    let mut ring_ids: Vec<WorkerId> = (0..128).map(|i| WorkerId(100 + i * 2)).collect();
    ring_ids.extend(large_ids.iter().step_by(2).map(|&id| WorkerId(id)));
    let large_ring = IdRing(ring_ids);

    let dup_ids = [10u64, 20, 20, 20, 30, 40, 40, 50];
    let dup_cands: Vec<Candidate> = dup_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| candidate_with(i as u32, id, if i == 3 { 40 } else { 1 }))
        .collect();
    let dup_kept_sorted: Vec<u32> = (0..dup_ids.len() as u32).collect();
    let dup_kept_unsorted: Vec<u32> = vec![5, 1, 7, 2, 0, 6, 3, 4];
    let dup_ring = IdRing(vec![
        WorkerId(999),
        WorkerId(20),
        WorkerId(40),
        WorkerId(10),
        WorkerId(888),
        WorkerId(50),
        WorkerId(30),
    ]);

    let single_cands = vec![candidate_with(0, 77, 0)];
    let single_ring = IdRing(vec![WorkerId(1), WorkerId(77), WorkerId(99)]);

    struct LentCase<'a> {
        label: &'a str,
        ring: &'a IdRing,
        cands: &'a [Candidate],
        kept: &'a [u32],
        positions: &'a [u64],
    }

    let scenarios = [
        LentCase {
            label: "empty",
            ring: &single_ring,
            cands: &single_cands,
            kept: &[],
            positions: &[0, 1],
        },
        LentCase {
            label: "single_hit",
            ring: &single_ring,
            cands: &single_cands,
            kept: &[0],
            positions: &[0, 1],
        },
        LentCase {
            label: "large_sorted",
            ring: &large_ring,
            cands: &large_cands,
            kept: &large_kept,
            positions: &[0, 17, 63, 129],
        },
        LentCase {
            label: "dup_sorted",
            ring: &dup_ring,
            cands: &dup_cands,
            kept: &dup_kept_sorted,
            positions: &[0, 1, 2, 5],
        },
        LentCase {
            label: "dup_unsorted",
            ring: &dup_ring,
            cands: &dup_cands,
            kept: &dup_kept_unsorted,
            positions: &[0, 1, 2, 5],
        },
    ];

    for scorer in &scorers {
        for case in &scenarios {
            let facts = RequestFacts {
                ring: Some(case.ring),
                ring_positions: case.positions,
                ..keyed(99)
            };
            let mut actual = vec![0.0; case.kept.len()];
            scorer.score(&facts, case.cands, case.kept, &mut actual);
            let expected = reference_rank_lent(
                scorer,
                &facts,
                case.ring,
                case.positions,
                case.cands,
                case.kept,
            );
            assert_eq!(
                actual, expected,
                "{} bounded={:?}",
                case.label, scorer.bounded
            );
        }
    }
}
