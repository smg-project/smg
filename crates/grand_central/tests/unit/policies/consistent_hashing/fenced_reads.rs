use std::{sync::mpsc, thread, time::Duration};

use super::*;
use crate::engine::view::{Health, Identity};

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

    // Fence two workers: the ring drops them while the stale `kept` still lists them.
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
        let live_ref = &live_kept;
        scope.spawn(move || {
            let mut out = vec![0.0; kept_ref.len()];
            scorer_ref.score(&keyed(42), pool_ref, kept_ref, &mut out);
            // Also verify scoring when every survivor in `kept` is fenced.
            let mut only_fenced = vec![0.0; 2];
            scorer_ref.score(&keyed(42), pool_ref, &[3, 6], &mut only_fenced);
            // `live_kept` matches the ring's exact 6 members: exercises the `members_are` fast path.
            let mut steady = vec![0.0; live_ref.len()];
            scorer_ref.score(&keyed(42), pool_ref, live_ref, &mut steady);
            let _ = tx.send((out, only_fenced, steady));
        });
        let recv = rx.recv_timeout(Duration::from_secs(5));
        // Release the read guard before returning so a failing mutant's thread unblocks and joins.
        drop(guard);
        recv
    });

    let (actual, only_fenced, steady) = result.expect(
        "score with only fenced missing workers must complete under an active ring read guard",
    );
    assert_eq!(actual[3], 0.0, "fenced worker 3 gets no score");
    assert_eq!(actual[6], 0.0, "fenced worker 6 gets no score");
    for (slot, &expected) in live_kept.iter().zip(&expected_live) {
        assert_eq!(actual[*slot as usize], expected, "live slot {slot} parity");
    }
    assert_eq!(only_fenced, vec![0.0, 0.0]);
    assert_eq!(steady, expected_live);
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
