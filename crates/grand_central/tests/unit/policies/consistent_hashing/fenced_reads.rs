use std::{sync::mpsc, thread, time::Duration};

use super::*;

#[test]
fn fenced_worker_scores_under_read_guard_without_taking_write_lock() {
    let scorer = ConsistentHash::new(None);
    let pool: Vec<Candidate> = (0..8).map(|i| candidate(i, 0)).collect();
    let kept: Vec<u32> = (0..8).collect();
    let mut seed_out = vec![0.0; kept.len()];
    scorer.score(&keyed(21), &pool, &kept, &mut seed_out);
    assert_eq!(scorer.ring().len(), 8);
    assert!(
        seed_out[3] > 0.0 && seed_out[6] > 0.0,
        "both workers to be removed must score positively before removal: {seed_out:?}"
    );

    // Fence two workers: the ring drops them while the stale `kept` still lists them.
    scorer.on_membership(&Membership::Removed(WorkerId(1_003)));
    scorer.on_membership(&Membership::Removed(WorkerId(1_006)));
    assert_eq!(scorer.ring().len(), 6);

    // Reference scores on a clean scorer containing only the 6 surviving workers.
    let live_kept: Vec<u32> = kept.iter().copied().filter(|&k| k != 3 && k != 6).collect();
    let reference = ConsistentHash::new(None);
    let mut expected_live = vec![0.0; live_kept.len()];
    reference.score(&keyed(21), &pool, &live_kept, &mut expected_live);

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
            scorer_ref.score(&keyed(21), pool_ref, kept_ref, &mut out);
            // Also verify scoring when every survivor in `kept` is fenced.
            let mut only_fenced = vec![0.0; 2];
            scorer_ref.score(&keyed(21), pool_ref, &[3, 6], &mut only_fenced);
            // `live_kept` matches the ring's exact 6 members: exercises the `members_are` fast path.
            let mut steady = vec![0.0; live_ref.len()];
            scorer_ref.score(&keyed(21), pool_ref, live_ref, &mut steady);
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
fn unretired_missing_worker_beside_fenced_worker_learns_and_scores() {
    for new_first in [true, false] {
        let scorer = ConsistentHash::new(None);
        let base: Vec<Candidate> = (0..4)
            .map(|i| Candidate {
                id: WorkerId(2_000 + u64::from(i)),
                key: 2_000 + i,
                ..candidate(i, 0)
            })
            .collect();
        let mut out = vec![0.0; 4];
        scorer.score(&keyed(7), &base, &[0, 1, 2, 3], &mut out);
        scorer.on_membership(&Membership::Removed(WorkerId(2_001)));

        let new_cand = Candidate {
            id: WorkerId(2_099),
            key: 2_099,
            ..candidate(4, 0)
        };
        let fenced_cand = Candidate {
            id: WorkerId(2_001),
            key: 2_001,
            ..candidate(5, 0)
        };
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
        let (new_score, fenced_score) = if new_first {
            (scores[3], scores[4])
        } else {
            (scores[4], scores[3])
        };
        assert!(
            new_score > 0.0,
            "new_first={new_first}: learned worker 2099 must score positively, got {scores:?}"
        );
        assert_eq!(
            fenced_score, 0.0,
            "new_first={new_first}: fenced worker 2001 must score zero, got {scores:?}"
        );
    }
}
