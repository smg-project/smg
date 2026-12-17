//! A copy binds the limit's own layout and budget, never the digest of the document around it.

use super::*;

/// Builds that digest a document differently still agree on a limit they both run.
#[tokio::test(start_paused = true)]
async fn a_standby_whose_document_differs_beside_the_limits_takes_their_copies() {
    let leader = Leader::leading();
    // Limits applied past the door the replication sends from: no document to send.
    policies(&leader.store)
        .apply(POLICY.into(), Format::Yaml)
        .expect("the rate limits");
    let source = leader.replication().telling(policies(&leader.store));
    assert!(passes(&leader.store, 7, 0, leader.at));
    assert!(!passes(&leader.store, 7, 0, leader.at));
    let beside = POLICY.replace("pick: round-robin", "pick: random");
    for snapshot in [true, false] {
        let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
        let own = policies(&store);
        own.apply(beside.clone().into_bytes(), Format::Yaml)
            .expect("the standby's own policy");
        let follower = Follower::new(Arc::clone(&store), log, holder(&store)).through(own);
        follower.expect_copies(true);
        let result = receive_baseline(&source, &leader, &follower, snapshot, stream_now());
        assert_eq!(result, Ok(true), "snapshot {snapshot}");
        assert!(!passes(&store, 7, 0, stream_now()), "the leader's spending");
    }
}
