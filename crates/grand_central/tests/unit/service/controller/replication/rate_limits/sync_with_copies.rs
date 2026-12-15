//! A standby's sync frame across a batch that stops short of its leader's head.

use super::*;

/// What lands on a standby of `POLICY` before a batch short of the head.
type Short = fn(&Leader, &mut Feed, &Follower) -> proto::ReplicationBatch;

fn baseline(leader: &Leader, feed: &mut Feed, follower: &Follower) {
    let initial = batch(feed.look(leader.at));
    follower.apply(&initial, leader.at).expect("the baseline");
}

/// A later sample's copy, with a worker written between the log read and the head read.
fn later_sample(leader: &Leader, feed: &mut Feed, follower: &Follower) -> proto::ReplicationBatch {
    baseline(leader, feed, follower);
    assert!(passes(&leader.store, 7, 0, leader.at));
    let mut live = batch(feed.look(leader.at + BEAT));
    assert_eq!(copies(&live).len(), 1);
    leader.writes(0);
    live.head_seq = leader.log.head().seq;
    live
}

/// A copy sent as a pointer, its replacement left for the next batch.
fn pointer(leader: &Leader, feed: &mut Feed, follower: &Follower) -> proto::ReplicationBatch {
    baseline(leader, feed, follower);
    for (tenant, beats) in [(7, 1), (8, 2)] {
        let at = leader.at + BEAT * beats;
        assert!(passes(&leader.store, tenant, 0, at));
        feed.source
            .sample(leader.term, at, false, || at)
            .expect("a sample");
    }
    let mut live = batch(feed.look(leader.at + BEAT * 2));
    live.events.truncate(1);
    assert_ne!(copies(&live)[0].replacement_seq, 0);
    live
}

/// A policy's first copies, the second limit's left out.
fn first_copies(leader: &Leader, feed: &mut Feed, _: &Follower) -> proto::ReplicationBatch {
    let mut initial = batch(feed.look(leader.at));
    initial.events.pop();
    assert_eq!(copies(&initial).len(), 1);
    initial
}

/// Only a stream's first batch or a limit without its installed copy withdraws the frame.
#[test]
fn a_batch_short_of_the_head_keeps_the_frame_while_each_limit_holds_its_copy() {
    let rows: [(&str, Short, bool, bool); 4] = [
        ("a later sample's copy", later_sample, false, true),
        ("the same, opening a stream", later_sample, true, false),
        ("a pointer ahead of its replacement", pointer, false, false),
        ("a policy's first copy alone", first_copies, false, false),
    ];
    for (what, short, first, kept) in rows {
        let leader = Leader::leading();
        let source = source(&leader);
        let mut feed = follows_from(&source, &leader, START, true);
        let (_, follower) = standby();
        let sent = short(&leader, &mut feed, &follower);
        follower.apply(&sent, leader.at).expect(what);
        assert!(follower.place().seq < sent.head_seq, "{what}");
        let (writer, lag) = Lag::new(3 * BEAT);
        writer.follow();
        writer.of_one_take();
        writer.applied(leader.at);
        follower.short_of_head(&writer, leader.term, first);
        assert_eq!(lag.unsynced_at(leader.at), !kept, "{what}");
    }
}

/// A leader's word that it owes no copies ends when a policy lands, even one the standby already runs.
#[test]
fn a_policy_landing_after_a_snapshot_without_copies_leaves_the_standby_waiting_for_them() {
    let leader = Leader::leading();
    let source = leader.replication().telling(policies(&leader.store));
    leader
        .store
        .apply(preset("random", 1))
        .expect("a policy with no limit");
    let mut feed = follows_from(&source, &leader, past_the_head(&leader), true);
    assert!(batch(feed.look(leader.at)).resync_required);
    let (parts, _) = source
        .restore(leader.term, || leader.at, true)
        .expect("the leader's cut")
        .expect("a cut with no copy pages");
    let first = batch(feed.part(parts, leader.at));
    let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let own = policies(&store);
    own.apply(POLICY.into(), Format::Yaml)
        .expect("the standby's own limits");
    let follower = Follower::new(Arc::clone(&store), log, holder(&store)).through(own);
    follower.expect_copies(true);
    let (cut, told, spending) = follower
        .staging()
        .take(&first, leader.at)
        .expect("one part")
        .expect("the whole snapshot");
    assert!(follower
        .restore(cut, told.as_ref(), spending)
        .expect("no copy is owed"));
    let place = follower.place();
    let landing = proto::ReplicationBatch {
        first_seq: place.seq + 1,
        term: place.term,
        events: vec![proto::ReplicationEvent {
            event: Some(Sent::Generation(worker_wire::generation_told(1))),
            ..proto::ReplicationEvent::default()
        }],
        head_seq: place.seq + 1,
        ..proto::ReplicationBatch::default()
    };
    assert!(matches!(
        follower.apply(&landing, leader.at),
        Err(Halt::Lost(_))
    ));
}
