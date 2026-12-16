//! A standby's sync frame across a batch that stops short of its leader's head.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use super::*;
use crate::{service::controller::replication::standby::LagWriter, store::memory::seam};

thread_local! {
    /// What the log of [`watched_standby`] runs where it tells a write that landed in it.
    static ON_WATCHED: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) };
}

/// A store and the log that runs [`ON_WATCHED`] as its journal takes a write.
fn watched_store() -> (Arc<MemoryStore>, Arc<Log>) {
    let log = Arc::new(Log::new(WATCHED_EVENTS).on_watched(|| {
        ON_WATCHED.with_borrow(|hook| {
            if let Some(hook) = hook {
                hook();
            }
        });
    }));
    let journal: Arc<dyn Journal> = Arc::<Log>::clone(&log);
    let store = Arc::new(MemoryStore::journaled(journal).with_decision_slots(1));
    (store, log)
}

/// A standby of `POLICY` over [`watched_store`].
fn watched_standby() -> Follower {
    let (store, log) = watched_store();
    let follower = Follower::new(Arc::clone(&store), log, holder(&store)).through(policies(&store));
    follower.expect_copies(true);
    follower
}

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

/// A standby that runs `POLICY` restored from a leader that runs no limit, its own generation told
/// next without a document.
fn own_policy_after_a_snapshot(writer: &LagWriter) -> (Follower, proto::ReplicationBatch, Instant) {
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
    let (store, log) = watched_store();
    let own = policies(&store);
    own.apply(POLICY.into(), Format::Yaml)
        .expect("the standby's own limits");
    let follower = Follower::new(Arc::clone(&store), log, holder(&store))
        .through(own)
        .withdrawing(writer);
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
        head_seq: place.seq + 2,
        ..proto::ReplicationBatch::default()
    };
    (follower, landing, leader.at)
}

/// A leader's word that it owes no copies ends when a policy lands, even one the standby already runs.
#[test]
fn a_policy_landing_after_a_snapshot_without_copies_leaves_the_standby_waiting_for_them() {
    let (writer, _) = Lag::new(3 * BEAT);
    let (follower, mut landing, at) = own_policy_after_a_snapshot(&writer);
    landing.head_seq = landing.first_seq;
    assert!(matches!(follower.apply(&landing, at), Err(Halt::Lost(_))));
}

/// A standby of `POLICY` that withdraws `writer`'s frame, past its baseline, and what lands next.
type Lands = fn(&LagWriter) -> (Follower, proto::ReplicationBatch, Instant);

fn past_baseline(writer: &LagWriter, next: Short) -> (Follower, proto::ReplicationBatch, Instant) {
    let leader = Leader::leading();
    let source = source(&leader);
    let mut feed = follows_from(&source, &leader, START, true);
    let follower = watched_standby().withdrawing(writer);
    let sent = next(&leader, &mut feed, &follower);
    (follower, sent, leader.at)
}

/// The leader's next policy past the baseline, its generation landing alone short of a worker
/// written after it.
fn policy(
    leader: &Leader,
    feed: &mut Feed,
    follower: &Follower,
    next: &str,
) -> proto::ReplicationBatch {
    baseline(leader, feed, follower);
    let documents = Arc::clone(feed.source.documents.as_ref().expect("the door"));
    documents
        .apply(next.as_bytes().to_vec(), Format::Yaml)
        .expect("the next policy");
    let mut landing = batch(feed.look(leader.at));
    landing.events.truncate(1);
    assert!(matches!(landing.events[0].event, Some(Sent::Generation(_))));
    leader.writes(0);
    landing.head_seq = leader.log.head().seq;
    landing
}

/// The frame is withdrawn before an event takes effect that leaves a limit without its installed copy.
#[test]
fn an_event_that_leaves_a_limit_without_its_copy_withdraws_the_frame_before_it_lands() {
    let rows: [(&str, Lands, bool); 6] = [
        (
            "a later sample's copy",
            |writer| past_baseline(writer, later_sample),
            false,
        ),
        ("a pointer", |writer| past_baseline(writer, pointer), true),
        (
            "a policy's first copy alone",
            |writer| past_baseline(writer, first_copies),
            true,
        ),
        (
            "a policy with a changed limit",
            |writer| {
                past_baseline(writer, |leader, feed, follower| {
                    let changed =
                        POLICY.replace("requests_per_minute: 1,", "requests_per_minute: 2,");
                    policy(leader, feed, follower, &changed)
                })
            },
            true,
        ),
        (
            "a policy with no limit",
            |writer| {
                past_baseline(writer, |leader, feed, follower| {
                    policy(leader, feed, follower, PLAIN)
                })
            },
            false,
        ),
        (
            "its own policy after a snapshot without copies",
            own_policy_after_a_snapshot,
            true,
        ),
    ];
    for (what, lands, withdrawn) in rows {
        let (writer, lag) = Lag::new(3 * BEAT);
        let (follower, next, at) = lands(&writer);
        writer.follow();
        writer.of_one_take();
        writer.applied(at);
        assert!(!lag.unsynced_at(at), "{what}: synced before it");
        // Whether the frame stood withdrawn as the policy swapped in and as the journal took a write.
        let (turned, journaled) = (Rc::new(Cell::new(None)), Rc::new(Cell::new(None)));
        let probe = |into: &Rc<Cell<Option<bool>>>| {
            let (lag, into) = (Arc::clone(&lag), Rc::clone(into));
            move || into.set(Some(lag.unsynced_at(at)))
        };
        seam::on_turn(probe(&turned));
        ON_WATCHED.set(Some(Box::new(probe(&journaled))));
        follower.apply(&next, at).expect(what);
        ON_WATCHED.set(None);
        assert!(follower.place().seq < next.head_seq, "{what}");
        assert_eq!(lag.unsynced_at(at), withdrawn, "{what}");
        let during = [turned.get(), journaled.get()];
        assert!(during.iter().any(Option::is_some), "{what}: nothing landed");
        assert!(
            during
                .iter()
                .flatten()
                .all(|&unsynced| unsynced == withdrawn),
            "{what}: withdrawn late: {during:?}"
        );
    }
}
