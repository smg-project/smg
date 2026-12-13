use std::cell::Cell;

use super::*;
use crate::{
    engine::framework::limits::{judge, TENANTS},
    service::controller::{
        decision_slots::tests::preset,
        policy::generations::Format,
        replication::standby::{Follower, Halt, Lag},
        Controller,
    },
};

const POLICY: &str = r#"apiVersion: smg.policy/v1
profiles:
  turns:
    filter: [healthy]
    pick: round-robin
admissions:
  batch:
    rate_limits:
      - { requests_per_minute: 1, mode: enforce }
      - { shared: true, tokens_per_minute: 10, mode: enforce }
bindings:
  - { match: { model: "*" }, profile: turns, admission: batch }
"#;

fn policies(store: &Arc<MemoryStore>) -> Arc<Generations> {
    let catalog = Controller::served_catalog(registry::StageRegistry::builtin());
    Arc::new(Generations::new(Arc::clone(store), Arc::new(catalog)))
}

pub(super) fn source(leader: &Leader) -> Replication {
    let documents = policies(&leader.store);
    documents
        .apply(POLICY.into(), Format::Yaml)
        .expect("the rate limits");
    leader.replication().telling(documents)
}

fn follows_from(source: &Replication, leader: &Leader, place: Position, copies: bool) -> Feed {
    let hello = proto::ReplicaHello {
        replica_id: STANDBY.to_owned(),
        last_applied_seq: place.seq,
        last_applied_term: place.term,
        rate_limit_copies: copies,
        ..proto::ReplicaHello::default()
    };
    source
        .joins(
            &Floors::default(),
            leader.term,
            &standby_identity(),
            &hello,
            leader.at,
        )
        .expect("the leader accepts the hello")
}

fn standby() -> (Arc<MemoryStore>, Follower) {
    let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let follower = Follower::new(Arc::clone(&store), log, holder(&store)).through(policies(&store));
    follower.expect_copies(true);
    (store, follower)
}

pub(super) fn passes(store: &MemoryStore, tenant: u64, tokens: u32, at: Instant) -> bool {
    store.with_snapshot(|world| {
        let admitted = world
            .spec()
            .engine()
            .admitted()
            .expect("a limited admission");
        let now = world.front().clock().micros(at);
        judge(admitted.limits_of(0), true, tenant, tokens, now, |_| ()).is_none()
    })
}

fn copies(batch: &proto::ReplicationBatch) -> Vec<&proto::RateLimitCopy> {
    batch
        .events
        .iter()
        .filter_map(|row| match &row.event {
            Some(Sent::RateLimits(copy)) => Some(copy),
            _ => None,
        })
        .collect()
}

#[test]
fn a_promoted_standby_refuses_the_tenant_and_admission_its_leader_exhausted() {
    let leader = Leader::leading();
    let source = source(&leader);
    let (store, follower) = standby();
    let mut feed = follows_from(&source, &leader, START, true);
    let initial = batch(feed.look(leader.at));
    assert_eq!(copies(&initial).len(), 2);
    follower.apply(&initial, leader.at).expect("the baseline");
    let (writer, lag) = Lag::new(3 * BEAT);
    writer.follow();
    writer.of_one_take();
    follower.at_head(&writer, leader.term, leader.at);
    assert!(!lag.unsynced_at(leader.at));
    let before = leader.log.head();
    assert!(passes(&leader.store, 7, 10, leader.at));
    assert!(!passes(&leader.store, 7, 0, leader.at));
    assert!(!passes(&leader.store, 8, 1, leader.at));
    assert_eq!(leader.log.head(), before, "no journal write at a decision");

    let now = leader.at + BEAT;
    let mut live = batch(feed.look(now));
    assert_eq!(copies(&live).len(), 2);
    assert_eq!(live.first_seq, before.seq + 1);
    let last = proto::ReplicationBatch {
        first_seq: live.first_seq + 1,
        events: live.events.split_off(1),
        ..live.clone()
    };
    follower.apply(&live, now).expect("the tenant limit");
    follower.at_head(&writer, leader.term, now);
    assert!(lag.unsynced_at(now), "the admission limit is still due");
    follower.apply(&last, now).expect("the admission limit");
    assert_eq!(follower.place(), leader.log.head());
    follower.at_head(&writer, leader.term, now);
    assert!(!lag.unsynced_at(now));
    assert!(election::taken(&store, leader.term + 1));
    assert!(!passes(&store, 7, 0, now));
    assert!(!passes(&store, 8, 1, now));
    assert!(passes(&store, 8, 0, now));
}

#[test]
fn an_unnegotiated_copy_rejects_the_whole_batch_before_the_term_or_policy_lands() {
    let leader = Leader::leading();
    let source = source(&leader);
    let mut feed = follows_from(&source, &leader, START, true);
    let initial = batch(feed.look(leader.at));
    assert_eq!(copies(&initial).len(), 2);
    let (store, follower) = standby();
    follower.expect_copies(false);
    assert!(matches!(
        follower.apply(&initial, leader.at),
        Err(Halt::Unread(_))
    ));
    assert_eq!(follower.place(), START);
    assert_eq!(store.snapshot().spec().generation(), 0);
}

#[test]
fn a_hello_cannot_resume_at_a_position_its_own_sample_creates() {
    let leader = Leader::leading();
    let source = source(&leader);
    assert!(passes(&leader.store, 7, 10, leader.at));
    let head = leader.log.head();
    let claimed = Position {
        seq: head.seq + 2,
        ..head
    };
    let mut feed = follows_from(&source, &leader, claimed, true);
    assert_eq!(leader.log.head(), claimed, "two new limit positions");
    assert_eq!(
        source.standing.said(leader.term, STANDBY, claimed.seq),
        Some(false),
        "the hello acknowledged neither copy"
    );
    assert_eq!(resync(&mut feed, leader.at), Why::Place(claimed));
}

#[test]
fn only_a_capable_standby_gets_spending_and_an_idle_limit_writes_no_new_copy() {
    let leader = Leader::leading();
    let source = source(&leader);
    let before = leader.log.head();
    let mut old = follows_from(&source, &leader, START, false);
    let first_old = batch(old.look(leader.at));
    assert_eq!(cases(&first_old), ["term", "generation"]);
    let (_, earlier) = standby();
    earlier.expect_copies(false);
    earlier
        .apply(&first_old, leader.at)
        .expect("an older receiver");
    assert_eq!(leader.log.head(), before);
    let mut new = follows_from(&source, &leader, START, true);
    let first = batch(new.look(leader.at));
    assert_eq!(copies(&first).len(), 2);
    let unsolicited = proto::ReplicationBatch {
        first_seq: before.seq + 1,
        events: first.events[2..].to_vec(),
        ..first.clone()
    };
    assert!(matches!(
        earlier.apply(&unsolicited, leader.at),
        Err(Halt::Unread(_))
    ));
    assert_eq!(earlier.place(), before);
    let marked = batch(old.look(leader.at));
    assert_eq!(cases(&marked), ["generation", "generation"]);
    for marker in &marked.events {
        assert_eq!(generation(marker), worker_wire::generation_told(1));
    }
    earlier
        .apply(&marked, leader.at)
        .expect("positions without copies");
    assert_eq!(earlier.place(), leader.log.head());
    let (store, follower) = standby();
    follower.apply(&first, leader.at).expect("the baseline");
    let head = leader.log.head();
    assert_eq!(follower.place(), head);
    let heartbeat = batch(new.look(leader.at + BEAT));
    assert!(heartbeat.events.is_empty());
    assert_eq!(leader.log.head(), head);
    assert!(passes(&store, 7, 10, leader.at));
}

#[test]
fn two_streams_share_one_changed_limit_after_many_decisions() {
    let leader = Leader::leading();
    let source = source(&leader);
    let mut one = follows_from(&source, &leader, START, true);
    let mut two = follows_from(&source, &leader, START, true);
    assert_eq!(batch(one.look(leader.at)), batch(two.look(leader.at)));
    let before = leader.log.head();
    for tenant in 1..=10_000 {
        assert!(passes(&leader.store, tenant, 0, leader.at));
    }
    assert!(matches!(one.look(leader.at + BEAT / 2), Step::Idle));
    assert_eq!(leader.log.head(), before);
    let now = leader.at + BEAT;
    let live = batch(one.look(now));
    assert_eq!(live, batch(two.look(now)));
    assert_eq!(live.events.len(), 1);
    assert_eq!(copies(&live)[0].tenant_fingerprints.len(), 10_000);
    assert_eq!(leader.log.head().seq, before.seq + 1);
    let mut entries = Vec::new();
    leader
        .log
        .read(before, Log::BATCH, &mut entries)
        .expect("one change");
    assert_eq!(entries.len(), 1);
    assert!(worker_wire::member(&entries[0]).is_none());
}

#[test]
fn a_join_between_sampling_and_replay_needs_no_snapshot() {
    let leader = Leader::leading();
    let source = source(&leader);
    let mut feed = follows_from(&source, &leader, START, true);
    let initial = batch(feed.look(leader.at));
    let wake = source
        .sample(leader.term, leader.at, false)
        .expect("the first stream's sample")
        .wake(leader.at + BEAT);
    assert!(passes(&leader.store, 7, 0, leader.at));
    let _joining = follows_from(&source, &leader, START, true);
    let live = batch(feed.replay(leader.at, wake));
    assert!(!live.resync_required);
    assert_eq!(live.first_seq, initial.head_seq + 1);
    assert_eq!(copies(&live)[0].tenant_fingerprints, [7]);
}

#[test]
fn the_snapshot_and_the_next_policy_each_carry_their_own_spending() {
    let leader = Leader::leading();
    let source = source(&leader);
    assert!(passes(&leader.store, 7, 10, leader.at));
    let mut feed = follows_from(&source, &leader, past_the_head(&leader), true);
    assert!(batch(feed.look(leader.at)).resync_required);
    let (store, follower) = standby();
    let mut staged = follower.staging();
    let (parts, cut) = source
        .restore(leader.term, leader.at, true)
        .expect("the leader's cut")
        .expect("room for a restore");
    assert_eq!(cut.at, leader.log.head());
    let mut older = follows_from(&source, &leader, past_the_head(&leader), false);
    assert!(batch(older.look(leader.at)).resync_required);
    let (without_copies, _) = source
        .restore(leader.term, leader.at, false)
        .expect("the same cut")
        .expect("room for the older peer");
    let changed = POLICY.replace("tokens_per_minute: 10", "tokens_per_minute: 9");
    let documents = source.documents.as_ref().expect("a policy");
    documents
        .apply(changed.into_bytes(), Format::Yaml)
        .expect("the next policy");
    let latest = batch(older.part(without_copies, leader.at))
        .snapshot
        .expect("the older peer's snapshot");
    assert!(latest.last && latest.rate_limits.is_none());
    assert_eq!(
        latest.generation.as_deref(),
        documents.standing_sent().as_ref()
    );
    let first = batch(feed.part(parts, leader.at));
    assert!(staged.take(&first, leader.at).expect("part zero").is_none());
    for index in 0..2 {
        let sent = batch(feed.look(leader.at));
        let part = sent.snapshot.as_ref().expect("one copy per part");
        let copy = part.rate_limits.as_ref().expect("a copy");
        assert!(part.workers.is_empty() && part.loads.is_empty() && part.generation.is_none());
        assert_eq!((copy.generation, copy.limit_index), (1, index));
        assert_eq!(follower.place(), START, "no partial restore");
        let whole = staged.take(&sent, leader.at).expect("a page");
        if index == 0 {
            assert!(whole.is_none());
        } else {
            let (stored, policy, spending) = whole.expect("the complete snapshot");
            assert_eq!(stored.at, cut.at);
            let number = policy
                .as_ref()
                .and_then(|event| event.status.as_ref())
                .map(|status| status.generation);
            assert_eq!(number, Some(1));
            assert!(follower
                .restore(stored, policy.as_ref(), spending)
                .expect("a valid cut"));
        }
    }
    assert!(!passes(&store, 7, 0, leader.at));
    assert!(!passes(&store, 8, 1, leader.at));
    let next = batch(feed.look(leader.at));
    assert_eq!(copies(&next).len(), 2);
    assert!(copies(&next).iter().all(|copy| copy.generation == 2));
    follower
        .apply(&next, leader.at)
        .expect("replay after the cut");
    assert_eq!(follower.place(), leader.log.head());
    assert!(election::taken(&store, leader.term + 1));
    assert!(!passes(&store, 7, 0, leader.at));
    assert!(!passes(&store, 8, 1, leader.at));
}

#[test]
fn a_full_tenant_table_fits_a_live_frame_and_two_separate_snapshot_pages() {
    let leader = Leader::leading();
    let policy = POLICY.replace(
        "requests_per_minute: 1",
        concat!(
            "requests_per_minute: 1, tokens_per_minute: 1, output_tokens_per_minute: 1, ",
            "uncached_tokens_per_minute: 1, cached_tokens_per_minute: 1, input_tokens_per_minute: 1"
        ),
    );
    let documents = policies(&leader.store);
    documents
        .apply(policy.into_bytes(), Format::Yaml)
        .expect("all six amounts");
    let source = leader.replication().telling(documents);
    for n in 1..=TENANTS as u64 {
        assert!(passes(
            &leader.store,
            n.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            0,
            leader.at
        ));
    }
    let mut feed = follows_from(&source, &leader, START, true);
    let live = batch(feed.look(leader.at));
    assert!(live.encoded_len() <= MESSAGE_BYTES);
    let full = copies(&live)[0];
    assert_eq!(full.amount_mask, 63);
    assert_eq!(full.spent.len(), 6 * TENANTS);
    let keys = &full.tenant_fingerprints;
    assert_eq!(keys.len(), TENANTS);
    let mut late = follows_from(&source, &leader, past_the_head(&leader), true);
    assert!(batch(late.look(leader.at)).resync_required);
    let first = batch(late.look(leader.at));
    let (store, follower) = standby();
    let mut staged = follower.staging();
    assert!(staged
        .take(&first, leader.at)
        .expect("the document")
        .is_none());
    let mut restored = Vec::new();
    for page in 0..2 {
        let sent = batch(late.look(leader.at));
        assert!(sent.encoded_len() <= MESSAGE_BYTES);
        assert!(staged.take(&sent, leader.at).expect("a page").is_none());
        let part = sent.snapshot.expect("a snapshot part");
        let copy = part.rate_limits.expect("a tenant page");
        assert_eq!((copy.page, copy.last_page), (page, page == 1));
        assert!(copy.encoded_len() <= MESSAGE_BYTES / 2);
        assert_eq!(copy.tenant_fingerprints.len(), TENANTS / 2);
        restored.extend(copy.tenant_fingerprints);
    }
    assert_eq!(&restored, keys);
    let shared = batch(late.look(leader.at));
    let (cut, policy, spending) = staged
        .take(&shared, leader.at)
        .expect("one limit")
        .expect("the last part");
    assert!(follower
        .restore(cut, policy.as_ref(), spending)
        .expect("the full table"));
    assert!(election::taken(&store, leader.term + 1));
    for key in [keys[0], keys[TENANTS - 1]] {
        assert!(!passes(&store, key, 0, leader.at));
    }
}

#[test]
fn only_an_older_leader_can_omit_the_whole_baseline() {
    let leader = Leader::leading();
    let source = source(&leader);
    let mut old = follows_from(&source, &leader, START, false);
    let policy = batch(old.look(leader.at));
    let mut late = follows_from(&source, &leader, past_the_head(&leader), false);
    assert!(batch(late.look(leader.at)).resync_required);
    let snapshot = batch(late.look(leader.at));

    for confirmed in [false, true] {
        let (_, follower) = standby();
        follower.expect_copies(confirmed);
        let result = follower.apply(&policy, leader.at);
        assert_eq!(result.is_err(), confirmed);
        let (writer, lag) = Lag::new(3 * BEAT);
        writer.follow();
        writer.of_one_take();
        follower.at_head(&writer, leader.term, leader.at);
        assert_eq!(lag.unsynced_at(leader.at), confirmed);

        let (_, late) = standby();
        late.expect_copies(confirmed);
        let (cut, policy, incoming) = late
            .staging()
            .take(&snapshot, leader.at)
            .expect("one part")
            .expect("last");
        let result = late.restore(cut, policy.as_ref(), incoming);
        if confirmed {
            assert!(result.is_err());
            assert_eq!(late.place(), START);
        } else {
            assert_eq!(result, Ok(true));
        }
    }
}

#[test]
fn a_skipped_copy_keeps_the_standby_unsynced_until_its_replacement_lands() {
    let leader = Leader::leading();
    let source = source(&leader);
    let mut feed = follows_from(&source, &leader, START, true);
    assert!(passes(&leader.store, 7, 0, leader.at));
    let _second = follows_from(&source, &leader, START, true);
    let mut earlier = batch(feed.look(leader.at));
    let latest = earlier.events.pop().expect("the replacing value");
    let next = copies(&earlier)[0].replacement_seq;
    assert_eq!(next, earlier.head_seq);
    // A pointer's acknowledgement is no spending: a StepDown waits for
    // the copy it points to.
    let pointer = copies(&earlier)[0].source_seq;
    feed.ack(pointer);
    assert_eq!(
        source.standing.said(leader.term, STANDBY, pointer),
        Some(false)
    );
    feed.ack(next);
    assert_eq!(source.standing.said(leader.term, STANDBY, next), Some(true));
    let (store, follower) = standby();
    let (writer, lag) = Lag::new(3 * BEAT);
    writer.follow();
    writer.of_one_take();
    follower
        .apply(&earlier, leader.at)
        .expect("the replacement is still due");
    follower.at_head(&writer, leader.term, leader.at);
    assert!(lag.unsynced_at(leader.at));

    drop(feed);
    let mut resumed = follows_from(&source, &leader, follower.place(), true);
    follower.expect_copies(true);
    let place = follower.place().seq;
    assert_eq!(
        source.standing.said(leader.term, STANDBY, place),
        Some(false),
        "a redial behind the set's last copy vouches for no spending"
    );
    let last = batch(resumed.look(leader.at));
    assert_eq!(last.first_seq, next);
    assert_eq!(last.events, [latest]);
    resumed.ack(next);
    assert_eq!(source.standing.said(leader.term, STANDBY, next), Some(true));
    follower
        .apply(&last, leader.at)
        .expect("the replacement landed");
    follower.at_head(&writer, leader.term, leader.at);
    assert!(!lag.unsynced_at(leader.at));
    assert!(!passes(&store, 7, 0, leader.at));
    assert!(election::taken(&store, leader.term + 1));
    assert!(passes(&store, 8, 0, leader.at));
    assert!(matches!(
        follower.apply(&last, leader.at),
        Err(Halt::Lost(_))
    ));
    assert!(
        !passes(&store, 8, 0, leader.at),
        "a late copy cannot erase the new charge"
    );
}

#[test]
fn a_reconnect_cannot_shorten_the_tail_announced_with_the_first_limit() {
    let leader = Leader::leading();
    let source = source(&leader);
    assert!(passes(&leader.store, 7, 10, leader.at));
    let mut feed = follows_from(&source, &leader, START, true);
    let _worker = leader.writes(0);
    let mut first = batch(feed.look(leader.at));
    first.events.truncate(first.events.len() - 2);
    assert_eq!(copies(&first).len(), 1);
    let (store, follower) = standby();
    follower.apply(&first, leader.at).expect("the tenant copy");
    let before = follower.place();
    drop(feed);

    let mut resumed = follows_from(&source, &leader, before, true);
    follower.expect_copies(true);
    let rest = batch(resumed.look(leader.at));
    assert_eq!(rest.events.len(), 2, "the admission copy and the worker");
    let mut short = rest.clone();
    short.events.truncate(1);
    short.head_seq = short.first_seq;
    assert!(matches!(
        follower.apply(&short, leader.at),
        Err(Halt::Unread(_))
    ));
    assert_eq!(follower.place(), before);
    let (writer, lag) = Lag::new(3 * BEAT);
    writer.follow();
    writer.of_one_take();
    follower.at_head(&writer, leader.term, leader.at);
    assert!(lag.unsynced_at(leader.at));
    follower.apply(&rest, leader.at).expect("the whole tail");
    follower.at_head(&writer, leader.term, leader.at);
    assert!(!lag.unsynced_at(leader.at));
    assert!(!passes(&store, 8, 1, leader.at));
}

#[test]
fn an_invalid_live_copy_moves_neither_the_log_nor_the_spending() {
    let leader = Leader::leading();
    let source = source(&leader);
    assert!(passes(&leader.store, 7, 0, leader.at));
    let (store, follower) = standby();
    let mut feed = follows_from(&source, &leader, START, true);
    follower
        .apply(&batch(feed.look(leader.at)), leader.at)
        .expect("the baseline");
    let before = follower.place();
    assert!(passes(&leader.store, 8, 0, leader.at));
    let now = leader.at + BEAT;
    let live = batch(feed.look(now));
    let valid = copies(&live)[0];
    assert_eq!(valid.tenant_fingerprints, [7, 8]);
    for head_seq in [0, before.seq] {
        let wrong = proto::ReplicationBatch {
            head_seq,
            ..live.clone()
        };
        assert!(matches!(follower.apply(&wrong, now), Err(Halt::Unread(_))));
        assert_eq!(follower.place(), before);
    }
    for bad in [
        proto::RateLimitCopy {
            generation: 2,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            digest: String::new(),
            ..valid.clone()
        },
        proto::RateLimitCopy {
            admission: "other".to_owned(),
            ..valid.clone()
        },
        proto::RateLimitCopy {
            limit_index: 1,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            by: 0,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            amount_mask: 2,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            refund_mask: 1 << 16,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            source_seq: before.seq,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            page: 1,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            last_page: false,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            replacement_seq: live.head_seq + 1,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            tenant_fingerprints: vec![8, 8],
            ..valid.clone()
        },
        proto::RateLimitCopy {
            spent: vec![1.0, f64::NAN],
            ..valid.clone()
        },
    ] {
        let mut wrong = live.clone();
        wrong.events[0].event = Some(Sent::RateLimits(bad));
        assert!(matches!(follower.apply(&wrong, now), Err(Halt::Unread(_))));
        assert_eq!(follower.place(), before);
        assert!(!passes(&store, 7, 0, now));
    }
    follower.apply(&live, now).expect("the right copy");
    assert!(!passes(&store, 8, 0, now));
}

#[test]
fn a_partial_or_mismatched_snapshot_changes_neither_the_policy_nor_the_cut() {
    let leader = Leader::leading();
    let source = source(&leader);
    assert!(passes(&leader.store, 7, 0, leader.at));
    let mut feed = follows_from(&source, &leader, past_the_head(&leader), true);
    assert!(batch(feed.look(leader.at)).resync_required);
    let first = batch(feed.look(leader.at));
    let tenants = batch(feed.look(leader.at));
    let admission = batch(feed.look(leader.at));
    let (store, follower) = standby();
    let start = || {
        let mut staged = follower.staging();
        assert!(staged
            .take(&first, leader.at)
            .expect("the policy")
            .is_none());
        staged
    };
    follower.expect_copies(false);
    assert!(start().take(&tenants, leader.at).is_err());
    follower.expect_copies(true);
    let part = tenants.snapshot.as_ref().expect("a tenant page");
    for mixed in [
        proto::ReplicationSnapshot {
            workers: vec![proto::WorkerRow::default()],
            ..part.clone()
        },
        proto::ReplicationSnapshot {
            loads: vec![proto::LoadSample::default()],
            ..part.clone()
        },
        proto::ReplicationSnapshot {
            generation: Some(Box::default()),
            ..part.clone()
        },
    ] {
        let batch = proto::ReplicationBatch {
            snapshot: Some(mixed),
            ..tenants.clone()
        };
        let refused = start().take(&batch, leader.at).expect_err("a mixed page");
        assert_eq!(refused.path, "batch.snapshot.rate_limits");
    }
    let mut wrong = tenants.clone();
    let page = wrong
        .snapshot
        .as_mut()
        .expect("the part")
        .rate_limits
        .as_mut()
        .expect("the page");
    page.page = 1;
    assert!(start().take(&wrong, leader.at).is_err());
    let mut short = tenants.clone();
    short.snapshot.as_mut().expect("the part").last = true;
    let (cut, policy, received) = start()
        .take(&short, leader.at)
        .expect("a page")
        .expect("last");
    assert!(follower.restore(cut, policy.as_ref(), received).is_err());
    let mut other = admission;
    other
        .snapshot
        .as_mut()
        .expect("the part")
        .rate_limits
        .as_mut()
        .expect("the page")
        .digest
        .clear();
    let mut staged = start();
    assert!(staged
        .take(&tenants, leader.at)
        .expect("the tenants")
        .is_none());
    let (cut, policy, received) = staged
        .take(&other, leader.at)
        .expect("a page")
        .expect("last");
    assert!(follower.restore(cut, policy.as_ref(), received).is_err());
    assert_eq!(follower.place(), START);
    assert_eq!(store.snapshot().spec().generation(), 0);
}

#[test]
fn a_standby_with_its_own_limits_restores_from_a_leader_that_runs_none() {
    let leader = Leader::leading();
    let source = leader.replication().telling(policies(&leader.store));
    // A policy with no limit, applied past the door: no document to send.
    leader
        .store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let mut feed = follows_from(&source, &leader, past_the_head(&leader), true);
    assert!(batch(feed.look(leader.at)).resync_required);
    let (parts, cut) = source
        .restore(leader.term, leader.at, true)
        .expect("the leader's cut")
        .expect("a cut with no copy pages");
    let first = batch(feed.part(parts, leader.at));
    let part = first.snapshot.as_ref().expect("part zero");
    assert!(part.last && part.rate_limits.is_none() && part.generation.is_none());

    let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let own = policies(&store);
    own.apply(POLICY.into(), Format::Yaml)
        .expect("the standby's own limits");
    let follower = Follower::new(Arc::clone(&store), log, holder(&store)).through(own);
    follower.expect_copies(true);
    let (stored, policy, spending) = follower
        .staging()
        .take(&first, leader.at)
        .expect("one part")
        .expect("the whole snapshot");
    assert_eq!(stored.at, cut.at);
    assert!(policy.is_none());
    assert!(follower
        .restore(stored, None, spending)
        .expect("no copy is owed"));
    let (writer, lag) = Lag::new(3 * BEAT);
    writer.follow();
    writer.of_one_take();
    follower.at_head(&writer, leader.term, leader.at);
    assert!(
        !lag.unsynced_at(leader.at),
        "its own limits wait for no copy"
    );
    assert_eq!(store.snapshot().spec().generation(), 1);
}

const PLAIN: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    pick: random\nbindings:\n  - profile: p\n";

#[test]
fn a_leader_with_limits_and_no_document_to_send_refuses_the_cut() {
    let leader = Leader::leading();
    // The store runs limits a door of its own applied; the door the
    // replication sends from has no document.
    policies(&leader.store)
        .apply(POLICY.into(), Format::Yaml)
        .expect("the rate limits");
    let source = leader.replication().telling(policies(&leader.store));
    let refused = source
        .restore(leader.term, leader.at, true)
        .expect_err("no snapshot without the counts");
    assert_eq!(refused.code(), Code::FailedPrecondition, "{refused:?}");
    // A standby that takes no copies is sent the store alone.
    assert!(source.restore(leader.term, leader.at, false).is_ok());
}

#[test]
fn an_empty_set_of_an_older_policy_waits_for_the_next_sample() {
    let leader = Leader::leading();
    let documents = policies(&leader.store);
    documents
        .apply(PLAIN.into(), Format::Yaml)
        .expect("a policy with no limit");
    let source = leader.replication().telling(Arc::clone(&documents));
    let empty = source
        .sample(leader.term, leader.at, true)
        .expect("an empty set");
    documents
        .apply(POLICY.into(), Format::Yaml)
        .expect("the first limits");
    let pages = Pages::new(documents.standing_sent(), Some(empty), true).expect("no refusal");
    assert!(
        pages.is_none(),
        "the new document is not sent without its counts"
    );
    let set = source
        .sample(leader.term, leader.at, false)
        .expect("the new set");
    let pages = Pages::new(documents.standing_sent(), Some(set), true).expect("no refusal");
    assert!(pages.is_some(), "the next sample counts the document");
}

#[test]
fn each_pointer_lands_when_its_own_replacement_is_acknowledged() {
    let leader = Leader::leading();
    let mut feed = leader.feed(Position { seq: 5, term: 1 }, RING);
    // The stream sent through 50: pointers at 10 and 30, replaced at 20 and 40.
    feed.place.seq = 50;
    feed.owe(10, 20);
    feed.owe(30, 40);
    feed.ack(20);
    assert_eq!(feed.said.load(Ordering::Relaxed), 20, "the first is paid");
    feed.ack(35);
    assert_eq!(feed.said.load(Ordering::Relaxed), 29, "the second is owed");
    feed.ack(40);
    assert_eq!(feed.said.load(Ordering::Relaxed), 40);
}

#[test]
fn a_pointer_to_a_pointer_lands_with_the_last_replacement() {
    let leader = Leader::leading();
    let mut feed = leader.feed(Position { seq: 5, term: 1 }, RING);
    // The copy at 20 replaces the pointer at 10, and was sent as a pointer to 30.
    feed.place.seq = 40;
    feed.owe(10, 20);
    feed.owe(20, 30);
    feed.ack(20);
    assert_eq!(feed.said.load(Ordering::Relaxed), 9, "the counts are at 30");
    feed.ack(30);
    assert_eq!(feed.said.load(Ordering::Relaxed), 30);
}

#[test]
fn a_stale_ack_after_a_restore_leaves_the_mark_until_the_restores_own() {
    let leader = Leader::leading();
    let _id = leader.writes(3);
    let mut feed = leader.feed(Position { seq: 1, term: 1 }, RING);
    let (parts, cut) = feed
        .source
        .restore(leader.term, leader.at, false)
        .expect("the leader's cut")
        .expect("room for a restore");
    let at = cut.at;
    drop(cut);
    let last = batch(feed.part(parts, leader.at));
    assert!(last.snapshot.expect("one part").last);
    let stale = at.seq - 1;
    assert!(stale > 1, "the stale ack is above the place sent before");
    feed.ack(stale);
    assert_eq!(
        feed.said.load(Ordering::Relaxed),
        1,
        "the restore is owed: only the place sent before it lands"
    );
    feed.ack(at.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), at.seq);
}

/// The feed at `place`, restored to the leader's head: the cut's place.
fn restored(leader: &Leader, place: Position, vouched: bool) -> (Feed, Position) {
    let mut feed = leader.feed(place, RING);
    feed.vouched = vouched;
    let (parts, cut) = feed
        .source
        .restore(leader.term, leader.at, false)
        .expect("the leader's cut")
        .expect("room for a restore");
    let at = cut.at;
    drop(cut);
    assert!(
        batch(feed.part(parts, leader.at))
            .snapshot
            .expect("one part")
            .last
    );
    (feed, at)
}

#[test]
fn an_ack_of_a_place_sent_before_a_restore_still_meets_a_hand_off() {
    let leader = Leader::leading();
    let _id = leader.writes(3);
    let place = Position { seq: 2, term: 1 };
    let (mut feed, at) = restored(&leader, place, true);
    assert!(at.seq > place.seq);
    // The acknowledgement of 2 was on its way when the snapshot was sent.
    feed.ack(place.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), place.seq);
}

#[test]
fn a_pointer_owed_before_a_restore_holds_a_stale_ack_after_it() {
    let leader = Leader::leading();
    let _id = leader.writes(3);
    let mut feed = leader.feed(Position { seq: 2, term: 1 }, RING);
    let (parts, cut) = feed
        .source
        .restore(leader.term, leader.at, false)
        .expect("the leader's cut")
        .expect("room for a restore");
    let at = cut.at;
    drop(cut);
    assert!(at.seq >= 3);
    // A pointer at 1 sent before the restore; its replacement at 3 never landed.
    feed.owe(1, 3);
    assert!(
        batch(feed.part(parts, leader.at))
            .snapshot
            .expect("one part")
            .last
    );
    feed.ack(2);
    assert_eq!(
        feed.said.load(Ordering::Relaxed),
        0,
        "the pointer is still owed"
    );
    feed.ack(at.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), at.seq);
}

#[test]
fn a_standby_restored_again_and_again_unacknowledged_holds_a_bounded_count_of_debts() {
    let leader = Leader::leading();
    let _id = leader.writes(3);
    let place = Position { seq: 2, term: 1 };
    let (mut feed, mut at) = restored(&leader, place, true);
    let mut before = at;
    // Writes go on and each restore ends unacknowledged.
    for _ in 0..3 * DEBTS {
        let _id = leader.writes(1);
        before = at;
        let (parts, cut) = feed
            .source
            .restore(leader.term, leader.at, false)
            .expect("the leader's cut")
            .expect("room for a restore");
        at = cut.at;
        drop(cut);
        assert!(
            batch(feed.part(parts, leader.at))
                .snapshot
                .expect("one part")
                .last
        );
        assert!(feed.owed.len() <= DEBTS, "{:?}", feed.owed);
    }
    assert_eq!(feed.owed.len(), DEBTS);
    // The acknowledgement before them all still meets a hand-off,
    feed.ack(place.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), place.seq);
    // and so does the late one of the restore before the last.
    feed.ack(before.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), before.seq);
    feed.ack(at.seq);
    assert!(feed.owed.is_empty());
    assert_eq!(feed.said.load(Ordering::Relaxed), at.seq);
}

#[test]
fn each_pointer_sent_before_a_restore_keeps_its_own_replacement() {
    let leader = Leader::leading();
    let _id = leader.writes(45);
    let mut feed = leader.feed(Position { seq: 2, term: 1 }, RING);
    let (parts, cut) = feed
        .source
        .restore(leader.term, leader.at, false)
        .expect("the leader's cut")
        .expect("room for a restore");
    let at = cut.at;
    drop(cut);
    assert!(at.seq > 41);
    // The stream sent through 41: pointers at 10 and 30, replaced at 20 and 40.
    feed.place.seq = 41;
    feed.owe(10, 20);
    feed.owe(30, 40);
    assert!(
        batch(feed.part(parts, leader.at))
            .snapshot
            .expect("one part")
            .last
    );
    // The acknowledgement of 20 was on its way: the hand-off waiting for 10 is met.
    feed.ack(20);
    assert_eq!(feed.said.load(Ordering::Relaxed), 20);
    feed.ack(at.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), at.seq);
}

#[test]
fn a_restore_that_takes_no_copies_cuts_once_under_a_moving_policy() {
    let leader = Leader::leading();
    let source = source(&leader);
    let documents = Arc::clone(source.documents.as_ref().expect("a policy"));
    let profiles = ["turns", "rounds"];
    let mut applies = 0;
    let restored = source.restore_between(leader.term, leader.at, false, || {
        // A policy lands after each cut.
        let document = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  {name}:\n    filter: [healthy]\n    pick: round-robin\nbindings:\n  - {{ match: {{ model: \"*\" }}, profile: {name} }}\n",
            name = profiles[applies % 2]
        );
        applies += 1;
        documents
            .apply(document.into(), Format::Yaml)
            .expect("a policy with no limit");
    });
    assert!(restored.expect("one cut").is_some());
    assert_eq!(applies, 1, "the cut is taken once");
}

#[test]
fn a_late_ack_of_the_first_restore_lands_after_a_second() {
    let leader = Leader::leading();
    let _id = leader.writes(3);
    let place = Position { seq: 2, term: 1 };
    let (mut feed, first) = restored(&leader, place, true);
    let _id = leader.writes(1);
    let (parts, cut) = feed
        .source
        .restore(leader.term, leader.at, false)
        .expect("the leader's cut")
        .expect("room for a restore");
    let second = cut.at;
    drop(cut);
    assert!(second.seq > first.seq);
    assert!(
        batch(feed.part(parts, leader.at))
            .snapshot
            .expect("one part")
            .last
    );
    // The first restore's acknowledgement was on its way when the second
    // was sent: a hand-off waiting for the first is met.
    feed.ack(first.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), first.seq);
    feed.ack(second.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), second.seq);
}

#[test]
fn a_pointer_settled_by_the_place_before_a_restore_lands_with_that_place() {
    let leader = Leader::leading();
    let _id = leader.writes(3);
    let place = Position { seq: 2, term: 1 };
    let mut feed = leader.feed(place, RING);
    // A pointer at 1 whose replacement at 2 was sent before the restore.
    feed.owe(1, 2);
    let (parts, cut) = feed
        .source
        .restore(leader.term, leader.at, false)
        .expect("the leader's cut")
        .expect("room for a restore");
    let at = cut.at;
    drop(cut);
    assert!(
        batch(feed.part(parts, leader.at))
            .snapshot
            .expect("one part")
            .last
    );
    feed.ack(place.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), place.seq);
    feed.ack(at.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), at.seq);
}

#[test]
fn a_policy_applied_inside_a_restore_is_cut_again_under_it() {
    let leader = Leader::leading();
    let source = source(&leader);
    assert!(passes(&leader.store, 7, 10, leader.at));
    let documents = Arc::clone(source.documents.as_ref().expect("a policy"));
    let unlimited = r#"apiVersion: smg.policy/v1
profiles:
  turns:
    filter: [healthy]
    pick: round-robin
bindings:
  - { match: { model: "*" }, profile: turns }
"#;
    let before = leader.log.head();
    let mut applied = false;
    let (_parts, cut) = source
        .restore_between(leader.term, leader.at, true, || {
            // The last limit leaves between the first cut and its reads.
            if !applied {
                applied = true;
                documents
                    .apply(unlimited.into(), Format::Yaml)
                    .expect("a policy with no limit");
            }
        })
        .expect("the leader's cut")
        .expect("room for a restore");
    assert!(applied);
    assert_ne!(leader.log.head(), before, "the apply is journaled");
    assert_eq!(cut.at, leader.log.head(), "the cut is taken again");
}

#[test]
fn a_place_the_log_never_held_lands_only_with_the_restore() {
    let leader = Leader::leading();
    let _id = leader.writes(3);
    let place = Position { seq: 2, term: 1 };
    let (mut feed, at) = restored(&leader, place, false);
    feed.ack(place.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), 0);
    feed.ack(at.seq);
    assert_eq!(feed.said.load(Ordering::Relaxed), at.seq);
}

#[test]
fn a_debt_past_the_bound_still_follows_its_replacement() {
    let leader = Leader::leading();
    let mut feed = leader.feed(Position { seq: 9, term: 1 }, RING);
    // One batch sends nine limits as pointers: 10 + i to 100 + i.
    for limit in 0..9 {
        feed.owe(10 + limit, 100 + limit);
    }
    // Limit 0's replacement at 100 goes out as a pointer to 200, in a
    // batch through 150 that the standby acknowledges.
    feed.place.seq = 99;
    feed.owe(100, 200);
    feed.place.seq = 150;
    feed.ack(150);
    assert_eq!(
        feed.said.load(Ordering::Relaxed),
        9,
        "limit 0 is due at 200"
    );
    feed.place.seq = 200;
    feed.ack(200);
    assert_eq!(feed.said.load(Ordering::Relaxed), 200);
}

#[test]
fn replay_keeps_each_debt_past_the_bound() {
    let leader = Leader::leading();
    let mut feed = leader.feed(Position { seq: 5, term: 1 }, RING);
    // Nine pointers sent and replaced: 10 to 20, 30 to 40, and so on.
    feed.place.seq = 200;
    for pair in 0..9 {
        feed.owe(10 + 20 * pair, 20 + 20 * pair);
    }
    assert_eq!(feed.owed.len(), 9);
    // A late acknowledgement of 20 meets a hand-off waiting for 10.
    feed.ack(20);
    assert_eq!(feed.said.load(Ordering::Relaxed), 20);
    // Nine pointers at 10..=18 to 20..=28 not yet sent; 20 then goes
    // out as a pointer to 40.
    let mut feed = leader.feed(Position { seq: 9, term: 1 }, RING);
    for limit in 0..9 {
        feed.owe(10 + limit, 20 + limit);
    }
    feed.place.seq = 19;
    feed.owe(20, 40);
    feed.place.seq = 30;
    feed.ack(28);
    assert_eq!(
        feed.said.load(Ordering::Relaxed),
        9,
        "the copy at 10 lands at 40"
    );
}

#[test]
fn a_long_chain_of_pointers_holds_one_debt() {
    let leader = Leader::leading();
    let mut feed = leader.feed(Position { seq: 5, term: 1 }, RING);
    feed.place.seq = 2_000;
    // Each replacement is itself a pointer to the next copy, and the
    // standby acknowledges each one in between.
    for step in 1..=100 {
        feed.owe(10 * step, 10 * (step + 1));
        feed.ack(10 * step + 5);
    }
    assert_eq!(feed.owed, vec![(10, 1_010)]);
    assert_eq!(feed.said.load(Ordering::Relaxed), 9);
    feed.ack(1_010);
    assert!(feed.owed.is_empty());
    assert_eq!(feed.said.load(Ordering::Relaxed), 1_010);
}

#[test]
fn a_restore_reads_its_limits_and_document_under_one_policy() {
    // A rate-limited policy stands in the store with no document; an
    // apply of a policy with no limit lands between the two reads. The
    // reads are made again under the new policy: no limit, and its document.
    let generation = Cell::new(1_u64);
    let mut reads = 0;
    let read = || {
        reads += 1;
        if reads == 1 {
            let limited = true;
            generation.set(2);
            Ok((limited, None))
        } else {
            Ok((false, Some(proto::GenerationEvent::default())))
        }
    };
    let (limited, document) = one_policy(|| generation.get(), read).expect("one policy");
    assert!(!limited);
    assert!(document.is_some());
    // A policy that moves under every read refuses the restore.
    let moving = Cell::new(0_u64);
    let refused = one_policy(
        || {
            moving.set(moving.get() + 1);
            moving.get()
        },
        || Ok(()),
    )
    .expect_err("no read under one policy");
    assert_eq!(refused.code(), Code::Unavailable);
}

#[test]
fn a_standby_that_takes_copies_stands_at_nothing_before_the_joins_sample() {
    let leader = Leader::leading();
    let source = source(&leader);
    let place = leader.log.head();
    let take = leads(&source.fence, leader.term, leader.at).expect("the replica leads the term");
    let hello = proto::ReplicaHello {
        last_applied_seq: place.seq,
        last_applied_term: place.term,
        rate_limit_copies: true,
        ..proto::ReplicaHello::default()
    };
    let _feed = Feed::join(&source, STANDBY, leader.term, take, &hello, leader.at);
    assert_eq!(
        source.standing.said(leader.term, STANDBY, place.seq),
        Some(false)
    );
}
