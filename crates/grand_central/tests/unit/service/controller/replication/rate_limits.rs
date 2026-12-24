use std::cell::Cell;

use tonic::metadata::MetadataMap;

use super::*;
use crate::{
    engine::framework::{
        admission::booked::Key,
        limits::{judge, spending, Charged, TENANTS},
    },
    service::controller::{
        decision_slots::tests::preset,
        frame_loads::tests::silent,
        gateways::tests::lease,
        lifecycle,
        policy::generations::Format,
        replication::{
            rate_limits::Incoming,
            standby::{Follower, Halt, Lag},
        },
        Controller,
    },
    store::{GatewayId, Hand, LookOutcome},
    tracking::lease::{Outcome, Said as LeaseEvent, TransportClass},
};

mod debts;
mod deltas;
mod other_documents;
mod sync_with_copies;

pub(super) const POLICY: &str = r#"apiVersion: smg.policy/v1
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

pub(super) fn policies(store: &Arc<MemoryStore>) -> Arc<Generations> {
    let catalog = Controller::served_catalog(registry::StageRegistry::builtin());
    Arc::new(Generations::new(Arc::clone(store), Arc::new(catalog)))
}

pub(super) fn source(leader: &Leader) -> Replication {
    source_with(leader, POLICY)
}

pub(super) fn source_with(leader: &Leader, policy: &str) -> Replication {
    let documents = policies(&leader.store);
    documents
        .apply(policy.into(), Format::Yaml)
        .expect("the rate limits");
    leader.replication().telling(documents)
}

pub(super) fn follows_from(
    source: &Replication,
    leader: &Leader,
    place: Position,
    copies: bool,
) -> Feed {
    feed_from(source, leader, place, copies, None)
}

pub(super) fn redial(source: &Replication, leader: &Leader, follower: &Follower) -> Feed {
    let (place, take) = follower.place_with_take();
    let mut headers = MetadataMap::new();
    follower.report_spending(place, &mut headers);
    let report = headers.get_bin(RATE_LIMIT_THROUGH);
    feed_from_take(source, leader, place, take.as_ref(), true, report)
}

pub(super) fn standby() -> (Arc<MemoryStore>, Follower) {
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

pub(super) fn receive_baseline(
    source: &Replication,
    leader: &Leader,
    follower: &Follower,
    snapshot: bool,
    received: Instant,
) -> Result<bool, Halt> {
    let place = if snapshot {
        past_the_head(leader)
    } else {
        follower.place()
    };
    let mut feed = follows_from(source, leader, place, true);
    let first = batch(feed.look(leader.at));
    if !snapshot {
        assert_eq!(copies(&first).len(), 2);
        return follower.apply(&first, received).map(|()| true);
    }
    assert!(first.resync_required);
    let mut staged = follower.staging();
    let (cut, told, spending) = (0..4)
        .find_map(|_| {
            staged
                .take(&batch(feed.look(leader.at)), received)
                .expect("a part")
        })
        .expect("the whole snapshot");
    let at = cut.at;
    let restored = follower
        .restore(cut, told.as_ref(), spending)
        .map_err(Halt::Unread)?;
    if restored {
        follower.note_restored(at, &first);
    }
    Ok(restored)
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
    follower.apply(&last, now).expect("the admission limit");
    assert_eq!(follower.place(), leader.log.head());
    follower.at_head(&writer, leader.term, now);
    assert!(!lag.unsynced_at(now));
    assert!(election::taken(&store, leader.term + 1, true));
    assert!(!passes(&store, 7, 0, now));
    assert!(!passes(&store, 8, 1, now));
    assert!(passes(&store, 8, 0, now));
}

#[test]
fn an_old_leaders_completion_cannot_refund_its_successors_spending() {
    for (snapshot, queued, empty_cut) in [
        (false, true, false),
        (false, false, false),
        (true, true, false),
        (true, false, false),
        (false, true, true),
        (true, true, true),
    ] {
        let mut leader = Leader::leading();
        let original = source(&leader);
        let store = &leader.store;
        assert!(lifecycle::tells(store, &leader.objects, silent()));
        assert!(passes(store, 7, 10, leader.at));
        assert!(leader.elector.release().expect("the old lease"));
        let follower = Follower::new(Arc::clone(store), Arc::clone(&leader.log), leader.objects())
            .through(original.documents.expect("the old policy"));
        follower.expect_copies(true);

        let mut next = Leader::leading();
        let source = source(&next);
        assert_eq!(next.log.head(), follower.place());
        assert!(next.elector.release().expect("the first term"));
        let Ok(TickOutcome::Acquired { term }) = next.elector.tick(next.at) else {
            panic!("the next term");
        };
        next.term = term;
        next.store.set_term(term);
        let before_copies = next.store.checkpoint();
        assert!(passes(&next.store, 17, 10, next.at));
        let mut feed = follows_from(&source, &next, follower.place(), true);
        let mut baseline = batch(feed.look(next.at));
        let mut feed = follows_from(&source, &next, past_the_head(&next), true);
        assert!(batch(feed.look(next.at)).resync_required);
        let parts = [(); 3].map(|()| batch(feed.look(next.at)));

        let gateway = GatewayId(1);
        let mut record = lease(gateway, 1, leader.at);
        record.term = leader.term;
        let world = store.snapshot();
        record.lease.generation = world.spec().generation();
        let on = world.spec().engine().admitted().expect("the admission");
        let charge = Charged::first(on.limits_of(0), 0, 0b10, 7, 10);
        assert!(charge.any());
        let issued = store
            .issue_decided(record, |held| {
                assert!(on.charged(Key::Lease(held.id.0), charge));
            })
            .expect("a charge under the old term");
        let mut decider = store.at_work();
        assert_eq!(decider.look(), LookOutcome::Quiet);
        let mut outcome = Outcome::reported(200, TransportClass::Ok);
        outcome.tokens_in = 1;
        let complete = || {
            store.hand(
                &Hand::new(gateway),
                issued.id,
                LeaseEvent::Completed(outcome),
            );
        };
        if queued {
            complete();
        }
        if empty_cut {
            let at = before_copies.at;
            assert_eq!(
                follower.restore(before_copies, None, Incoming::default()),
                Ok(true)
            );
            assert!(
                store.longest_on_file(0, None).1,
                "the old charge is still on file"
            );
            baseline
                .events
                .retain(|row| matches!(row.event, Some(Sent::RateLimits(_))));
            baseline.first_seq = at.seq + 1;
        }
        let restore = || {
            let mut staged = follower.staging();
            let (cut, told, spending) = parts
                .iter()
                .find_map(|part| staged.take(part, leader.at).expect("a valid part"))
                .expect("the whole snapshot");
            let document = told.as_ref().filter(|_| !empty_cut);
            follower
                .restore(cut, document, spending)
                .expect("the same policy")
        };
        if snapshot {
            assert!(!restore(), "the old file still has work");
        } else {
            let Err(Halt::Lost(at)) = follower.apply(&baseline, leader.at) else {
                panic!("replay must stop before the first copy");
            };
            assert_eq!(at.seq, copies(&baseline)[0].source_seq);
            baseline
                .events
                .retain(|row| matches!(row.event, Some(Sent::RateLimits(_))));
            baseline.first_seq = at.seq;
        }
        assert_eq!(store.term(), term);
        assert!(
            store.finish_term(|| false),
            "the election ends the old leases"
        );
        assert_eq!(
            passes(store, 9, 8, leader.at),
            queued,
            "only a queued end refunds the old charge"
        );
        if snapshot {
            assert!(restore());
        } else {
            follower
                .apply(&baseline, leader.at)
                .expect("the remaining copies");
        }
        if !queued {
            complete();
        }
        decider.apply();
        assert!(!passes(store, 17, 0, leader.at), "the successor's tenant");
        assert!(
            !passes(store, 8, 1, leader.at),
            "snapshot {snapshot}, queued {queued}, empty cut {empty_cut}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_copy_refills_from_receipt_even_when_an_earlier_event_delays_installation() {
    let leader = Leader::leading();
    let source = source(&leader);
    assert!(passes(&leader.store, 7, 10, leader.at));
    assert!(!passes(&leader.store, 8, 1, leader.at));
    for snapshot in [false, true] {
        let (store, follower) = standby();
        let received = stream_now();
        tokio::time::advance(7 * BEAT).await;
        assert_eq!(
            receive_baseline(&source, &leader, &follower, snapshot, received),
            Ok(true)
        );
        let world = store.snapshot();
        let on = world.spec().engine().admitted().expect("the admission");
        let (_, spent, ..) = spending::sample(&on.limits_of(0)[1], 0).expect("installed spending");
        assert!(
            (8.0..9.0).contains(&spent[0]),
            "{spent:?}, snapshot {snapshot}"
        );
        assert!(!passes(&store, 8, 2, stream_now()));
        assert!(
            passes(&store, 8, 1, stream_now()),
            "one token refills in six seconds, snapshot {snapshot}"
        );
    }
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
    feed.ack(claimed.seq);
    assert_eq!(
        source.standing.said(leader.term, STANDBY, claimed.seq),
        Some(false),
        "a place the leader never sent"
    );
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

    for refusal in 1..=100 {
        let at = now + (BEAT / 100) * refusal;
        assert!(!passes(&leader.store, 1, 0, at));
    }
    assert!(batch(one.look(now + BEAT)).events.is_empty());
    assert_eq!(leader.log.head().seq, before.seq + 1);
}

#[test]
fn a_join_between_sampling_and_replay_needs_no_snapshot() {
    let leader = Leader::leading();
    let source = source(&leader);
    let mut feed = follows_from(&source, &leader, START, true);
    let initial = batch(feed.look(leader.at));
    let wake = source
        .sample(leader.term, leader.at, false, || leader.at)
        .expect("the first stream's sample")
        .wake(leader.at + BEAT);
    assert!(passes(&leader.store, 7, 0, leader.at));
    let _joining = follows_from(&source, &leader, START, true);
    let live = batch(feed.replay(leader.at, wake, || leader.at + BEAT / 4));
    assert!(!live.resync_required);
    assert_eq!(live.first_seq, initial.head_seq + 1);
    assert_eq!(copies(&live)[0].tenant_fingerprints, [7]);
    assert_eq!(copies(&live)[0].age_micros, 250_000);
}

#[test]
fn a_new_policys_entry_waits_for_a_sample_released_after_the_look_sampled() {
    let leader = Leader::leading();
    let documents = policies(&leader.store);
    documents
        .apply(PLAIN.into(), Format::Yaml)
        .expect("a policy with no limit");
    let source = leader.replication().telling(Arc::clone(&documents));
    let mut feed = follows_from(&source, &leader, START, true);
    let _ = feed.look(leader.at);
    documents
        .apply(POLICY.into(), Format::Yaml)
        .expect("the first limits");
    source.release_old_samples();
    assert!(source.samples.lock().is_none());
    let placed = feed.place;
    let step = feed.replay(leader.at, leader.at + BEAT, || leader.at);
    assert!(
        matches!(step, Step::Idle),
        "the generation goes out with its counts: {step:?}"
    );
    assert_eq!(feed.place, placed);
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
        .restore(leader.term, || leader.at, true)
        .expect("the leader's cut")
        .expect("room for a restore");
    assert_eq!(cut.at, leader.log.head());
    let mut older = follows_from(&source, &leader, past_the_head(&leader), false);
    assert!(batch(older.look(leader.at)).resync_required);
    let (without_copies, _) = source
        .restore(leader.term, || leader.at, false)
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
        Some(&documents.standing_sent())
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
    assert!(election::taken(&store, leader.term + 1, true));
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
    assert!(election::taken(&store, leader.term + 1, true));
    for key in [keys[0], keys[TENANTS - 1]] {
        assert!(!passes(&store, key, 0, leader.at));
    }
}

#[test]
fn every_copy_ages_through_the_scan_even_when_an_older_sample_is_still_in_flight() {
    for snapshot in [false, true] {
        let leader = Leader::leading();
        let source = source(&leader);
        let at = leader.at;
        let place = if snapshot {
            past_the_head(&leader)
        } else {
            leader.log.head()
        };
        let mut feed = follows_from(&source, &leader, place, true);
        if snapshot {
            assert!(batch(feed.look(at)).resync_required);
            assert_eq!(batch(feed.look(at)).snapshot.expect("the cut").part, 0);
        } else {
            feed.backlog = 1;
            let first = batch(feed.look(at));
            assert_eq!(copies(&first)[0].limit_index, 0);
            feed.ack(first.first_seq);
        }

        assert!(passes(&leader.store, 7, 10, at));
        let started = at + BEAT;
        let sent = started + Duration::from_millis(125);
        let clock = Cell::new(started);
        let next = batch(feed.look_with(|| clock.replace(sent)));
        let copy = if snapshot {
            next.snapshot
                .as_ref()
                .and_then(|part| part.rate_limits.as_deref())
                .expect("a page")
        } else {
            copies(&next)[0]
        };
        assert_eq!(copy.age_micros, 1_125_000, "snapshot {snapshot}");
        assert_eq!(copy.replacement_seq, 0);
        assert!(copy.source_seq < next.head_seq);
    }
}

#[test]
fn a_copy_a_frame_left_out_leads_the_next_frame_whatever_a_later_sample_journals() {
    let leader = Leader::leading();
    let amounts = concat!(
        "tokens_per_minute: 1, output_tokens_per_minute: 1, uncached_tokens_per_minute: 1, ",
        "cached_tokens_per_minute: 1, input_tokens_per_minute: 1"
    );
    let policy = POLICY
        .replace(
            "requests_per_minute: 1",
            &format!("requests_per_minute: 1, {amounts}"),
        )
        .replace(
            "shared: true, tokens_per_minute: 10",
            &format!("requests_per_minute: 2, {amounts}"),
        );
    let documents = policies(&leader.store);
    documents
        .apply(policy.into_bytes(), Format::Yaml)
        .expect("two tenant limits");
    let source = leader.replication().telling(documents);
    let tenant = |n: u64| n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    // Two copies of this many tenants outweigh one frame.
    for n in 1..=60_000 {
        assert!(passes(&leader.store, tenant(n), 0, leader.at));
    }
    let mut feed = follows_from(&source, &leader, START, true);
    let first = batch(feed.look(leader.at));
    let limits: Vec<_> = copies(&first).iter().map(|copy| copy.limit_index).collect();
    assert_eq!(limits, [0]);
    assert!(passes(&leader.store, tenant(60_001), 0, leader.at));
    let next = batch(feed.look(leader.at + BEAT));
    let sent = copies(&next);
    assert_eq!(sent.len(), 1);
    assert_eq!((sent[0].limit_index, sent[0].replacement_seq), (1, 0));
    assert_eq!(sent[0].tenant_fingerprints.len(), 60_000);
    assert!(
        feed.copying.is_none(),
        "the stream releases the completed sample"
    );
    feed.ack(next.first_seq);
    let following = batch(feed.look(leader.at + BEAT));
    let copy = copies(&following)[0];
    assert_eq!(
        (copy.limit_index, copy.tenant_fingerprints.len()),
        (0, 60_001)
    );
    assert!(feed.copying.is_some());
    assert!(batch(feed.resync(Why::Backlog(RING), leader.at + BEAT)).resync_required);
    assert!(
        feed.copying.is_none(),
        "a restore replaces the unfinished sample"
    );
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
    // A pointer's acknowledgement is no spending: a StepDown waits for the copy it points to.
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
    let mut resumed = redial(&source, &leader, &follower);
    follower.expect_copies(true);
    let place = follower.place().seq;
    assert_eq!(resumed.said.load(Ordering::Relaxed), 0);
    assert_eq!(
        source.standing.said(leader.term, STANDBY, place),
        Some(false),
        "the missing tenant baseline still needs its replacement"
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
    assert!(election::taken(&store, leader.term + 1, true));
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
fn a_redial_completes_the_copies_its_first_frame_left_out() {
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
    let mut resumed = redial(&source, &leader, &follower);
    follower.expect_copies(true);
    let rest = batch(resumed.look(leader.at));
    assert_eq!(rest.events.len(), 2, "the admission copy and the worker");
    assert_eq!(rest.first_seq, before.seq + 1);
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
    leader
        .store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let mut feed = follows_from(&source, &leader, past_the_head(&leader), true);
    feed.snapshot_generation = true;
    assert!(batch(feed.look(leader.at)).resync_required);
    let (parts, cut) = source
        .restore(leader.term, || leader.at, true)
        .expect("the leader's cut")
        .expect("a cut with no copy pages");
    let first = batch(feed.part(parts, leader.at));
    let part = first.snapshot.as_ref().expect("part zero");
    assert!(part.last && part.rate_limits.is_none());
    assert_eq!(
        part.generation.as_deref(),
        Some(&worker_wire::generation_told(1))
    );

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
    assert_eq!(policy, Some(worker_wire::generation_told(1)));
    assert!(follower
        .restore(stored, policy.as_ref(), spending)
        .expect("no copy is owed"));
    let (writer, lag) = Lag::new(3 * BEAT);
    writer.follow();
    writer.of_one_take();
    follower.at_head(&writer, leader.term, leader.at);
    assert!(
        !lag.unsynced_at(leader.at),
        "its own limits wait for no copy"
    );
    let restored = follower.place();
    assert_eq!(restored, cut.at);
    let mut headers = MetadataMap::new();
    follower.report_spending(restored, &mut headers);
    assert!(!headers.contains_key(RATE_LIMIT_THROUGH));
    assert_eq!(store.snapshot().spec().generation(), 1);
}

pub(super) const PLAIN: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    pick: random\nbindings:\n  - profile: p\n";

#[tokio::test(start_paused = true)]
async fn copies_of_the_same_document_require_the_same_effective_budget() {
    use crate::document::spec::{AppliedSpec, PolicySpec};

    let yaml = POLICY
        .replace("    rate_limits:", "    share: 0.5\n    rate_limits:")
        .replace(
            "requests_per_minute: 1",
            "shared: true, requests_per_minute: 120",
        );
    let mut document: PolicySpec = serde_yaml::from_str(&yaml).expect("a shared budget");
    document.generation = 1;
    let apply = |store: &MemoryStore, half| {
        let spec = if half {
            AppliedSpec::validate(&document)
        } else {
            let catalog = Controller::served_catalog(registry::StageRegistry::builtin());
            AppliedSpec::validate_in(&document, &catalog, &[])
        };
        store
            .apply(spec.expect("a valid policy"))
            .expect("the first policy");
    };
    for (leader_half, standby_half) in [(true, false), (false, true), (true, true), (false, false)]
    {
        let leader = Leader::leading();
        apply(&leader.store, leader_half);
        let documents = policies(&leader.store);
        assert_eq!(documents.standing_sent(), worker_wire::generation_told(1));
        let source = leader.replication().telling(documents);
        let budget = if leader_half { 60 } else { 120 };
        for _ in 0..budget {
            assert!(passes(&leader.store, 7, 0, leader.at));
        }
        assert!(!passes(&leader.store, 7, 0, leader.at));
        for snapshot in [true, false] {
            let (store, follower) = standby();
            apply(&store, standby_half);
            let result = receive_baseline(&source, &leader, &follower, snapshot, stream_now());
            if leader_half == standby_half {
                assert_eq!(result, Ok(true));
                assert_eq!(follower.place(), leader.log.head());
                assert!(election::taken(&store, leader.term + 1, true));
                assert!(!passes(&store, 7, 0, stream_now()));
            } else {
                let Err(Halt::Unread(refused)) = result else {
                    panic!("a different budget, snapshot {snapshot}, leader half {leader_half}");
                };
                if snapshot {
                    assert_eq!(refused.path, "batch.snapshot.rate_limits");
                    assert_eq!(follower.place(), START);
                } else {
                    assert_eq!(refused.path, "batch.events.rate_limits");
                }
                assert!(
                    passes(&store, 7, 0, stream_now()),
                    "the local counters were untouched"
                );
            }
        }
    }
}

#[test]
fn copies_sent_without_a_document_restore_only_a_standby_that_runs_their_policy() {
    let leader = Leader::leading();
    policies(&leader.store)
        .apply(POLICY.into(), Format::Yaml)
        .expect("the rate limits");
    let source = leader.replication().telling(policies(&leader.store));
    assert!(passes(&leader.store, 7, 10, leader.at));
    let mut feed = follows_from(&source, &leader, past_the_head(&leader), true);
    feed.snapshot_generation = true;
    assert!(batch(feed.look(leader.at)).resync_required);
    let parts: Vec<_> = (0..3).map(|_| batch(feed.look(leader.at))).collect();
    let first = parts[0].snapshot.as_ref().expect("part zero");
    assert!(!first.last);
    assert_eq!(
        first.generation.as_deref(),
        Some(&worker_wire::generation_told(1))
    );
    let other = POLICY.replace("tokens_per_minute: 10", "tokens_per_minute: 9");
    for (policy, runs) in [(POLICY.to_owned(), true), (other, false)] {
        let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
        let own = policies(&store);
        own.apply(policy.into_bytes(), Format::Yaml)
            .expect("the standby's own policy");
        let follower = Follower::new(Arc::clone(&store), log, holder(&store)).through(own);
        follower.expect_copies(true);
        let mut staged = follower.staging();
        assert!(staged.take(&parts[0], leader.at).expect("rows").is_none());
        assert!(staged.take(&parts[1], leader.at).expect("a copy").is_none());
        let (cut, told, spending) = staged
            .take(&parts[2], leader.at)
            .expect("a copy")
            .expect("the whole snapshot");
        assert_eq!(told, Some(worker_wire::generation_told(1)));
        let restored = follower.restore(cut, told.as_ref(), spending);
        if runs {
            assert_eq!(restored, Ok(true));
            assert!(!passes(&store, 7, 0, leader.at), "the leader's spending");
        } else {
            assert!(restored.is_err(), "copies of another policy");
            assert_eq!(follower.place(), START);
        }
    }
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
        .sample(leader.term, leader.at, true, || leader.at)
        .expect("an empty set");
    documents
        .apply(POLICY.into(), Format::Yaml)
        .expect("the first limits");
    let pages = Pages::new(
        Some(documents.standing_sent()),
        Some(empty),
        documents.generation(),
    );
    assert!(
        pages.is_none(),
        "the new document is not sent without its counts"
    );
    let set = source
        .sample(leader.term, leader.at, false, || leader.at)
        .expect("the new set");
    let pages = Pages::new(
        Some(documents.standing_sent()),
        Some(set),
        documents.generation(),
    );
    assert!(pages.is_some(), "the next sample counts the document");
}

#[test]
fn a_stale_ack_after_a_restore_leaves_the_mark_until_the_restores_own() {
    let leader = Leader::leading();
    let _id = leader.writes(3);
    let mut feed = leader.feed(Position { seq: 1, term: 1 }, RING);
    let (parts, cut) = feed
        .source
        .restore(leader.term, || leader.at, false)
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

fn restored(leader: &Leader, place: Position, vouched: bool) -> (Feed, Position) {
    let mut feed = leader.feed(place, RING);
    feed.vouched = vouched;
    let (parts, cut) = feed
        .source
        .restore(leader.term, || leader.at, false)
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
fn a_hand_off_counts_the_last_sent_copy_even_during_a_later_restore() {
    for parts in 0..=2 {
        let leader = Leader::leading();
        let source = source(&leader);
        let mut feed = follows_from(&source, &leader, START, true);
        let sent = batch(feed.look(leader.at));
        let head = sent.head_seq;
        let said = |seq| source.standing.said(leader.term, STANDBY, seq);
        assert_eq!(feed.place.seq, head);
        assert!(passes(&leader.store, 7, 0, leader.at));
        let now = leader.at + BEAT;
        assert!(batch(feed.resync(Why::Backlog(RING), now)).resync_required);
        for _ in 0..parts {
            let part = batch(feed.look(now)).snapshot.expect("the next part");
            assert!(!part.last);
        }
        feed.ack(head - 1);
        assert_eq!(said(head - 1), Some(false), "the last copy is owed");
        feed.ack(head);
        assert_eq!(said(head), Some(true), "{parts} parts received");
        assert_eq!(said(head + 1), Some(false), "no credit for the cut");
    }
}

#[test]
fn an_ack_of_a_place_sent_before_a_restore_still_meets_a_hand_off() {
    let leader = Leader::leading();
    let _id = leader.writes(3);
    let place = Position { seq: 2, term: 1 };
    let (mut feed, at) = restored(&leader, place, true);
    assert!(at.seq > place.seq);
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
        .restore(leader.term, || leader.at, false)
        .expect("the leader's cut")
        .expect("room for a restore");
    let at = cut.at;
    drop(cut);
    assert!(at.seq >= 3);
    feed.owe(1, [(1, 3)]);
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
fn each_pointer_sent_before_a_restore_keeps_its_own_replacement() {
    let leader = Leader::leading();
    let _id = leader.writes(165);
    let mut feed = leader.feed(Position { seq: 2, term: 1 }, RING);
    let (parts, cut) = feed
        .source
        .restore(leader.term, || leader.at, false)
        .expect("the leader's cut")
        .expect("room for a restore");
    let at = cut.at;
    drop(cut);
    assert!(at.seq > 161);
    feed.place.seq = 161;
    for at in (10..170).step_by(20) {
        feed.owe(at, [(at, at + 10)]);
    }
    assert!(
        batch(feed.part(parts, leader.at))
            .snapshot
            .expect("one part")
            .last
    );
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
    let restored = source.restore_between(leader.term, || leader.at, false, || {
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
        .restore(leader.term, || leader.at, false)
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
    feed.owe(1, [(1, 2)]);
    let (parts, cut) = feed
        .source
        .restore(leader.term, || leader.at, false)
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
        .restore_between(
            leader.term,
            || leader.at,
            true,
            || {
                if !applied {
                    applied = true;
                    documents
                        .apply(unlimited.into(), Format::Yaml)
                        .expect("a policy with no limit");
                }
            },
        )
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
fn a_long_chain_of_pointers_holds_one_debt() {
    let leader = Leader::leading();
    let mut feed = leader.feed(Position { seq: 5, term: 1 }, RING);
    feed.place.seq = 2_000;
    for at in (10..=1_000).step_by(10) {
        feed.owe(at, [(at, at + 10)]);
        feed.ack(at + 5);
    }
    assert_eq!(feed.owed, vec![(10, 1_010)]);
    assert_eq!(feed.said.load(Ordering::Relaxed), 9);
    feed.ack(1_010);
    assert!(feed.owed.is_empty());
    assert_eq!(feed.said.load(Ordering::Relaxed), 1_010);
}

#[test]
fn a_restore_reads_its_limits_and_document_under_one_policy() {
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
    let moved = Cell::new(false);
    let failed_once = || {
        moved
            .replace(true)
            .then_some(())
            .ok_or_else(|| Status::unavailable("a moved read"))
    };
    one_policy(|| u64::from(moved.get()), failed_once).expect("the read made again");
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
        last_applied_acquired_at_micros: take.stamp,
        last_applied_acquired_by: take.holder.clone(),
        ..proto::ReplicaHello::default()
    };
    let _feed = Feed::join(&source, STANDBY, leader.term, take, &hello, leader.at);
    assert_eq!(
        source.standing.said(leader.term, STANDBY, place.seq),
        Some(false)
    );
}

#[derive(Clone, Copy, Debug)]
enum Move {
    Sent(u64),
    Pointer(u64, u64),
    Moved(u64, &'static [u64]),
    Restore(u64, u64),
    Ack(u64, u64),
}

#[test]
fn each_acknowledgement_raises_the_mark_as_far_as_its_spending_landed() {
    use Move::{Ack, Moved, Pointer, Restore, Sent};
    let pairs = |count: u64| (0..count).map(|pair| Pointer(10 + 20 * pair, 20 + 20 * pair));
    let wait = STEP_DOWN_WAIT.as_secs();
    let rows: [(&str, Vec<Move>); 12] = [
        (
            "each pointer lands with its own replacement",
            vec![
                Sent(50),
                Pointer(10, 20),
                Pointer(30, 40),
                Ack(20, 20),
                Ack(35, 29),
                Ack(40, 40),
            ],
        ),
        (
            "a pointer to a pointer lands with the last replacement",
            vec![
                Sent(40),
                Pointer(10, 20),
                Pointer(20, 30),
                Ack(20, 9),
                Ack(30, 30),
            ],
        ),
        (
            "a debt on a policy event waits for each copy of the limits that replace it",
            vec![
                Sent(14),
                Moved(10, &[11]),
                Moved(11, &[13, 14]),
                Moved(12, &[13, 14]),
                Ack(13, 9),
                Ack(14, 14),
            ],
        ),
        (
            "a policy event that carries its own spending keeps the debts that wait for it",
            vec![
                Sent(12),
                Moved(10, &[11]),
                Moved(11, &[]),
                Ack(10, 9),
                Ack(11, 11),
            ],
        ),
        (
            "nine pointers sent in replay keep their own",
            [Sent(200)]
                .into_iter()
                .chain(pairs(9))
                .chain([Ack(20, 20), Ack(180, 180)])
                .collect(),
        ),
        (
            "a debt among nine moves on where its replacement is a pointer",
            (0..9)
                .map(|limit| Pointer(10 + limit, 20 + limit))
                .chain([Sent(19), Pointer(20, 40), Sent(30), Ack(28, 9)])
                .chain([Sent(40), Ack(40, 40)])
                .collect(),
        ),
        (
            "eight pointers sent before a restore keep their own",
            [Sent(161)]
                .into_iter()
                .chain(pairs(8))
                .chain([Restore(200, 0), Ack(20, 20), Ack(200, 200)])
                .collect(),
        ),
        (
            "a replacement the cut carries lands with the restore",
            vec![
                Sent(30),
                Pointer(10, 50),
                Restore(60, 0),
                Ack(30, 9),
                Ack(60, 60),
            ],
        ),
        (
            "a late acknowledgement of each restore lands after the next",
            vec![
                Sent(10),
                Restore(20, 0),
                Restore(30, 1),
                Restore(40, 2),
                Ack(10, 10),
                Ack(20, 20),
                Ack(30, 30),
                Ack(40, 40),
            ],
        ),
        (
            "a stale acknowledgement after a restore lands at its own place",
            vec![
                Sent(10),
                Pointer(6, 8),
                Restore(20, 0),
                Ack(7, 5),
                Ack(8, 8),
            ],
        ),
        (
            "the debts of a restore inside the longest hand-off wait keep their own",
            vec![
                Sent(10),
                Pointer(6, 8),
                Restore(20, 0),
                Restore(30, wait - 1),
                Ack(8, 8),
            ],
        ),
        (
            "past that wait they fold into one, from the earliest place among them",
            vec![
                Sent(10),
                Pointer(6, 8),
                Restore(20, 0),
                Restore(30, wait),
                Ack(8, 5),
                Ack(20, 20),
                Ack(30, 30),
            ],
        ),
    ];
    let leader = Leader::leading();
    for (row, moves) in rows {
        let mut feed = leader.feed(Position { seq: 5, term: 1 }, RING);
        for step in moves {
            match step {
                Sent(place) => feed.place.seq = place,
                Pointer(at, replacement) => feed.owe(at, [(at, replacement)]),
                Moved(at, replacements) => feed.owe(at, replacements.iter().map(|&to| (at, to))),
                Restore(cut, seconds) => {
                    let ended = leader.at + Duration::from_secs(seconds);
                    feed.restored_to(Position { seq: cut, term: 1 }, ended);
                }
                Ack(seq, mark) => {
                    feed.ack(seq);
                    assert_eq!(feed.said.load(Ordering::Relaxed), mark, "{row}: {step:?}");
                }
            }
        }
    }
}

#[test]
fn restores_a_second_apart_hold_one_debt_each_for_the_longest_hand_off_wait() {
    let leader = Leader::leading();
    let mut feed = leader.feed(Position { seq: 5, term: 1 }, RING);
    let wait = STEP_DOWN_WAIT.as_secs();
    for second in 0..=2 * wait {
        let cut = Position {
            seq: 10 * (second + 1),
            term: 1,
        };
        feed.restored_to(cut, leader.at + Duration::from_secs(second));
    }
    assert_eq!(feed.owed.len() as u64, wait + 1, "{:?}", feed.owed);
    feed.ack(5);
    assert_eq!(
        feed.said.load(Ordering::Relaxed),
        5,
        "the place before them all"
    );
    let before_last = 10 * 2 * wait;
    feed.ack(before_last);
    assert_eq!(feed.said.load(Ordering::Relaxed), before_last);
}

#[test]
fn a_redial_owes_each_limits_copy_wherever_its_pointer_leads() {
    let leader = Leader::leading();
    let source = source(&leader);
    let place = leader.log.head();
    let mut feed = follows_from(&source, &leader, place, true);
    let (tenant, admission) = (place.seq + 1, place.seq + 2);
    assert_eq!(leader.log.head().seq, admission, "the join's sample");
    assert!(passes(&leader.store, 8, 0, leader.at));
    let _resampled = source
        .sample(leader.term, leader.at, true, || leader.at)
        .expect("a new tenant copy");
    let live = batch(feed.look(leader.at));
    let pointer = copies(&live)[0];
    assert_eq!(
        (pointer.source_seq, pointer.replacement_seq),
        (tenant, admission + 1)
    );
    feed.ack(admission);
    assert_eq!(
        source.standing.said(leader.term, STANDBY, place.seq),
        Some(false),
        "the tenant limit's spending lands with its replacement"
    );
    feed.ack(admission + 1);
    assert_eq!(
        source.standing.said(leader.term, STANDBY, admission + 1),
        Some(true)
    );
}

#[tokio::test(start_paused = true)]
async fn a_named_hand_off_accepts_a_redial_before_an_unrelated_worker_write() {
    for policy in [None, Some(PLAIN)] {
        let leader = Leader::leading();
        let documents = policies(&leader.store);
        if let Some(policy) = policy {
            documents
                .apply(policy.into(), Format::Yaml)
                .expect("no limits");
        }
        let source = leader.replication().telling(documents);
        let place = leader.log.head();
        let (result, feed) = tokio::join!(
            biased;
            source.synced_standby(leader.term, STANDBY, BEAT),
            async {
                leader.writes(0);
                follows_from(&source, &leader, place, true)
            }
        );
        assert_eq!(result, Ok(()), "the hello covered the wait's head");
        assert_eq!(feed.said.load(Ordering::Relaxed), place.seq);
        assert!(feed.head() > place.seq);
    }
}

#[test]
fn a_redial_after_the_last_limit_left_owes_the_policy_that_removed_it() {
    let leader = Leader::leading();
    let source = source(&leader);
    let documents = Arc::clone(source.documents.as_ref().expect("the door"));
    let place = leader.log.head();
    drop(follows_from(&source, &leader, place, true));
    assert_eq!(leader.log.head().seq, place.seq + 2);
    let unlimited = r#"apiVersion: smg.policy/v1
profiles:
  turns:
    filter: [healthy]
    pick: round-robin
bindings:
  - { match: { model: "*" }, profile: turns }
"#;
    documents
        .apply(unlimited.into(), Format::Yaml)
        .expect("a policy with no limit");
    let head = leader.log.head();
    leader.writes(0);
    let mut resumed = follows_from(&source, &leader, place, true);
    assert_eq!(
        source.standing.said(leader.term, STANDBY, place.seq),
        Some(false),
        "the place runs the limited policy without its spending"
    );
    resumed.place = head;
    resumed.ack(head.seq - 1);
    assert_eq!(resumed.said.load(Ordering::Relaxed), 0);
    resumed.ack(head.seq);
    assert_eq!(
        source.standing.said(leader.term, STANDBY, head.seq),
        Some(true)
    );
    let at_removal = follows_from(&source, &leader, head, true);
    assert_eq!(at_removal.said.load(Ordering::Relaxed), head.seq);
}

#[test]
fn a_debt_waits_for_its_own_copy_wherever_pointers_move_it() {
    type Row = (&'static [u64], &'static [(u64, u64)], u64, u64);
    let cases: [Row; 10] = [
        (&[90, 100], &[], 100, 100),
        (&[90, 120], &[], 110, 0),
        (&[90, 120], &[], 120, 120),
        (&[110, 120], &[], 120, 120),
        (&[110, 120], &[(110, 130)], 120, 0),
        (&[110, 120], &[(110, 130)], 130, 130),
        (&[110, 120], &[(110, 130), (130, 140)], 130, 0),
        (&[110, 120], &[(110, 130), (130, 140)], 140, 140),
        (&[90], &[(105, 115)], 110, 104),
        (&[90], &[(105, 115)], 115, 115),
    ];
    let leader = Leader::leading();
    for (copies, pointers, acked, mark) in cases {
        let mut feed = leader.feed(Position { seq: 100, term: 1 }, RING);
        feed.takes_copies(copies.iter().copied(), &[]);
        feed.place.seq = 200;
        for &(at, replacement) in pointers {
            feed.owe(at, [(at, replacement)]);
        }
        feed.ack(acked);
        assert_eq!(
            feed.said.load(Ordering::Relaxed),
            mark,
            "{copies:?}, {pointers:?}, acknowledged at {acked}"
        );
    }
}

#[test]
fn a_lead_lost_inside_a_sample_ends_the_stream_behind_the_named_leave() {
    let mut leader = Leader::leading();
    let source = source(&leader);
    let documents = Arc::clone(source.documents.as_ref().expect("the door"));
    let mut feed = follows_from(&source, &leader, START, true);
    let mut answer = None;
    source.names(leader.term, STANDBY.to_owned(), |left| answer = Some(left));
    let answer = answer.expect("the name's word is said");
    assert!(passes(&leader.store, 7, 0, leader.at));
    let now = leader.at + BEAT;
    let step = std::thread::scope(|scope| {
        let mut looking = None;
        documents.observing(|_, _, _| {
            let feed = &mut feed;
            let look = scope.spawn(move || feed.look(now));
            // The look holds the set from its sample's start, past its first
            // read of the fence, and waits for this lock to publish.
            while !look.is_finished() && source.samples.try_lock().is_some() {
                std::thread::yield_now();
            }
            assert!(leader.elector.step_down(None, now).expect("the release"));
            looking = Some(look);
        });
        looking
            .expect("the look")
            .join()
            .expect("the look's thread")
    });
    assert!(matches!(step, Step::Idle), "{step:?}");
    answer
        .send(())
        .expect("the cell holds the answer's other end");
    match feed.look(now) {
        Step::Close(status) => assert_eq!(successor(&status).as_deref(), Some(STANDBY)),
        other => panic!("the stream's end, not {other:?}"),
    }
}

#[test]
fn neither_join_nor_restore_can_publish_a_sample_that_outlasts_the_lease() {
    let leader = Leader::leading();
    let source = source(&leader);
    let head = leader.log.head();
    let ends = source.fence.turns_at(leader.at).expect("the lease");
    for restore in [false, true] {
        let time = Cell::new(leader.at);
        let clock = || time.replace(ends + Duration::from_micros(1));
        let result = if restore {
            source.restore(leader.term, clock, true).map(|_| ())
        } else {
            let hello = proto::ReplicaHello {
                replica_id: STANDBY.to_owned(),
                rate_limit_copies: true,
                ..proto::ReplicaHello::default()
            };
            source
                .joins(
                    &Floors::default(),
                    leader.term,
                    &standby_identity(),
                    &hello,
                    None,
                    clock,
                )
                .map(|_| ())
        };
        assert_eq!(result.expect_err("an expired lease").code(), Code::Aborted);
        assert_eq!(leader.log.head(), head);
    }
}

#[test]
fn a_sample_that_outlasts_the_lead_journals_and_hands_back_nothing() {
    let leader = Leader::leading();
    let source = source(&leader);
    let _first = source
        .sample(leader.term, leader.at, true, || leader.at)
        .expect("the first set");
    let head = leader.log.head();
    let ends = source.fence.turns_at(leader.at).expect("the lead's end");
    assert_eq!(source.fence.leader_term(ends), Some(leader.term));
    for charged in [false, true] {
        if charged {
            assert!(passes(&leader.store, 7, 0, leader.at));
        }
        let refused = source
            .sample(leader.term, ends, true, || ends + Duration::from_micros(1))
            .expect_err("no set past the lead");
        assert_eq!(refused.code(), Code::Aborted, "charged: {charged}");
        assert_eq!(leader.log.head(), head, "charged: {charged}");
    }
}

#[test]
fn a_restore_whose_sample_finds_the_lead_released_cuts_nothing() {
    let mut leader = Leader::leading();
    let source = source(&leader);
    let _first = source
        .sample(leader.term, leader.at, true, || leader.at)
        .expect("the first set");
    // A release leaves the log leading: only the fence says the lead ended.
    assert!(leader
        .elector
        .step_down(None, leader.at)
        .expect("the release"));
    let lost = source
        .restore(leader.term, || leader.at, true)
        .expect_err("no cut past the lead");
    assert_eq!(lost.code(), Code::Aborted, "{lost:?}");
}

const NAMED_POLICY: &str = r#"apiVersion: smg.policy/v1
tenants:
  fast: {}
  slow: {}
profiles:
  turns:
    filter: [healthy]
    pick: round-robin
admissions:
  batch:
    rate_limits:
      - requests_per_minute: 60
        burst_s: 5
        mode: enforce
        tenants:
          fast: { requests_per_minute: 600 }
          slow: { requests_per_minute: 12 }
bindings:
  - { match: { model: "*" }, profile: turns, admission: batch }
"#;

fn receive_single_baseline(
    source: &Replication,
    leader: &Leader,
    follower: &Follower,
    snapshot: bool,
    received: Instant,
) -> Result<bool, Halt> {
    let place = if snapshot {
        past_the_head(leader)
    } else {
        follower.place()
    };
    let mut feed = follows_from(source, leader, place, true);
    let first = batch(feed.look(leader.at));
    if !snapshot {
        assert_eq!(copies(&first).len(), 1);
        return follower.apply(&first, received).map(|()| true);
    }
    assert!(first.resync_required);
    let mut staged = follower.staging();
    let (cut, told, spending) = (0..4)
        .find_map(|_| {
            staged
                .take(&batch(feed.look(leader.at)), received)
                .expect("a part")
        })
        .expect("the whole snapshot");
    let at = cut.at;
    let restored = follower
        .restore(cut, told.as_ref(), spending)
        .map_err(Halt::Unread)?;
    if restored {
        follower.note_restored(at, &first);
    }
    Ok(restored)
}

#[test]
fn a_promoted_standby_keeps_a_named_tenants_own_spending_and_refill() {
    use crate::engine::view::fingerprint;

    let (fast, slow, other) = (
        fingerprint(b"fast"),
        fingerprint(b"slow"),
        fingerprint(b"other"),
    );
    for snapshot in [false, true] {
        let leader = Leader::leading();
        let source = source_with(&leader, NAMED_POLICY);
        let (store, follower) = standby();
        for _ in 0..45 {
            assert!(passes(&leader.store, fast, 0, leader.at));
        }
        assert!(passes(&leader.store, slow, 0, leader.at));
        for _ in 0..5 {
            assert!(passes(&leader.store, other, 0, leader.at));
        }
        let mut feed = follows_from(&source, &leader, START, true);
        if snapshot {
            assert_eq!(
                receive_single_baseline(&source, &leader, &follower, true, leader.at),
                Ok(true)
            );
            feed = redial(&source, &leader, &follower);
        } else {
            let initial = batch(feed.look(leader.at));
            assert_eq!(copies(&initial).len(), 1);
            follower.apply(&initial, leader.at).expect("the baseline");
        }
        let before = leader.log.head();
        let idle = leader.at + BEAT;
        let heartbeat = batch(feed.look(idle));
        assert!(
            heartbeat.events.is_empty(),
            "refilling by each tenant's own rate writes no copy, snapshot {snapshot}"
        );
        assert_eq!(leader.log.head(), before);

        let later = leader.at + 2 * BEAT;
        // Over two seconds `fast` refills 20 (45 -> 25); 18 new charges land at 43,
        // matching what the parent's 1/s rate would predict with no new charges.
        for _ in 0..18 {
            assert!(passes(&leader.store, fast, 0, later));
        }
        let live = batch(feed.look(later));
        assert_eq!(copies(&live).len(), 1, "snapshot {snapshot}");
        follower.apply(&live, later).expect("the updated copy");
        assert!(election::taken(&store, leader.term + 1, true));
        for _ in 0..7 {
            assert!(passes(&store, fast, 0, later), "snapshot {snapshot}");
        }
        assert!(!passes(&store, fast, 0, later), "fast spent 43 of 50");
        assert!(!passes(&store, slow, 0, later), "slow refilled 0.4 of 1");
        for _ in 0..2 {
            assert!(passes(&store, other, 0, later), "snapshot {snapshot}");
        }
        assert!(!passes(&store, other, 0, later), "other spent 3 of 5");
    }
}

#[tokio::test(start_paused = true)]
async fn copies_require_matching_named_tenant_budgets() {
    use crate::engine::view::fingerprint;

    let fast = fingerprint(b"fast");
    let leader = Leader::leading();
    policies(&leader.store)
        .apply(NAMED_POLICY.into(), Format::Yaml)
        .expect("leader policy");
    let source = leader.replication().telling(policies(&leader.store));
    for _ in 0..50 {
        assert!(passes(&leader.store, fast, 0, leader.at));
    }
    assert!(!passes(&leader.store, fast, 0, leader.at));

    let same_budget = NAMED_POLICY.replace("pick: round-robin", "pick: random");
    let different_override =
        NAMED_POLICY.replace("requests_per_minute: 600", "requests_per_minute: 300");
    let no_override = NAMED_POLICY.replace(
        "        tenants:\n          fast: { requests_per_minute: 600 }\n          slow: { requests_per_minute: 12 }\n",
        "",
    );
    for (standby_yaml, accepted) in [
        (&same_budget, true),
        (&different_override, false),
        (&no_override, false),
    ] {
        for snapshot in [false, true] {
            let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
            let own = policies(&store);
            own.apply(standby_yaml.clone().into_bytes(), Format::Yaml)
                .expect("standby policy");
            let follower = Follower::new(Arc::clone(&store), log, holder(&store)).through(own);
            follower.expect_copies(true);
            let result =
                receive_single_baseline(&source, &leader, &follower, snapshot, stream_now());
            if accepted {
                assert_eq!(result, Ok(true), "snapshot {snapshot}");
                assert!(!passes(&store, fast, 0, stream_now()));
            } else {
                let Err(Halt::Unread(refused)) = result else {
                    panic!("expected digest mismatch, snapshot {snapshot}");
                };
                let expected = if snapshot {
                    "batch.snapshot.rate_limits"
                } else {
                    "batch.events.rate_limits"
                };
                assert_eq!(refused.path, expected);
            }
        }
    }
}

#[test]
fn a_promoted_standby_enforces_the_leaders_no_tenant_and_past_bound_fallback_spending() {
    for snapshot in [false, true] {
        let leader = Leader::leading();
        let source = source(&leader);
        let (store, follower) = standby();
        assert!(passes(&leader.store, 0, 0, leader.at));
        assert!(!passes(&leader.store, 0, 0, leader.at));
        for n in 1..=TENANTS as u64 {
            assert!(passes(
                &leader.store,
                n.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                0,
                leader.at
            ));
        }
        let overflow_a = (TENANTS as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let overflow_b = (TENANTS as u64 + 2).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        assert!(passes(&leader.store, overflow_a, 0, leader.at));
        assert!(!passes(&leader.store, overflow_b, 0, leader.at));

        let mut feed = follows_from(
            &source,
            &leader,
            if snapshot {
                past_the_head(&leader)
            } else {
                START
            },
            true,
        );
        feed.rate_limit_fallbacks = true;
        if snapshot {
            assert!(batch(feed.look(leader.at)).resync_required);
            let mut staged = follower.staging();
            let (cut, told, spending) = (0..5)
                .find_map(|_| {
                    staged
                        .take(&batch(feed.look(leader.at)), leader.at)
                        .expect("a snapshot part")
                })
                .expect("the whole snapshot");
            assert!(follower
                .restore(cut, told.as_ref(), spending)
                .expect("restored"));
        } else {
            let live = batch(feed.look(leader.at));
            follower.apply(&live, leader.at).expect("live copy");
        }
        assert!(election::taken(&store, leader.term + 1, true));
        assert!(!passes(&store, 0, 0, leader.at), "snapshot {snapshot}");
        assert!(
            !passes(&store, overflow_b, 0, leader.at),
            "snapshot {snapshot}"
        );
    }
}
