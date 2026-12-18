//! A standby's restore: when it begins, the parts it is sent in, its cut, its room and its hold.

use std::cell::Cell;

use super::*;

#[tokio::test(start_paused = true)]
async fn a_queued_charge_survives_promotion_and_another_gateway_cannot_claim_the_ticket() {
    use smg_worker::load::state::LoadSnapshot;

    use super::rate_limits::{policies, receive_baseline, source_with, POLICY};
    use crate::{
        engine::{
            decision::{Decision, ShedReason},
            view::{Role, WireModes},
        },
        service::{
            controller::{
                decision_slots::{
                    tests::{frame, ready, taken_at, GATEWAY, MODEL},
                    DecisionCall, Part,
                },
                frame_decision::{decide, filing::issue, FrameBuffers},
                wire::Checked,
            },
            proto::identity::Form,
        },
        store::GatewayId,
    };

    let policy = POLICY.replace(
        "    rate_limits:",
        "    load_limits:
      single: [{ limit: 1, metrics: [{ name: sent.requests }] }]
    scheduler:
      mode: enforce
      retry_after_s: { min: 1, max: 2 }
      queues: [{ priority: -1, size: 8, timeout_ms: 60000 }]
    rate_limits:",
    );
    let ask = |replica: &Leader, gateway, tenant: u8, ticket| {
        let (store, objects) = (&replica.store, &replica.objects);
        let mut request = frame(tenant, u64::from(tenant));
        request.holds_requests = true;
        request.ticket = ticket;
        let facts = request.facts.as_mut().expect("a request");
        facts.priority = -100;
        facts.tenant = Some(proto::Identity {
            form: Some(Form::Hash(u64::from(tenant))),
        });
        let request = Checked::new(request).expect("a valid ask");
        let now = stream_now();
        let term = store.term();
        let call = DecisionCall {
            term,
            ..taken_at(&request, gateway, (now, now), None)
        };
        let mut frames = FrameBuffers::default();
        let loads = Arc::new(LoadSnapshot::default());
        let own = Part::default();
        store.deciding(|world| {
            let answer = decide(store, world, objects, &call, &mut frames, &loads, &own);
            let (decision, booked) = answer.expect("the controller decides");
            issue(store, world, objects, &call, term, &decision, booked).expect("file any pick");
            decision
        })
    };
    for snapshot in [false, true] {
        let leader = Leader::leading();
        let source = source_with(&leader, &policy);
        ready(
            &leader.store,
            &leader.objects,
            "w",
            MODEL,
            Role::Single,
            WireModes::HTTP,
        );
        assert!(ask(&leader, GATEWAY, 1, None).pick().is_some());
        let Decision::Queue(waiting) = ask(&leader, GATEWAY, 2, None) else {
            panic!("the first request occupies the only place");
        };
        let ticket = Some(waiting.ticket);
        let again = ask(&leader, GATEWAY, 2, ticket);
        assert!(matches!(again, Decision::Queue(same) if same.ticket == waiting.ticket));

        let next = Leader::elected();
        let store = &next.store;
        let follower =
            standby::Follower::new(Arc::clone(store), Arc::clone(&next.log), next.objects())
                .through(policies(store));
        follower.expect_copies(true);
        let copied = receive_baseline(&source, &leader, &follower, snapshot, stream_now());
        assert_eq!(copied, Ok(true));
        assert!(election::taken(store, leader.term + 1, true));
        for (gateway, stated) in [(GATEWAY, None), (GATEWAY, ticket), (GatewayId(12), ticket)] {
            let fresh = ask(&next, gateway, 2, stated);
            assert!(matches!(fresh, Decision::Shed(shed) if shed.reason == ShedReason::FlowLimit));
        }
        assert!(ask(&next, GATEWAY, 3, None).pick().is_some());
    }
}

#[tokio::test(start_paused = true)]
async fn every_page_of_a_sample_gets_the_longest_refill_seen_once() {
    use super::rate_limits::{passes, source_with, standby, POLICY};

    let leader = Leader::leading();
    let policy = POLICY.replace(
        "requests_per_minute: 1",
        "requests_per_minute: 60, burst_s: 1",
    );
    let source = source_with(&leader, &policy);
    assert!(passes(&leader.store, 7, 0, leader.at));
    assert!(!passes(&leader.store, 7, 0, leader.at));
    let (mut parts, _) = source
        .restore(leader.term, || leader.at, true)
        .expect("the leader's cut")
        .expect("room for a restore");
    let document = parts.next(leader.at).expect("the policy").0;
    let tenant = parts.next(leader.at).expect("a spent bucket").0;
    let mut shared = parts.next(leader.at).expect("the admission").0;
    shared.snapshot.as_mut().expect("the last part").part = 4;

    // Sender ages and local gaps in milliseconds. Each page dates the same sample.
    for (ages, gaps, filled) in [
        ([0_u64, 1, 2], [0, 1, 1_200], Some(true)),
        ([0, 1, 1_200], [0, 0, 1], Some(true)),
        ([0, 700, 701], [0, 1, 500], Some(true)),
        ([0, 600, 601], [0, 600, 1], Some(false)),
        ([0, 600, 599], [0, 1_200, 0], None),
    ] {
        let (store, follower) = standby();
        let mut staged = follower.staging();
        assert!(staged
            .take(&document, stream_now())
            .expect("policy")
            .is_none());
        for (number, (age, gap)) in (0_u32..).zip(ages.into_iter().zip(gaps)) {
            let mut sent = tenant.clone();
            let part = sent.snapshot.as_mut().expect("the tenant part");
            part.part = number + 1;
            let page = part.rate_limits.as_mut().expect("a page");
            page.page = number;
            page.last_page = number == 2;
            page.tenant_fingerprints[0] = 7 + u64::from(number);
            page.age_micros = age * 1_000;
            tokio::time::advance(Duration::from_millis(gap)).await;
            let result = staged.take(&sent, stream_now());
            if number == 2 && filled.is_none() {
                assert_eq!(
                    result.expect_err("a younger page").path,
                    "batch.snapshot.rate_limits"
                );
            } else {
                assert!(result.expect("a page in order").is_none());
            }
        }
        let Some(filled) = filled else { continue };
        let (cut, told, incoming) = staged
            .take(&shared, stream_now())
            .expect("the last part")
            .expect("the complete copy");
        assert!(follower
            .restore(cut, told.as_ref(), incoming)
            .expect("restored"));
        assert!(election::taken(&store, leader.term + 1, true));
        for key in 7..=9 {
            assert_eq!(
                passes(&store, key, 0, stream_now()),
                filled,
                "{ages:?}, tenant {key}"
            );
        }
    }
}

#[test]
fn a_page_that_does_not_continue_the_copy_before_it_is_refused() {
    use super::rate_limits::{passes, source_with, standby, POLICY};

    let leader = Leader::leading();
    let source = source_with(&leader, POLICY);
    assert!(passes(&leader.store, 7, 0, leader.at));
    let (mut parts, _) = source
        .restore(leader.term, || leader.at, true)
        .expect("the leader's cut")
        .expect("room for a restore");
    let document = parts.next(leader.at).expect("the policy").0;
    let mut first = parts.next(leader.at).expect("a spent bucket").0;
    let part = first.snapshot.as_mut().expect("the tenant part");
    part.part = 1;
    part.rate_limits.as_mut().expect("a page").last_page = false;
    let mut next = first.clone();
    let part = next.snapshot.as_mut().expect("the tenant part");
    part.part = 2;
    let page = part.rate_limits.as_mut().expect("a page");
    page.page = 1;
    page.last_page = true;
    page.tenant_fingerprints[0] = 8;

    type Change = (&'static str, fn(&mut proto::RateLimitCopy));
    let cases: [Change; 9] = [
        ("the next page", |_| {}),
        ("a skipped page", |page| page.page = 2),
        ("another sample", |page| page.source_seq -= 1),
        ("another policy", |page| page.generation += 1),
        ("another budget", |page| page.digest.push('0')),
        ("another admission", |page| page.admission.push('0')),
        ("another limit", |page| page.limit_index += 1),
        ("other amounts", |page| page.amount_mask <<= 1),
        ("other refunds", |page| page.refund_mask ^= 1),
    ];
    let mut refusals = Vec::new();
    for (case, change) in cases {
        let (_, follower) = standby();
        let mut staged = follower.staging();
        for earlier in [&document, &first] {
            assert!(staged.take(earlier, leader.at).expect(case).is_none());
        }
        let mut sent = next.clone();
        let snapshot = sent.snapshot.as_mut().expect("the tenant part");
        change(snapshot.rate_limits.as_mut().expect("a page"));
        let refused = staged.take(&sent, leader.at).err();
        refusals.push((case, refused.map(|refused| refused.path)));
    }
    assert_eq!(refusals[0], ("the next page", None));
    let page = Some("batch.snapshot.rate_limits");
    assert!(
        refusals[1..].iter().all(|(_, path)| *path == page),
        "{refusals:?}"
    );
}

#[test]
fn a_policy_change_during_a_sample_keeps_the_stream_and_its_unfinished_snapshot() {
    use crate::service::controller::policy::generations::Format;

    let ahead = Leader::leading();
    let updated = rate_limits::source(&ahead).documents.expect("the door");
    updated
        .apply(rate_limits::PLAIN.into(), Format::Yaml)
        .expect("a later generation");
    for snapshot in [true, false] {
        let mut leader = Leader::leading();
        let source = rate_limits::source(&leader);
        let place = if snapshot {
            past_the_head(&leader)
        } else {
            START
        };
        let mut feed = rate_limits::follows_from(&source, &leader, place, true);
        assert_eq!(batch(feed.look(leader.at)).resync_required, snapshot);
        if snapshot {
            assert_eq!(
                batch(feed.look(leader.at)).snapshot.expect("the cut").part,
                0
            );
        }
        assert!(rate_limits::passes(&leader.store, 7, 10, leader.at));
        let head = leader.log.head();
        // The door has advanced past the policy the sampler read.
        feed.source.documents = Some(Arc::clone(&updated));
        let now = leader.at + BEAT;
        let step = feed.look(now);
        if snapshot {
            assert_eq!(batch(step).snapshot.expect("the first page").part, 1);
        } else {
            assert!(matches!(step, Step::Idle), "{step:?}");
        }
        assert_eq!(leader.log.head(), head);
        feed.source.documents.clone_from(&source.documents);
        if snapshot {
            let last = batch(feed.look(now)).snapshot.expect("the second page");
            assert!(last.last);
            assert_eq!(last.part, 2);
        }
        // Outside a snapshot the failed sample is taken again a beat on, past the renew deadline.
        let again = now + BEAT;
        let renewed = leader.elector.tick(again);
        assert!(
            matches!(renewed, Ok(TickOutcome::Renewed { .. })),
            "{renewed:?}"
        );
        let next = batch(feed.look(again));
        assert_eq!(next.first_seq, head.seq + 1);
        assert!(matches!(next.events[0].event, Some(Sent::RateLimits(_))));
    }
}

#[test]
fn a_replay_through_an_earlier_policys_copy_restores_for_that_reason() {
    use crate::service::controller::policy::generations::Format;

    let leader = Leader::leading();
    let source = rate_limits::source(&leader);
    let _sampled = rate_limits::follows_from(&source, &leader, START, true);
    let changed = rate_limits::POLICY.replace("tokens_per_minute: 10", "tokens_per_minute: 9");
    let documents = source.documents.as_ref().expect("a policy");
    documents
        .apply(changed.into_bytes(), Format::Yaml)
        .expect("the next policy");
    let mut feed = rate_limits::follows_from(&source, &leader, START, true);
    assert_eq!(resync(&mut feed, leader.at), Why::Superseded);
}

/// A door ahead of every leader's policy: a source that tells it publishes no sample.
pub(super) fn door_ahead() -> Arc<Generations> {
    use crate::service::controller::policy::generations::Format;

    let ahead = Leader::leading();
    let door = rate_limits::source(&ahead).documents.expect("the door");
    door.apply(rate_limits::PLAIN.into(), Format::Yaml)
        .expect("a later generation");
    door
}

/// A feed at `place` that takes copies through a door ahead of the
/// leader's policy: every sample of the leader's limits is refused.
pub(super) fn unsampled_from(leader: &Leader, place: Position) -> Feed {
    let mut feed = leader.feed(place, RING);
    feed.source = rate_limits::source(leader).telling(door_ahead());
    feed.rate_limit_copies = true;
    feed
}

#[test]
fn a_stream_whose_samples_fail_ends_with_why_before_its_standby_leaves_it() {
    let leader = Leader::leading();
    let mut feed = unsampled_from(&leader, leader.log.head());
    // Each look sends nothing and looks again a beat later.
    assert!(matches!(feed.look(leader.at), Step::Idle));
    assert_eq!(feed.next_look, leader.at + BEAT);
    assert!(matches!(feed.look(leader.at + BEAT), Step::Idle));
    // Two silent beats, one short of the standby's quiet bound.
    let ends = leader.at + 2 * BEAT;
    assert_eq!(feed.next_look, ends);
    match feed.look(ends) {
        Step::Close(status) => assert_eq!(status.code(), Code::Unavailable, "{status:?}"),
        other => panic!("the stream's end, not {other:?}"),
    }
}

#[test]
fn a_cut_with_no_sample_of_its_policy_waits_on_its_clock_not_on_room() {
    let leader = Leader::leading();
    let lost = past_the_head(&leader);
    let mut feed = unsampled_from(&leader, lost);
    let refused = feed
        .source
        .restore(leader.term, || leader.at, true)
        .expect_err("no set counts the policy");
    assert_eq!(refused.code(), Code::Unavailable, "{refused:?}");
    feed.restore = Restore::Word(Why::Place(lost));
    assert_eq!(resync(&mut feed, leader.at), Why::Place(lost));
    assert!(matches!(feed.look(leader.at), Step::Idle));
    assert!(feed.room.is_none(), "no restore holds the room");
    assert_eq!(feed.next_look, leader.at + BEAT);
    assert!(matches!(feed.look(leader.at + BEAT), Step::Idle));
    assert!(matches!(feed.look(leader.at + 2 * BEAT), Step::Close(_)));
}

fn split_sample(source: &Replication, leader: &Leader, place: Position) -> Feed {
    let mut feed = rate_limits::follows_from(source, leader, place, true);
    feed.backlog = 1;
    let first = batch(feed.look(leader.at));
    assert!(matches!(
        first.events.first().and_then(|event| event.event.as_ref()),
        Some(Sent::RateLimits(copy)) if copy.limit_index == 0
    ));
    feed
}

#[test]
fn a_stalled_replay_releases_its_old_sample_without_a_poll_and_resyncs() {
    let leader = Leader::leading();
    let source = rate_limits::source(&leader);
    let mut feed = split_sample(&source, &leader, leader.log.head());
    let old = Arc::downgrade(source.samples.lock().as_ref().expect("the split sample"));
    assert!(rate_limits::passes(&leader.store, 7, 10, leader.at));
    source
        .sample(leader.term, leader.at, true, || leader.at)
        .expect("a new sample");
    source.cuts.sweep(leader.at + STALLED - BEAT);
    assert!(old.upgrade().is_some(), "the second copy is still due");
    source.cuts.sweep(leader.at + STALLED);
    assert!(old.upgrade().is_none(), "no stream poll or drop");
    assert!(batch(feed.look(leader.at)).resync_required);
    assert!(batch(feed.look(leader.at)).snapshot.is_some());
}

#[test]
fn a_late_poll_cannot_revive_a_split_sample_before_the_sweep() {
    let leader = Leader::leading();
    let source = rate_limits::source(&leader);
    let mut feed = split_sample(&source, &leader, leader.log.head());
    feed.ack(feed.place.seq);
    let now = leader.at + STALLED;
    assert!(batch(feed.replay(now, now + BEAT, || now)).resync_required);
    assert!(feed.copying.is_none());
}

#[test]
fn snapshots_and_split_replays_share_one_bound_until_their_last_frame_or_drop() {
    for snapshots in [0, 1, RESTORES] {
        let leader = Leader::leading();
        let source = rate_limits::source(&leader);
        let place = leader.log.head();
        let mut cuts: Vec<_> = (0..snapshots)
            .map(|_| {
                source
                    .restore(leader.term, || leader.at, true)
                    .expect("the term is served")
                    .expect("room for a cut")
            })
            .collect();
        let mut streams: Vec<_> = (snapshots..RESTORES)
            .map(|_| split_sample(&source, &leader, place))
            .collect();
        let mut next = rate_limits::follows_from(&source, &leader, START, true);
        next.backlog = 1;
        for event in ["term", "generation"] {
            let before = batch(next.look(leader.at));
            assert_eq!(cases(&before), [event]);
            assert!(next.copying.is_none());
            next.ack(before.first_seq);
        }
        assert!(
            batch(next.look(leader.at)).resync_required,
            "{snapshots} snapshots"
        );
        assert!(matches!(next.look(leader.at), Step::Idle));
        if snapshots == 0 {
            let stream = streams.first_mut().expect("all split replays");
            stream.ack(stream.place.seq);
            let last = batch(stream.look(leader.at));
            assert_eq!(stream.place.seq, last.head_seq);
        } else if snapshots == RESTORES {
            cuts.pop();
        } else {
            streams.pop();
        }
        assert!(batch(next.look(leader.at)).snapshot.is_some());
    }
}

#[test]
fn a_store_above_one_message_is_sent_in_parts_of_a_page_each() {
    let leader = Leader::leading();
    // 400 workers whose rows hold three labels at a value's bound: more
    // rows than one message holds.
    for n in 0..400 {
        let key = format!("http://w{n:03}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            models: vec!["m".to_owned()],
            dp_size: 1,
            labels: ["a", "b", "c"]
                .map(|key| (key.to_owned(), "v".repeat(4_096)))
                .into(),
            ..WorkerFacts::default()
        };
        let _id = leader.registers(facts);
    }
    let cut = leader.replication().cut(leader.term).expect("a cut");
    let sent = parts(Arc::clone(&cut), leader.at);
    let sizes: Vec<usize> = sent.iter().map(|part| part.encoded_len()).collect();
    let whole_bytes: usize = sizes.iter().sum();
    assert!(whole_bytes > MESSAGE_BYTES, "{whole_bytes}");
    // Each part is a page of rows at most, under the batch's own fields:
    // half of what the transport reads.
    let page = watch_workers::PAGE_BYTES + 64;
    assert!(sizes.iter().all(|size| *size <= page), "{sizes:?}");
    // Every part says the cut's place and its epoch, in order, and the
    // one that ends the rows is the last.
    let at = (cut.at.seq + 1, cut.at.term);
    for (number, batch) in sent.iter().enumerate() {
        let part = batch.snapshot.as_ref().expect("a part");
        assert_eq!((batch.first_seq, batch.term), at, "part {number}");
        assert_eq!(
            (part.part as usize, part.membership_epoch),
            (number, cut.epoch)
        );
        assert_eq!(part.last, number + 1 == sent.len(), "part {number}");
    }
    // The parts are the cut whole, in its order: the rows, and no load
    // row.
    let (rows, loads) = whole(&sent);
    let told: Vec<u64> = rows.iter().map(|row| row.id).collect();
    let held: Vec<u64> = cut.rows.iter().map(|row| row.id.0).collect();
    assert_eq!(told, held);
    assert_eq!((rows.len(), loads.len()), (400, 0));
}

#[test]
fn a_store_that_holds_nothing_is_one_empty_part() {
    let leader = Leader::leading();
    let cut = leader.replication().cut(leader.term).expect("a cut");
    let sent = parts(cut, leader.at);
    assert_eq!(sent.len(), 1);
    let part = sent[0].snapshot.as_ref().expect("a part");
    assert!(part.last && part.workers.is_empty() && part.loads.is_empty());
    let head = leader.log.head();
    assert_eq!((sent[0].first_seq, sent[0].term), (head.seq + 1, head.term));
}

#[test]
fn a_cut_is_shared_by_the_streams_restored_at_its_place_and_kept_by_none() {
    let leader = Leader::leading();
    leader.writes(1);
    let replication = leader.replication();
    let first = replication.cut(leader.term).expect("a cut");
    let second = replication.cut(leader.term).expect("a cut");
    assert!(Arc::ptr_eq(&first, &second), "one copy at one place");
    // A stream holds a clone of the call: the same kept cut.
    let third = replication.clone().cut(leader.term).expect("a cut");
    assert!(Arc::ptr_eq(&first, &third));
    // A write moves the head: the next stream takes its own cut there.
    leader.writes(1);
    let later = replication.cut(leader.term).expect("a cut");
    assert!(!Arc::ptr_eq(&first, &later));
    assert_eq!(later.at, leader.log.head());
    // Nothing is kept past the last stream that holds a cut: the next
    // at the same place copies the rows again.
    let held = Arc::downgrade(&later);
    drop(later);
    assert!(held.upgrade().is_none(), "the rows are let go");
    let again = replication.cut(leader.term).expect("a cut");
    assert_eq!(again.at, leader.log.head());
}

#[test]
fn a_standby_the_log_does_not_continue_is_restored_by_the_looks_after_the_word() {
    let leader = Leader::leading();
    leader.writes(3);
    let head = leader.log.head();
    let lost = past_the_head(&leader);
    let mut feed = leader.feed(lost, RING);
    assert_eq!(resync(&mut feed, leader.at), Why::Place(lost));
    // The snapshot is one part, the row's, and the last.
    let rows = batch(feed.look(leader.at));
    let part = rows.snapshot.as_ref().expect("the rows' part");
    assert_eq!((rows.first_seq, rows.term), (head.seq + 1, head.term));
    assert_eq!((part.part, part.last, part.workers.len()), (0, true, 1));
    assert!(part.loads.is_empty(), "a leader sends no load row");
    // The standby stands at the snapshot's place and owes nothing: the
    // log follows from there.
    assert_eq!((feed.place, feed.acked), (head, head.seq));
    assert!(matches!(feed.look(leader.at), Step::Idle));
    assert_eq!(feed.next_look, leader.at + BEAT, "the heartbeat's look");
    Journal::generation(&*leader.log, None, 9);
    let next = batch(feed.look(leader.at));
    assert_eq!((next.first_seq, next.events.len()), (head.seq + 1, 1));
    assert!(next.snapshot.is_none());
}

#[test]
fn a_repeat_restore_on_a_stream_waits_a_beat_from_the_end_of_the_last() {
    let leader = Leader::leading();
    leader.writes(3);
    let lost = past_the_head(&leader);
    let at = leader.at + Duration::from_millis(125);
    let clock = Cell::new(leader.at);
    let mut feed = leader.feed(lost, RING);
    // The first cut costs 125 ms. Both the next cut and handoff accounting date from its end.
    assert_eq!(resync(&mut feed, leader.at), Why::Place(lost));
    while !matches!(feed.restore, Restore::No) {
        assert!(batch(feed.look_with(|| clock.replace(at)))
            .snapshot
            .is_some());
    }
    assert_eq!(feed.cuts.back(), Some(&(feed.place.seq, at)));
    // Writes outran the snapshot's send, and the log no longer holds
    // the place it left the standby at: the word again,
    feed.place = lost;
    assert_eq!(resync(&mut feed, at), Why::Place(lost));
    // and the cut a beat from the first restore's last part, no sooner.
    assert!(matches!(feed.look(at), Step::Idle));
    assert_eq!(feed.next_look, at + BEAT);
    let short = at + BEAT - Duration::from_millis(1);
    assert!(matches!(feed.look(short), Step::Idle));
    assert_eq!(feed.next_look, at + BEAT);
    assert!(batch(feed.look(at + BEAT)).snapshot.is_some());
}

#[test]
fn a_leader_holds_four_restores_and_the_next_waits_for_one_to_end() {
    let leader = Leader::leading();
    let source = leader.replication();
    let (term, at) = (leader.term, leader.at);
    let restore = |now| {
        let admitted = source
            .restore(term, || now, false)
            .expect("the term is served");
        admitted.map(|(parts, _)| parts)
    };
    // A cut that is refused gives its room back: five refusals leave
    // the leader's four rooms free.
    for _ in 0..5 {
        assert!(source.restore(term + 1, || at, false).is_err());
    }
    // Four restores under way, each at a head of its own: four by the
    // case's own count, the number the contract tells a standby.
    let mut held = Vec::new();
    for _ in 0..4 {
        leader.writes(1);
        held.push(restore(at).expect("room for a restore"));
    }
    // One more waits, and the leader cuts nothing for it. A term that
    // is not served is refused there as its cut would be.
    assert!(restore(at).is_none());
    assert!(source.restore(term + 1, || at, false).is_err());
    // A stream that ends inside its restore gives its room up,
    drop(held.pop());
    let mut fifth = restore(at).expect("room once a restore ended");
    assert!(restore(at).is_none());
    // and so does one that took its last part.
    while let Some((_, ends)) = fifth.next(at) {
        if ends.is_some() {
            break;
        }
    }
    assert!(fifth.next(at).is_none(), "nothing follows the last part");
    assert!(
        restore(at).is_some(),
        "room once a restore's last part left"
    );
}

/// A restore past the four waits on its stream, and the word is said
/// again a beat after the stream's last frame: the standby's quiet
/// bound, three beats, does not lapse while the cut waits.
#[test]
fn a_restore_that_waits_for_room_is_told_the_word_again_each_beat() {
    let leader = Leader::leading();
    leader.writes(3);
    let (term, at) = (leader.term, leader.at);
    let lost = past_the_head(&leader);
    let mut feed = leader.feed(lost, RING);
    let source = feed.source.clone();
    // Four restores under way: the leader holds as many as it may.
    let mut held = Vec::new();
    for _ in 0..4 {
        held.push(
            source
                .restore(term, || at, false)
                .expect("the term is served"),
        );
    }
    assert!(held.iter().all(Option::is_some));
    // The fifth standby is told the word half a beat after its
    // stream's last frame, and its cut waits in silence short of a
    // beat from the word: the word is the frame the beat counts from.
    let said = at + BEAT / 2;
    assert_eq!(resync(&mut feed, said), Why::Place(lost));
    assert!(matches!(feed.look(said), Step::Idle));
    assert_eq!(feed.next_look, said + BEAT);
    let short = said + BEAT - Duration::from_millis(1);
    assert!(matches!(feed.look(short), Step::Idle));
    assert_eq!(feed.next_look, said + BEAT);
    // A beat from the word it is said again, and the cut waits on. The
    // looks stay inside the lead's window, which ends two beats after
    // the take.
    assert_eq!(resync(&mut feed, said + BEAT), Why::Place(lost));
    assert!(matches!(feed.look(said + BEAT), Step::Idle));
    assert_eq!(feed.next_look, said + BEAT + BEAT);
    // Room: the next look makes the cut and sends its first part.
    held.pop();
    assert!(batch(feed.look(said + BEAT)).snapshot.is_some());
}

/// A room taken with no cut made yet is a hold all the same: a sweep
/// leaves it, and a restore beside four rooms waits.
#[test]
fn a_room_with_no_cut_yet_is_held_through_a_sweep() {
    let leader = Leader::leading();
    leader.writes(3);
    let source = leader.replication();
    source.cuts.holds.lock().extend((0..RESTORES).map(|_| {
        Arc::new(Hold {
            held: Mutex::default(),
            freed: watch::Sender::default(),
        })
    }));
    // A room dates no part: no instant lets it go.
    source.cuts.sweep(leader.at + STALLED + STALLED);
    assert_eq!(source.cuts.holds.lock().len(), RESTORES);
    let fifth = source
        .restore(leader.term, || leader.at, false)
        .expect("the term is served");
    assert!(fifth.is_none(), "a restore beside four rooms waits");
}

#[test]
fn a_restore_whose_stream_took_no_part_for_the_bound_lets_its_cut_go() {
    let leader = Leader::leading();
    leader.writes_a_page_and_one();
    let at = leader.at;
    let lost = past_the_head(&leader);
    // A stream inside its restore: the word, the cut and its first part.
    let mut feed = leader.feed(lost, RING);
    let source = feed.source.clone();
    assert_eq!(resync(&mut feed, at), Why::Place(lost));
    assert!(batch(feed.look(at)).snapshot.is_some());
    assert!(matches!(feed.restore, Restore::Parts(_)));
    let held = || source.cuts.holds.lock().len();
    // Short of the bound the leader's clock leaves the hold: 60 s by
    // the case's own number, the one the contract tells a standby,
    let bound = Duration::from_secs(60);
    source.cuts.sweep(at + bound - Duration::from_millis(1));
    assert_eq!(held(), 1);
    // and at the bound it lets the cut go, though no look came.
    source.cuts.sweep(at + bound);
    assert_eq!(held(), 0);
    // The stream ends at its next look, where the transport asks one.
    match feed.look(at) {
        Step::Close(status) => assert_eq!(status.code(), Code::DeadlineExceeded),
        other => panic!("the stream's end, not {other:?}"),
    }
}

/// A part taken dates its hold anew: a stream that takes its parts a
/// beat short of the bound apart is never let go for its age.
#[test]
fn a_part_taken_renews_its_hold() {
    let leader = Leader::leading();
    leader.writes(3);
    let at = leader.at;
    let cut = leader.replication().cut(leader.term).expect("a cut");
    let hold = Hold::of(cut, at);
    let taken = at + STALLED - BEAT;
    let mut part = proto::ReplicationSnapshot::default();
    assert!(hold.take(taken, &mut part).is_some());
    // The bound counts from the part, not from the hold's start.
    assert!(hold.keeps(at + STALLED));
    assert!(hold.keeps(taken + STALLED - Duration::from_millis(1)));
    assert!(!hold.keeps(taken + STALLED));
    assert!(
        hold.take(taken + STALLED, &mut part).is_none(),
        "the cut was let go"
    );
}

#[tokio::test(start_paused = true)]
async fn the_clock_releases_a_stalled_replay_then_a_renewed_snapshot_without_another_poll() {
    let mut leader = Leader::leading();
    let source = rate_limits::source(&leader);
    let _replay = split_sample(&source, &leader, leader.log.head());
    let (mut parts, cut) = source
        .restore(leader.term, || leader.at, true)
        .expect("the term is served")
        .expect("room");
    let snapshot = Arc::downgrade(&cut);
    drop(cut);
    let sample = Arc::downgrade(source.samples.lock().as_ref().expect("published"));
    let mut freed = source.cuts.freed.subscribe();
    let (stop, stopped) = watch::channel(false);
    let check = async {
        tokio::time::advance(STALLED - BEAT).await;
        let (_, last) = parts.next(stream_now()).expect("the first snapshot part");
        assert!(last.is_none(), "the snapshot still owes its counters");
        assert_eq!(source.held(), 2);
        assert!(source.samples.lock().is_some(), "still the same term");
        assert!(leader.elector.release().expect("leave the sampled term"));
        let next = Position {
            term: leader.term + 1,
            seq: leader.log.head().seq + 1,
        };
        let guard = leader.log.adopt(next).expect("the successor's term");
        leader.store.follow_term(next);
        assert!(guard.landed());
        for remaining in [1, 0] {
            tokio::time::timeout(STALLED + BEAT, freed.changed())
                .await
                .expect("the clock released a slot")
                .expect("the leader still holds the sender");
            assert_eq!(source.held(), remaining);
            assert!(source.samples.lock().is_none(), "the published term ended");
            assert_eq!(sample.upgrade().is_some(), remaining == 1);
            assert_eq!(snapshot.upgrade().is_some(), remaining == 1);
        }
        stop.send_replace(true);
    };
    tokio::join!(biased; source.run(stopped), check);
    assert!(parts.next(stream_now()).is_none());
}

#[test]
fn a_replica_deposed_inside_a_restore_cuts_and_sends_no_further() {
    let leader = Leader::leading();
    leader.writes_a_page_and_one();
    let lost = past_the_head(&leader);
    let past = leader.at + ElectionSettings::default().renew_deadline + Duration::from_millis(1);
    let closed = |step: Step| match step {
        Step::Close(status) => assert_eq!(status.code(), Code::Aborted),
        other => panic!("the stream's end, not {other:?}"),
    };
    // Deposed between the word and the cut.
    let mut feed = leader.feed(lost, RING);
    assert_eq!(resync(&mut feed, leader.at), Why::Place(lost));
    closed(feed.look(past));
    // Deposed between two parts.
    let mut feed = leader.feed(lost, RING);
    assert_eq!(resync(&mut feed, leader.at), Why::Place(lost));
    assert!(batch(feed.look(leader.at)).snapshot.is_some());
    closed(feed.look(past));
    assert_eq!(feed.place, lost, "no standby is told it stands there");
}

#[test]
fn a_standby_cut_at_its_backlog_owes_nothing_after_its_restore() {
    let leader = Leader::leading();
    leader.writes(8);
    let mut feed = leader.feed(START, 4);
    // Four events sent and none acknowledged: the word a beat later.
    assert_eq!(batch(feed.look(leader.at)).events.len(), 4);
    assert!(matches!(feed.look(leader.at), Step::Idle));
    let later = leader.at + BEAT;
    assert_eq!(resync(&mut feed, later), Why::Backlog(4));
    // The snapshot, then the head: the backlog is empty again.
    let mut parts = 0;
    while batch(feed.look(later))
        .snapshot
        .is_some_and(|part| !part.last)
    {
        parts += 1;
    }
    assert_eq!(parts, 0, "one part, the rows', and it is the last");
    let head = leader.log.head();
    assert_eq!((feed.place, feed.acked), (head, head.seq));
    assert!(matches!(feed.look(later), Step::Idle));
}

#[test]
fn a_restore_this_replica_cuts_nothing_for_ends_the_stream() {
    // The store took a later term after the word: a cut would stand
    // under that term, not the feed's.
    let leader = Leader::leading();
    leader.writes(1);
    let lost = past_the_head(&leader);
    let mut feed = leader.feed(lost, RING);
    assert_eq!(resync(&mut feed, leader.at), Why::Place(lost));
    leader.store.set_term(leader.term + 1);
    match feed.look(leader.at) {
        Step::Close(status) => assert_eq!(status.code(), Code::Unavailable),
        other => panic!("the stream's end, not {other:?}"),
    }
}

#[test]
fn a_snapshots_parts_are_the_stores_cut_at_its_place() {
    let leader = Leader::leading();
    let id = leader.writes(3);
    let head = leader.log.head();
    let cut = leader.replication().cut(leader.term).expect("a cut");
    assert_eq!((cut.at, cut.epoch), (head, leader.store.epoch()));
    // One part, the row's, and the last. It says the place as a
    // heartbeat says the head, and the epoch.
    let sent = parts(Arc::clone(&cut), leader.at);
    assert_eq!(sent.len(), 1);
    for (number, batch) in sent.iter().enumerate() {
        assert_eq!((batch.first_seq, batch.term), (head.seq + 1, head.term));
        assert!(batch.events.is_empty() && !batch.resync_required);
        let part = batch.snapshot.as_ref().expect("a part");
        assert_eq!((part.part as usize, part.last), (number, number == 0));
        assert_eq!(part.membership_epoch, leader.store.epoch());
    }
    let (rows, loads) = whole(&sent);
    assert_eq!(rows.iter().map(|row| row.id).collect::<Vec<_>>(), [id.0]);
    assert!(loads.is_empty(), "a leader cuts no load row into a part");

    // A row's admission crosses as its age at the part's send.
    let later = parts(cut, Instant::now() + Duration::from_secs(5));
    let age = whole(&later).0[0].admitted_age_ms;
    assert!((5_000..65_000).contains(&age), "{age} ms");
}

/// The leader's log as its store's journal, and one write that lands
/// as a cut reads its place: where a write of another thread can.
struct AtTheCut {
    log: Arc<Log>,
    lands: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl Journal for AtTheCut {
    fn member(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        change: MembershipChange,
        row: Option<&WorkerRow>,
        left: Option<&WorkerRow>,
    ) -> bool {
        self.log.member(at, term, epoch, change, row, left)
    }

    fn status(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        overloaded: bool,
        models: Arc<[String]>,
    ) -> bool {
        self.log
            .status(at, term, epoch, id, from, to, overloaded, models)
    }

    fn term_rose(&self, term: u64) {
        self.log.term_rose(term);
    }

    fn generation(&self, at: Option<Position>, generation: u64) {
        self.log.generation(at, generation);
    }

    fn term_followed(&self, at: Position) {
        self.log.term_followed(at);
    }

    fn head(&self) -> Position {
        // Taken out before it runs: the write reads no head itself.
        let lands = self.lands.lock().take();
        if let Some(lands) = lands {
            lands();
        }
        self.log.head()
    }

    fn followed(&self) -> Option<u64> {
        self.log.followed()
    }

    fn led(&self) -> Option<u64> {
        self.log.led()
    }

    fn released(&self) {
        self.log.released();
    }

    fn restart(&self, at: Position) -> bool {
        self.log.restart(at).is_ok()
    }
}

#[test]
fn a_snapshot_a_take_landed_inside_is_refused() {
    let leader = Leader::elected();
    let told = Arc::new(AtomicUsize::new(0));
    let log = {
        let told = Arc::clone(&told);
        Arc::new(Log::new(WATCHED_EVENTS).on_watched(move || {
            told.fetch_add(1, Ordering::Relaxed);
        }))
    };
    let journal = Arc::new(AtTheCut {
        log: Arc::clone(&log),
        lands: Mutex::default(),
    });
    let store = Arc::new(MemoryStore::journaled(Arc::clone(&journal) as _));
    store.set_term(leader.term);
    // The journal hands the store's release on to its log, or the
    // log's listener hears of no write: the term's start is told.
    assert_eq!(
        told.load(Ordering::Relaxed),
        1,
        "the release was not handed on"
    );
    let cut_from = holder(&store);
    let replication = Replication::new(
        Arc::clone(&store),
        log,
        leader.elector.fence(),
        cut_from,
        Wakes::none(),
    );
    // No stream holds the cut past this line: the next call takes its
    // own.
    let served = replication.cut(leader.term).expect("a cut").at;
    assert_eq!(served.term, leader.term);

    // The store takes the next term after the call's admission, as the
    // cut reads its place: the place is that take's.
    let later = leader.term + 1;
    *journal.lands.lock() = Some(Box::new({
        let store = Arc::clone(&store);
        move || store.set_term(later)
    }));
    let refused = replication
        .cut(leader.term)
        .expect_err("a term beside a later term's place");
    assert_eq!(refused.code(), Code::Unavailable);
    assert_eq!(store.term(), later, "the take landed inside the call");
    // The later term's call is served at that place.
    let served = replication.cut(later).expect("the later term's snapshot");
    assert_eq!(served.at.term, later);
}

/// A dropped frame is unsent: the reopened stream sends at once, the word if it moved state.
#[test]
fn a_frame_the_fence_drops_after_its_build_is_unsent() {
    type Frame = (&'static str, fn(&mut Feed, Instant), bool);
    let cases: [Frame; 4] = [
        (
            "a heartbeat",
            |feed, at| assert!(matches!(feed.look(at), Step::Batch(_))),
            false,
        ),
        ("events", |_, _| {}, true),
        (
            "the word",
            |feed, _| feed.restore = Restore::Word(Why::Dropped),
            true,
        ),
        (
            "a part",
            |feed, _| feed.restore = Restore::Cut(Why::Dropped),
            true,
        ),
    ];
    let leader = Leader::leading();
    let source = rate_limits::source(&leader);
    let _first = source
        .sample(leader.term, leader.at, true, || leader.at)
        .expect("the first set");
    let late = source.fence.turns_at(leader.at).expect("the lease") + Duration::from_micros(1);
    // The election's answer to the named leave is owed, so the stream idles.
    let mut owed = None;
    source.names(leader.term, STANDBY.to_owned(), |answer| {
        owed = Some(answer);
    });
    let beat = leader.at + BEAT;
    for (frame, before, resyncs) in cases {
        let calls = Cell::new(0);
        let counting = || {
            calls.set(calls.get() + 1);
            beat
        };
        let mut counted = rate_limits::follows_from(&source, &leader, START, true);
        before(&mut counted, leader.at);
        assert!(
            matches!(counted.look_with(counting), Step::Batch(_)),
            "{frame}"
        );
        let last = calls.replace(0);
        let closing = || {
            calls.set(calls.get() + 1);
            if calls.get() < last {
                beat
            } else {
                late
            }
        };
        let mut feed = rate_limits::follows_from(&source, &leader, START, true);
        before(&mut feed, leader.at);
        assert!(matches!(feed.look_with(closing), Step::Idle), "{frame}");
        // The renewal reopens the fence under the same term.
        let next = batch(feed.look(beat));
        assert_eq!(next.resync_required, resyncs, "after {frame}");
    }
    assert!(owed.is_some());
}

/// A cut a lapse ends anywhere in its look is owed where the fence reopens, from part zero.
#[test]
fn a_cut_the_fence_ends_is_still_owed_where_it_reopens() {
    let leader = Leader::leading();
    let source = rate_limits::source(&leader);
    let _first = source
        .sample(leader.term, leader.at, true, || leader.at)
        .expect("the first set");
    let late = source.fence.turns_at(leader.at).expect("the lease") + Duration::from_micros(1);
    let mut owed = None;
    source.names(leader.term, STANDBY.to_owned(), |answer| {
        owed = Some(answer);
    });
    let calls = Cell::new(0);
    let counting = || {
        calls.set(calls.get() + 1);
        leader.at
    };
    let mut feed = rate_limits::follows_from(&source, &leader, START, true);
    feed.restore = Restore::Cut(Why::Dropped);
    assert!(matches!(feed.look_with(counting), Step::Batch(_)));
    let last = calls.get();
    for lapses_at in 1..=last {
        calls.set(0);
        let lapsing = || {
            calls.set(calls.get() + 1);
            if calls.get() < lapses_at {
                leader.at
            } else {
                late
            }
        };
        let mut feed = rate_limits::follows_from(&source, &leader, START, true);
        feed.restore = Restore::Cut(Why::Dropped);
        let step = feed.look_with(lapsing);
        assert!(
            matches!(step, Step::Idle),
            "clock call {lapses_at}: {step:?}"
        );
        // The renewal reopens the fence under the same term.
        let mut sent = batch(feed.look(leader.at));
        if sent.resync_required {
            sent = batch(feed.look(leader.at));
        }
        let part = sent.snapshot.map(|part| part.part);
        assert_eq!(part, Some(0), "the fence closed at clock call {lapses_at}");
    }
    assert!(owed.is_some());
}
