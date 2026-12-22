use std::{sync::mpsc as sync_mpsc, thread};

use axum::body::Bytes;
use http_body_util::StreamBody;
use tokio::sync::mpsc;
use tokio_stream::{wrappers::ReceiverStream, StreamExt as _};
use tonic::{codec::Codec as _, metadata::AsciiMetadataValue, Request, Streaming};
use tonic_prost::ProstCodec;

use super::*;

fn tenant(n: u64) -> u64 {
    n.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn delta_feed(source: &Replication, leader: &Leader, place: Position) -> Feed {
    let mut feed = follows_from(source, leader, place, true);
    feed.deltas = Some((0, Vec::new()));
    feed
}

fn delta_standby() -> (Arc<MemoryStore>, Follower) {
    let (store, follower) = standby();
    follower.expect_deltas(true);
    (store, follower)
}

fn sweep_limits(store: &MemoryStore, at: Instant) {
    store.with_snapshot(|world| {
        let admitted = world
            .spec()
            .engine()
            .admitted()
            .expect("a limited admission");
        let now = world.front().clock().micros(at);
        for (_, _, limit) in admitted.rate_limits() {
            limit.sweep(now);
        }
    });
}

fn held_tenants(store: &MemoryStore) -> usize {
    store.with_snapshot(|world| {
        world
            .spec()
            .engine()
            .admitted()
            .expect("a limited admission")
            .rate_limits()
            .next()
            .expect("tenant limit")
            .2
            .read()
            .counters
    })
}

#[tokio::test(start_paused = true)]
async fn a_delta_stream_sends_only_the_single_changed_tenant_row() {
    let leader = Leader::leading();
    if let Some(gap) = leader.at.checked_duration_since(stream_now()) {
        tokio::time::advance(gap).await;
    }
    let source = source(&leader);
    let start = stream_now();
    for n in 1..=10_000 {
        assert!(passes(&leader.store, tenant(n), 0, start));
    }

    let (frames, sent) = mpsc::channel::<Result<http_body::Frame<Bytes>, Status>>(4);
    let hello = proto::ReplicaFrame {
        frame: Some(Frame::Hello(proto::ReplicaHello {
            replica_id: STANDBY.to_owned(),
            rate_limit_copies: true,
            ..Default::default()
        })),
    };
    let size = u32::try_from(hello.encoded_len()).expect("small frame");
    let mut bytes = vec![0];
    bytes.extend_from_slice(&size.to_be_bytes());
    hello.encode(&mut bytes).expect("encodes");
    frames
        .try_send(Ok(http_body::Frame::data(Bytes::from(bytes))))
        .expect("sends hello");
    let inbound = Streaming::new_request(
        ProstCodec::<proto::ReplicationBatch, proto::ReplicaFrame>::default().decoder(),
        StreamBody::new(ReceiverStream::new(sent)),
        None,
        None,
    );
    let mut request = Request::new(inbound);
    request
        .metadata_mut()
        .insert(RATE_LIMIT_DELTAS, AsciiMetadataValue::from_static("1"));
    let response = source
        .replicate(
            &Floors::default(),
            leader.term,
            &standby_identity(),
            request,
            |_| None,
        )
        .await
        .expect("stream opens");
    assert_eq!(
        response.metadata().get(RATE_LIMIT_DELTAS),
        Some(&AsciiMetadataValue::from_static("1")),
        "leader confirms delta replication"
    );
    let mut batches = response.into_inner();
    let baseline = batches
        .next()
        .await
        .expect("baseline batch")
        .expect("ok baseline");
    let base_copy = copies(&baseline)[0];
    assert_eq!(base_copy.base_seq, 0);
    assert_eq!(base_copy.tenant_fingerprints.len(), 10_000);
    let baseline_bytes = base_copy.encoded_len();

    tokio::time::advance(BEAT).await;
    let idle = batches
        .next()
        .await
        .expect("idle heartbeat")
        .expect("ok idle");
    assert!(idle.events.is_empty(), "0 changed tenants sends 0 rows");

    tokio::time::advance(BEAT).await;
    let now = stream_now();
    assert!(passes(&leader.store, tenant(10_001), 0, now));
    let next = batches
        .next()
        .await
        .expect("delta batch")
        .expect("ok delta");
    let sent_copies = copies(&next);
    assert_eq!(sent_copies.len(), 1);
    assert_eq!(sent_copies[0].base_seq, base_copy.source_seq);
    assert_eq!(sent_copies[0].tenant_fingerprints, vec![tenant(10_001)]);
    assert!(
        sent_copies[0].encoded_len() * 1_000 < baseline_bytes,
        "1-row delta ({}) must be >1000x smaller than 10_000-row baseline ({baseline_bytes})",
        sent_copies[0].encoded_len()
    );
}

#[test]
fn a_promoted_standby_enforces_exact_limits_after_delta_replication_and_evictions() {
    let mut leader = Leader::leading();
    let source = source(&leader);
    let (store, follower) = delta_standby();
    for n in 1..=20 {
        assert!(passes(&leader.store, tenant(n), 0, leader.at));
    }

    let mut feed = delta_feed(&source, &leader, START);
    let baseline = batch(feed.look(leader.at));
    let base_seq = copies(&baseline)[0].source_seq;
    assert_eq!(copies(&baseline)[0].base_seq, 0);
    follower.apply(&baseline, leader.at).expect("baseline");
    assert_eq!(held_tenants(&store), 20);

    let t1 = leader.at + BEAT;
    let idle = batch(feed.look(t1));
    assert!(idle.events.is_empty(), "unchanged tick sends no events");

    let t2 = leader.at + 2 * BEAT;
    assert!(passes(&leader.store, tenant(21), 0, t2));
    let delta1 = batch(feed.look(t2));
    let c1 = copies(&delta1);
    assert_eq!(c1.len(), 1);
    assert_eq!(c1[0].base_seq, base_seq);
    assert_eq!(c1[0].tenant_fingerprints, vec![tenant(21)]);
    follower.apply(&delta1, t2).expect("apply 1-row delta");
    assert_eq!(held_tenants(&store), 21);

    let t3 = leader.at + Duration::from_secs(61);
    for sec in 2..=61 {
        let _ = leader.elector.tick(leader.at + Duration::from_secs(sec));
    }
    sweep_limits(&leader.store, t3);
    assert_eq!(held_tenants(&leader.store), 1);
    let delta2 = batch(feed.look(t3));
    let c2 = copies(&delta2);
    assert_eq!(c2.len(), 1);
    assert_eq!(c2[0].base_seq, c1[0].source_seq);
    assert_eq!(c2[0].tenant_fingerprints.len(), 20);
    assert!(c2[0].spent.iter().all(|&v| v == 0.0));
    follower.apply(&delta2, t3).expect("apply deletion delta");
    assert_eq!(held_tenants(&store), 1);

    assert!(election::taken(&store, leader.term + 1, true));
    assert!(
        !passes(&store, tenant(21), 0, t3),
        "tenant 21 stays limited after takeover"
    );
    assert!(
        passes(&store, tenant(1), 0, t3),
        "expired tenant 1 was removed and can pass after takeover"
    );
}

#[test]
fn reconnect_and_sequence_gap_fall_back_to_full_copy_with_base_seq_zero() {
    let mut leader = Leader::leading();
    let source = source(&leader);
    let (store, follower) = delta_standby();
    assert!(passes(&leader.store, tenant(1), 0, leader.at));

    let mut feed = delta_feed(&source, &leader, START);
    let baseline = batch(feed.look(leader.at));
    follower.apply(&baseline, leader.at).expect("baseline");

    let mut reconnected = delta_feed(&source, &leader, follower.place());
    let t1 = leader.at + BEAT;
    let _ = leader.elector.tick(t1);
    assert!(passes(&leader.store, tenant(2), 0, t1));
    let after_reconnect = batch(reconnected.look(t1));
    let rc = copies(&after_reconnect);
    assert_eq!(rc.len(), 1);
    assert_eq!(rc[0].base_seq, 0, "reconnect sends full copy first");
    assert_eq!(rc[0].tenant_fingerprints.len(), 2);
    follower
        .apply(&after_reconnect, t1)
        .expect("apply full copy after reconnect");

    let t2 = leader.at + 2 * BEAT;
    let _ = leader.elector.tick(t2);
    assert!(passes(&leader.store, tenant(3), 0, t2));
    let resumed = batch(reconnected.look(t2));
    assert_eq!(copies(&resumed)[0].base_seq, rc[0].source_seq);
    assert_eq!(copies(&resumed)[0].tenant_fingerprints, vec![tenant(3)]);
    follower
        .apply(&resumed, t2)
        .expect("delta resumes after reconnect");

    let t3 = leader.at + 3 * BEAT;
    let _ = leader.elector.tick(t3);
    assert!(passes(&leader.store, tenant(4), 0, t3));
    source
        .sample(leader.term, t3, false, || t3)
        .expect("tick 3 sample");
    let t4 = leader.at + 4 * BEAT;
    let _ = leader.elector.tick(t4);
    assert!(passes(&leader.store, tenant(5), 0, t4));
    let caught_up = batch(reconnected.look(t4));
    let sent = copies(&caught_up);
    assert_eq!(sent.len(), 2, "pointer + live fallback copy");
    assert_ne!(sent[0].replacement_seq, 0);
    assert_eq!(sent[0].base_seq, 0);
    assert_eq!(sent[1].replacement_seq, 0);
    assert_eq!(sent[1].base_seq, 0, "gap falls back to full copy");
    assert_eq!(sent[1].tenant_fingerprints.len(), 5);
    follower
        .apply(&caught_up, t4)
        .expect("apply pointer + fallback full copy");
    assert_eq!(held_tenants(&store), 5);

    let t5 = leader.at + 5 * BEAT;
    let _ = leader.elector.tick(t5);
    assert!(passes(&leader.store, tenant(6), 0, t5));
    let after_gap = batch(reconnected.look(t5));
    assert_eq!(copies(&after_gap)[0].base_seq, sent[1].source_seq);
    assert_eq!(copies(&after_gap)[0].tenant_fingerprints, vec![tenant(6)]);
    follower
        .apply(&after_gap, t5)
        .expect("delta resumes after gap fallback");
    assert_eq!(held_tenants(&store), 6);
}

#[test]
fn base_seq_mismatch_and_invalid_deltas_fail_closed_and_recover_via_full_copy() {
    let leader = Leader::leading();
    let source = source(&leader);
    let (store, follower) = delta_standby();
    assert!(passes(&leader.store, tenant(1), 0, leader.at));

    let mut feed = delta_feed(&source, &leader, START);
    let baseline = batch(feed.look(leader.at));
    let base_seq = copies(&baseline)[0].source_seq;
    follower.apply(&baseline, leader.at).expect("baseline");

    let t1 = leader.at + BEAT;
    assert!(passes(&leader.store, tenant(2), 0, t1));
    let live = batch(feed.look(t1));
    let valid = copies(&live)[0].clone();
    assert_eq!(valid.base_seq, base_seq);
    let before = follower.place();

    for bad in [
        proto::RateLimitCopy {
            base_seq: base_seq - 1,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            base_seq: valid.source_seq,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            base_seq: valid.source_seq + 1,
            ..valid.clone()
        },
        proto::RateLimitCopy {
            replacement_seq: live.head_seq,
            tenant_fingerprints: Vec::new(),
            spent: Vec::new(),
            ..valid.clone()
        },
        proto::RateLimitCopy {
            tenant_fingerprints: vec![tenant(2), tenant(2)],
            spent: vec![1.0, 1.0],
            ..valid.clone()
        },
    ] {
        let mut wrong = live.clone();
        wrong.events[0].event = Some(Sent::RateLimits(bad));
        assert!(matches!(follower.apply(&wrong, t1), Err(Halt::Unread(_))));
        assert_eq!(follower.place(), before);
        assert_eq!(held_tenants(&store), 1);
    }

    let (_, old_follower) = standby();
    old_follower.apply(&baseline, leader.at).expect("baseline");
    assert!(matches!(
        old_follower.apply(&live, t1),
        Err(Halt::Unread(_))
    ));

    let (_, fresh) = delta_standby();
    let mut bad_baseline = baseline.clone();
    for event in &mut bad_baseline.events {
        if let Some(Sent::RateLimits(copy)) = &mut event.event {
            if copy.limit_index == 0 {
                copy.base_seq = 1;
            }
        }
    }
    assert!(matches!(
        fresh.apply(&bad_baseline, leader.at),
        Err(Halt::Unread(_))
    ));

    let mut snap_feed = follows_from(&source, &leader, past_the_head(&leader), true);
    assert!(batch(snap_feed.look(t1)).resync_required);
    let mut staged = follower.staging();
    let part0 = batch(snap_feed.look(t1));
    assert!(staged.take(&part0, t1).expect("part 0").is_none());
    let mut part1 = batch(snap_feed.look(t1));
    part1
        .snapshot
        .as_mut()
        .expect("snapshot")
        .rate_limits
        .as_mut()
        .expect("page")
        .base_seq = base_seq;
    assert!(staged.take(&part1, t1).is_err());

    let mut recovery_feed = delta_feed(&source, &leader, follower.place());
    let recovered = batch(recovery_feed.look(t1));
    assert_eq!(copies(&recovered)[0].base_seq, 0);
    assert_eq!(copies(&recovered)[0].tenant_fingerprints.len(), 2);
    follower
        .apply(&recovered, t1)
        .expect("recovers via full copy");
    assert_eq!(held_tenants(&store), 2);
}

#[test]
fn old_standby_without_delta_header_receives_full_copies_and_snapshots_materialize_whole_tables() {
    let leader = Leader::leading();
    let source = source(&leader);
    let (_, old_follower) = standby();
    for n in 1..=10 {
        assert!(passes(&leader.store, tenant(n), 0, leader.at));
    }

    let mut old_feed = follows_from(&source, &leader, START, true);
    let initial = batch(old_feed.look(leader.at));
    old_follower.apply(&initial, leader.at).expect("baseline");

    let t1 = leader.at + BEAT;
    assert!(passes(&leader.store, tenant(11), 0, t1));
    let full = batch(old_feed.look(t1));
    let sent = copies(&full);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].base_seq, 0, "old standby gets base_seq = 0");
    assert_eq!(sent[0].tenant_fingerprints.len(), 11);
    old_follower.apply(&full, t1).expect("old standby applies");

    let (snap_store, snap_follower) = delta_standby();
    let mut snap_feed = delta_feed(&source, &leader, past_the_head(&leader));
    assert!(batch(snap_feed.look(t1)).resync_required);
    let mut staged = snap_follower.staging();
    let mut saw_page = false;
    let whole = (0..4)
        .find_map(|_| {
            let b = batch(snap_feed.look(t1));
            if let Some(copy) = b.snapshot.as_ref().and_then(|s| s.rate_limits.as_deref()) {
                assert_eq!(copy.base_seq, 0, "snapshot pages always have base_seq = 0");
                saw_page = true;
            }
            staged.take(&b, t1).expect("valid snapshot part")
        })
        .expect("complete snapshot");
    assert!(saw_page);
    assert_eq!(
        snap_follower.restore(whole.0, whole.1.as_ref(), whole.2),
        Ok(true)
    );
    assert_eq!(held_tenants(&snap_store), 11);
}

#[test]
fn failed_scan_resets_dirty_tracking_before_releasing_samples_lock() {
    let policy = POLICY.replace(
        "- { shared: true, tokens_per_minute: 10, mode: enforce }",
        "- { requests_per_minute: 20, mode: enforce }",
    );
    let leader = Leader::leading();
    let source = source_with(&leader, &policy);
    assert!(passes(&leader.store, tenant(1), 0, leader.at));
    source
        .sample(leader.term, leader.at, false, || leader.at)
        .expect("baseline sample");

    let t1 = leader.at + BEAT;
    assert!(passes(&leader.store, tenant(2), 0, t1));
    let world = leader.store.snapshot();
    let admitted = world.spec().engine().admitted().expect("two tenant limits");
    let mut all = admitted.rate_limits().map(|(_, _, l)| l);
    let limit0 = all.next().expect("limit 0");
    let limit1 = all.next().expect("limit 1");

    let (entered_tx, entered_rx) = sync_mpsc::channel();
    let (go_tx, go_rx) = sync_mpsc::channel();
    let source_ref = &source;
    let term = leader.term;
    let expired = leader.at + Duration::from_secs(3600);
    let locked_during_reset = thread::scope(|scope| {
        let failed = scope.spawn(move || {
            let res = source_ref.sample(term, t1, false, || {
                entered_tx.send(()).expect("entered publish");
                go_rx.recv().expect("released");
                expired
            });
            assert!(res.is_err(), "expired lease fails scan");
        });
        entered_rx.recv().expect("wait for drain");
        let hold = limit1.hold_plain_shard(0);
        go_tx.send(()).expect("unblock scan");
        loop {
            if limit0.dirty_is_reset() {
                break;
            }
            assert!(!failed.is_finished(), "failed scan ended without resetting");
            thread::yield_now();
        }
        let locked = source.samples.is_locked();
        drop(hold);
        failed.join().expect("join failed scan");
        locked
    });
    assert!(
        locked_during_reset,
        "reset_dirty must run before releasing the samples lock"
    );
    assert!(limit0.dirty_is_reset() && limit1.dirty_is_reset());
    let recovered = source
        .sample(leader.term, t1, false, || t1)
        .expect("recovery sample");
    let mut feed = delta_feed(&source, &leader, START);
    let sent = batch(feed.look(t1));
    let live: Vec<_> = copies(&sent)
        .into_iter()
        .filter(|c| c.replacement_seq == 0)
        .collect();
    assert_eq!(live.len(), 2);
    assert_eq!(live[0].base_seq, 0);
    assert_eq!(live[0].tenant_fingerprints.len(), 2);
    assert_eq!(live[1].base_seq, 0);
    assert_eq!(live[1].tenant_fingerprints.len(), 2);
    assert_eq!(recovered.last_seq(), live[1].source_seq);
}

#[test]
fn restore_drops_samples_lock_before_materializing_full_copies() {
    let leader = Leader::leading();
    let source = source(&leader);
    assert!(passes(&leader.store, tenant(1), 0, leader.at));
    source
        .sample(leader.term, leader.at, false, || leader.at)
        .expect("baseline sample");

    let t1 = leader.at + BEAT;
    assert!(passes(&leader.store, tenant(2), 0, t1));
    source
        .sample(leader.term, t1, false, || t1)
        .expect("delta sample");

    let mut locked = true;
    let (mut parts, _) = source
        .restore_between(
            leader.term,
            || t1,
            true,
            || {
                locked = source.samples.is_locked();
            },
        )
        .expect("restore ok")
        .expect("restore parts");
    assert!(
        !locked,
        "samples lock must be dropped before snapshot full_for materialization"
    );
    let _ = parts.next(t1).expect("part 0");
    let (part1, _) = parts.next(t1).expect("part 1");
    let copy = part1
        .snapshot
        .expect("snapshot")
        .rate_limits
        .expect("first tenant page");
    assert_eq!(copy.base_seq, 0);
    assert_eq!(copy.tenant_fingerprints.len(), 2);
}

#[test]
fn dirty_overflow_falls_back_to_base_seq_zero_and_mask_only_delta_preserves_rows() {
    let mut leader = Leader::leading();
    let source = source(&leader);
    let (store, follower) = delta_standby();
    for k in 1..=TENANTS as u64 {
        assert!(passes(&leader.store, k, 0, leader.at));
    }
    let mut feed = delta_feed(&source, &leader, START);
    let baseline = batch(feed.look(leader.at));
    let base_seq = copies(&baseline)[0].source_seq;
    assert_eq!(copies(&baseline)[0].base_seq, 0);
    follower.apply(&baseline, leader.at).expect("baseline");
    assert_eq!(held_tenants(&store), TENANTS);

    let t1 = leader.at + BEAT;
    let _ = leader.elector.tick(t1);
    assert!(passes(&leader.store, (3u64 << 32) | 1, 0, t1));
    let mask_batch = batch(feed.look(t1));
    let mask_copies = copies(&mask_batch);
    assert_eq!(mask_copies.len(), 1);
    assert_eq!(mask_copies[0].base_seq, base_seq);
    assert!(mask_copies[0].tenant_fingerprints.is_empty());
    assert!(mask_copies[0].spent.is_empty());
    assert_eq!(mask_copies[0].refund_mask, 1 << 3);
    follower
        .apply(&mask_batch, t1)
        .expect("mask-only delta applies");
    assert_eq!(held_tenants(&store), TENANTS);

    let t2 = leader.at + Duration::from_secs(61);
    for sec in 2..=61 {
        let _ = leader.elector.tick(leader.at + Duration::from_secs(sec));
    }
    sweep_limits(&leader.store, t2);
    assert!(passes(&leader.store, TENANTS as u64 + 1, 0, t2));
    let overflow = batch(feed.look(t2));
    let ov_copies = copies(&overflow);
    assert_eq!(ov_copies.len(), 1);
    assert_eq!(ov_copies[0].base_seq, 0, "mark overflow sends full copy");
    assert_eq!(ov_copies[0].tenant_fingerprints, vec![TENANTS as u64 + 1]);
    follower.apply(&overflow, t2).expect("overflow full copy");
    assert_eq!(held_tenants(&store), 1);
}

#[test]
fn fallback_full_copy_preserves_dirty_marks_and_converges_with_delta_peer() {
    let mut leader = Leader::leading();
    let source = source(&leader);
    let (store_a, follower_a) = delta_standby();
    let (store_b, follower_b) = delta_standby();
    assert!(passes(&leader.store, tenant(1), 0, leader.at));

    let mut feed_a = delta_feed(&source, &leader, START);
    let mut feed_b = delta_feed(&source, &leader, START);
    let base = batch(feed_a.look(leader.at));
    follower_a.apply(&base, leader.at).expect("A baseline");
    let base_b = batch(feed_b.look(leader.at));
    follower_b.apply(&base_b, leader.at).expect("B baseline");
    feed_b.deltas = Some((0, Vec::new()));

    let t1 = leader.at + BEAT;
    let _ = leader.elector.tick(t1);
    assert!(passes(&leader.store, tenant(2), 0, t1));
    let delta1 = batch(feed_a.look(t1));
    let c1 = copies(&delta1)[0];
    assert_ne!(c1.base_seq, 0);
    assert_eq!(c1.tenant_fingerprints, vec![tenant(2)]);
    follower_a.apply(&delta1, t1).expect("A delta 1");
    assert_eq!(held_tenants(&store_a), 2);

    assert!(passes(&leader.store, tenant(3), 0, t1));
    let fallback_b = batch(feed_b.look(t1));
    let fb = copies(&fallback_b)[0];
    assert_eq!(fb.source_seq, c1.source_seq);
    assert_eq!(fb.base_seq, 0);
    assert_eq!(fb.tenant_fingerprints.len(), 3);
    follower_b.apply(&fallback_b, t1).expect("B fallback copy");
    assert_eq!(held_tenants(&store_b), 3);

    let t2 = leader.at + 2 * BEAT;
    let _ = leader.elector.tick(t2);
    let delta2_a = batch(feed_a.look(t2));
    let c2_a = copies(&delta2_a)[0];
    assert_eq!(c2_a.base_seq, c1.source_seq);
    assert_eq!(c2_a.tenant_fingerprints, vec![tenant(3)]);
    follower_a.apply(&delta2_a, t2).expect("A delta 2");

    let delta2_b = batch(feed_b.look(t2));
    let c2_b = copies(&delta2_b)[0];
    assert_eq!(c2_b.base_seq, fb.source_seq);
    assert_eq!(c2_b.tenant_fingerprints, vec![tenant(3)]);
    follower_b.apply(&delta2_b, t2).expect("B delta 2");

    assert_eq!(held_tenants(&store_a), 3);
    assert_eq!(held_tenants(&store_b), 3);
    let sample_store = |store: &MemoryStore| {
        store.with_snapshot(|world| {
            let limit = world
                .spec()
                .engine()
                .admitted()
                .expect("admitted")
                .rate_limits()
                .next()
                .expect("tenant limit")
                .2;
            spending::sample(limit, world.front().clock().micros(t2))
        })
    };
    let (keys_a, spent_a, mask_a, _) = sample_store(&store_a).expect("sample A");
    let (keys_b, spent_b, mask_b, _) = sample_store(&store_b).expect("sample B");
    assert_eq!((keys_a, mask_a), (keys_b, mask_b));
    assert_eq!(spent_a.len(), spent_b.len());
    for (a, b) in spent_a.iter().zip(&spent_b) {
        assert!((a - b).abs() < 1e-9, "converged spent differs: {a} vs {b}");
    }
}
