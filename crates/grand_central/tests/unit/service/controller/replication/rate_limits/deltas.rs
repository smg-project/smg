use std::{sync::mpsc as sync_mpsc, thread};

use axum::body::Bytes;
use http_body_util::StreamBody;
use tokio::sync::mpsc;
use tokio_stream::{wrappers::ReceiverStream, StreamExt as _};
use tonic::{codec::Codec as _, metadata::AsciiMetadataValue, Request, Streaming};
use tonic_prost::ProstCodec;

use super::*;
use crate::engine::framework::limits::{self, EndCounts};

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

    for claimed in [base_seq - 1, valid.source_seq, valid.source_seq + 1] {
        let mut wrong = live.clone();
        wrong.events[0].event = Some(Sent::RateLimits(proto::RateLimitCopy {
            base_seq: claimed,
            ..valid.clone()
        }));
        assert_eq!(
            follower.apply(&wrong, t1),
            Err(Halt::DeltaBase {
                installed: base_seq,
                claimed,
            })
        );
        assert_eq!(follower.place(), before);
        assert_eq!(held_tenants(&store), 1);
    }
    for bad in [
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
        assert!(matches!(
            follower.apply(&wrong, t1),
            Err(Halt::Unread(r)) if r.path == "batch.events.rate_limits"
        ));
        assert_eq!(follower.place(), before);
        assert_eq!(held_tenants(&store), 1);
    }

    let (_, old_follower) = standby();
    old_follower.apply(&baseline, leader.at).expect("baseline");
    assert!(matches!(
        old_follower.apply(&live, t1),
        Err(Halt::Unread(r)) if r.path == "batch.events.rate_limits.base_seq"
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
    assert_eq!(
        fresh.apply(&bad_baseline, leader.at),
        Err(Halt::DeltaBase {
            installed: 0,
            claimed: 1,
        })
    );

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

fn set_over_bound(store: &MemoryStore, key: u64, at: Option<Instant>) {
    store.with_snapshot(|world| {
        let limit0 = world
            .spec()
            .engine()
            .admitted()
            .expect("admitted")
            .rate_limits()
            .next()
            .expect("tenant limit")
            .2;
        limit0.set_plain_over_bound(key, at.map(|t| world.front().clock().micros(t)));
    });
}

struct CapacityRace {
    leader: Leader,
    source: Replication,
    t_base: Instant,
    t1: Instant,
    old_feed: Feed,
    old_store: Arc<MemoryStore>,
    old_follower: Follower,
}

async fn fill_for_capacity_race() -> CapacityRace {
    let policy = POLICY.replace("requests_per_minute: 1", "requests_per_minute: 2");
    let (old_store, old_follower) = standby();
    let mut leader = Leader::leading();
    if let Some(gap) = leader.at.checked_duration_since(stream_now()) {
        tokio::time::advance(gap).await;
    }
    let t0 = stream_now();
    let _ = leader.elector.tick(t0);
    let source = source_with(&leader, &policy);
    assert!(passes(&leader.store, 1, 0, t0));
    tokio::time::advance(BEAT).await;
    let t_base = stream_now();
    let _ = leader.elector.tick(t_base);
    assert!(passes(&leader.store, 2, 0, t_base));
    for k in 1..=(TENANTS - 2) as u64 {
        assert!(passes(&leader.store, (1u64 << 32) | k, 0, t_base));
    }
    assert_eq!(held_tenants(&leader.store), TENANTS);

    let mut old_feed = follows_from(&source, &leader, START, true);
    let baseline = batch(old_feed.look(t_base));
    old_follower.apply(&baseline, t_base).expect("baseline");
    assert_eq!(held_tenants(&old_store), TENANTS);

    tokio::time::advance(BEAT).await;
    let t1 = stream_now();
    let _ = leader.elector.tick(t1);
    assert!(passes(&leader.store, 2, 0, t1));
    source
        .sample(leader.term, t1, false, || t1)
        .expect("delta sample at t1");
    CapacityRace {
        leader,
        source,
        t_base,
        t1,
        old_feed,
        old_store,
        old_follower,
    }
}

#[tokio::test(start_paused = true)]
async fn table_walk_race_in_full_copy_idles_old_standby_instead_of_resyncing() {
    let CapacityRace {
        leader,
        t1,
        mut old_feed,
        old_store,
        old_follower,
        ..
    } = fill_for_capacity_race().await;
    let extra = (4u64 << 32) | 1;

    set_over_bound(&leader.store, extra, Some(t1));
    let feed_step = old_feed.look(t1);
    set_over_bound(&leader.store, extra, None);
    assert!(
        matches!(feed_step, Step::Idle),
        "transient table-walk race must idle old standby instead of resyncing: {feed_step:?}"
    );
    assert!(
        matches!(old_feed.restore, Restore::No),
        "transient race must not schedule Why::Superseded restore: {:?}",
        old_feed.restore
    );
    assert_eq!(old_feed.next_look, t1 + RECHECK);

    tokio::time::advance(RECHECK).await;
    let retry_at = stream_now();
    let retried = batch(old_feed.look(retry_at));
    assert!(!retried.resync_required);
    let sent = copies(&retried);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].base_seq, 0);
    assert_eq!(sent[0].tenant_fingerprints.len(), TENANTS);
    old_follower
        .apply(&retried, retry_at)
        .expect("old standby applies retried live full copy");
    assert_eq!(held_tenants(&old_store), TENANTS);
}

#[tokio::test(start_paused = true)]
async fn repeated_table_walk_race_in_live_replay_closes_at_unsampled_deadline() {
    let CapacityRace {
        mut leader,
        source,
        t_base,
        t1,
        mut old_feed,
        ..
    } = fill_for_capacity_race().await;
    let mid = t1 + Duration::from_millis(500);
    tokio::time::advance(Duration::from_millis(500)).await;
    let _ = leader.elector.tick(mid);
    source
        .sample(leader.term, mid, true, || mid)
        .expect("refreshed delta sample");

    let extra = (4u64 << 32) | 1;
    set_over_bound(&leader.store, extra, Some(mid));

    let ends = t_base + UNSAMPLED;
    assert!(matches!(old_feed.look(mid), Step::Idle));
    assert_eq!(old_feed.next_look, mid + RECHECK);

    let early = mid + Duration::from_millis(5);
    tokio::time::advance(Duration::from_millis(5)).await;
    let early_step = old_feed.look(early);
    let early_next = old_feed.next_look;

    let step2 = mid + RECHECK;
    tokio::time::advance(step2 - early).await;
    assert!(matches!(old_feed.look(step2), Step::Idle));
    assert_eq!(old_feed.next_look, step2 + RECHECK);

    let near = ends - Duration::from_millis(5);
    tokio::time::advance(near - step2).await;
    let _ = leader.elector.tick(near);
    let near_step = old_feed.look(near);
    let near_next = old_feed.next_look;

    tokio::time::advance(Duration::from_millis(5)).await;
    let _ = leader.elector.tick(ends);
    let end_step = old_feed.look(ends);
    set_over_bound(&leader.store, extra, None);
    match end_step {
        Step::Close(status) => {
            assert_eq!(status.code(), Code::Unavailable);
            assert_eq!(
                status.message(),
                "the tenant table changed during the sample"
            );
        }
        other => panic!("expected Unavailable close at UNSAMPLED deadline, got {other:?}"),
    }
    assert!(matches!(early_step, Step::Idle));
    assert_eq!(
        early_next,
        mid + RECHECK,
        "early wake before RECHECK must keep scheduled retry time"
    );
    assert!(matches!(near_step, Step::Idle));
    assert_eq!(
        near_next, ends,
        "retry within RECHECK of UNSAMPLED deadline must clamp next_look to ends"
    );
}

#[tokio::test(start_paused = true)]
async fn restore_retries_transient_full_for_table_walk_race() {
    let CapacityRace {
        leader, source, t1, ..
    } = fill_for_capacity_race().await;
    let extra = (4u64 << 32) | 1;

    let set = source
        .samples
        .lock()
        .clone()
        .expect("published delta sample");
    let world = leader.store.snapshot();
    set_over_bound(&leader.store, extra, Some(t1));
    let direct_race = set.full_for(&world);
    set_over_bound(&leader.store, extra, None);
    assert_eq!(
        direct_race.expect_err("table-walk race error"),
        Miss::TableChanged,
        "full_for must report TableChanged, not Superseded, on the table-walk race"
    );

    let injected = Cell::new(false);
    let retried = Cell::new(false);
    let restore_res = source.restore_between(
        leader.term,
        || {
            if injected.replace(false) {
                set_over_bound(&leader.store, extra, None);
                retried.set(true);
            }
            t1
        },
        true,
        || {
            set_over_bound(&leader.store, extra, Some(t1));
            injected.set(true);
        },
    );
    assert!(
        retried.get(),
        "restore_between must retry after first full_for Miss::TableChanged"
    );
    let (mut parts, _) = restore_res
        .expect("restore must retry transient full_for race instead of failing")
        .expect("restore parts");
    let _ = parts.next(t1).expect("part 0");
    let (part1, _) = parts.next(t1).expect("part 1");
    let copy = part1
        .snapshot
        .expect("snapshot")
        .rate_limits
        .expect("first rate-limit page");
    assert_eq!(copy.base_seq, 0);
    assert!(!copy.tenant_fingerprints.is_empty());

    let retries = Cell::new(0usize);
    set_over_bound(&leader.store, extra, Some(t1));
    let double_race = source.full_for(&set, leader.term, || {
        retries.set(retries.get() + 1);
        t1
    });
    set_over_bound(&leader.store, extra, None);
    assert_eq!(retries.get(), 1, "full_for must retry once before failing");
    let err = double_race.expect_err("repeated table-walk race returns Unavailable");
    assert_eq!(err.code(), Code::Unavailable);
    assert_eq!(err.message(), "the tenant table changed during the sample");

    let documents = source.documents.as_ref().expect("documents");
    let changed = POLICY.replace("tokens_per_minute: 10", "tokens_per_minute: 9");
    documents
        .apply(changed.into_bytes(), Format::Yaml)
        .expect("newer policy generation");
    let set2 = source
        .samples
        .lock()
        .clone()
        .expect("older generation delta sample");
    assert_eq!(
        set2.full_for(&leader.store.snapshot())
            .expect_err("superseded policy"),
        Miss::Superseded,
        "policy generation mismatch must remain Miss::Superseded"
    );
}

#[test]
fn delta_base_mismatch_and_unnegotiated_delta_are_distinguished_from_invalid_copy() {
    let leader = Leader::leading();
    let source = source(&leader);
    let (_, follower) = delta_standby();
    assert!(passes(&leader.store, tenant(1), 0, leader.at));

    let mut feed = delta_feed(&source, &leader, START);
    let baseline = batch(feed.look(leader.at));
    let base_seq = copies(&baseline)[0].source_seq;
    follower.apply(&baseline, leader.at).expect("baseline");

    let t1 = leader.at + BEAT;
    assert!(passes(&leader.store, tenant(2), 0, t1));
    let live = batch(feed.look(t1));
    let valid = copies(&live)[0].clone();

    let mut invalid = live.clone();
    invalid.events[0].event = Some(Sent::RateLimits(proto::RateLimitCopy {
        tenant_fingerprints: vec![tenant(2), tenant(2)],
        spent: vec![1.0, 1.0],
        ..valid.clone()
    }));
    let invalid_err = follower.apply(&invalid, t1).expect_err("duplicate key");
    assert!(matches!(
        invalid_err,
        Halt::Unread(r) if r.path == "batch.events.rate_limits"
    ));

    let mut mismatch = live.clone();
    mismatch.events[0].event = Some(Sent::RateLimits(proto::RateLimitCopy {
        base_seq: base_seq - 1,
        ..valid.clone()
    }));
    let mismatch_err = follower
        .apply(&mismatch, t1)
        .expect_err("base_seq mismatch");
    assert_ne!(
        mismatch_err, invalid_err,
        "base_seq drift must not collapse into generic invalid-copy LIVE refusal"
    );
    assert_eq!(
        mismatch_err,
        Halt::DeltaBase {
            installed: base_seq,
            claimed: base_seq - 1,
        }
    );

    let (_, old_follower) = standby();
    old_follower.apply(&baseline, leader.at).expect("baseline");
    let unnegotiated_err = old_follower
        .apply(&live, t1)
        .expect_err("unnegotiated delta");
    assert_ne!(
        unnegotiated_err, invalid_err,
        "unnegotiated delta must not collapse into generic invalid-copy LIVE refusal"
    );
    assert!(matches!(
        unnegotiated_err,
        Halt::Unread(r)
            if r.path == "batch.events.rate_limits.base_seq"
                && r.why.contains("negotiated")
    ));
}

#[test]
fn a_promoted_standby_enforces_fallback_budgets_replicated_over_live_deltas() {
    let mut leader = Leader::leading();
    let source = source(&leader);
    let (store, follower) = delta_standby();
    for n in 1..=TENANTS as u64 {
        assert!(passes(&leader.store, tenant(n), 0, leader.at));
    }

    let mut feed = delta_feed(&source, &leader, START);
    feed.rate_limit_fallbacks = true;
    let baseline = batch(feed.look(leader.at));
    let base_seq = copies(&baseline)[0].source_seq;
    assert_eq!(copies(&baseline)[0].base_seq, 0);
    assert_eq!(copies(&baseline)[0].refund_mask, 0);
    follower.apply(&baseline, leader.at).expect("baseline");
    assert_eq!(held_tenants(&store), TENANTS);

    let t1 = leader.at + BEAT;
    let _ = leader.elector.tick(t1);
    assert!(passes(&leader.store, 0, 0, t1));
    assert!(!passes(&leader.store, 0, 0, t1));

    let no_tenant_live = batch(feed.look(t1));
    let sent_no_tenant = copies(&no_tenant_live);
    assert_eq!(sent_no_tenant.len(), 1);
    assert_eq!(sent_no_tenant[0].base_seq, base_seq);
    assert_eq!(sent_no_tenant[0].refund_mask, 0);
    assert!(sent_no_tenant[0].tenant_fingerprints.is_empty());
    let width = sent_no_tenant[0].amount_mask.count_ones() as usize;
    assert_eq!(sent_no_tenant[0].spent.len(), 2 * width);
    let seq1 = sent_no_tenant[0].source_seq;
    follower
        .apply(&no_tenant_live, t1)
        .expect("no-tenant fallback delta");
    assert_eq!(held_tenants(&store), TENANTS);

    let t2 = leader.at + 2 * BEAT;
    let _ = leader.elector.tick(t2);
    let idle = batch(feed.look(t2));
    assert!(
        idle.events.is_empty(),
        "natural fallback refill sends no delta"
    );

    let t3 = leader.at + 3 * BEAT;
    let _ = leader.elector.tick(t3);
    let overflow_a = tenant(TENANTS as u64 + 1);
    let overflow_b = tenant(TENANTS as u64 + 2);
    assert!(passes(&leader.store, overflow_a, 0, t3));
    assert!(!passes(&leader.store, overflow_b, 0, t3));

    let live = batch(feed.look(t3));
    let sent = copies(&live);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].base_seq, seq1);
    assert_ne!(sent[0].refund_mask, 0);
    assert!(sent[0].tenant_fingerprints.is_empty());
    assert_eq!(sent[0].spent.len(), 2 * width);
    follower.apply(&live, t3).expect("overflow fallback delta");
    assert_eq!(held_tenants(&store), TENANTS);

    assert!(election::taken(&store, leader.term + 1, true));
    assert!(!passes(&store, 0, 0, t3));
    assert!(!passes(&store, overflow_b, 0, t3));
}

#[tokio::test(start_paused = true)]
async fn fallback_full_copy_preserves_fallback_dirty_marks_and_converges_with_delta_peer() {
    let token_policy = r#"apiVersion: smg.policy/v1
profiles:
  turns:
    filter: [healthy]
    pick: round-robin
admissions:
  batch:
    rate_limits:
      - { tokens_per_minute: 60, mode: enforce }
bindings:
  - { match: { model: "*" }, profile: turns, admission: batch }
"#;
    let (store_a, follower_a) = delta_standby();
    let (store_b, follower_b) = delta_standby();
    let mut leader = Leader::leading();
    if let Some(gap) = leader.at.checked_duration_since(stream_now()) {
        tokio::time::advance(gap).await;
    }
    let t0 = stream_now();
    let _ = leader.elector.tick(t0);
    let source = source_with(&leader, token_policy);
    let sample_store = |store: &MemoryStore, at: Instant| {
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
            spending::sample(limit, world.front().clock().micros(at))
        })
    };

    let mut feed_a = delta_feed(&source, &leader, START);
    let mut feed_b = delta_feed(&source, &leader, START);
    feed_a.rate_limit_fallbacks = true;
    feed_b.rate_limit_fallbacks = true;
    let base_a = batch(feed_a.look(t0));
    follower_a.apply(&base_a, t0).expect("A baseline");
    let base_b = batch(feed_b.look(t0));
    follower_b.apply(&base_b, t0).expect("B baseline");
    feed_b.deltas = Some((0, Vec::new()));

    tokio::time::advance(BEAT).await;
    let t1 = stream_now();
    let _ = leader.elector.tick(t1);
    assert!(passes(&leader.store, 0, 50, t1));
    let delta1 = batch(feed_a.look(t1));
    let c1 = copies(&delta1)[0];
    assert_ne!(c1.base_seq, 0);
    assert!(c1.tenant_fingerprints.is_empty());
    assert_eq!(c1.spent, vec![50.0, 0.0]);
    follower_a.apply(&delta1, t1).expect("A delta 1");

    leader.store.with_snapshot(|world| {
        let admitted = world
            .spec()
            .engine()
            .admitted()
            .expect("a limited admission");
        let limits = admitted.limits_of(0);
        let charge = Charged::first(limits, 0, 1, 0, 50);
        assert!(charge.any());
        let now = world.front().clock().micros(t1);
        limits::true_up(
            limits,
            false,
            charge,
            EndCounts {
                tokens_in: 10,
                tokens_out: 0,
                tokens_cached: 0,
            },
            false,
            || now,
        );
    });

    let fallback_b = batch(feed_b.look(t1));
    let fb = copies(&fallback_b)[0];
    assert_eq!(fb.source_seq, c1.source_seq);
    assert_eq!(fb.base_seq, 0);
    assert_eq!(fb.spent, vec![10.0, 0.0]);
    follower_b.apply(&fallback_b, t1).expect("B fallback copy");

    assert!(passes(&leader.store, 0, 40, t1));
    let (_, recharged, _, _) = sample_store(&leader.store, t1).expect("untracked leader sample");
    assert_eq!(recharged, vec![50.0, 0.0]);

    tokio::time::advance(BEAT).await;
    let t2 = stream_now();
    let _ = leader.elector.tick(t2);
    let delta2_a = batch(feed_a.look(t2));
    let c2_a = copies(&delta2_a);
    assert_eq!(
        c2_a.len(),
        1,
        "fallback writes around Sample::full must emit a delta on the next beat"
    );
    assert_eq!(c2_a[0].base_seq, c1.source_seq);
    assert!(c2_a[0].tenant_fingerprints.is_empty());
    follower_a.apply(&delta2_a, t2).expect("A delta 2");

    let delta2_b = batch(feed_b.look(t2));
    let c2_b = copies(&delta2_b);
    assert_eq!(
        c2_b.len(),
        1,
        "second feed must receive the converging fallback delta"
    );
    assert_eq!(c2_b[0].base_seq, fb.source_seq);
    assert!(c2_b[0].tenant_fingerprints.is_empty());
    follower_b.apply(&delta2_b, t2).expect("B delta 2");

    let (keys_l, spent_l, mask_l, _) = sample_store(&leader.store, t2).expect("sample leader");
    let (keys_a, spent_a, mask_a, _) = sample_store(&store_a, t2).expect("sample A");
    let (keys_b, spent_b, mask_b, _) = sample_store(&store_b, t2).expect("sample B");
    assert_eq!((&keys_a, mask_a), (&keys_l, mask_l));
    assert_eq!((&keys_b, mask_b), (&keys_l, mask_l));
    assert_eq!(spent_l.len(), 2);
    assert!(
        (spent_l[0] - 49.0).abs() < 1e-9,
        "leader spent: {spent_l:?}"
    );
    assert_eq!(spent_a.len(), 2);
    assert_eq!(spent_b.len(), 2);
    assert!(
        (spent_a[0] - 49.0).abs() < 1e-9,
        "peer A spent diverged: {spent_a:?}"
    );
    assert!(
        (spent_b[0] - 49.0).abs() < 1e-9,
        "peer B spent diverged: {spent_b:?}"
    );
    assert_eq!((spent_a[1], spent_b[1]), (0.0, 0.0));
    assert!(election::taken(&store_b, leader.term + 1, true));
    assert!(!passes(&store_b, 0, 12, t2));
    assert!(passes(&store_b, 0, 10, t2));
}
