use std::{convert::identity, thread, time::Duration};

use futures::FutureExt;
use tokio::time::{self, Instant};
use tonic::Status;

use super::*;
use crate::{
    service::gossip::{stream_message::Payload, StreamMessageType},
    transport::sync_stream::build_heartbeat,
    MeshKV, StreamConfig, StreamNamespace, StreamRouting,
};

fn namespace(kv: &MeshKV, prefix: &str, routing: StreamRouting) -> Arc<StreamNamespace> {
    kv.configure_stream_prefix(
        prefix,
        StreamConfig {
            max_buffer_bytes: 4096,
            routing,
        },
    )
}

fn entries(msg: StreamMessage) -> Vec<StreamEntry> {
    assert_eq!(msg.message_type(), StreamMessageType::StreamBatch);
    assert_eq!(msg.peer_id, "local");
    let Some(Payload::StreamBatch(batch)) = msg.payload else {
        panic!("expected stream batch")
    };
    batch.entries
}

#[test]
fn hints_require_a_known_peer_and_a_bounded_broadcast_key_and_skip_rounds() {
    let kv = MeshKV::new("local".into());
    let ns = namespace(&kv, "th1:", StreamRouting::Broadcast);
    let targeted = namespace(&kv, "to:", StreamRouting::Targeted);
    assert!(kv.subscribe_hints("").is_none());
    assert!(!ns.has_hint_receivers());
    assert!(!ns.try_broadcast_hint("th1:", Bytes::new()));
    let mut peer = kv.subscribe_hints("peer").unwrap();
    assert!(ns.has_hint_receivers());
    assert!(!targeted.has_hint_receivers());
    assert!(!targeted.try_broadcast_hint("to:x", Bytes::new()));
    assert!(!ns.try_broadcast_hint("other:", Bytes::new()));
    assert!(!ns.try_broadcast_hint("th1:π", Bytes::from(vec![0; 507])));
    assert!(ns.try_broadcast_hint("th1:π", Bytes::from(vec![1; 506])));
    assert_eq!(peer.rx.try_recv().unwrap().data.len(), 506);
    assert!(peer.rx.try_recv().is_err());
    targeted.publish_to("peer", "to:x", Bytes::from_static(b"fifo"));
    let round = kv.collect_round_batch();
    assert!(round.drain_entries.is_empty());
    assert_eq!(round.targeted_entries.len(), 1);
    assert_eq!(round.targeted_entries[0].1, "to:x");
    assert!(kv.collect_round_batch().targeted_entries.is_empty());
    drop(peer);
    assert!(!ns.has_hint_receivers());
}

#[tokio::test(start_paused = true)]
async fn hints_wake_both_sender_shapes_before_the_next_tick() {
    let kv = MeshKV::new("local".into());
    let ns = namespace(&kv, "th1:", StreamRouting::Broadcast);
    let mut a = kv.subscribe_hints("a");
    let mut b = kv.subscribe_hints("b");
    let (client, mut outgoing) = mpsc::channel::<StreamMessage>(128);
    let (server, mut responses) = mpsc::channel::<Result<StreamMessage, Status>>(128);
    let mut ca = time::interval(Duration::from_secs(1));
    let mut cb = time::interval(Duration::from_secs(1));
    ca.tick().await;
    cb.tick().await;
    let before = Instant::now();
    // Poll both senders first, so publication must wake already parked senders.
    let mut seq_a = || 7;
    let mut seq_b = || 11;
    tokio::select! {
        biased;
        _ = wait_for_round(&mut ca, &mut a, &client, "local", &mut seq_a, identity) => panic!("client waited for tick"),
        _ = wait_for_round(&mut cb, &mut b, &server, "local", &mut seq_b, Ok) => panic!("server waited for tick"),
        () = async {
            assert!(ns.try_broadcast_hint("th1:", Bytes::from_static(b"x")));
            let first = outgoing.recv().await.unwrap();
            let second = responses.recv().await.unwrap().unwrap();
            assert_eq!((first.sequence, second.sequence), (7, 11));
            let values = entries(first);
            assert_eq!(values, entries(second));
            assert_eq!(values.len(), 1);
            assert_eq!(values[0].key, "th1:");
            assert_eq!(values[0].data.as_ref(), b"x");
            assert_eq!((values[0].chunk_index, values[0].total_chunks), (0, 1));
        } => {}
    }
    assert_eq!(Instant::now(), before);
    drop(a);
    assert!(ns.has_hint_receivers());
    drop(b);
    assert!(!ns.has_hint_receivers());
}

#[tokio::test(start_paused = true)]
async fn hints_recover_from_lag_and_leave_three_quarters_for_normal_traffic() {
    let kv = MeshKV::new("local".into());
    let ns = namespace(&kv, "th1:", StreamRouting::Broadcast);
    let mut hints = kv.subscribe_hints("slow");
    let (tx, mut rx) = mpsc::channel::<StreamMessage>(8);
    let mut clock = time::interval(Duration::from_secs(1));
    clock.tick().await;
    for i in 0..=HINT_CAPACITY {
        assert!(ns.try_broadcast_hint("th1:", Bytes::from(vec![i as u8])));
    }
    let mut sequence = 0;
    let mut next = || {
        sequence += 1;
        sequence
    };
    assert!(
        wait_for_round(&mut clock, &mut hints, &tx, "local", &mut next, identity)
            .now_or_never()
            .is_none()
    );
    assert_eq!(tx.capacity(), 6);
    for i in 0..6 {
        tx.try_send(build_heartbeat(i, "local")).unwrap();
    }
    assert!(ns.try_broadcast_hint("th1:", Bytes::new()));
    assert!(
        wait_for_round(&mut clock, &mut hints, &tx, "local", &mut next, identity)
            .now_or_never()
            .is_none()
    );
    assert_eq!(sequence, 2);
    for first in [1_u8, 17] {
        let values = entries(rx.try_recv().unwrap());
        assert_eq!(values.len(), 16);
        assert_eq!(values[0].data[0], first);
    }
    for _ in 0..6 {
        assert_eq!(
            rx.try_recv().unwrap().message_type(),
            StreamMessageType::Heartbeat
        );
    }
    assert!(hints.as_mut().unwrap().rx.try_recv().is_err());
}

#[tokio::test(start_paused = true)]
async fn hints_defer_to_a_due_tick_and_detach_on_close() {
    let kv = MeshKV::new("local".into());
    let ns = namespace(&kv, "th1:", StreamRouting::Broadcast);
    let mut hints = kv.subscribe_hints("peer");
    let (tx, mut rx) = mpsc::channel::<StreamMessage>(8);
    let mut clock = time::interval(Duration::from_secs(1));
    clock.tick().await;
    assert!(ns.try_broadcast_hint("th1:", Bytes::new()));
    time::advance(Duration::from_millis(1100)).await;
    assert!(wait_for_round(&mut clock, &mut hints, &tx, "local", &mut || 1, identity).await);
    assert!(rx.try_recv().is_err());
    drop(ns);
    drop(kv);
    assert!(
        wait_for_round(&mut clock, &mut hints, &tx, "local", &mut || 1, identity)
            .now_or_never()
            .is_none()
    );
    assert!(rx.try_recv().is_ok());
    assert!(hints.is_none());
    assert!(
        wait_for_round(&mut clock, &mut hints, &tx, "local", &mut || 1, identity)
            .now_or_never()
            .is_none()
    );
    drop(rx);
    assert!(!wait_for_round(&mut clock, &mut hints, &tx, "local", &mut || 1, identity).await);
}

#[test]
fn hints_concurrent_publishers_preserve_the_same_order_for_each_peer() {
    let kv = MeshKV::new("local".into());
    let ns = namespace(&kv, "th1:", StreamRouting::Broadcast);
    let mut a = kv.subscribe_hints("a").unwrap();
    let mut b = kv.subscribe_hints("b").unwrap();
    thread::scope(|scope| {
        for start in [0_u8, 32, 64, 96] {
            let ns = ns.clone();
            scope.spawn(move || {
                for n in start..start + 32 {
                    assert!(ns.try_broadcast_hint("th1:", Bytes::from(vec![n])));
                }
            });
        }
    });
    let mut seen = Vec::new();
    while let Ok(hint) = a.rx.try_recv() {
        assert_eq!(hint.data, b.rx.try_recv().unwrap().data);
        seen.push(hint.data[0]);
    }
    seen.sort_unstable();
    assert_eq!(seen, (0_u8..128).collect::<Vec<_>>());
    assert!(b.rx.try_recv().is_err());
}
