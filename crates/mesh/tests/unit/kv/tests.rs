use std::time::Duration;

use super::*;

#[test]
fn test_derive_replica_id_deterministic() {
    let id1 = MeshKV::derive_replica_id("gateway-1");
    let id2 = MeshKV::derive_replica_id("gateway-1");
    assert_eq!(id1, id2, "Same server_name must produce same replica_id");
}

#[test]
fn test_derive_replica_id_different_names() {
    let id1 = MeshKV::derive_replica_id("gateway-1");
    let id2 = MeshKV::derive_replica_id("gateway-2");
    assert_ne!(
        id1, id2,
        "Different server_names should produce different replica_ids"
    );
}

#[test]
fn test_configure_crdt_prefix() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    assert_eq!(ns.prefix(), "worker:");
    assert!(kv.is_prefix_configured("worker:"));
}

#[test]
fn test_configs_prefix_auto_registered() {
    let kv = MeshKV::new("test-node".to_string());
    assert!(kv.is_prefix_configured("config:"));
    let configs = kv.configs();
    assert_eq!(configs.prefix(), "config:");
}

#[test]
fn test_configs_put_get_round_trip() {
    let kv = MeshKV::new("test-node".to_string());
    let configs = kv.configs();
    configs.put("config:rate_limit", b"100".to_vec());
    assert_eq!(
        configs.get("config:rate_limit"),
        Some(b"100".to_vec()),
        "config namespace round-trips through the shared CRDT store"
    );
}

#[test]
#[should_panic(expected = "already configured")]
fn test_configure_config_prefix_twice_panics() {
    let kv = MeshKV::new("test-node".to_string());
    kv.configure_crdt_prefix("config:", MergeStrategy::LastWriterWins);
}

#[test]
fn test_configure_stream_prefix() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_stream_prefix(
        "td:",
        StreamConfig {
            max_buffer_bytes: 1024,
            routing: StreamRouting::Broadcast,
        },
    );
    assert_eq!(ns.prefix(), "td:");
    assert_eq!(ns.routing(), StreamRouting::Broadcast);
    assert!(kv.is_prefix_configured("td:"));
}

#[test]
#[should_panic(expected = "already configured")]
fn test_duplicate_prefix_panics() {
    let kv = MeshKV::new("test-node".to_string());
    kv.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    kv.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins); // panics
}

#[test]
#[should_panic(expected = "already configured")]
fn test_duplicate_prefix_across_modes_panics() {
    let kv = MeshKV::new("test-node".to_string());
    kv.configure_crdt_prefix("data:", MergeStrategy::LastWriterWins);
    kv.configure_stream_prefix(
        "data:",
        StreamConfig {
            max_buffer_bytes: 1024,
            routing: StreamRouting::Broadcast,
        },
    ); // panics
}

#[test]
fn test_crdt_put_get() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);

    ns.put("worker:7", b"healthy".to_vec());
    let val = ns.get("worker:7");
    assert_eq!(val, Some(b"healthy".to_vec()));
}

#[test]
fn test_crdt_delete() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);

    ns.put("worker:7", b"healthy".to_vec());
    ns.delete("worker:7");
    assert_eq!(ns.get("worker:7"), None);
}

#[test]
fn test_crdt_keys() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);

    ns.put("worker:1", b"a".to_vec());
    ns.put("worker:2", b"b".to_vec());
    ns.put("worker:3", b"c".to_vec());

    let mut keys = ns.keys("");
    keys.sort();
    assert_eq!(keys, vec!["worker:1", "worker:2", "worker:3"]);
}

#[test]
#[should_panic(expected = "does not match prefix")]
fn test_crdt_put_wrong_prefix_panics() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
    ns.put("policy:1", b"wrong".to_vec()); // panics
}

#[test]
#[should_panic(expected = "only valid on Targeted")]
fn test_stream_publish_to_on_broadcast_panics() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_stream_prefix(
        "td:",
        StreamConfig {
            max_buffer_bytes: 1024,
            routing: StreamRouting::Broadcast,
        },
    );
    ns.publish_to("peer-1", "td:model-x", Bytes::from("data")); // panics
}

#[tokio::test]
async fn test_crdt_subscribe() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);

    let mut sub = ns.subscribe("");
    ns.put("worker:7", b"healthy".to_vec());

    let (key, value) = tokio::time::timeout(Duration::from_millis(100), sub.receiver.recv())
        .await
        .expect("timeout")
        .expect("channel closed");

    assert_eq!(key, "worker:7");
    let frags = value.expect("put yields Some");
    assert_eq!(frags.len(), 1, "single local write is a single fragment");
    assert_eq!(frags[0].as_ref(), b"healthy");
}

#[tokio::test]
async fn test_crdt_subscribe_delete() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);

    let mut sub = ns.subscribe("");
    ns.put("worker:7", b"healthy".to_vec());
    ns.delete("worker:7");

    let (key, value) = tokio::time::timeout(Duration::from_millis(100), sub.receiver.recv())
        .await
        .expect("timeout")
        .expect("channel closed");
    assert_eq!(key, "worker:7");
    assert!(value.is_some());

    let (key, value) = tokio::time::timeout(Duration::from_millis(100), sub.receiver.recv())
        .await
        .expect("timeout")
        .expect("channel closed");
    assert_eq!(key, "worker:7");
    assert!(value.is_none(), "delete should notify with None");
}

#[test]
fn waiting_publish_never_evicts_queued_pages() {
    let mesh = MeshKV::new("test-node".into());
    let pages = mesh.configure_stream_prefix(
        "tree:page:",
        StreamConfig {
            max_buffer_bytes: 3,
            routing: StreamRouting::Targeted,
        },
    );
    let send = |peer, value, live| {
        pages.publish_to_wait(
            peer,
            "tree:page:1",
            Bytes::from_static(value),
            Duration::ZERO,
            || live,
        )
    };
    assert!(send("A", b"abc", true));
    assert!(!send("B", b"d", true)); // Full: preserve A's pending page.
    assert!(!send("A", b"x", false)); // A replaced producer cannot wait for space.
    assert_eq!(pages.drain_targeted_buffer()[0].2.as_ref(), b"abc");
    assert!(!send("B", b"abcd", true)); // Too large even for an empty queue.
    assert!(send("A", b"x", false)); // An in-flight page can finish without waiting.
    assert_eq!(pages.drain_targeted_buffer()[0].2.as_ref(), b"x");
    assert!(send("B", b"d", true));
    assert_eq!(pages.drain_targeted_buffer()[0].2.as_ref(), b"d");
}

#[test]
fn replaced_producer_does_not_enqueue_after_a_drain() {
    use std::sync::{atomic::AtomicBool, mpsc};

    let mesh = MeshKV::new("test-node".into());
    let pages = mesh.configure_stream_prefix(
        "tree:page:",
        StreamConfig {
            max_buffer_bytes: 1,
            routing: StreamRouting::Targeted,
        },
    );
    pages.publish_to("A", "tree:page:0", Bytes::from_static(b"x"));
    let live = AtomicBool::new(true);
    let (waiting, started) = mpsc::channel();
    std::thread::scope(|scope| {
        let producer = scope.spawn(|| {
            pages.publish_to_wait(
                "A",
                "tree:page:1",
                Bytes::from_static(b"y"),
                Duration::from_secs(5),
                || {
                    let current = live.load(Ordering::Acquire);
                    waiting.send(()).unwrap();
                    current
                },
            )
        });
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        live.store(false, Ordering::Release);
        assert_eq!(pages.drain_targeted_buffer().len(), 1);
        assert!(!producer.join().unwrap());
        assert!(pages.drain_targeted_buffer().is_empty());
    });
}

#[test]
fn test_targeted_backpressure_drops_oldest() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_stream_prefix(
        "tree:page:",
        StreamConfig {
            max_buffer_bytes: 20, // tiny limit
            routing: StreamRouting::Targeted,
        },
    );

    ns.publish_to("peer-A", "tree:page:m1", Bytes::from("aaaaaaaaaa")); // 10 bytes
    ns.publish_to("peer-A", "tree:page:m2", Bytes::from("bbbbbbbbbb")); // 10 bytes
    ns.publish_to("peer-A", "tree:page:m3", Bytes::from("cccccccccc")); // over limit

    let drained = ns.drain_targeted_buffer();
    let total_bytes: usize = drained.iter().map(|(_, _, v)| v.len()).sum();
    assert!(
        total_bytes <= 20,
        "buffer should be within limit, got {total_bytes}"
    );
    assert_eq!(drained.len(), 2);
    assert_eq!(drained[0].1, "tree:page:m2");
    assert_eq!(drained[1].1, "tree:page:m3");
}

#[test]
fn test_drain_targeted_buffer() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_stream_prefix(
        "tree:page:",
        StreamConfig {
            max_buffer_bytes: 1024,
            routing: StreamRouting::Targeted,
        },
    );

    ns.publish_to("peer-A", "tree:page:m1", Bytes::from("page1"));
    ns.publish_to("peer-B", "tree:page:m2", Bytes::from("page2"));

    let entries = ns.drain_targeted_buffer();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].0, "peer-A");
    assert_eq!(entries[1].0, "peer-B");

    let entries2 = ns.drain_targeted_buffer();
    assert!(entries2.is_empty());
}

#[test]
fn test_collect_round_batch() {
    let kv = MeshKV::new("test-node".to_string());
    let targeted_ns = kv.configure_stream_prefix(
        "tree:page:",
        StreamConfig {
            max_buffer_bytes: 1024,
            routing: StreamRouting::Targeted,
        },
    );

    targeted_ns.publish_to("peer-A", "tree:page:m1", Bytes::from("page"));

    let batch = kv.collect_round_batch();
    assert_eq!(batch.targeted_entries.len(), 1);
    assert_eq!(batch.targeted_entries[0].0, "peer-A");

    let batch2 = kv.collect_round_batch();
    assert!(batch2.targeted_entries.is_empty());
}

#[test]
fn test_collect_round_batch_with_drain_callback() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_stream_prefix(
        "td:",
        StreamConfig {
            max_buffer_bytes: 1024,
            routing: StreamRouting::Broadcast,
        },
    );

    let _handle = ns.register_drain(Box::new(|| {
        vec![(
            "td:from-drain".to_string(),
            Bytes::from_static(b"drain-data"),
        )]
    }));

    let batch = kv.collect_round_batch();
    assert_eq!(batch.drain_entries.len(), 1);
    assert_eq!(batch.drain_entries[0].0, "td:from-drain");
}

#[test]
#[should_panic(expected = "drain already registered")]
fn test_duplicate_drain_registration_panics() {
    let kv = MeshKV::new("test-node".to_string());
    let ns = kv.configure_stream_prefix(
        "td:",
        StreamConfig {
            max_buffer_bytes: 1024,
            routing: StreamRouting::Broadcast,
        },
    );

    let _h1 = ns.register_drain(Box::new(Vec::new));
    let _h2 = ns.register_drain(Box::new(Vec::new)); // panics
}

#[tokio::test]
async fn test_subscribe_with_sender_delivers_remote_peer_id() {
    let kv = MeshKV::new("router-1".to_string());
    let ns = kv.configure_stream_prefix(
        "td:",
        StreamConfig {
            max_buffer_bytes: 2048,
            routing: StreamRouting::Broadcast,
        },
    );
    assert_eq!(ns.max_buffer_bytes(), 2048);

    let mut plain = ns.subscribe("");
    let mut with_sender = ns.subscribe_with_sender("");
    let dropped_sub = ns.subscribe_with_sender("");
    drop(dropped_sub);

    let peer_arc: Arc<str> = Arc::from("router-0");
    kv.notify_subscribers_from(
        Some(&peer_arc),
        "td:m1",
        Some(vec![Bytes::from_static(b"p1")]),
    );
    kv.notify_subscribers_from(None, "td:m2", Some(vec![Bytes::from_static(b"p2")]));

    let (k1, v1) = plain.receiver.try_recv().expect("plain event 1");
    assert_eq!(k1, "td:m1");
    assert_eq!(v1, Some(vec![Bytes::from_static(b"p1")]));
    let (k2, _) = plain.receiver.try_recv().expect("plain event 2");
    assert_eq!(k2, "td:m2");

    let (peer1, pk1, pv1) = with_sender.receiver.try_recv().expect("peer event 1");
    let peer1_arc = peer1.expect("remote peer name");
    assert_eq!(peer1_arc.as_ref(), "router-0");
    assert!(
        Arc::ptr_eq(&peer1_arc, &peer_arc),
        "queued event must share the sender Arc<str> instead of cloning a new String"
    );
    assert_eq!(pk1, "td:m1");
    assert_eq!(pv1, Some(vec![Bytes::from_static(b"p1")]));

    let (peer2, pk2, _) = with_sender.receiver.try_recv().expect("peer event 2");
    assert_eq!(peer2, None);
    assert_eq!(pk2, "td:m2");

    assert_eq!(
        kv.subscriber_registry
            .subscribers
            .get("td:")
            .map(|v| v.len()),
        Some(2),
        "closed subscription sender must be pruned on notify"
    );
}

#[test]
fn test_register_prunes_closed_subscribers_and_empty_buckets_before_notify() {
    let kv = MeshKV::new("router-1".to_string());
    let ns = kv.configure_stream_prefix(
        "td:",
        StreamConfig {
            max_buffer_bytes: 2048,
            routing: StreamRouting::Broadcast,
        },
    );

    let stale_plain = ns.subscribe("stale-a");
    drop(stale_plain);
    let live_a = ns.subscribe("live-a");
    assert!(
        !kv.subscriber_registry
            .subscribers
            .contains_key("td:stale-a"),
        "plain register must prune empty closed prefix buckets before notify"
    );
    assert!(kv.subscriber_registry.subscribers.contains_key("td:live-a"));

    let stale_peer = ns.subscribe_with_sender("stale-b");
    drop(stale_peer);
    let live_b = ns.subscribe_with_sender("live-b");
    assert!(
        !kv.subscriber_registry
            .subscribers
            .contains_key("td:stale-b"),
        "peer register must prune empty closed prefix buckets before notify"
    );
    assert!(kv.subscriber_registry.subscribers.contains_key("td:live-b"));
    assert_eq!(kv.subscriber_registry.subscribers.len(), 2);

    drop((live_a, live_b));
}
