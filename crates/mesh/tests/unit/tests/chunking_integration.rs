//! Integration tests for the mesh stream chunking transport.
//!
//! The sender and receiver halves run through their public call seams without a gRPC loop,
//! so a failure points at the chunking, assembler or dispatch code.
//!
//! - Round trips: a small value takes the single-chunk fast path with no assembler state;
//!   an oversized value is split by `chunk_value`, reassembled by `ChunkAssembler` and
//!   delivered as fragments.
//! - A timed-out partial assembly is GC'd and the subscriber never fires.
//! - Overlapping publishes to one key resolve to the newer generation.
//! - Parallel publishes to distinct keys, and from two senders under one key, do not mix.
//! - `tree:page:*` values are bounded by the repair-page size contract, so they take the
//!   single-chunk fast path in `dispatch_stream_batch` without touching the assembler.

use std::{sync::Arc, time::Duration};

use bytes::Bytes;
use tokio::sync::mpsc::error::TryRecvError;

use crate::{
    kv::{MeshKV, StreamConfig, StreamNamespace, StreamRouting},
    service::gossip::StreamEntry,
    transport::{
        chunking::{build_stream_batches, chunk_value, next_generation},
        limits::{DEFAULT_MAX_CHUNKS_PER_BATCH, MAX_STREAM_CHUNK_BYTES},
        sync_stream::dispatch_stream_batch,
    },
};

/// Chunk size for tests, smaller than production; callers must stay below whatever cap is
/// set. Tests that force a chunk count size their payload against it.
const TEST_MAX_CHUNK_BYTES: usize = 1024;

/// Test helper wrapping [`dispatch_stream_batch`] with a `&str` peer name.
fn dispatch_from_peer(
    mesh_kv: &MeshKV,
    peer_id: &str,
    entries: impl IntoIterator<Item = StreamEntry>,
) {
    let source_peer = (!peer_id.is_empty()).then(|| Arc::<str>::from(peer_id));
    dispatch_stream_batch(mesh_kv, source_peer.as_ref(), entries);
}

/// Feed the sender's `StreamBatch`es to the receiver's dispatch path, one call per batch.
/// Stands in for the wire: the entries bypass prost.
fn deliver_batches(mesh_kv: &MeshKV, peer_id: &str, entries: Vec<StreamEntry>) {
    let source_peer = (!peer_id.is_empty()).then(|| Arc::<str>::from(peer_id));
    for batch in build_stream_batches(
        entries,
        DEFAULT_MAX_CHUNKS_PER_BATCH,
        MAX_STREAM_CHUNK_BYTES,
    ) {
        dispatch_stream_batch(mesh_kv, source_peer.as_ref(), batch.entries);
    }
}

/// Concatenate a fragmented subscriber payload into one `Vec<u8>` for comparison.
fn flatten_payload(fragments: &[Bytes]) -> Vec<u8> {
    fragments.iter().flat_map(|b| b.iter().copied()).collect()
}

/// A receiver with the `td:` prefix configured as a 64 KiB broadcast stream:
/// where the round-trip tests start.
fn receiver_with_td_stream() -> (MeshKV, Arc<StreamNamespace>) {
    let mesh_kv = MeshKV::new("receiver".to_string());
    let ns = mesh_kv.configure_stream_prefix(
        "td:",
        StreamConfig {
            max_buffer_bytes: 64 * 1024,
            routing: StreamRouting::Broadcast,
        },
    );
    (mesh_kv, ns)
}

#[tokio::test]
async fn round_trip_single_chunk_fires_subscriber() {
    let (mesh_kv, ns) = receiver_with_td_stream();
    let mut sub = ns.subscribe("model-1");
    let mut peer_sub = ns.subscribe_with_sender("model-1");

    let value = Bytes::from_static(b"hello-tenant-delta");
    let entries = chunk_value(
        "td:model-1".to_string(),
        next_generation(),
        value.clone(),
        TEST_MAX_CHUNK_BYTES,
    );
    assert_eq!(entries.len(), 1, "small value takes single-chunk fast path");
    assert_eq!(entries[0].total_chunks, 1);

    deliver_batches(&mesh_kv, "sender", entries);

    let (key, payload) = sub
        .receiver
        .recv()
        .await
        .expect("subscriber channel should yield event");
    assert_eq!(key, "td:model-1");
    let fragments = payload.expect("non-delete publish");
    assert_eq!(flatten_payload(&fragments), value.to_vec());

    let (sender, peer_key, peer_payload) = peer_sub
        .receiver
        .try_recv()
        .expect("peer subscriber should yield event");
    assert_eq!(sender.as_deref(), Some("sender"));
    assert_eq!(peer_key, "td:model-1");
    assert_eq!(
        flatten_payload(&peer_payload.expect("non-delete publish")),
        value.to_vec()
    );
    assert_eq!(
        mesh_kv.chunk_assembler().in_flight(),
        0,
        "single-chunk fast path should not allocate assembler state"
    );
}

#[tokio::test]
async fn round_trip_multi_chunk_reassembles_in_fragments() {
    let (mesh_kv, ns) = receiver_with_td_stream();
    let mut sub = ns.subscribe("model-big");

    // Three full chunks plus a short tail.
    let payload: Vec<u8> = (0u8..=255)
        .cycle()
        .take(3 * TEST_MAX_CHUNK_BYTES + 7)
        .collect();
    let value = Bytes::from(payload.clone());

    let entries = chunk_value(
        "td:model-big".to_string(),
        next_generation(),
        value,
        TEST_MAX_CHUNK_BYTES,
    );
    assert_eq!(entries.len(), 4, "3 full chunks + 1 tail chunk");
    assert!(entries.iter().all(|e| e.total_chunks == 4));

    deliver_batches(&mesh_kv, "sender", entries);

    let (key, fragments) = sub
        .receiver
        .recv()
        .await
        .expect("subscriber should fire on full reassembly");
    let fragments = fragments.expect("non-delete");
    assert_eq!(key, "td:model-big");
    assert_eq!(fragments.len(), 4, "one Bytes per chunk, no concat");
    assert_eq!(flatten_payload(&fragments), payload);
    assert_eq!(
        mesh_kv.chunk_assembler().in_flight(),
        0,
        "completed assembly removed from map"
    );
}

#[tokio::test]
async fn partial_assembly_times_out_and_is_gcd() {
    let (mesh_kv, ns) = receiver_with_td_stream();
    let mut sub = ns.subscribe("stalled");

    let payload = vec![0u8; 2 * TEST_MAX_CHUNK_BYTES];
    let all_entries = chunk_value(
        "td:stalled".to_string(),
        next_generation(),
        Bytes::from(payload),
        TEST_MAX_CHUNK_BYTES,
    );
    assert_eq!(all_entries.len(), 2);

    // Only the first chunk is delivered.
    let first = vec![all_entries[0].clone()];
    deliver_batches(&mesh_kv, "sender", first);
    assert_eq!(
        mesh_kv.chunk_assembler().in_flight(),
        1,
        "partial assembly retained"
    );

    // The sleep makes `Instant::elapsed()` cross the 1 ms threshold on coarse clocks.
    tokio::time::sleep(Duration::from_millis(10)).await;
    mesh_kv.chunk_assembler().gc(Duration::from_millis(1));
    assert_eq!(
        mesh_kv.chunk_assembler().in_flight(),
        0,
        "stale partial should be evicted by gc"
    );

    // The value never completed, so the subscriber never fires.
    match sub.receiver.try_recv() {
        Err(TryRecvError::Empty) => {}
        other => panic!("no event expected for GC'd partial, got {other:?}"),
    }
}

#[tokio::test]
async fn concurrent_generations_newer_wins_older_dropped() {
    let (mesh_kv, ns) = receiver_with_td_stream();
    let mut sub = ns.subscribe("racing");

    let old_value: Vec<u8> = (0u8..=255).cycle().take(2 * TEST_MAX_CHUNK_BYTES).collect();
    let new_value: Vec<u8> = (128u8..=255)
        .chain(0u8..=127)
        .cycle()
        .take(2 * TEST_MAX_CHUNK_BYTES)
        .collect();
    assert_ne!(
        old_value, new_value,
        "sanity: distinct payloads for the two generations"
    );

    let gen_old = next_generation();
    let gen_new = next_generation();
    assert!(gen_new > gen_old, "sanity: generation counter monotonic");

    let old_entries = chunk_value(
        "td:racing".to_string(),
        gen_old,
        Bytes::from(old_value.clone()),
        TEST_MAX_CHUNK_BYTES,
    );
    let new_entries = chunk_value(
        "td:racing".to_string(),
        gen_new,
        Bytes::from(new_value.clone()),
        TEST_MAX_CHUNK_BYTES,
    );

    // Reordered delivery from one peer: old[0], new[0], old[1], new[1].
    deliver_batches(
        &mesh_kv,
        "sender",
        vec![
            old_entries[0].clone(),
            new_entries[0].clone(),
            old_entries[1].clone(),
            new_entries[1].clone(),
        ],
    );

    let (key, fragments) = sub
        .receiver
        .recv()
        .await
        .expect("newer generation should complete reassembly");
    assert_eq!(key, "td:racing");
    let fragments = fragments.expect("non-delete");
    assert_eq!(
        flatten_payload(&fragments),
        new_value,
        "receiver reassembled the newer generation's payload"
    );
    assert!(
        sub.receiver.try_recv().is_err(),
        "older generation must not deliver after being superseded"
    );
    assert_eq!(
        mesh_kv.chunk_assembler().in_flight(),
        0,
        "completed newer-gen assembly removed; older was discarded"
    );
}

#[tokio::test]
async fn multi_key_parallel_reassembly_isolates_per_key() {
    let (mesh_kv, ns) = receiver_with_td_stream();
    let mut sub_a = ns.subscribe("model-A");
    let mut sub_b = ns.subscribe("model-B");

    let value_a: Vec<u8> = (0u8..=255).cycle().take(2 * TEST_MAX_CHUNK_BYTES).collect();
    let value_b: Vec<u8> = (255u8..=255)
        .chain(0u8..=254)
        .cycle()
        .take(2 * TEST_MAX_CHUNK_BYTES)
        .collect();

    let a_entries = chunk_value(
        "td:model-A".to_string(),
        next_generation(),
        Bytes::from(value_a.clone()),
        TEST_MAX_CHUNK_BYTES,
    );
    let b_entries = chunk_value(
        "td:model-B".to_string(),
        next_generation(),
        Bytes::from(value_b.clone()),
        TEST_MAX_CHUNK_BYTES,
    );

    // Interleaved, so neither value finishes before the other starts.
    deliver_batches(
        &mesh_kv,
        "sender",
        vec![
            a_entries[0].clone(),
            b_entries[0].clone(),
            a_entries[1].clone(),
            b_entries[1].clone(),
        ],
    );

    let (key_a, frag_a) = sub_a.receiver.recv().await.expect("A fires");
    assert_eq!(key_a, "td:model-A");
    assert_eq!(flatten_payload(&frag_a.expect("non-delete")), value_a);

    let (key_b, frag_b) = sub_b.receiver.recv().await.expect("B fires");
    assert_eq!(key_b, "td:model-B");
    assert_eq!(flatten_payload(&frag_b.expect("non-delete")), value_b);

    assert!(
        sub_a.receiver.try_recv().is_err(),
        "A subscriber must not see B's payload"
    );
    assert!(
        sub_b.receiver.try_recv().is_err(),
        "B subscriber must not see A's payload"
    );
    assert_eq!(mesh_kv.chunk_assembler().in_flight(), 0);
}

#[tokio::test]
async fn same_key_from_two_peers_reassembles_independently() {
    let (mesh_kv, ns) = receiver_with_td_stream();
    let mut sub = ns.subscribe("shared-key");
    let mut peer_sub = ns.subscribe_with_sender("shared-key");

    // Different payloads under the same key: the assembler scopes in-flight state by
    // (peer_id, key), so neither sender's chunks land in the other's slot.
    let value_from_a: Vec<u8> = (0u8..=127).cycle().take(2 * TEST_MAX_CHUNK_BYTES).collect();
    let value_from_b: Vec<u8> = (128u8..=255)
        .cycle()
        .take(2 * TEST_MAX_CHUNK_BYTES)
        .collect();

    let a_entries = chunk_value(
        "td:shared-key".to_string(),
        next_generation(),
        Bytes::from(value_from_a.clone()),
        TEST_MAX_CHUNK_BYTES,
    );
    let b_entries = chunk_value(
        "td:shared-key".to_string(),
        next_generation(),
        Bytes::from(value_from_b.clone()),
        TEST_MAX_CHUNK_BYTES,
    );

    dispatch_from_peer(&mesh_kv, "peer-A", [a_entries[0].clone()]);
    dispatch_from_peer(&mesh_kv, "peer-B", [b_entries[0].clone()]);
    dispatch_from_peer(&mesh_kv, "peer-A", [a_entries[1].clone()]);
    dispatch_from_peer(&mesh_kv, "peer-B", [b_entries[1].clone()]);

    // One fire per (peer, key) assembly.
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    for _ in 0..2 {
        let (_k, frag) = sub.receiver.recv().await.expect("both peers complete");
        payloads.push(flatten_payload(&frag.expect("non-delete")));
    }
    payloads.sort();
    let mut expected = vec![value_from_a.clone(), value_from_b.clone()];
    expected.sort();
    assert_eq!(
        payloads, expected,
        "both payloads delivered without collision"
    );

    // The sender-attributed subscriber pairs each payload with its sender peer.
    let mut attributed: Vec<(Option<String>, Vec<u8>)> = Vec::new();
    for _ in 0..2 {
        let (peer, _k, frag) = peer_sub
            .receiver
            .try_recv()
            .expect("peer subscriber receives both assemblies");
        attributed.push((
            peer.map(|p| p.to_string()),
            flatten_payload(&frag.expect("non-delete")),
        ));
    }
    attributed.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        attributed,
        vec![
            (Some("peer-A".to_string()), value_from_a),
            (Some("peer-B".to_string()), value_from_b),
        ],
        "reassembled payloads must stay attributed to their originating peers"
    );
    assert_eq!(mesh_kv.chunk_assembler().in_flight(), 0);
}

#[tokio::test]
async fn tree_page_takes_single_chunk_fast_path_no_assembler_state() {
    let mesh_kv = MeshKV::new("receiver".to_string());
    let ns = mesh_kv.configure_stream_prefix(
        "tree:page:",
        StreamConfig {
            max_buffer_bytes: 8 * 1024 * 1024,
            routing: StreamRouting::Targeted,
        },
    );
    let mut sub = ns.subscribe("model-x");

    // A ~256 KB tree page, under the chunk bound, so `chunk_value` returns a single entry.
    let page: Vec<u8> = (0u8..=255).cycle().take(256 * 1024).collect();
    let entries = chunk_value(
        "tree:page:model-x:0".to_string(),
        next_generation(),
        Bytes::from(page.clone()),
        MAX_STREAM_CHUNK_BYTES,
    );
    assert_eq!(
        entries.len(),
        1,
        "bounded tree:page value must stay single-chunk"
    );
    assert_eq!(entries[0].total_chunks, 1);

    let in_flight_before = mesh_kv.chunk_assembler().in_flight();
    let total_bytes_before = mesh_kv.chunk_assembler().total_bytes();

    dispatch_from_peer(&mesh_kv, "peer-A", entries);

    let (key, frag) = sub
        .receiver
        .recv()
        .await
        .expect("single-chunk tree page fires subscriber immediately");
    assert_eq!(key, "tree:page:model-x:0");
    assert_eq!(flatten_payload(&frag.expect("non-delete")), page);

    assert_eq!(
        mesh_kv.chunk_assembler().in_flight(),
        in_flight_before,
        "single-chunk fast path must not allocate assembler state"
    );
    assert_eq!(
        mesh_kv.chunk_assembler().total_bytes(),
        total_bytes_before,
        "single-chunk fast path must not retain any chunk bytes"
    );
}
