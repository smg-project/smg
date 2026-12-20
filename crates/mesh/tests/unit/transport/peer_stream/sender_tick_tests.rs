use bytes::Bytes;

use super::*;
use crate::kv::RoundBatch;

fn round_batch_with(
    drain: Vec<(&str, &[u8])>,
    targeted: Vec<(&str, &str, &[u8])>,
) -> Arc<RoundBatch> {
    Arc::new(RoundBatch {
        drain_entries: drain
            .into_iter()
            .map(|(k, v)| (k.to_string(), Bytes::copy_from_slice(v)))
            .collect(),
        targeted_entries: targeted
            .into_iter()
            .map(|(t, k, v)| (t.to_string(), k.to_string(), Bytes::copy_from_slice(v)))
            .collect(),
        crdt_ops: Arc::default(),
    })
}

fn batch_keys(batches: &[StreamBatch]) -> Vec<String> {
    batches
        .iter()
        .flat_map(|b| b.entries.iter().map(|e| e.key.clone()))
        .collect()
}

#[test]
fn skips_when_peer_unknown_and_keeps_watermark_unchanged() {
    // With learned_peer = None the old code consumed the batch with peer_id = "" and advanced
    // last_stream_batch, so targeted entries were lost and never re-sent.
    let rb = round_batch_with(
        vec![("td:foo", b"d")],
        vec![("peer_X", "tree:req:abc", b"r")],
    );
    let decision = plan_sender_tick(None, &rb, None);
    assert!(matches!(decision, SenderTick::SkipPeerUnknown));
}

#[test]
fn skips_when_peer_is_empty_string() {
    let rb = round_batch_with(vec![], vec![("", "tree:req:weird", b"r")]);
    let decision = plan_sender_tick(None, &rb, Some(""));
    assert!(matches!(decision, SenderTick::SkipPeerUnknown));
}

#[test]
fn emits_drain_and_targeted_once_peer_is_known() {
    let rb = round_batch_with(
        vec![("td:foo", b"d")],
        vec![("peer_X", "tree:req:abc", b"r")],
    );
    let pre = plan_sender_tick(None, &rb, None);
    assert!(matches!(pre, SenderTick::SkipPeerUnknown));

    let post = plan_sender_tick(None, &rb, Some("peer_X"));
    let SenderTick::Emit(batches) = post else {
        panic!("expected Emit after peer learned, got {post:?}");
    };
    let keys = batch_keys(&batches);
    assert!(keys.contains(&"td:foo".to_string()), "drain entry emitted");
    assert!(
        keys.contains(&"tree:req:abc".to_string()),
        "targeted entry for peer_X emitted"
    );
}

#[test]
fn does_not_resend_same_arc_after_consume() {
    let rb = round_batch_with(vec![("td:foo", b"d")], vec![]);
    let decision = plan_sender_tick(Some(&rb), &rb, Some("peer_X"));
    assert!(matches!(decision, SenderTick::SkipBatchUnchanged));
}

#[test]
fn emits_only_targeted_entries_for_learned_peer() {
    let rb = round_batch_with(
        vec![("td:bcast", b"b")],
        vec![
            ("peer_X", "tree:req:x", b"x"),
            ("peer_Y", "tree:req:y", b"y"),
        ],
    );
    let SenderTick::Emit(batches) = plan_sender_tick(None, &rb, Some("peer_X")) else {
        panic!("expected Emit");
    };
    let keys = batch_keys(&batches);
    assert!(keys.contains(&"td:bcast".to_string()));
    assert!(keys.contains(&"tree:req:x".to_string()));
    assert!(
        !keys.contains(&"tree:req:y".to_string()),
        "must not include entries addressed to other peers"
    );
}

#[test]
fn drain_only_batch_still_emits_when_peer_learned() {
    let rb = round_batch_with(vec![("td:foo", b"d"), ("td:bar", b"d")], vec![]);
    let SenderTick::Emit(batches) = plan_sender_tick(None, &rb, Some("peer_X")) else {
        panic!("expected Emit for drain-only batch");
    };
    let keys = batch_keys(&batches);
    assert!(keys.contains(&"td:foo".to_string()));
    assert!(keys.contains(&"td:bar".to_string()));
}
