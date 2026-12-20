use std::collections::BTreeSet;

use kv_index::{salt::namespace_seed, ContentHash, ReferenceIndexer, SequenceHash, StoredBlock};
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared, KvCacheEvent,
    KvCacheTier,
};
use smg_worker::kv_events::{apply::convert_kv_block, batch_facts};

use super::*;
use crate::{
    policies::kv_index::event_monitor::recovery::{Cursor, GAP_CLEAR_THRESHOLD, RESTART_WINDOW},
    routers::common::snapshot::test_support::kv_cache_cleared,
};

/// Token ids for engine block `id`: distinct content per id.
fn tokens_for(id: i64) -> Vec<u32> {
    (0..4u32).map(|i| (id as u32) * 16 + i).collect()
}

fn kv_block(id: i64) -> KvBlock {
    KvBlock {
        block_hash: id,
        token_ids: tokens_for(id),
        block_size: 4,
        ..Default::default()
    }
}

fn stored(parent: Option<i64>, ids: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: ids.iter().map(|&id| kv_block(id)).collect(),
            parent_block_hash: parent,
            ..Default::default()
        })),
    }
}

fn removed(ids: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: ids.to_vec(),
            ..Default::default()
        })),
    }
}

/// One stored block of `width` tokens under `parent`, its tokens unique to `id`.
fn stored_width(parent: Option<i64>, id: i64, width: i32) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![KvBlock {
                block_hash: id,
                token_ids: (0..width as u32).map(|i| (id as u32) * 64 + i).collect(),
                block_size: width,
                ..Default::default()
            }],
            parent_block_hash: parent,
            ..Default::default()
        })),
    }
}

fn batch(seq: u64, rank: Option<i32>, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        sequence_number: seq,
        timestamp: 0.0,
        events,
        dp_rank: rank,
        snapshot: None,
        load: None,
    }
}

/// Batch accounting reads the index's per-worker count so lookups pay nothing for the gauge.
#[test]
fn index_block_gauge_follows_stores_removals_and_a_clear() {
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};

    fn index_blocks(handle: &PrometheusHandle) -> Option<f64> {
        handle
            .render()
            .lines()
            .find(|line| line.starts_with("smg_kv_index_blocks{worker=\"grpc://w1:9000\"}"))
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    }

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let mut sim = Sim::new();
        assert_eq!(index_blocks(&handle), None, "nothing applied yet");

        assert_eq!(
            sim.feed(&batch(1, None, vec![stored(None, &[1, 2, 3])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 3);
        assert_eq!(index_blocks(&handle), Some(3.0), "three blocks stored");

        assert_eq!(
            sim.feed(&batch(2, None, vec![removed(&[3])])),
            BatchOutcome::Applied
        );
        assert_eq!(index_blocks(&handle), Some(2.0), "one removed");

        assert_eq!(
            sim.feed(&batch(3, None, vec![stored(Some(2), &[4, 5])])),
            BatchOutcome::Applied
        );
        assert_eq!(index_blocks(&handle), Some(4.0), "two more stored");

        assert_eq!(
            sim.feed(&batch(4, None, vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert_eq!(index_blocks(&handle), Some(0.0), "cleared");
    });
}

/// Snapshot blocks count under `op="snapshot"`. Only live batches contribute apply times.
#[test]
fn a_relay_snapshot_sets_the_worker_gauge_and_counts_its_blocks() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let series = |name: &str, labels: &[&str]| -> Option<f64> {
        handle
            .render()
            .lines()
            .find(|line| line.starts_with(name) && labels.iter().all(|label| line.contains(label)))
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    };
    let worker = "worker=\"grpc://w1:9000\"";
    metrics::with_local_recorder(&recorder, || {
        let mut sim = Sim::new();
        let chunks = snapshot_chunks(
            5,
            None,
            &[
                vec![stored(None, &[1, 2, 3])],
                vec![stored(Some(3), &[4, 5])],
            ],
            5,
        );
        for chunk in &chunks {
            assert_eq!(sim.feed(chunk), BatchOutcome::Applied);
        }
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 5);
        assert_eq!(
            series("smg_kv_index_blocks{", &[worker]),
            Some(5.0),
            "the gauge reads the snapshot's live set"
        );
        assert_eq!(
            series("smg_kv_event_blocks_total{", &[worker, "op=\"snapshot\""]),
            Some(5.0),
            "the snapshot's blocks are counted"
        );
        assert_eq!(
            series("smg_kv_event_blocks_total{", &[worker, "op=\"stored\""]),
            None,
            "a snapshot is not a publisher's store"
        );
        assert_eq!(
            series("smg_kv_event_apply_seconds_count{", &[worker]),
            None,
            "a snapshot chunk's apply is not the live stream's pace"
        );

        assert_eq!(
            sim.feed(&batch(6, None, vec![stored(Some(5), &[6, 7])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            series("smg_kv_event_apply_seconds_count{", &[worker]),
            Some(1.0),
            "a live batch's apply is one sample of it"
        );
        assert_eq!(
            sim.feed(&batch(7, None, vec![removed(&[7])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 6);
        assert_eq!(series("smg_kv_index_blocks{", &[worker]), Some(6.0));
        assert_eq!(
            series("smg_kv_event_blocks_total{", &[worker, "op=\"stored\""]),
            Some(2.0)
        );
        assert_eq!(
            series("smg_kv_event_blocks_total{", &[worker, "op=\"removed\""]),
            Some(1.0)
        );
        assert_eq!(
            series("smg_kv_event_blocks_total{", &[worker, "op=\"snapshot\""]),
            Some(5.0),
            "the snapshot count stands"
        );
    });
}

#[test]
fn a_relay_snapshot_does_not_observe_event_lag() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    const STAMPED_AT: f64 = 1_700_000_000.0;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let series = |name: &str, labels: &[&str]| -> Option<f64> {
        handle
            .render()
            .lines()
            .find(|line| line.starts_with(name) && labels.iter().all(|label| line.contains(label)))
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    };
    let worker = "worker=\"grpc://w1:9000\"";
    metrics::with_local_recorder(&recorder, || {
        let mut sim = Sim::new();
        let mut chunks = snapshot_chunks(
            5,
            None,
            &[
                vec![stored(None, &[1, 2, 3])],
                vec![stored(Some(3), &[4, 5])],
            ],
            5,
        );
        for chunk in &mut chunks {
            chunk.timestamp = STAMPED_AT;
            assert_eq!(sim.feed(chunk), BatchOutcome::Applied);
        }
        assert_eq!(
            series("smg_kv_event_lag_seconds_count{", &[worker]),
            None,
            "snapshot chunks must not observe smg_kv_event_lag_seconds"
        );

        let mut live = batch(6, None, vec![stored(Some(5), &[6, 7])]);
        live.timestamp = STAMPED_AT;
        assert_eq!(sim.feed(&live), BatchOutcome::Applied);
        assert_eq!(
            series("smg_kv_event_lag_seconds_count{", &[worker]),
            Some(1.0),
            "only live batches should observe smg_kv_event_lag_seconds"
        );
    });
}

/// The reference sees only what the subscriber should apply.
struct Sim {
    indexer: KvIndex,
    worker: u32,
    state: WorkerStreamState,
    reference: ReferenceIndexer,
    /// Widest block in tokens since the last clear, or zero until the first store.
    block_of_record: i32,
}

impl Sim {
    fn new() -> Self {
        let indexer = KvIndex::chain();
        let worker = indexer.intern_worker("grpc://w1:9000").unwrap();
        Self {
            indexer,
            worker,
            state: WorkerStreamState::default(),
            reference: ReferenceIndexer::new(),
            block_of_record: 0,
        }
    }

    fn feed(&mut self, b: &KvEventBatch) -> BatchOutcome {
        KvEventMonitor::admit_batch(
            b,
            batch_facts(b),
            "grpc://w1:9000",
            self.worker,
            &self.indexer,
            &mut self.state,
            &mut |_: &KvEventBatch| {},
        )
    }

    /// Match admission by starting a chain for an unknown parent and skipping stores
    /// whose positive width falls below the block of record.
    fn reference_apply(&mut self, b: &KvEventBatch) {
        let seed = namespace_seed(None, None);
        for event in &b.events {
            match event.data.as_ref().unwrap() {
                kv_cache_event::Data::Stored(st) => {
                    let width = st.blocks.first().map_or(0, |block| block.block_size);
                    if width > self.block_of_record {
                        self.block_of_record = width;
                    } else if width > 0 && width < self.block_of_record {
                        continue;
                    }
                    let blocks: Vec<StoredBlock> = st
                        .blocks
                        .iter()
                        .map(|block| convert_kv_block(block, seed))
                        .collect();
                    let parent = st.parent_block_hash.map(SequenceHash::from);
                    if self
                        .reference
                        .apply_stored(self.worker, &blocks, parent)
                        .is_err()
                    {
                        self.reference
                            .apply_stored(self.worker, &blocks, None)
                            .unwrap();
                    }
                }
                kv_cache_event::Data::Removed(rm) => {
                    let hashes: Vec<SequenceHash> = rm
                        .block_hashes
                        .iter()
                        .map(|&h| SequenceHash::from(h))
                        .collect();
                    self.reference.apply_removed(self.worker, &hashes);
                }
                kv_cache_event::Data::Cleared(_) => self.reference_clear(),
            }
        }
    }

    /// Feed to both: what a correctly delivered batch does.
    fn deliver(&mut self, b: &KvEventBatch) -> BatchOutcome {
        self.reference_apply(b);
        self.feed(b)
    }

    /// The reference must clear its width record with the index, as production does.
    fn reference_clear(&mut self) {
        self.reference.apply_cleared(self.worker);
        self.block_of_record = 0;
    }

    fn assert_matches_reference(&self) {
        let production: BTreeSet<(u32, usize, ContentHash, SequenceHash)> =
            self.indexer.debug_blocks().into_iter().collect();
        assert_eq!(production, self.reference.blocks(), "index content");
        for query in self.queries() {
            let scores = self.indexer.find_matches(&query, false).scores;
            let expected = self.reference.find_matches(&query);
            let got: Vec<(u32, u32)> = scores.into_iter().collect();
            let want: Vec<(u32, u32)> = expected.into_iter().filter(|(_, s)| *s > 0).collect();
            assert_eq!(got, want, "scores for {query:?}");
        }
    }

    fn queries(&self) -> Vec<Vec<ContentHash>> {
        let mut chains: Vec<Vec<ContentHash>> = Vec::new();
        let blocks = self.reference.blocks();
        let max_pos = blocks.iter().map(|b| b.1).max().unwrap_or(0);
        let mut by_pos: Vec<Vec<ContentHash>> = vec![Vec::new(); max_pos + 1];
        for (_, pos, content, _) in &blocks {
            if !by_pos[*pos].contains(content) {
                by_pos[*pos].push(*content);
            }
        }
        let mut chain = Vec::new();
        for level in &by_pos {
            if let Some(c) = level.first() {
                chain.push(*c);
                chains.push(chain.clone());
            }
        }
        if let Some(full) = chains.last().cloned() {
            let mut mutated = full.clone();
            if mutated.len() > 1 {
                mutated[1] = ContentHash(0xDEAD_BEEF);
                chains.push(mutated);
            }
        }
        chains.push(vec![ContentHash(1), ContentHash(2)]);
        chains
    }
}

#[test]
fn recovery_in_order_stream_matches_reference() {
    let mut sim = Sim::new();
    assert_eq!(
        sim.deliver(&batch(1, None, vec![stored(None, &[1, 2, 3])])),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.deliver(&batch(2, None, vec![stored(Some(3), &[4, 5])])),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.deliver(&batch(3, None, vec![removed(&[5])])),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.deliver(&batch(4, None, vec![stored(Some(4), &[6])])),
        BatchOutcome::Applied
    );
    sim.assert_matches_reference();
}

#[test]
fn recovery_stream_numbered_from_zero_matches_reference() {
    // vLLM and SGLang publishers start at zero, so an applied zero is a live cursor.
    let mut sim = Sim::new();
    assert_eq!(
        sim.deliver(&batch(
            0,
            None,
            vec![kv_cache_cleared(), stored(None, &[1, 2])]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.deliver(&batch(1, None, vec![stored(Some(2), &[3])])),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(1, None, vec![removed(&[1])])),
        BatchOutcome::Skipped
    );
    assert_eq!(sim.state.resume_sequence(), 1);
    sim.assert_matches_reference();
}

#[test]
fn recovery_gap_filled_by_replay_matches_reference() {
    let mut sim = Sim::new();
    sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
    sim.deliver(&batch(2, None, vec![stored(Some(2), &[3])]));
    let b3 = batch(3, None, vec![removed(&[3])]);
    let b4 = batch(4, None, vec![stored(Some(2), &[7])]);
    assert_eq!(
        sim.feed(&b4),
        BatchOutcome::Gap {
            expected: 3,
            received: 4
        }
    );
    assert_eq!(sim.state.resume_sequence(), 2);
    assert_eq!(sim.deliver(&b3), BatchOutcome::Applied);
    assert_eq!(sim.deliver(&b4), BatchOutcome::Applied);
    assert_eq!(
        sim.deliver(&batch(5, None, vec![stored(Some(7), &[8])])),
        BatchOutcome::Applied
    );
    assert!(!sim.state.ranks[&0].is_degraded());
    sim.assert_matches_reference();
}

#[test]
fn recovery_gap_without_replay_keeps_state_and_continues() {
    let mut sim = Sim::new();
    sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
    sim.deliver(&batch(2, None, vec![stored(Some(2), &[3])]));
    // This models a Rust relay without replay history sending 5 again after the request.
    let b5 = batch(5, None, vec![stored(Some(3), &[9])]);
    assert_eq!(
        sim.feed(&b5),
        BatchOutcome::Gap {
            expected: 3,
            received: 5
        }
    );
    assert_eq!(sim.deliver(&b5), BatchOutcome::Applied);
    assert!(sim.state.ranks[&0].is_degraded());
    assert_eq!(
        sim.deliver(&batch(6, None, vec![stored(Some(9), &[10])])),
        BatchOutcome::Applied
    );
    sim.assert_matches_reference();
    // A later gap starts a fresh single replay attempt.
    assert_eq!(
        sim.feed(&batch(8, None, vec![])),
        BatchOutcome::Gap {
            expected: 7,
            received: 8
        }
    );
}

/// The recorder does not guarantee label order.
fn series_value(
    handle: &metrics_exporter_prometheus::PrometheusHandle,
    name: &str,
    labels: &[&str],
) -> Option<f64> {
    handle
        .render()
        .lines()
        .find(|line| {
            line.starts_with(&format!("{name}{{"))
                && labels.iter().all(|label| line.contains(label))
        })
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|value| value.parse().ok())
}

/// A replay request records a sighting. Count missed batches once on an unrecovered gap
/// or when a refused replay, publisher restart or cleared gap drops a pending replay.
struct GapCounters {
    recorder: metrics_exporter_prometheus::PrometheusRecorder,
    handle: metrics_exporter_prometheus::PrometheusHandle,
}

impl GapCounters {
    const WORKER: &'static str = "worker=\"grpc://w1:9000\"";

    fn new() -> Self {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        Self { recorder, handle }
    }

    fn gaps(&self, outcome: &str) -> Option<f64> {
        series_value(
            &self.handle,
            "smg_kv_event_gaps_total",
            &[Self::WORKER, &format!("outcome=\"{outcome}\"")],
        )
    }

    fn missed(&self) -> Option<f64> {
        series_value(
            &self.handle,
            "smg_kv_event_missed_batches_total",
            &[Self::WORKER],
        )
    }

    fn resyncs(&self, reason: &str) -> Option<f64> {
        series_value(
            &self.handle,
            "smg_kv_event_resyncs_total",
            &[Self::WORKER, &format!("reason=\"{reason}\"")],
        )
    }
}

#[test]
fn a_replayed_gap_counts_no_missed_batches() {
    let counters = GapCounters::new();
    metrics::with_local_recorder(&counters.recorder, || {
        // The subscription start creates the worker's series at zero.
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
        sim.deliver(&batch(2, None, vec![stored(Some(2), &[3])]));
        let b3 = batch(3, None, vec![removed(&[3])]);
        let b4 = batch(4, None, vec![stored(Some(2), &[7])]);
        assert_eq!(
            sim.feed(&b4),
            BatchOutcome::Gap {
                expected: 3,
                received: 4
            }
        );
        let at_request = counters.missed();
        assert_eq!(sim.deliver(&b3), BatchOutcome::Applied);
        assert_eq!(sim.deliver(&b4), BatchOutcome::Applied);
        assert_eq!(
            sim.deliver(&batch(5, None, vec![stored(Some(7), &[8])])),
            BatchOutcome::Applied
        );
        assert_eq!(counters.gaps("replay_requested"), Some(1.0), "the sighting");
        assert_eq!(counters.gaps("unrecovered_kept"), Some(0.0));
        assert_eq!(counters.gaps("unrecovered_cleared"), Some(0.0));
        assert_eq!(
            [at_request, counters.missed()],
            [Some(0.0), Some(0.0)],
            "missed batches at the request and after the replay"
        );
        sim.assert_matches_reference();
    });
}

#[test]
fn an_unrecovered_gap_counts_its_missed_batches_once() {
    let counters = GapCounters::new();
    metrics::with_local_recorder(&counters.recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
        sim.deliver(&batch(2, None, vec![stored(Some(2), &[3])]));
        let b5 = batch(5, None, vec![stored(Some(3), &[9])]);
        assert_eq!(
            sim.feed(&b5),
            BatchOutcome::Gap {
                expected: 3,
                received: 5
            }
        );
        let at_request = counters.missed();
        assert_eq!(sim.deliver(&b5), BatchOutcome::Applied);
        let after_the_skip = counters.missed();
        assert_eq!(counters.gaps("replay_requested"), Some(1.0));
        assert_eq!(counters.gaps("unrecovered_kept"), Some(1.0));
        assert_eq!(counters.gaps("unrecovered_cleared"), Some(0.0));
        assert_eq!(
            sim.feed(&batch(7, None, vec![])),
            BatchOutcome::Gap {
                expected: 6,
                received: 7
            }
        );
        assert_eq!(counters.gaps("replay_requested"), Some(2.0));
        assert_eq!(
            [at_request, after_the_skip, counters.missed()],
            [Some(0.0), Some(2.0), Some(2.0)],
            "missed batches at the request, once the stream skipped ahead, after a later request"
        );
    });
}

/// On replay refusal (`OUT_OF_RANGE` at resume or `DATA_LOSS` on stream), the subscriber
/// drops worker state at resync before the gap can reach an unrecovered outcome.
#[test]
fn a_refused_replay_counts_its_pending_gap_as_missed_once() {
    let counters = GapCounters::new();
    metrics::with_local_recorder(&counters.recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
        sim.deliver(&batch(2, None, vec![stored(Some(2), &[3])]));
        assert_eq!(
            sim.feed(&batch(6, None, vec![stored(Some(3), &[9])])),
            BatchOutcome::Gap {
                expected: 3,
                received: 6
            }
        );
        assert_eq!(
            counters.missed(),
            Some(0.0),
            "nothing is known lost at the request"
        );
        KvEventMonitor::reset_worker(
            &sim.indexer,
            sim.worker,
            &mut sim.state,
            "grpc://w1:9000",
            ResyncReason::OutOfRange,
        );
        assert_eq!(sim.state.ranks[&0].replay_pending(), None);
        assert_eq!(counters.resyncs("out_of_range"), Some(1.0));
        assert_eq!(
            counters.missed(),
            Some(3.0),
            "the three batches the refused replay would have brought, once"
        );
    });
}

/// A first sequence below the cursor on reconnect signals a restart even before replay.
#[test]
fn a_restart_the_gateway_notices_counts_the_pending_gap_as_missed_once() {
    let counters = GapCounters::new();
    metrics::with_local_recorder(&counters.recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
        sim.deliver(&batch(2, None, vec![stored(Some(2), &[3])]));
        assert_eq!(
            sim.feed(&batch(6, None, vec![stored(Some(3), &[9])])),
            BatchOutcome::Gap {
                expected: 3,
                received: 6
            }
        );
        assert_eq!(
            counters.missed(),
            Some(0.0),
            "nothing is known lost at the request"
        );
        sim.state.ranks.get_mut(&0).unwrap().reconnected();
        let fresh = batch(1, None, vec![stored(None, &[7])]);
        sim.reference_clear();
        sim.reference_apply(&fresh);
        assert_eq!(sim.feed(&fresh), BatchOutcome::Applied);
        assert_eq!(sim.state.ranks[&0].replay_pending(), None);
        assert_eq!(counters.resyncs("publisher_restart"), Some(1.0));
        assert_eq!(
            counters.missed(),
            Some(3.0),
            "the three batches the dropped replay would have brought, once"
        );
        sim.assert_matches_reference();
    });
}

/// On a publisher restart, an unpinned worker resets the other ranks' cursors with the
/// index and loses their pending replays.
#[test]
fn a_restart_another_rank_notices_counts_a_pending_gap_as_missed_once() {
    let counters = GapCounters::new();
    metrics::with_local_recorder(&counters.recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.deliver(&batch(1, Some(0), vec![stored(None, &[1, 2])]));
        sim.deliver(&batch(2, Some(0), vec![stored(Some(2), &[3])]));
        sim.deliver(&batch(1, Some(1), vec![stored(None, &[101, 102])]));
        sim.deliver(&batch(2, Some(1), vec![stored(Some(102), &[103])]));
        assert_eq!(
            sim.feed(&batch(6, Some(1), vec![stored(Some(103), &[109])])),
            BatchOutcome::Gap {
                expected: 3,
                received: 6
            }
        );
        assert_eq!(
            counters.missed(),
            Some(0.0),
            "nothing is known lost at the request"
        );
        sim.state.reconnected();
        let fresh = batch(1, Some(0), vec![stored(None, &[7])]);
        sim.reference_clear();
        sim.reference_apply(&fresh);
        assert_eq!(sim.feed(&fresh), BatchOutcome::Applied);
        assert_eq!(
            sim.state.ranks[&1].replay_pending(),
            None,
            "rank 1's cursor started over with the index"
        );
        assert_eq!(counters.resyncs("publisher_restart"), Some(1.0));
        assert_eq!(
            counters.missed(),
            Some(3.0),
            "the three batches rank 1's dropped replay would have brought, once"
        );
        sim.assert_matches_reference();
    });
}

/// An indexed rank's unrecovered gap above `GAP_CLEAR_THRESHOLD` clears the pooled index.
/// Count the batches lost by resetting other cursors alongside that rank's own loss.
#[test]
fn a_cleared_gap_on_another_rank_counts_a_pending_gap_as_missed_once() {
    let counters = GapCounters::new();
    metrics::with_local_recorder(&counters.recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.deliver(&batch(1, Some(0), vec![stored(None, &[1, 2])]));
        sim.deliver(&batch(1, Some(1), vec![stored(None, &[101, 102])]));
        assert_eq!(
            sim.feed(&batch(5, Some(1), vec![stored(Some(102), &[105])])),
            BatchOutcome::Gap {
                expected: 2,
                received: 5
            }
        );
        assert_eq!(
            sim.feed(&batch(4, Some(0), vec![stored(Some(2), &[4])])),
            BatchOutcome::Gap {
                expected: 2,
                received: 4
            }
        );
        assert_eq!(
            counters.missed(),
            Some(0.0),
            "nothing is known lost at the requests"
        );
        let far = 2 + GAP_CLEAR_THRESHOLD + 1;
        let skip = batch(far, Some(0), vec![stored(None, &[7])]);
        sim.reference_clear();
        sim.reference_apply(&skip);
        assert_eq!(sim.feed(&skip), BatchOutcome::Applied);
        assert_eq!(
            sim.state.ranks[&1].replay_pending(),
            None,
            "rank 1's cursor started over with the index"
        );
        assert_eq!(counters.resyncs("gap_cleared"), Some(1.0));
        assert_eq!(
            counters.missed(),
            Some((far - 2) as f64 + 3.0),
            "rank 0's own gap and the three batches rank 1's dropped replay would have brought, once"
        );
        sim.assert_matches_reference();
    });
}

#[test]
fn recovery_duplicates_and_out_of_order_batches_are_skipped() {
    let mut sim = Sim::new();
    let b1 = batch(1, None, vec![stored(None, &[1, 2])]);
    let b2 = batch(2, None, vec![stored(Some(2), &[3])]);
    let b3 = batch(3, None, vec![removed(&[3])]);
    let b4 = batch(4, None, vec![stored(Some(2), &[4])]);
    sim.deliver(&b1);
    sim.deliver(&b2);
    sim.deliver(&b3);
    // Sequence 1 below this cursor would signal a restart. See
    // `a_counter_at_its_start_below_the_cursor_is_a_restart`.
    assert_eq!(sim.feed(&b2), BatchOutcome::Skipped);
    assert_eq!(sim.feed(&b3), BatchOutcome::Skipped);
    sim.deliver(&b4);
    sim.assert_matches_reference();
}

#[test]
fn recovery_publisher_restart_clears_the_rank() {
    let mut sim = Sim::new();
    sim.deliver(&batch(1, None, vec![stored(None, &[1, 2, 3])]));
    for seq in 2..=(RESTART_WINDOW + 5) {
        sim.deliver(&batch(seq, None, vec![]));
    }
    // The engine restarts: its cache is empty and it counts from 0 again.
    let fresh = batch(0, None, vec![stored(None, &[21, 22])]);
    sim.reference_clear();
    sim.reference_apply(&fresh);
    assert_eq!(sim.feed(&fresh), BatchOutcome::Applied);
    assert_eq!(
        sim.deliver(&batch(1, None, vec![stored(Some(22), &[23])])),
        BatchOutcome::Applied
    );
    assert!(!sim.state.ranks[&0].is_degraded());
    sim.assert_matches_reference();
}

/// Clearing the width record lets narrower blocks after a restart count as full blocks.
#[test]
fn recovery_publisher_restart_with_a_narrower_block_matches_reference() {
    let mut sim = Sim::new();
    sim.deliver(&batch(
        1,
        None,
        vec![stored_width(None, 1, 32), stored_width(Some(1), 2, 32)],
    ));
    for seq in 2..=(RESTART_WINDOW + 5) {
        sim.deliver(&batch(seq, None, vec![]));
    }
    assert_eq!(sim.state.index.counters.sub_block_stores, 0);
    let fresh = batch(
        0,
        None,
        vec![stored_width(None, 11, 4), stored_width(Some(11), 12, 4)],
    );
    sim.reference_clear();
    sim.reference_apply(&fresh);
    assert_eq!(sim.feed(&fresh), BatchOutcome::Applied);
    assert_eq!(
        sim.indexer.worker_block_count(sim.worker),
        2,
        "the narrower blocks are indexed"
    );
    assert_eq!(sim.state.index.counters.sub_block_stores, 0);
    assert!(!sim.state.ranks[&0].is_degraded());
    sim.assert_matches_reference();
}

#[test]
fn recovery_restart_seen_on_a_fresh_connection_clears_the_rank() {
    let mut sim = Sim::new();
    sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
    sim.deliver(&batch(2, None, vec![stored(Some(2), &[3])]));
    // The relay and mock engine stream live without replay here. The restart empties the cache.
    sim.state.ranks.get_mut(&0).unwrap().reconnected();
    let fresh = batch(1, None, vec![stored(None, &[7])]);
    sim.reference_clear();
    sim.reference_apply(&fresh);
    assert_eq!(sim.feed(&fresh), BatchOutcome::Applied);
    sim.assert_matches_reference();
    assert_eq!(sim.state.resume_sequence(), 1);
}

#[test]
fn recovery_clear_below_the_cursor_is_a_restart() {
    let mut sim = Sim::new();
    sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
    sim.deliver(&batch(2, None, vec![stored(Some(2), &[3])]));
    // SGLang can send AllBlocksCleared on its first batch after restart on the same stream.
    let first = batch(0, None, vec![kv_cache_cleared(), stored(None, &[9])]);
    sim.reference_clear();
    sim.reference_apply(&first);
    assert_eq!(sim.feed(&first), BatchOutcome::Applied);
    sim.assert_matches_reference();
    // A residency agent's clear at the cursor is a duplicate here.
    let agent = KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
            ownership: Some("kvcr".to_string()),
        })),
    };
    assert_eq!(
        sim.feed(&batch(0, None, vec![agent])),
        BatchOutcome::Skipped
    );
    sim.assert_matches_reference();
}

#[test]
fn recovery_cleared_event_matches_reference() {
    let mut sim = Sim::new();
    sim.deliver(&batch(1, None, vec![stored(None, &[1, 2, 3])]));
    sim.deliver(&batch(2, None, vec![kv_cache_cleared()]));
    sim.deliver(&batch(3, None, vec![stored(None, &[4])]));
    sim.assert_matches_reference();
    assert_eq!(sim.reference.worker_block_count(sim.worker), 1);
}

#[test]
fn recovery_dp_ranks_keep_independent_cursors() {
    let mut sim = Sim::new();
    // Two publishers, each numbering from 1, interleaved on one stream.
    sim.deliver(&batch(1, Some(0), vec![stored(None, &[1, 2])]));
    sim.deliver(&batch(1, Some(1), vec![stored(None, &[101, 102])]));
    sim.deliver(&batch(2, Some(1), vec![stored(Some(102), &[103])]));
    sim.deliver(&batch(2, Some(0), vec![stored(Some(2), &[3])]));
    assert_eq!(
        sim.deliver(&batch(3, Some(0), vec![removed(&[3])])),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(2, Some(1), vec![stored(None, &[200])])),
        BatchOutcome::Skipped
    );
    assert_eq!(
        sim.deliver(&batch(3, Some(1), vec![stored(Some(103), &[104])])),
        BatchOutcome::Applied
    );
    assert_eq!(sim.state.ranks.len(), 2);
    assert_eq!(sim.state.degraded_ranks(), 0);
    assert_eq!(sim.state.resume_sequence(), 3);
    sim.assert_matches_reference();
    // Resetting rank 0's cursor on rank 1's restart prevents a second clear on rank 0's next batch.
    sim.state.reconnected();
    let fresh = batch(1, Some(1), vec![stored(None, &[111])]);
    sim.reference_clear();
    sim.reference_apply(&fresh);
    assert_eq!(sim.feed(&fresh), BatchOutcome::Applied);
    assert_eq!(
        sim.deliver(&batch(4, Some(0), vec![stored(None, &[5])])),
        BatchOutcome::Applied
    );
    sim.assert_matches_reference();
    assert_eq!(sim.state.resume_sequence(), 4);
}

#[test]
fn recovery_resync_forgets_copy_counts() {
    // Clear pooled copy counts on index reset so a stale host copy cannot keep a block routable.
    let mut sim = Sim::new();
    let mut on_host = stored(None, &[1, 2]);
    if let Some(kv_cache_event::Data::Stored(st)) = on_host.data.as_mut() {
        st.tier = Some(KvCacheTier::Host as i32);
    }
    sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
    sim.deliver(&batch(2, None, vec![on_host]));
    sim.state.reconnected();
    let fresh = batch(1, None, vec![stored(None, &[1, 2])]);
    sim.reference_clear();
    sim.reference_apply(&fresh);
    assert_eq!(sim.feed(&fresh), BatchOutcome::Applied);
    assert_eq!(
        sim.deliver(&batch(2, None, vec![removed(&[2])])),
        BatchOutcome::Applied
    );
    sim.assert_matches_reference();
    assert_eq!(sim.reference.worker_block_count(sim.worker), 1);
}

/// Relay chunks end at `through`. Each carries a marker and chunk zero starts with a clear.
fn snapshot_chunks(
    through: u64,
    rank: Option<i32>,
    stores_per_chunk: &[Vec<KvCacheEvent>],
    blocks: u64,
) -> Vec<KvEventBatch> {
    let count = stores_per_chunk.len() as u32;
    stores_per_chunk
        .iter()
        .enumerate()
        .map(|(index, stores)| {
            let mut events = Vec::new();
            if index == 0 {
                events.push(kv_cache_cleared());
            }
            events.extend(stores.iter().cloned());
            KvEventBatch {
                sequence_number: through + 1 - u64::from(count) + index as u64,
                timestamp: 0.0,
                events,
                dp_rank: rank,
                snapshot: Some(KvSnapshotChunk {
                    index: index as u32,
                    count,
                    blocks,
                    unknown_before: 0,
                }),
                load: None,
            }
        })
        .collect()
}

/// Pinning limits indexing to the worker's rank and unranked batches. Admission still tracks
/// every rank for the same gap detection and resume cursor as an unpinned worker.
#[test]
fn another_ranks_batch_moves_its_cursor_and_stays_out_of_the_index() {
    let mut sim = Sim::new();
    sim.state.rank = Some(1);
    assert_eq!(
        sim.feed(&batch(1, Some(0), vec![stored(None, &[1, 2])])),
        BatchOutcome::Skipped
    );
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
    assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(1));
    assert_eq!(
        sim.state.resume_sequence(),
        1,
        "the resubscribe cursor is rank 0's, moved by rank 0's batch"
    );
    assert_eq!(
        sim.feed(&batch(1, Some(1), vec![stored(None, &[3, 4])])),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(2, None, vec![stored(None, &[5])])),
        BatchOutcome::Applied
    );
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 3);
    assert_eq!(
        sim.feed(&batch(3, Some(0), vec![stored(None, &[6])])),
        BatchOutcome::Skipped
    );
    assert_eq!(sim.state.resume_sequence(), 3);
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 3);
}

/// A relay snapshot uses one sequence across ranks. Even another rank's chunk counts,
/// sets its rank's cursor and clears the worker if it is chunk zero.
#[test]
fn another_ranks_snapshot_chunk_counts_toward_the_snapshot_and_stays_out_of_the_index() {
    let mut sim = Sim::new();
    sim.state.rank = Some(1);
    let mut chunks = snapshot_chunks(
        5,
        Some(0),
        &[vec![stored(None, &[1, 2, 3])], vec![stored(None, &[4, 5])]],
        5,
    );
    chunks[1].dp_rank = Some(1);
    assert_eq!(sim.feed(&chunks[0]), BatchOutcome::Skipped);
    assert!(
        sim.state.snapshot.is_some(),
        "the first chunk opened the snapshot"
    );
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
    assert_eq!(sim.feed(&chunks[1]), BatchOutcome::Applied);
    assert!(sim.state.snapshot.is_none(), "both chunks counted");
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 2);
    assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(4));
    assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Live(5));
    assert_eq!(sim.state.resume_sequence(), 4);
}

/// The relay sends no chunk for a rank that holds no block, so another rank's first chunk
/// can be all a pinned worker hears of a snapshot: its blocks gauge follows that clear.
#[test]
fn another_ranks_snapshot_clears_a_pinned_workers_index_blocks_gauge() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let gauge = || {
        series_value(
            &handle,
            "smg_kv_index_blocks",
            &["worker=\"grpc://w1:9000\""],
        )
    };
    metrics::with_local_recorder(&recorder, || {
        let mut sim = Sim::new();
        sim.state.rank = Some(1);
        assert_eq!(
            sim.feed(&batch(1, Some(1), vec![stored(None, &[1, 2, 3])])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(3.0));
        let chunks = snapshot_chunks(5, Some(0), &[vec![stored(None, &[7])]], 1);
        assert_eq!(sim.feed(&chunks[0]), BatchOutcome::Skipped);
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert_eq!(gauge(), Some(0.0), "the gauge after the snapshot's clear");
    });
}

/// A pinned worker resyncs once for its own restart. Another rank's restart says nothing
/// about this worker's blocks.
#[test]
fn another_ranks_restart_leaves_this_ranks_index_and_cursor() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let restarts = || {
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[worker, "reason=\"publisher_restart\""],
        )
    };
    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.state.rank = Some(1);
        sim.feed(&batch(1, Some(0), vec![stored(None, &[1, 2])]));
        sim.feed(&batch(2, Some(0), vec![stored(Some(2), &[3])]));
        assert_eq!(
            sim.feed(&batch(1, Some(1), vec![stored(None, &[101, 102])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(2, Some(1), vec![stored(Some(102), &[103])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 3);
        sim.state.reconnected();
        assert_eq!(
            sim.feed(&batch(1, Some(0), vec![stored(None, &[7])])),
            BatchOutcome::Skipped
        );
        assert_eq!(
            sim.indexer.worker_block_count(sim.worker),
            3,
            "rank 1's blocks stay in the index"
        );
        assert_eq!(
            sim.state.ranks[&1].cursor(),
            Cursor::Live(2),
            "rank 1's cursor keeps its place"
        );
        assert_eq!(
            sim.state.resume_sequence(),
            1,
            "rank 0's cursor started over"
        );
        assert_eq!(restarts(), Some(0.0), "no resync of this worker");
        assert_eq!(
            sim.state.degraded_ranks(),
            0,
            "rank 0's cursor is not this worker's gauge"
        );
        assert_eq!(
            sim.feed(&batch(3, Some(1), vec![stored(Some(103), &[104])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 4);
        sim.state.reconnected();
        assert_eq!(
            sim.feed(&batch(1, Some(1), vec![stored(None, &[111])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert_eq!(restarts(), Some(1.0));
    });
}

/// Unranked batches use rank 0's cursor. A worker pinned elsewhere includes that cursor
/// in its degraded count only once it carries an unranked batch.
#[test]
fn an_unranked_batch_puts_rank_zeros_cursor_in_a_pinned_workers_gauge() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let gauge = || {
        series_value(
            &handle,
            "smg_kv_event_degraded_ranks",
            &["worker=\"grpc://w1:9000\""],
        )
    };
    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.state.rank = Some(1);
        assert_eq!(
            sim.feed(&batch(1, Some(0), vec![stored(None, &[1, 2])])),
            BatchOutcome::Skipped
        );
        sim.state.ranks.get_mut(&0).unwrap().mark_degraded();
        assert_eq!(
            sim.state.degraded_ranks(),
            0,
            "rank 0's own batches are not this worker's"
        );
        assert_eq!(gauge(), Some(0.0));
        assert_eq!(
            sim.feed(&batch(2, None, vec![stored(None, &[3])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert_eq!(
            sim.state.degraded_ranks(),
            1,
            "an unranked batch rode rank 0's degraded cursor into this worker's index"
        );
        assert_eq!(
            gauge(),
            Some(1.0),
            "the gauge is republished on the batch that put the cursor in"
        );
    });
}

/// A pinned worker counts rank 0's degraded cursor from its first batch naming no rank on,
/// also where the cursor answers that batch with a gap or drops it as stale.
#[test]
fn a_first_unranked_batch_the_cursor_does_not_apply_still_moves_a_pinned_workers_gauge() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let gauge = || {
        series_value(
            &handle,
            "smg_kv_event_degraded_ranks",
            &["worker=\"grpc://w1:9000\""],
        )
    };
    metrics::with_local_recorder(&recorder, || {
        // Beside a worker pinned to rank 1, rank 0 lost a gap for good: degraded, not yet counted.
        let pinned = || {
            Metrics::init_kv_event_series("grpc://w1:9000");
            let mut sim = Sim::new();
            sim.state.rank = Some(1);
            for seq in [1, 4, 4] {
                sim.feed(&batch(seq, Some(0), vec![]));
            }
            assert_eq!((sim.state.degraded_ranks(), gauge()), (0, Some(0.0)));
            sim
        };

        let mut sim = pinned();
        assert_eq!(
            sim.feed(&batch(6, None, vec![])),
            BatchOutcome::Gap {
                expected: 5,
                received: 6
            }
        );
        let at_the_gap = (sim.state.degraded_ranks(), gauge());
        assert_eq!(sim.feed(&batch(5, None, vec![])), BatchOutcome::Applied);
        assert_eq!(sim.feed(&batch(6, None, vec![])), BatchOutcome::Applied);
        let after_the_replay = (sim.state.degraded_ranks(), gauge());

        let mut sim = pinned();
        assert_eq!(sim.feed(&batch(4, None, vec![])), BatchOutcome::Skipped);
        let at_the_stale_batch = (sim.state.degraded_ranks(), gauge());

        assert_eq!(
            [at_the_gap, after_the_replay, at_the_stale_batch],
            [(1, Some(1.0)); 3],
            "degraded ranks and their gauge at the gap, after the replay, at the stale batch"
        );
    });
}

fn index_blocks(sim: &Sim) -> BTreeSet<(u32, usize, ContentHash, SequenceHash)> {
    sim.indexer.debug_blocks().into_iter().collect()
}

/// After the relay's history rolls, a new gateway takes the live set in one snapshot resync.
/// Live batches must resume at the next sequence after the cut.
#[test]
fn a_relay_snapshot_is_applied_as_a_resync_and_rebuilds_the_live_set() {
    let mut seen = Sim::new();
    seen.deliver(&batch(1, None, vec![stored(None, &[1, 2, 3])]));
    seen.deliver(&batch(2, None, vec![stored(Some(3), &[4, 5])]));
    seen.deliver(&batch(3, None, vec![stored(None, &[10])]));
    seen.deliver(&batch(4, None, vec![removed(&[5, 10])]));
    seen.deliver(&batch(5, None, vec![stored(Some(2), &[6])]));
    seen.assert_matches_reference();

    let chunks = snapshot_chunks(
        5,
        None,
        &[
            vec![stored(None, &[1, 2, 3])],
            vec![stored(Some(3), &[4]), stored(Some(2), &[6])],
        ],
        5,
    );
    let mut fresh = Sim::new();
    for chunk in &chunks {
        assert_eq!(fresh.feed(chunk), BatchOutcome::Applied);
    }
    assert!(fresh.state.snapshot.is_none(), "both chunks arrived");
    assert_eq!(fresh.state.ranks[&0].cursor(), Cursor::Live(5));
    assert_eq!(fresh.state.resume_sequence(), 5);
    assert_eq!(
        index_blocks(&fresh),
        index_blocks(&seen),
        "index after the snapshot"
    );
    assert_eq!(
        index_blocks(&fresh),
        seen.reference.blocks(),
        "against the reference"
    );

    assert_eq!(
        fresh.feed(&batch(5, None, vec![stored(None, &[99])])),
        BatchOutcome::Skipped
    );
    let live = batch(6, None, vec![stored(Some(6), &[7]), removed(&[4])]);
    assert_eq!(fresh.feed(&live), BatchOutcome::Applied);
    assert_eq!(seen.deliver(&live), BatchOutcome::Applied);
    seen.assert_matches_reference();
    assert_eq!(
        index_blocks(&fresh),
        index_blocks(&seen),
        "index after the live batch"
    );
    assert_eq!(seen.reference.worker_block_count(seen.worker), 5);
}

/// List each remaining physical copy once so removals evict the same blocks as on the live stream.
#[test]
fn a_relay_snapshot_carries_the_copies_the_engine_still_holds() {
    let mut seen = Sim::new();
    seen.feed(&batch(1, None, vec![stored(None, &[1, 2])]));
    seen.feed(&batch(
        2,
        None,
        vec![stored(None, &[1]), stored(Some(1), &[2])],
    ));
    seen.feed(&batch(3, None, vec![removed(&[1])]));
    let chunks = snapshot_chunks(
        3,
        None,
        &[vec![stored(None, &[1, 2]), stored(Some(1), &[2])]],
        3,
    );
    let mut fresh = Sim::new();
    assert_eq!(fresh.feed(&chunks[0]), BatchOutcome::Applied);
    assert_eq!(index_blocks(&fresh), index_blocks(&seen));
    for (seq, hashes) in [(4, &[1][..]), (5, &[2][..]), (6, &[2][..])] {
        let removal = batch(seq, None, vec![removed(hashes)]);
        assert_eq!(fresh.feed(&removal), BatchOutcome::Applied);
        assert_eq!(seen.feed(&removal), BatchOutcome::Applied);
        assert_eq!(index_blocks(&fresh), index_blocks(&seen), "after {seq}");
    }
    assert!(index_blocks(&fresh).is_empty(), "every copy is gone");
}

/// Snapshot chunks bypass gap and duplicate checks regardless of the rank's cursor.
#[test]
fn a_snapshot_replaces_whatever_the_rank_held_and_moves_its_cursor() {
    let mut sim = Sim::new();
    sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
    sim.deliver(&batch(2, None, vec![stored(Some(2), &[3])]));
    assert_eq!(
        sim.feed(&batch(9, None, vec![stored(None, &[9])])),
        BatchOutcome::Gap {
            expected: 3,
            received: 9
        }
    );
    let chunks = snapshot_chunks(40, None, &[vec![stored(None, &[7, 8])]], 2);
    assert_eq!(sim.feed(&chunks[0]), BatchOutcome::Applied);
    sim.reference_apply(&chunks[0]);
    sim.assert_matches_reference();
    assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(40));
    assert!(sim.state.ranks[&0].replay_pending().is_none());
    assert!(!sim.state.ranks[&0].is_degraded());
    assert_eq!(sim.reference.worker_block_count(sim.worker), 2);
    let next = batch(41, None, vec![removed(&[7])]);
    assert_eq!(sim.deliver(&next), BatchOutcome::Applied);
    sim.assert_matches_reference();
    assert_eq!(sim.reference.worker_block_count(sim.worker), 1);
}

/// If the relay joined late and could not replay the start, `unknown_before` marks the
/// rank degraded until resync. A complete snapshot clears the mark.
#[test]
fn a_snapshot_that_starts_late_marks_the_rank_degraded() {
    let mut sim = Sim::new();
    let mut late = snapshot_chunks(9, None, &[vec![stored(None, &[1])]], 1);
    late[0].snapshot.as_mut().unwrap().unknown_before = 40;
    assert_eq!(sim.feed(&late[0]), BatchOutcome::Applied);
    assert!(sim.state.ranks[&0].is_degraded());
    assert_eq!(sim.state.degraded_ranks(), 1);
    assert_eq!(
        sim.feed(&batch(10, None, vec![stored(Some(1), &[2])])),
        BatchOutcome::Applied
    );
    assert!(sim.state.ranks[&0].is_degraded(), "until the next resync");
    let whole = snapshot_chunks(12, None, &[vec![stored(None, &[1])]], 1);
    assert_eq!(sim.feed(&whole[0]), BatchOutcome::Applied);
    assert!(!sim.state.ranks[&0].is_degraded());
    assert_eq!(sim.state.degraded_ranks(), 0);
}

/// If the stream ends mid-snapshot, discard the cursors to request the full snapshot from zero.
#[test]
fn a_stream_that_ends_mid_snapshot_starts_the_next_subscription_from_zero() {
    let mut sim = Sim::new();
    let chunks = snapshot_chunks(
        10,
        None,
        &[vec![stored(None, &[1])], vec![stored(Some(1), &[2])]],
        2,
    );
    assert_eq!(sim.feed(&chunks[0]), BatchOutcome::Applied);
    assert_eq!(
        sim.state.snapshot,
        Some(SnapshotProgress {
            count: 2,
            applied: 1,
            blocks: 2
        })
    );
    assert_eq!(sim.state.resume_sequence(), 9);
    assert!(sim.state.abandon_snapshot());
    assert_eq!(sim.state.resume_sequence(), 0);
    assert!(!sim.state.abandon_snapshot());
    for chunk in &chunks {
        assert_eq!(sim.feed(chunk), BatchOutcome::Applied);
    }
    assert!(sim.state.snapshot.is_none());
    assert_eq!(sim.state.resume_sequence(), 10);
    assert!(!sim.state.abandon_snapshot());
}

/// Missing parents trigger retries from the root. The counters show how much of a chain
/// arrives detached during a soak.
#[test]
fn parentless_stores_are_counted_per_worker() {
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};

    fn counter(handle: &PrometheusHandle, name: &str) -> Option<f64> {
        handle
            .render()
            .lines()
            .find(|line| line.starts_with(&format!("{name}{{worker=\"grpc://w1:9000\"}}")))
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    }

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let mut sim = Sim::new();
        sim.deliver(&batch(1, None, vec![stored(None, &[1, 2])]));
        assert_eq!(
            counter(&handle, "smg_kv_event_parentless_stores_total"),
            None
        );
        // The parent of this store was never seen (dropped or evicted).
        sim.deliver(&batch(2, None, vec![stored(Some(99), &[3, 4, 5])]));
        assert_eq!(
            counter(&handle, "smg_kv_event_parentless_stores_total"),
            Some(1.0)
        );
        assert_eq!(
            counter(&handle, "smg_kv_event_parentless_blocks_total"),
            Some(3.0)
        );
        assert_eq!(sim.state.index.counters.parentless_stores, 1);
        sim.deliver(&batch(3, None, vec![stored(Some(2), &[6])]));
        assert_eq!(
            counter(&handle, "smg_kv_event_parentless_stores_total"),
            Some(1.0)
        );
        sim.assert_matches_reference();
    });
}

/// Count only the unplaced suffix on either attempt. The reference has no arena cap,
/// so this test uses `feed` alone.
#[test]
fn cap_refusals_are_counted_per_worker_on_either_attempt() {
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};

    fn counter(handle: &PrometheusHandle, name: &str) -> Option<f64> {
        handle
            .render()
            .lines()
            .find(|line| line.starts_with(&format!("{name}{{worker=\"grpc://w1:9000\"}}")))
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    }

    // The run owns the first chain's second block. Its 2^18 child slots fit 196,608 live children.
    const CHAINS: i64 = 196_609;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let mut sim = Sim::new();
        let fill: Vec<KvCacheEvent> = (0..CHAINS)
            .map(|chain| stored(None, &[1, 1_000 + chain]))
            .collect();
        sim.feed(&batch(1, None, fill));
        assert_eq!(
            counter(&handle, "smg_kv_event_cap_refused_stores_total"),
            None,
            "the table takes the children up to the cap"
        );
        assert_eq!(
            sim.indexer.worker_block_count(sim.worker),
            CHAINS as usize + 1
        );
        // The first block is placed, the second declined: one block refused.
        sim.feed(&batch(2, None, vec![stored(None, &[1, 2_000_000])]));
        assert_eq!(
            counter(&handle, "smg_kv_event_cap_refused_stores_total"),
            Some(1.0)
        );
        assert_eq!(
            counter(&handle, "smg_kv_event_cap_refused_blocks_total"),
            Some(1.0)
        );
        assert_eq!(sim.state.index.counters.cap_refused_stores, 1);
        assert_eq!(sim.state.index.counters.cap_refused_blocks, 1);
        // The missing parent forces a retry from the root, where the same cap applies.
        sim.feed(&batch(3, None, vec![stored(Some(99), &[1, 2_000_001])]));
        assert_eq!(
            counter(&handle, "smg_kv_event_cap_refused_stores_total"),
            Some(2.0)
        );
        assert_eq!(
            counter(&handle, "smg_kv_event_cap_refused_blocks_total"),
            Some(2.0)
        );
        assert_eq!(
            counter(&handle, "smg_kv_event_parentless_stores_total"),
            Some(1.0)
        );
        // The index already held the first block and acquired neither refused block.
        assert_eq!(
            sim.indexer.worker_block_count(sim.worker),
            CHAINS as usize + 1
        );
    });
}

/// A positive width below the block of record counts as a sub-block even with a missing parent.
#[test]
fn sub_block_stores_are_counted_and_not_indexed() {
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};

    fn counter(handle: &PrometheusHandle, name: &str) -> Option<f64> {
        handle
            .render()
            .lines()
            .find(|line| line.starts_with(&format!("{name}{{worker=\"grpc://w1:9000\"}}")))
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    }

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let mut sim = Sim::new();
        sim.deliver(&batch(
            1,
            None,
            vec![
                stored_width(None, 1, 32),
                stored_width(Some(1), 2, 32),
                stored_width(Some(999), 3, 4),
            ],
        ));
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 2);
        assert_eq!(
            counter(&handle, "smg_kv_event_sub_block_stores_total"),
            Some(1.0)
        );
        assert_eq!(
            counter(&handle, "smg_kv_event_sub_block_blocks_total"),
            Some(1.0)
        );
        assert_eq!(
            counter(&handle, "smg_kv_event_parentless_stores_total"),
            None
        );
        assert_eq!(sim.state.index.counters.sub_block_stores, 1);
        assert_eq!(sim.state.index.counters.parentless_stores, 0);
        sim.deliver(&batch(2, None, vec![stored_width(Some(2), 4, 32)]));
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 3);
        assert_eq!(
            counter(&handle, "smg_kv_event_parentless_stores_total"),
            None
        );
        sim.assert_matches_reference();
    });
}

/// At the next block boundary this hybrid engine stores the full block and a one-hash prompt
/// tail at finer granularity. The tail must not start a root chain.
#[test]
fn a_tail_entry_beside_a_full_block_under_a_wider_record_is_not_parent_less() {
    fn run(parent: Option<i64>, ids: &[i64], width: u32) -> KvCacheEvent {
        KvCacheEvent {
            event_id: 0,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: ids
                    .iter()
                    .map(|&id| KvBlock {
                        block_hash: id,
                        token_ids: (0..width).map(|i| (id as u32) * 1000 + i).collect(),
                        block_size: width as i32,
                        ..Default::default()
                    })
                    .collect(),
                parent_block_hash: parent,
                ..Default::default()
            })),
        }
    }
    let mut sim = Sim::new();
    let prefix: Vec<i64> = (1..=13).collect();
    sim.deliver(&batch(1, None, vec![run(None, &prefix, 256)]));
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 13);
    // The tail's parent is an unpublished intermediate hash one hash block before the tail.
    sim.deliver(&batch(
        2,
        None,
        vec![run(Some(13), &[14], 256), run(Some(9001), &[901], 8)],
    ));
    // The next turn adds a second copy of the full block with its own tail.
    sim.deliver(&batch(
        3,
        None,
        vec![run(Some(13), &[14], 256), run(Some(9002), &[902], 8)],
    ));
    assert_eq!(
        sim.state.index.counters.parentless_stores, 0,
        "a tail entry is not a parent-less store"
    );
    assert_eq!(sim.state.index.counters.parentless_blocks, 0);
    assert_eq!(
        (
            sim.state.index.counters.sub_block_stores,
            sim.state.index.counters.sub_block_blocks
        ),
        (2, 2),
        "the two entries are counted as sub-block stores"
    );
    assert_eq!(
        sim.indexer.worker_block_count(sim.worker),
        14,
        "the full blocks only"
    );
    // The eviction of each block lists the entry beside the full hash.
    sim.deliver(&batch(4, None, vec![removed(&[14, 901])]));
    assert_eq!(
        sim.indexer.worker_block_count(sim.worker),
        14,
        "the second copy of the full block stands"
    );
    sim.deliver(&batch(5, None, vec![removed(&[14, 902])]));
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 13);
    sim.assert_matches_reference();
}

/// On a shared engine row, one rank's restart clears only that rank's blocks while an
/// unranked batch routes strictly to rank 0.
#[test]
fn a_shared_stream_isolates_rank_restarts_and_routes_unranked_to_rank_zero() {
    use super::RankTarget;

    let mut sim = Sim::new();
    sim.state.rank = Some(0);
    let rank1_url = "grpc://w1:9000@1";
    let rank1_id = sim.indexer.intern_worker(rank1_url).unwrap();
    sim.state.targets = Some(HashMap::from([
        (
            0,
            RankTarget {
                worker_id: sim.worker,
                worker_url: "grpc://w1:9000".to_string(),
                index: WorkerIndexState::default(),
            },
        ),
        (
            1,
            RankTarget {
                worker_id: rank1_id,
                worker_url: rank1_url.to_string(),
                index: WorkerIndexState::default(),
            },
        ),
    ]));

    assert_eq!(
        sim.feed(&batch(1, Some(0), vec![stored(None, &[1, 2])])),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(1, Some(1), vec![stored(None, &[101, 102])])),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(2, Some(1), vec![stored(Some(102), &[103])])),
        BatchOutcome::Applied
    );
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 2);
    assert_eq!(sim.indexer.worker_block_count(rank1_id), 3);

    // Rank 1 restarts at seq 1 after reconnect: rank 1 clears to 1 block, rank 0 keeps 2.
    sim.state.reconnected();
    assert_eq!(
        sim.feed(&batch(1, Some(1), vec![stored(None, &[201])])),
        BatchOutcome::Applied
    );
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 2);
    assert_eq!(sim.indexer.worker_block_count(rank1_id), 1);

    // Unranked batch routes strictly to rank 0 and leaves rank 1 untouched.
    assert_eq!(
        sim.feed(&batch(2, None, vec![stored(None, &[301])])),
        BatchOutcome::Applied
    );
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 3);
    assert_eq!(sim.indexer.worker_block_count(rank1_id), 1);
}

/// On a single-target pinned row, an own-rank restart resets sibling cursors so a
/// subsequent unranked batch at seq 1 is applied rather than triggering a second clear.
#[test]
fn a_pinned_single_target_restart_resets_sibling_cursors_so_unranked_store_does_not_re_clear() {
    let mut sim = Sim::new();
    sim.state.rank = Some(1);

    assert_eq!(
        sim.feed(&batch(5, None, vec![stored(None, &[1])])),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(5, Some(1), vec![stored(None, &[2])])),
        BatchOutcome::Applied
    );
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 2);

    // Rank 1 restarts at seq 1: clears old blocks, stores block 10, and resets cursor 0.
    assert_eq!(
        sim.feed(&batch(1, Some(1), vec![stored(None, &[10])])),
        BatchOutcome::Applied
    );
    assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Initial);
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);

    // Unranked store at seq 1 sees cursor 0 at Initial and keeps block 10 beside block 20.
    assert_eq!(
        sim.feed(&batch(1, None, vec![stored(None, &[20])])),
        BatchOutcome::Applied
    );
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 2);
}

/// On a shared engine row, a sibling rank's stale, replay-request, snapshot-resync,
/// and reset metrics are recorded under the sibling's worker URL.
#[test]
fn a_shared_stream_records_sibling_stale_replay_and_resync_metrics_on_sibling_url() {
    use super::RankTarget;

    let counters = GapCounters::new();
    metrics::with_local_recorder(&counters.recorder, || {
        let mut sim = Sim::new();
        sim.state.rank = Some(0);
        let rank1_url = "grpc://w1:9000@1";
        let rank1_label = format!("worker=\"{rank1_url}\"");
        let rank1_id = sim.indexer.intern_worker(rank1_url).unwrap();
        sim.state.targets = Some(HashMap::from([
            (
                0,
                RankTarget {
                    worker_id: sim.worker,
                    worker_url: "grpc://w1:9000".to_string(),
                    index: WorkerIndexState::default(),
                },
            ),
            (
                1,
                RankTarget {
                    worker_id: rank1_id,
                    worker_url: rank1_url.to_string(),
                    index: WorkerIndexState::default(),
                },
            ),
        ]));

        assert_eq!(
            sim.feed(&batch(1, Some(1), vec![stored(None, &[101])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(1, Some(1), vec![stored(None, &[101])])),
            BatchOutcome::Skipped
        );
        assert_eq!(
            sim.feed(&batch(5, Some(1), vec![stored(None, &[105])])),
            BatchOutcome::Gap {
                expected: 2,
                received: 5
            }
        );

        KvEventMonitor::reset_worker(
            &sim.indexer,
            sim.worker,
            &mut sim.state,
            "grpc://w1:9000",
            ResyncReason::DataLoss,
        );

        let chunk0 = KvEventBatch {
            snapshot: Some(KvSnapshotChunk {
                index: 0,
                count: 1,
                blocks: 1,
                ..Default::default()
            }),
            ..batch(10, Some(0), vec![stored(None, &[201])])
        };
        assert_eq!(sim.feed(&chunk0), BatchOutcome::Applied);

        assert_eq!(
            series_value(
                &counters.handle,
                "smg_kv_event_batches_total",
                &[&rank1_label, "disposition=\"stale\""],
            ),
            Some(1.0),
            "stale batch recorded under sibling URL"
        );
        assert_eq!(
            series_value(
                &counters.handle,
                "smg_kv_event_gaps_total",
                &[&rank1_label, "outcome=\"replay_requested\""],
            ),
            Some(1.0),
            "replay_requested recorded under sibling URL"
        );
        assert_eq!(
            series_value(
                &counters.handle,
                "smg_kv_event_missed_batches_total",
                &[&rank1_label],
            ),
            Some(3.0),
            "pending gap missed batches attributed to sibling URL"
        );
        assert_eq!(
            series_value(
                &counters.handle,
                "smg_kv_event_resyncs_total",
                &[&rank1_label, "reason=\"data_loss\""],
            ),
            Some(1.0),
            "reset_worker resync recorded under sibling URL"
        );
        assert_eq!(
            series_value(
                &counters.handle,
                "smg_kv_event_resyncs_total",
                &[&rank1_label, "reason=\"snapshot\""],
            ),
            Some(1.0),
            "snapshot resync recorded under sibling URL"
        );
    });
}

/// A pinned standalone worker indexes unranked batches on rank 0's cursor; a gap on
/// an unranked batch that goes unrecovered must still mark its degraded-rank gauge.
#[test]
fn a_lost_unranked_gap_marks_a_pinned_workers_degraded_gauge() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let gauge = || {
        series_value(
            &handle,
            "smg_kv_event_degraded_ranks",
            &["worker=\"grpc://w1:9000\""],
        )
    };
    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.state.rank = Some(1);
        assert_eq!(
            sim.feed(&batch(1, Some(0), vec![stored(None, &[1])])),
            BatchOutcome::Skipped
        );
        assert_eq!(
            sim.feed(&batch(4, None, vec![removed(&[1])])),
            BatchOutcome::Gap {
                expected: 2,
                received: 4
            }
        );
        sim.state.reconnected();
        assert_eq!(
            sim.feed(&batch(5, Some(0), vec![stored(None, &[2])])),
            BatchOutcome::Skipped
        );
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));
    });
}

/// An in-band clear on a pinned standalone worker's own rank leaves rank 0's degraded
/// cursor untouched, so the degraded-rank gauge must not dip to zero.
#[test]
fn an_in_band_ranked_clear_keeps_a_pinned_workers_degraded_gauge_steady() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let gauge = || {
        series_value(
            &handle,
            "smg_kv_event_degraded_ranks",
            &["worker=\"grpc://w1:9000\""],
        )
    };
    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.state.rank = Some(1);
        assert_eq!(
            sim.feed(&batch(1, None, vec![stored(None, &[1])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(4, None, vec![stored(None, &[2])])),
            BatchOutcome::Gap {
                expected: 2,
                received: 4
            }
        );
        assert_eq!(
            sim.feed(&batch(4, None, vec![stored(None, &[2])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(1, Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));
    });
}
