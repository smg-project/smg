//! The records-only `SubscribeKvEvents` stream with `loads_only`: each rank's load record, read
//! when a write bumps the servicer's [`LoadSignal`] or a heartbeat or time-moved figure is due.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
    time::Duration,
};

use engine_zmq_client::LoadSignal;
use futures::stream;
use smg_grpc_client::common_proto as common;
use tokio::time::Instant;
use tonic::Status;

use crate::{
    kv_events::{
        unix_seconds, LoadFromState, LoadSource, RankClock, RankLoads, DEFAULT_HEARTBEAT_BACKOFF,
        DEFAULT_HEARTBEAT_INTERVAL, DEFAULT_LOAD_TICK,
    },
    BoxStream,
};

pub(crate) const DEFAULT_MIN_GAP: Duration = Duration::from_millis(20);

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cadence {
    pub(crate) min_gap: Duration,
    pub(crate) load_tick: Duration,
    pub(crate) heartbeat_interval: Duration,
    pub(crate) heartbeat_backoff: Duration,
}

impl Default for Cadence {
    fn default() -> Self {
        Self {
            min_gap: DEFAULT_MIN_GAP,
            load_tick: DEFAULT_LOAD_TICK,
            heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
            heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
        }
    }
}

/// A rank count of 0 means the servicer is gone, which ends the stream.
pub(crate) trait RankedLoads: Send + Sync {
    fn rank_count(&self) -> usize;
    fn rank_ids(&self) -> Vec<i32> {
        crate::load_report::rank_ids(self.rank_count()).collect()
    }
    fn rank_record(&self, rank: i32) -> Option<common::EngineLoad>;
}

impl<S: RankLoads> RankedLoads for LoadFromState<S> {
    fn rank_count(&self) -> usize {
        self.0.upgrade().map_or(0, |state| state.rank_count())
    }

    fn rank_ids(&self) -> Vec<i32> {
        self.0
            .upgrade()
            .map_or_else(Vec::new, |state| state.managed_ranks().into_owned())
    }

    fn rank_record(&self, rank: i32) -> Option<common::EngineLoad> {
        LoadSource::load(self, Some(rank))
    }
}

fn moves_by(record: &common::EngineLoad, now: Instant, load_tick: Duration) -> Option<Instant> {
    // Whole seconds: the unit `load_changed` compares engine silence in.
    let silence = record
        .engine_silence_ms
        .map(|ms| now + Duration::from_millis(u64::from(1_000 - ms % 1_000)));
    let throughput = (record.gen_throughput > 0.0).then(|| now + load_tick);
    silence.into_iter().chain(throughput).min()
}

struct LoadRecordStream {
    source: Arc<dyn RankedLoads>,
    /// Bumped at every write that may move a record; `None`: read every `load_tick`.
    signal: Option<LoadSignal>,
    cadence: Cadence,
    ranks: BTreeMap<i32, RankClock>,
    pending: VecDeque<common::KvEventBatch>,
    last_read: Option<(Instant, u64)>,
    read_by: Instant,
    sample: u64,
}

impl LoadRecordStream {
    fn new(source: Arc<dyn RankedLoads>, signal: Option<LoadSignal>, cadence: Cadence) -> Self {
        Self {
            source,
            signal,
            cadence,
            ranks: BTreeMap::new(),
            pending: VecDeque::new(),
            last_read: None,
            read_by: Instant::now(),
            sample: 0,
        }
    }

    /// Returns `false` once the servicer is gone.
    fn collect_due(&mut self, now: Instant) -> bool {
        let rank_ids = self.source.rank_ids();
        if rank_ids.is_empty() {
            return false;
        }
        self.ranks.retain(|rank, _| rank_ids.contains(rank));
        let Cadence {
            load_tick,
            heartbeat_interval,
            heartbeat_backoff,
            ..
        } = self.cadence;
        // A rank with no record yet has no heartbeat: reading every backoff interval still sees
        // one appear without a write. A source with no signal is read every tick.
        let mut read_by = now
            + if self.signal.is_some() {
                heartbeat_backoff
            } else {
                load_tick
            };
        for rank in rank_ids {
            let clock = self.ranks.entry(rank).or_insert_with(RankClock::new);
            let Some(mut record) = self.source.rank_record(rank) else {
                continue;
            };
            if let Some(at) = moves_by(&record, now, load_tick) {
                read_by = read_by.min(at);
            }
            if clock.due(&record, now, heartbeat_interval, heartbeat_backoff) {
                self.sample += 1;
                record.sample = self.sample;
                record.load_only = true;
                clock.sent(&record, now);
                self.pending.push_back(common::KvEventBatch {
                    sequence_number: 0,
                    timestamp: unix_seconds(),
                    events: Vec::new(),
                    dp_rank: Some(rank),
                    snapshot: None,
                    load: Some(record),
                });
            }
            if let Some(at) = clock.heartbeat_at(heartbeat_interval, heartbeat_backoff) {
                read_by = read_by.min(at);
            }
        }
        self.read_by = read_by;
        true
    }

    async fn next(&mut self) -> Option<common::KvEventBatch> {
        loop {
            if let Some(batch) = self.pending.pop_front() {
                return Some(batch);
            }
            if let Some((read_at, seen)) = self.last_read {
                let earliest = read_at + self.cadence.min_gap;
                if Instant::now() < earliest {
                    tokio::time::sleep_until(earliest).await;
                }
                match &self.signal {
                    Some(signal) => tokio::select! {
                        biased;
                        () = signal.changed(seen) => {}
                        () = tokio::time::sleep_until(self.read_by) => {}
                    },
                    None => tokio::time::sleep_until(self.read_by).await,
                }
            }
            // Taken before the read: a write from here on is read on the next pass.
            let seen = self.signal.as_ref().map_or(0, LoadSignal::version);
            let now = Instant::now();
            self.last_read = Some((now, seen));
            if !self.collect_due(now) {
                return None;
            }
        }
    }
}

pub(crate) fn load_records(
    source: Arc<dyn RankedLoads>,
    signal: Option<LoadSignal>,
    cadence: Cadence,
) -> BoxStream<common::KvEventBatch> {
    let records = LoadRecordStream::new(source, signal, cadence);
    Box::pin(stream::unfold(records, |mut records| async move {
        records
            .next()
            .await
            .map(|batch| (Ok::<_, Status>(batch), records))
    }))
}

pub(crate) fn load_records_of<S: RankLoads + 'static>(
    state: &Arc<S>,
) -> BoxStream<common::KvEventBatch> {
    load_records(
        Arc::new(LoadFromState(Arc::downgrade(state))),
        Some(state.engine_link().load_signal.clone()),
        Cadence::default(),
    )
}

#[cfg(test)]
#[path = "../tests/unit/load_stream/tests.rs"]
mod tests;
