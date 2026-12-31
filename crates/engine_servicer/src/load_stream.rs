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
use tokio::{sync::watch, time::Instant};
use tonic::Status;

use crate::{
    kv_events::{
        add_queue_age, engine_dead, engine_not_alive, is_engine_dead, unix_seconds,
        yield_for_flush, LoadFromState, LoadSample, LoadSource, RankClock, RankLoads,
        DEFAULT_HEARTBEAT_BACKOFF, DEFAULT_HEARTBEAT_INTERVAL, DEFAULT_LOAD_TICK,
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

/// Leaving `ranks` empty means the servicer is gone, which ends the stream.
pub(crate) trait RankedLoads: Send + Sync {
    fn rank_ids(&self, ranks: &mut Vec<i32>);
    fn rank_record(&self, rank: i32) -> Option<common::EngineLoad>;
    /// `sampled_at` and `measured_at` are `None` for unreported placeholders.
    fn rank_sample(&self, rank: i32) -> Option<LoadSample> {
        self.rank_record(rank).map(LoadSample::measured_now)
    }

    fn engine_closed(&self) -> Option<watch::Receiver<bool>> {
        None
    }
}

impl<S: RankLoads> RankedLoads for LoadFromState<S> {
    fn rank_ids(&self, ranks: &mut Vec<i32>) {
        if let Some(state) = self.0.upgrade() {
            ranks.extend_from_slice(&state.managed_ranks());
        }
    }

    fn rank_record(&self, rank: i32) -> Option<common::EngineLoad> {
        LoadSource::load(self, Some(rank))
    }

    fn rank_sample(&self, rank: i32) -> Option<LoadSample> {
        LoadSource::load_sample(self, Some(rank))
    }

    fn engine_closed(&self) -> Option<watch::Receiver<bool>> {
        LoadSource::engine_closed(self)
    }
}

async fn signal_changed(signal: Option<&LoadSignal>, seen: u64) {
    match signal {
        Some(signal) => signal.changed(seen).await,
        None => std::future::pending().await,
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
    engine_closed: Option<watch::Receiver<bool>>,
    cadence: Cadence,
    rank_ids: Vec<i32>,
    ranks: BTreeMap<i32, RankClock>,
    pending: VecDeque<(common::KvEventBatch, Option<Instant>)>,
    last_read: Option<(Instant, u64)>,
    read_by: Instant,
    sample: u64,
    yield_before_next: bool,
}

impl LoadRecordStream {
    fn new(source: Arc<dyn RankedLoads>, signal: Option<LoadSignal>, cadence: Cadence) -> Self {
        Self {
            engine_closed: source.engine_closed(),
            source,
            signal,
            cadence,
            rank_ids: Vec::new(),
            ranks: BTreeMap::new(),
            pending: VecDeque::new(),
            last_read: None,
            read_by: Instant::now(),
            sample: 0,
            yield_before_next: false,
        }
    }

    /// Returns `false` once the servicer is gone.
    fn collect_due(&mut self, now: Instant) -> bool {
        self.rank_ids.clear();
        self.source.rank_ids(&mut self.rank_ids);
        if self.rank_ids.is_empty() {
            return false;
        }
        let rank_ids = &self.rank_ids;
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
        for &rank in rank_ids {
            let clock = self.ranks.entry(rank).or_insert_with(RankClock::new);
            let Some(sample) = self.source.rank_sample(rank) else {
                continue;
            };
            let (mut record, sampled_at) = (sample.record, sample.sampled_at);
            if let Some(at) = moves_by(&record, now, load_tick) {
                read_by = read_by.min(at);
            }
            let (interval, backoff) = (heartbeat_interval, heartbeat_backoff);
            if clock.due(&record, sampled_at, now, interval, backoff) {
                self.sample += 1;
                record.sample = self.sample;
                record.load_only = true;
                clock.sent(&record, sampled_at, now);
                let batch = common::KvEventBatch {
                    sequence_number: 0,
                    timestamp: unix_seconds(),
                    events: Vec::new(),
                    dp_rank: Some(rank),
                    snapshot: None,
                    load: Some(record),
                    publisher_incarnation: 0,
                    replayed: false,
                };
                self.pending.push_back((batch, sample.measured_at));
            }
            if let Some(at) = clock.heartbeat_at(heartbeat_interval, heartbeat_backoff) {
                read_by = read_by.min(at);
            }
        }
        self.read_by = read_by;
        true
    }

    async fn next(&mut self) -> Option<Result<common::KvEventBatch, Status>> {
        if self.yield_before_next {
            self.yield_before_next = false;
            yield_for_flush().await;
        }
        loop {
            if is_engine_dead(self.engine_closed.as_ref()) {
                return Some(Err(engine_not_alive()));
            }
            if let Some((mut batch, measured_at)) = self.pending.pop_front() {
                add_queue_age(&mut batch, measured_at);
                self.yield_before_next = batch.load.is_some();
                return Some(Ok(batch));
            }
            if let Some((read_at, seen)) = self.last_read {
                let earliest = read_at + self.cadence.min_gap;
                if Instant::now() < earliest {
                    tokio::select! {
                        biased;
                        () = engine_dead(&mut self.engine_closed) => return Some(Err(engine_not_alive())),
                        () = tokio::time::sleep_until(earliest) => {}
                    }
                }
                tokio::select! {
                    biased;
                    () = engine_dead(&mut self.engine_closed) => return Some(Err(engine_not_alive())),
                    () = signal_changed(self.signal.as_ref(), seen) => {}
                    () = tokio::time::sleep_until(self.read_by) => {}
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
    Box::pin(stream::unfold(Some(records), |records| async move {
        let mut records = records?;
        let item = records.next().await?;
        let next = item.is_ok().then_some(records);
        Some((item, next))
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
