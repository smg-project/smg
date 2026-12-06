//! The records-only stream of `SubscribeKvEvents` with `loads_only`: the
//! servicer's load record for every data-parallel rank, sent when it moves,
//! and nothing else.
//!
//! A gateway that routes by load and keeps no KV index asks for this instead
//! of the event stream. It is served from the servicer's own `GetLoads`
//! bookkeeping ([`RankLoads`] through [`LoadFromState`]), so it needs no
//! KV-event relay: an engine whose events are off streams its load all the
//! same. Every batch is `load_only`, numbered 0 (there is no sequence to
//! repeat and the subscriber admits nothing), stamped with its rank, and
//! carries the record with its telemetry. A rank's record goes out when it
//! changed ([`RankClock::due`]) or when its heartbeat is due
//! (`heartbeat_interval`, `heartbeat_backoff` after two unchanged
//! heartbeats), each rank on its own clock, so a quiet rank keeps reporting
//! while another is busy: the gateway prices each rank worker by its own
//! rank's current figures. The stream ends when the servicer state is gone.
//!
//! The records are read when something wrote to them, not on a timer: every
//! write that may move a record (the engine client's dispatches, routed
//! batches and releases; the load tracker's submits, first outputs, prefill
//! samples, tokens and stream ends; the connect) bumps the servicer's
//! [`LoadSignal`], and the stream waits on it. A busy engine writes per
//! token, so two reads are at least `min_gap` apart: the writes of a gap are
//! one read, and a change waits at most that long. Some figures move with
//! time alone, and the stream reads again when they would: an engine silence
//! at each whole second it crosses (the unit
//! [`load_changed`](crate::kv_events::load_changed) compares it in), so a
//! wedge goes out within a gap of the engine crossing the bound; a generation
//! throughput every `load_tick` while tokens are in its window, as the window
//! slides; a heartbeat when it is due. The prefill capacity, which forgets a
//! sample a minute after it, goes out with the next write or heartbeat. A
//! rank with nothing in motion (an idle rank) is read on a write or at its
//! heartbeat, nothing else. A source whose writes bump no signal (the SGLang
//! encoder's admission ledger) is read every `load_tick`, as before.

use std::{collections::VecDeque, sync::Arc, time::Duration};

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

/// The least time between two reads of the records, however often they are
/// written: about one scheduler step, so a busy rank sends at most a record a
/// step (the event stream sends its load core with every step's batch),
/// fifty a second, where the 100 ms tick this replaces sent ten and kept a
/// change waiting up to 100 ms.
pub(crate) const DEFAULT_MIN_GAP: Duration = Duration::from_millis(20);

/// When a rank's record is read: at most once per `min_gap`, after a write
/// or when a figure that moves with time would have moved, and at least at
/// its heartbeat.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cadence {
    /// The least time between two reads, however often the records are
    /// written.
    pub(crate) min_gap: Duration,
    /// How often a record whose generation throughput still holds tokens is
    /// read again with no write, as the window slides, and how often a source
    /// with no signal is read: the relay's tick.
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

/// Where the stream reads: the record of each rank and how many ranks the
/// servicer serves now (0 once the servicer is gone, which ends the stream).
pub(crate) trait RankedLoads: Send + Sync {
    fn rank_count(&self) -> usize;
    fn rank_record(&self, rank: i32) -> Option<common::EngineLoad>;
}

impl<S: RankLoads> RankedLoads for LoadFromState<S> {
    fn rank_count(&self) -> usize {
        self.0.upgrade().map_or(0, |state| state.rank_count())
    }

    fn rank_record(&self, rank: i32) -> Option<common::EngineLoad> {
        LoadSource::load(self, Some(rank))
    }
}

/// When `record` moves with time alone, with no write: its engine silence at
/// the next whole second, its generation throughput `load_tick` from `now`
/// while tokens are in the window; `None` for a record at rest.
fn moves_by(record: &common::EngineLoad, now: Instant, load_tick: Duration) -> Option<Instant> {
    let silence = record
        .engine_silence_ms
        .map(|ms| now + Duration::from_millis(u64::from(1_000 - ms % 1_000)));
    let throughput = (record.gen_throughput > 0.0).then(|| now + load_tick);
    silence.into_iter().chain(throughput).min()
}

struct LoadRecordStream {
    source: Arc<dyn RankedLoads>,
    /// Bumped at every write that may move a record; `None`: the source is
    /// read every `load_tick`.
    signal: Option<LoadSignal>,
    cadence: Cadence,
    ranks: Vec<RankClock>,
    /// The batches a read found due, sent one per poll.
    pending: VecDeque<common::KvEventBatch>,
    /// When the records were last read and the signal's count before that
    /// read; `None` before the first read, which is at once.
    last_read: Option<(Instant, u64)>,
    /// The latest the next read waits with no write: the earliest of the
    /// ranks' heartbeats and the instants their figures move with time.
    read_by: Instant,
    /// Records sent on this stream (`EngineLoad.sample`).
    sample: u64,
}

impl LoadRecordStream {
    fn new(source: Arc<dyn RankedLoads>, signal: Option<LoadSignal>, cadence: Cadence) -> Self {
        Self {
            source,
            signal,
            cadence,
            ranks: Vec::new(),
            pending: VecDeque::new(),
            last_read: None,
            read_by: Instant::now(),
            sample: 0,
        }
    }

    /// Queue the record of every rank whose record moved or whose heartbeat
    /// is due at `now`, and set when to read again with no write; `false`
    /// once the servicer is gone.
    fn collect_due(&mut self, now: Instant) -> bool {
        let count = self.source.rank_count();
        if count == 0 {
            return false;
        }
        self.ranks.truncate(count);
        self.ranks.resize_with(count, RankClock::new);
        let Cadence {
            load_tick,
            heartbeat_interval,
            heartbeat_backoff,
            ..
        } = self.cadence;
        // A rank with no record yet has no heartbeat to keep: a read every
        // backoff interval still sees one appear without a write. A source
        // with no signal is read every tick.
        let mut read_by = now
            + if self.signal.is_some() {
                heartbeat_backoff
            } else {
                load_tick
            };
        for (index, clock) in self.ranks.iter_mut().enumerate() {
            let rank = i32::try_from(index).unwrap_or(i32::MAX);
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
                // One read per gap, however many writes the gap holds.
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
            // The count is taken before the read: a write from here on is
            // read on the next pass.
            let seen = self.signal.as_ref().map_or(0, LoadSignal::version);
            let now = Instant::now();
            self.last_read = Some((now, seen));
            if !self.collect_due(now) {
                return None;
            }
        }
    }
}

/// The records-only stream over `source`, read when `signal` says a record
/// may have moved (every `load_tick` without one), at `cadence`.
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

/// The records-only stream of a servicer state: its ranks, each rank's
/// `GetLoads` figures with the engine link's liveness on the record, read
/// when the link's load signal moves.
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
