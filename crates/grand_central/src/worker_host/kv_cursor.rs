//! Each replica subscribes independently. A cursor belongs to one worker row (one rank).
//! The row id selects it and the rank checks it. The collector reports a new connection or
//! snapshot start to every row of the engine, including ranks absent from the snapshot.
//! Resync with `ResyncReason::Snapshot` before the first block. Chunks only add blocks.
//!
//! The subscriber must stop reading the rank's stream at the index lanes' capacity to avoid
//! dropping batches. The worker crate defines the port types in `smg_worker::kv_events::port`.

use smg_worker::kv_events::port::KvCursor;

/// Treat a sequence at least this far behind as a restart. Replay starts at the requested
/// sequence, so legitimate duplicates should be close to the cursor.
pub const RESTART_WINDOW: u64 = 1_024;

/// For an unrecovered gap, clear above this many missed batches, as on servicer replay overflow.
pub const GAP_CLEAR_THRESHOLD: u64 = 1_024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchAdmission {
    /// Apply the batch; the cursor advanced to it.
    Apply,
    /// A duplicate of something already applied; drop it.
    Stale,
    /// Clear the restarted rank before applying the batch.
    Restart,
    /// On the first gap, reconnect from `expected`. Leave this batch for replay.
    Replay { expected: u64 },
    /// A gap while replay is pending loses `missed` batches. Clear the rank if `cleared`,
    /// otherwise retain its state as degraded. Then apply the batch.
    Unrecovered { missed: u64, cleared: bool },
}

/// Keep per-rank admission in sync with the gateway event monitor.
#[derive(Clone, Copy, Debug, Default)]
pub struct RankCursor {
    applied: Option<u64>,
    /// Expected sequence and the sequence that exposed the gap.
    replay: Option<(u64, u64)>,
    degraded: bool,
    fresh: bool,
}

impl RankCursor {
    /// The first batch may start anywhere. At or below the cursor an engine cache clear
    /// (`clears`) signals restart. Below it, also restart on the first batch of a new connection,
    /// at counter start or at least [`RESTART_WINDOW`] behind.
    pub fn admit(&mut self, seq: u64, clears: bool) -> BatchAdmission {
        let fresh = std::mem::replace(&mut self.fresh, false);
        let Some(last) = self.applied else {
            self.applied = Some(seq);
            self.replay = None;
            return BatchAdmission::Apply;
        };
        if seq == last + 1 {
            self.applied = Some(seq);
            self.replay = None;
            return BatchAdmission::Apply;
        }
        if seq <= last {
            // Replay starts at the next expected sequence, so a lower 0 or 1 signals counter reset.
            let restarted = clears
                || (fresh && seq < last)
                || (seq <= 1 && seq < last)
                || seq + RESTART_WINDOW <= last;
            if !restarted {
                return BatchAdmission::Stale;
            }
            self.applied = Some(seq);
            self.replay = None;
            self.degraded = false;
            return BatchAdmission::Restart;
        }
        let expected = last + 1;
        if self.replay.is_none() {
            self.replay = Some((expected, seq));
            return BatchAdmission::Replay { expected };
        }
        let missed = seq - expected;
        let cleared = missed > GAP_CLEAR_THRESHOLD;
        self.replay = None;
        self.degraded = !cleared;
        self.applied = Some(seq);
        BatchAdmission::Unrecovered { missed, cleared }
    }

    /// Snapshot chunks bypass admission. Set the cursor to the chunk's stamp and discard pending
    /// replay. `partial` means the snapshot could not cover the engine's whole life.
    pub fn resync_to(&mut self, seq: u64, partial: bool) {
        self.applied = Some(seq);
        self.replay = None;
        self.degraded = partial;
        self.fresh = false;
    }

    /// Call before the first batch of each new connection.
    pub fn reconnected(&mut self) {
        self.fresh = true;
    }

    /// Batches a pending replay was asked for (`received - expected`), or 0 when none is pending.
    pub fn pending_gap(&self) -> u64 {
        self.replay
            .map_or(0, |(expected, received)| received - expected)
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn view(&self) -> KvCursor {
        KvCursor {
            applied: self.applied.unwrap_or(0),
            replay_pending: self.replay.is_some(),
            degraded: self.degraded,
        }
    }
}
