//! The collector resyncs every row of the engine with `ResyncReason::Snapshot` once, before a
//! snapshot's first chunk. The subscriber must stop reading the rank's stream at the index lanes'
//! capacity to avoid dropping batches.

use smg_worker::kv_events::port::KvCursor;

/// Treat a sequence at least this far behind as a restart. Replay starts at the requested
/// sequence, so legitimate duplicates should be close to the cursor.
pub const RESTART_WINDOW: u64 = 1_024;

/// The count of missed batches above which an unrecovered gap clears the rank.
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
    /// A gap while replay is pending loses `missed` batches. Clear the rank if `cleared`, and
    /// mark it degraded unless the batch clears the cache; then apply the batch.
    Unrecovered { missed: u64, cleared: bool },
}

/// Keep per-rank admission in sync with the gateway event monitor.
#[derive(Clone, Copy, Debug, Default)]
pub struct RankCursor {
    applied: Option<u64>,
    incarnation: u64,
    replay: Option<(u64, u64)>,
    degraded: bool,
    fresh: bool,
    /// The rank started behind its stream, with no clear, restart or reset since. Kept out of
    /// [`Self::view`]: the gauge shows it, the public summary does not.
    pub(super) late: bool,
}

impl RankCursor {
    fn track_incarnation(&mut self, incarnation: u64) {
        if incarnation != 0 {
            self.incarnation = incarnation;
        }
    }

    #[cfg(test)]
    pub fn admit(&mut self, seq: u64, clears: bool, incarnation: u64) -> BatchAdmission {
        self.admit_clear(seq, clears, clears, incarnation)
    }

    /// What to do with the batch numbered `seq` ([`BatchAdmission`]); the first batch may start
    /// anywhere. A non-zero `incarnation` that differs from the observed one restarts the rank.
    /// `restart_clear`: the batch has an unowned clear, so at or below the cursor it is a restart.
    /// `clears_cache`: it has a clear the index applies (any owner but `kvcr`).
    pub(super) fn admit_clear(
        &mut self,
        seq: u64,
        restart_clear: bool,
        clears_cache: bool,
        incarnation: u64,
    ) -> BatchAdmission {
        let fresh = std::mem::replace(&mut self.fresh, false);
        if incarnation != 0 && self.incarnation != 0 && incarnation != self.incarnation {
            self.resync_to(seq, false, incarnation);
            return BatchAdmission::Restart;
        }
        let Some(last) = self.applied else {
            self.applied = Some(seq);
            self.track_incarnation(incarnation);
            self.replay = None;
            return BatchAdmission::Apply;
        };
        if last.checked_add(1) == Some(seq) {
            self.applied = Some(seq);
            self.track_incarnation(incarnation);
            self.replay = None;
            if clears_cache {
                self.degraded = false;
            }
            return BatchAdmission::Apply;
        }
        if seq <= last {
            // Replay starts at the next expected sequence, so a lower 0 or 1 signals counter reset.
            let restarted = restart_clear
                || (fresh && seq < last)
                || (seq <= 1 && seq < last)
                || last.saturating_sub(seq) >= RESTART_WINDOW;
            if !restarted {
                return BatchAdmission::Stale;
            }
            self.applied = Some(seq);
            self.track_incarnation(incarnation);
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
        self.degraded = !clears_cache;
        self.applied = Some(seq);
        self.track_incarnation(incarnation);
        BatchAdmission::Unrecovered { missed, cleared }
    }

    /// Moves the cursor to `seq` for a snapshot chunk, which bypasses admission, and marks the rank
    /// degraded where the snapshot is `partial`.
    pub fn resync_to(&mut self, seq: u64, partial: bool, incarnation: u64) {
        self.applied = Some(seq);
        self.incarnation = incarnation;
        self.replay = None;
        self.degraded = partial;
        self.fresh = false;
    }

    /// Marks a new connection; call it before the connection's first batch.
    pub fn reconnected(&mut self) {
        self.fresh = true;
    }

    /// Batches a pending replay was asked for (`received - expected`), or 0 when none is pending.
    pub fn pending_gap(&self) -> u64 {
        self.replay
            .map_or(0, |(expected, received)| received - expected)
    }

    /// Whether the next batch is the rank's first, or its first since a reset.
    pub fn starts(&self) -> bool {
        self.applied.is_none()
    }

    pub fn reset_sequence(&mut self) {
        *self = Self {
            incarnation: self.incarnation,
            ..Self::default()
        };
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn view(&self) -> KvCursor {
        KvCursor {
            applied: self.applied.unwrap_or(0),
            publisher_incarnation: self.incarnation,
            replay_pending: self.replay.is_some(),
            degraded: self.degraded,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/kv_cursor/tests.rs"]
mod tests;
