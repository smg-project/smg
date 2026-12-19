//! Admission state for one KV-event stream rank: cursors and gap recovery.
//!
//! Each engine publisher (one per data-parallel rank) numbers its batches with its own
//! monotonic sequence. The subscriber keeps one [`RankState`] per `(worker, dp_rank)` and asks
//! it what to do with each batch:
//!
//! - contiguous and first batches are applied; duplicates (a replay overlapping what was
//!   applied) are skipped;
//! - a publisher restart clears the rank's state and applies the batch (the engine's cache is
//!   empty again). It shows as a sequence below the cursor on a fresh connection (servers
//!   resume strictly after the cursor, so nothing legitimate sits there), a cache clear carried
//!   below the cursor (SGLang's first batch after startup), a counter at its start (0 or 1)
//!   below the cursor, or a sequence far below the cursor mid-stream;
//! - a gap is answered once by asking the server to replay from the expected sequence. If the
//!   next batch still skips ahead, the server kept no history (the Rust relay never replays,
//!   the SGLang servicer only within its buffer) and the rank is marked degraded: a small gap
//!   keeps the existing state (an engine still holds most of those blocks and will never re-send
//!   stores for them), a large one clears it, mirroring the servicers' `OUT_OF_RANGE` /
//!   `DATA_LOSS` signal.
//!
//! The Rust relay serves a state snapshot in band: once its history no longer starts at the
//! publisher's first batch, a subscription from zero begins with `KvSnapshotChunk` chunks. They
//! are applied as a `snapshot` resync outside these rules, the cursor set to each chunk's stamp
//! ([`RankState::resync_to`]); nothing is buffered because the stream is ordered.

/// A sequence this far below the cursor is a restarted publisher, not a late duplicate
/// (replays start at the sequence asked for, so duplicates sit just below the cursor).
pub(crate) const RESTART_WINDOW: u64 = 1_024;

/// Missed batches beyond this clear the rank instead of keeping its state, as the servicers
/// do when their replay buffer overflows.
pub(crate) const GAP_CLEAR_THRESHOLD: u64 = 1_024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Cursor {
    /// Nothing admitted yet: the first batch sets the cursor wherever it is.
    #[default]
    Initial,
    /// The last sequence number applied.
    Live(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingReplay {
    /// The sequence the server was asked to resume from.
    expected: u64,
    /// The sequence that revealed the gap.
    received: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Admission {
    /// Apply the batch's events; the cursor advanced to it.
    Apply,
    /// A duplicate of something already applied; drop it.
    Stale,
    /// The publisher restarted: clear the rank's blocks, then apply.
    Restart,
    /// A gap with no replay asked yet: reconnect from `expected`; this batch is not applied
    /// (the replay resends it).
    Replay { expected: u64 },
    /// A gap the server could not fill: `missed` batches are lost. The rank's state is kept
    /// (`cleared == false`) or dropped (`cleared == true`); then apply the batch.
    Unrecovered { missed: u64, cleared: bool },
}

#[derive(Debug, Default)]
pub(crate) struct RankState {
    cursor: Cursor,
    replay: Option<PendingReplay>,
    /// Set when a gap could not be recovered; cleared by a resync.
    degraded: bool,
    /// No batch received yet on the current connection.
    fresh: bool,
}

impl RankState {
    #[cfg(test)]
    pub(crate) fn cursor(&self) -> Cursor {
        self.cursor
    }

    /// The cursor to send when (re)subscribing: the last sequence applied, or 0 for none.
    /// Servers resume strictly after it, so a pending replay's `expected` is `cursor + 1`.
    pub(crate) fn resume_from(&self) -> u64 {
        match self.cursor {
            Cursor::Live(last) => last,
            Cursor::Initial => 0,
        }
    }

    /// A new connection was made: a first batch below the cursor on it is a restart.
    pub(crate) fn reconnected(&mut self) {
        self.fresh = true;
    }

    pub(crate) fn is_degraded(&self) -> bool {
        self.degraded
    }

    /// Cancel any pending replay and degradation while keeping the live sequence.
    pub(crate) fn clear_pending_replay(&mut self) {
        self.replay = None;
        self.degraded = false;
    }

    #[cfg(test)]
    pub(crate) fn replay_pending(&self) -> Option<PendingReplay> {
        self.replay
    }

    /// The batches a pending replay was asked for (`received - expected`), 0 when none is
    /// pending. Read before a reset drops the replay, so a refused resume counts them.
    pub(crate) fn pending_gap(&self) -> u64 {
        self.replay
            .map_or(0, |replay| replay.received - replay.expected)
    }

    /// Decide what to do with a batch carrying `seq`; `clears` says whether it carries the
    /// engine's own cache clear.
    pub(crate) fn admit(&mut self, seq: u64, clears: bool) -> Admission {
        let fresh = std::mem::replace(&mut self.fresh, false);
        match self.cursor {
            Cursor::Initial => {
                self.cursor = Cursor::Live(seq);
                self.replay = None;
                Admission::Apply
            }
            Cursor::Live(last) if seq == last + 1 => {
                self.cursor = Cursor::Live(seq);
                self.replay = None;
                Admission::Apply
            }
            Cursor::Live(last) if seq <= last => {
                // Replays never reach below `cursor + 1`, so 0 or 1 under a cursor of 2 or
                // more is a restarted counter, not a late duplicate.
                let restarted = clears
                    || (fresh && seq < last)
                    || (seq <= 1 && seq < last)
                    || seq + RESTART_WINDOW <= last;
                if restarted {
                    self.cursor = Cursor::Live(seq);
                    self.replay = None;
                    self.degraded = false;
                    Admission::Restart
                } else {
                    Admission::Stale
                }
            }
            Cursor::Live(last) => {
                let expected = last + 1;
                match self.replay {
                    None => {
                        self.replay = Some(PendingReplay {
                            expected,
                            received: seq,
                        });
                        Admission::Replay { expected }
                    }
                    Some(pending) => {
                        // Asked to resume from `expected`; the server skipped ahead anyway: no
                        // history there.
                        debug_assert_eq!(pending.expected, expected);
                        let missed = seq - expected;
                        let cleared = missed > GAP_CLEAR_THRESHOLD;
                        self.replay = None;
                        self.degraded = !cleared;
                        self.cursor = Cursor::Live(seq);
                        Admission::Unrecovered { missed, cleared }
                    }
                }
            }
        }
    }

    /// A snapshot chunk stamped `seq` was applied: the cursor is `seq`, wherever it was, and
    /// nothing is pending or degraded.
    pub(crate) fn resync_to(&mut self, seq: u64) {
        self.cursor = Cursor::Live(seq);
        self.replay = None;
        self.degraded = false;
        self.fresh = false;
    }

    /// The relay's snapshot could not cover the engine's whole life
    /// (`KvSnapshotChunk.unknown_before`): the rank's blocks are a partial set until the
    /// next resync, as after an unrecovered gap.
    pub(crate) fn mark_degraded(&mut self) {
        self.degraded = true;
    }

    /// The server declared its history gone (`OUT_OF_RANGE` / `DATA_LOSS`) or the subscriber
    /// dropped the rank: forget the cursor so the next stream is taken from where it starts.
    pub(crate) fn reset(&mut self) {
        self.cursor = Cursor::Initial;
        self.replay = None;
        self.degraded = false;
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/policies/kv_index/event_monitor/recovery/tests.rs"]
mod tests;
