/// A sequence this far below the cursor is a restarted publisher, not a late duplicate
/// (replays start at the sequence asked for, so duplicates sit just below the cursor).
pub(crate) const RESTART_WINDOW: u64 = 1_024;

/// An unrecovered gap up to this keeps the rank's blocks: the engine still holds most of them
/// and never re-sends their stores.
pub(crate) const GAP_CLEAR_THRESHOLD: u64 = 1_024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Cursor {
    #[default]
    Initial,
    Live(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingReplay {
    expected: u64,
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
    incarnation: u64,
    catch_up_incarnation: u64,
    replay: Option<PendingReplay>,
    degraded: bool,
    fresh: bool,
    /// An unfinished snapshot dropped or part-filled the rank's blocks: a live batch degrades it.
    unsettled: bool,
}

impl RankState {
    #[cfg(test)]
    pub(crate) fn cursor(&self) -> Cursor {
        self.cursor
    }

    pub(crate) fn incarnation(&self) -> u64 {
        self.incarnation
    }

    #[cfg(test)]
    pub(crate) fn catch_up_incarnation(&self) -> u64 {
        self.catch_up_incarnation
    }

    /// The cursor to send when (re)subscribing: the last sequence applied, or 0 for none.
    /// Servers resume strictly after it, so a pending replay's `expected` is `cursor + 1`.
    pub(crate) fn resume_from(&self) -> u64 {
        match self.cursor {
            Cursor::Live(last) => last,
            Cursor::Initial => 0,
        }
    }

    pub(crate) fn reconnected(&mut self) {
        self.fresh = true;
    }

    pub(crate) fn is_degraded(&self) -> bool {
        self.degraded
    }

    /// Whether the rank is live or degraded. A clean `Initial` rank never has a replay open.
    pub(crate) fn is_active(&self) -> bool {
        matches!(self.cursor, Cursor::Live(_)) || self.degraded
    }

    /// Starts the rank over after a sibling's large gap or restart dropped its live blocks: degraded
    /// if `counted` and active. Keeps `self.incarnation` beside a differing `incarnation` as a
    /// one-shot catch-up until the rank's next batch, avoiding false restarts on either life.
    pub(crate) fn reset_after_sibling_gap(&mut self, counted: bool, incarnation: u64) {
        let was_active = self.is_active();
        self.reset_sequence();
        if self.incarnation != 0 && incarnation != self.incarnation {
            self.catch_up_incarnation = incarnation;
        }
        self.degraded = counted && was_active;
    }

    /// Starts the rank over at a snapshot's first chunk. A `counted` active rank is unsettled until
    /// a snapshot completes and keeps its incarnation beside a differing snapshot `incarnation` as
    /// a one-shot catch-up; any other keeps only an incarnation it was heard in.
    pub(crate) fn start_over_unsettled(&mut self, counted: bool, incarnation: u64) {
        let unsettled = self.unsettled || (counted && self.is_active());
        self.reset_sequence();
        if unsettled {
            if self.incarnation != 0 && incarnation != self.incarnation {
                self.catch_up_incarnation = incarnation;
            }
        } else if self.incarnation != incarnation {
            self.incarnation = 0;
        }
        self.unsettled = unsettled;
    }

    /// Starts the rank over when a snapshot is abandoned, keeping its incarnation and any pending
    /// catch-up stamp, and marks a `counted` active rank unsettled.
    pub(crate) fn abandon_snapshot(&mut self, counted: bool) {
        let unsettled = self.unsettled || (counted && self.is_active());
        let catch_up = self.catch_up_incarnation;
        self.reset_sequence();
        self.catch_up_incarnation = catch_up;
        self.unsettled = unsettled;
    }

    pub(crate) fn is_unsettled(&self) -> bool {
        self.unsettled
    }

    pub(crate) fn settle(&mut self) {
        self.degraded |= std::mem::take(&mut self.unsettled);
    }

    /// A completed snapshot speaks for every rank: one it had no chunk of holds nothing.
    pub(crate) fn snapshot_completed(&mut self) {
        self.unsettled = false;
        self.catch_up_incarnation = 0;
        if self.cursor == Cursor::Initial {
            self.incarnation = 0;
        }
    }

    pub(crate) fn clear_pending_replay(&mut self) {
        self.replay = None;
        self.degraded = false;
        self.unsettled = false;
        self.catch_up_incarnation = 0;
    }

    #[cfg(test)]
    pub(crate) fn replay_pending(&self) -> Option<PendingReplay> {
        self.replay
    }

    /// Read before a reset drops the replay, so a refused resume counts these batches.
    pub(crate) fn pending_gap(&self) -> u64 {
        self.replay
            .map_or(0, |replay| replay.received - replay.expected)
    }

    fn track_incarnation(&mut self, incarnation: u64) {
        if incarnation != 0 {
            self.incarnation = incarnation;
        }
    }

    #[cfg(test)]
    pub(crate) fn admit(&mut self, seq: u64, clears: bool, incarnation: u64) -> Admission {
        self.admit_with(seq, clears, clears, true, incarnation)
    }

    /// `restart_clear`: the batch has an unowned clear, a restart at or below the cursor.
    /// `clears_cache`: it has an effective clear (any owner but `kvcr`) on an exclusive index.
    /// `indexed`: the worker's index takes the batch; no other clear lifts `degraded`.
    pub(crate) fn admit_with(
        &mut self,
        seq: u64,
        restart_clear: bool,
        clears_cache: bool,
        indexed: bool,
        incarnation: u64,
    ) -> Admission {
        let fresh = std::mem::replace(&mut self.fresh, false);
        let catch_up = std::mem::take(&mut self.catch_up_incarnation);
        if incarnation != 0 && self.incarnation != 0 && incarnation != self.incarnation {
            if incarnation == catch_up {
                self.incarnation = incarnation;
            } else {
                self.resync_to(seq, incarnation);
                return Admission::Restart;
            }
        }
        match self.cursor {
            Cursor::Initial => {
                self.cursor = Cursor::Live(seq);
                self.track_incarnation(incarnation);
                self.replay = None;
                if indexed && clears_cache {
                    self.degraded = false;
                }
                Admission::Apply
            }
            Cursor::Live(last) if last.checked_add(1) == Some(seq) => {
                self.cursor = Cursor::Live(seq);
                self.track_incarnation(incarnation);
                self.replay = None;
                if indexed && clears_cache {
                    self.degraded = false;
                }
                Admission::Apply
            }
            Cursor::Live(last) if seq <= last => {
                // Replays never reach below `cursor + 1`, so 0 or 1 under a cursor of 2 or
                // more is a restarted counter, not a late duplicate.
                let restarted = restart_clear
                    || (fresh && seq < last)
                    || (seq <= 1 && seq < last)
                    || last.saturating_sub(seq) >= RESTART_WINDOW;
                if restarted {
                    self.cursor = Cursor::Live(seq);
                    self.track_incarnation(incarnation);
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
                        debug_assert_eq!(pending.expected, expected);
                        let missed = seq - expected;
                        let cleared = missed > GAP_CLEAR_THRESHOLD;
                        self.replay = None;
                        self.degraded = !(indexed && clears_cache);
                        self.cursor = Cursor::Live(seq);
                        self.track_incarnation(incarnation);
                        Admission::Unrecovered { missed, cleared }
                    }
                }
            }
        }
    }

    pub(crate) fn resync_to(&mut self, seq: u64, incarnation: u64) {
        self.cursor = Cursor::Live(seq);
        self.incarnation = incarnation;
        self.catch_up_incarnation = 0;
        self.replay = None;
        self.degraded = false;
        self.fresh = false;
    }

    pub(crate) fn mark_degraded(&mut self) {
        self.degraded = true;
    }

    pub(crate) fn reset_sequence(&mut self) {
        self.cursor = Cursor::Initial;
        self.replay = None;
        self.degraded = false;
        self.unsettled = false;
        self.catch_up_incarnation = 0;
    }

    pub(crate) fn reset(&mut self) {
        self.reset_sequence();
        self.incarnation = 0;
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/kv_events/event_monitor/recovery/tests.rs"]
mod tests;
