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
    replay: Option<PendingReplay>,
    degraded: bool,
    fresh: bool,
    /// The rank placed blocks in its worker's index since that index was last empty.
    holds: bool,
}

impl RankState {
    #[cfg(test)]
    pub(crate) fn cursor(&self) -> Cursor {
        self.cursor
    }

    pub(crate) fn incarnation(&self) -> u64 {
        self.incarnation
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

    pub(crate) fn note_stored(&mut self) {
        self.holds = true;
    }

    pub(crate) fn clear_holds(&mut self) {
        self.holds = false;
    }

    /// The index this rank stores into was emptied. Unless the rank's `own` batch did it, a rank
    /// that held blocks there is now degraded.
    pub(crate) fn index_emptied(&mut self, own: bool) {
        if std::mem::take(&mut self.holds) && !own {
            self.degraded = true;
        }
    }

    /// Starts the rank over after a sibling's large gap emptied the index. Keeps `incarnation` so
    /// a later restart still fires, and marks a `counted` rank degraded if it held blocks, had a
    /// pending replay, or was already degraded.
    pub(crate) fn reset_after_sibling_gap(&mut self, counted: bool) {
        let degraded = counted && (self.holds || self.degraded || self.replay.is_some());
        self.reset_sequence();
        self.holds = false;
        self.degraded = degraded;
    }

    pub(crate) fn clear_pending_replay(&mut self) {
        self.replay = None;
        self.degraded = false;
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

    /// What to do with the batch numbered `seq`. `restart_clear`: it has an unowned clear, so at
    /// or below the cursor it is a restart. `clears_cache`: it has a clear the index applies (any
    /// owner but `kvcr`). `indexed`: the worker's index takes the batch; no other lifts `degraded`.
    pub(crate) fn admit_with(
        &mut self,
        seq: u64,
        restart_clear: bool,
        clears_cache: bool,
        indexed: bool,
        incarnation: u64,
    ) -> Admission {
        let fresh = std::mem::replace(&mut self.fresh, false);
        if incarnation != 0 && self.incarnation != 0 && incarnation != self.incarnation {
            let degraded = self.degraded && !indexed;
            self.resync_to(seq, incarnation);
            self.degraded = degraded;
            return Admission::Restart;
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
            Cursor::Live(last) if seq == last + 1 => {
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
                    || seq + RESTART_WINDOW <= last;
                if restarted {
                    self.cursor = Cursor::Live(seq);
                    self.track_incarnation(incarnation);
                    self.replay = None;
                    if indexed {
                        self.degraded = false;
                    }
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
    }

    pub(crate) fn reset(&mut self) {
        self.cursor = Cursor::Initial;
        self.incarnation = 0;
        self.replay = None;
        self.degraded = false;
        self.holds = false;
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/policies/kv_index/event_monitor/recovery/tests.rs"]
mod tests;
