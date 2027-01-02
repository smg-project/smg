/// The header facts of one batch, read by the cursor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchFacts {
    /// The publisher's sequence number: monotonic per rank, each rank its own counter.
    pub sequence: u64,
    /// Non-zero publisher incarnation from the batch, or `0` from a legacy servicer.
    pub publisher_incarnation: u64,
    pub clears: bool,
    pub snapshot: Option<SnapshotChunk>,
}

/// One chunk of a relay's in-band snapshot, stamped with a sequence the relay chose so live batches
/// continue after the last one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SnapshotChunk {
    /// The snapshot could not cover the engine's whole life: the rank's
    /// blocks are a partial set until the next resync.
    pub unknown_before: bool,
}

/// What the sink did with a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchOutcome {
    /// The cursor advanced; the batch was applied to the index where its rank is one
    /// the sink indexes for the id.
    Applied,
    /// A duplicate below the cursor, or a batch for an id the sink holds nothing for:
    /// not taken, and the cursor stays.
    Skipped,
    /// `expected` is the first sequence the rank is missing; not applied, the collector
    /// resubscribes from rank 0's cursor (servicers replay rank 0's publisher), which resends it.
    /// Only a rank's first gap; a second is applied as lost history ([`KvCursor::degraded`]).
    Gap { expected: u64, received: u64 },
}

/// Why a rank's cursor was reset or its blocks replaced, and the label the resync is counted under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResyncReason {
    OutOfRange,
    DataLoss,
    SnapshotAbandoned,
    PublisherRestart,
    GapCleared,
    Snapshot,
}

impl ResyncReason {
    /// The metric label of the reason.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OutOfRange => "out_of_range",
            Self::DataLoss => "data_loss",
            Self::SnapshotAbandoned => "snapshot_abandoned",
            Self::PublisherRestart => "publisher_restart",
            Self::GapCleared => "gap_cleared",
            Self::Snapshot => "snapshot",
        }
    }
}

/// One rank's cursor as a subscriber reads it before it (re)subscribes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvCursor {
    pub applied: u64,
    pub publisher_incarnation: u64,
    pub replay_pending: bool,
    pub degraded: bool,
}
