#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchFacts {
    /// The publisher's sequence number: monotonic per rank, each rank its own counter.
    pub sequence: u64,
    pub clears: bool,
    pub snapshot: Option<SnapshotChunk>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SnapshotChunk {
    /// The snapshot could not cover the engine's whole life: the rank's
    /// blocks are a partial set until the next resync.
    pub unknown_before: bool,
}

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
    Gap { expected: u64, received: u64 },
}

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvCursor {
    pub applied: u64,
    pub replay_pending: bool,
    pub degraded: bool,
}

pub trait KvEventSink: Send + Sync {
    type Batch: ?Sized;

    type Id: Copy + Send + Sync + 'static;

    fn admit(
        &self,
        id: Self::Id,
        rank: u16,
        facts: BatchFacts,
        batch: &Self::Batch,
    ) -> BatchOutcome;

    fn reconnected(&self, id: Self::Id);

    fn resync(&self, id: Self::Id, rank: Option<u16>, reason: ResyncReason);

    fn cursor(&self, id: Self::Id, rank: u16) -> Option<KvCursor>;

    /// A same-key successor is interned only after this returns.
    fn removed(&self, id: Self::Id);

    fn block_size(&self, model: &str) -> Option<u32>;

    fn set_block_size(&self, model: &str, size: u32);
}
