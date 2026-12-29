#[cfg(feature = "runtime")]
use tokio::sync::watch;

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
    /// `0` asks for every block again; the sink's `cursor` is `None` until the next batch.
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

/// Watch returned by [`KvEventSink::take_resync`] for an in-place stream resync.
#[cfg(feature = "runtime")]
#[derive(Debug)]
pub struct ResyncWatch {
    /// Revision watch; must hold `applied` when nothing is pending (even with no receiver).
    /// Advancing past `applied` wakes the collector to reconnect; the next call must report
    /// `resynced`.
    pub changes: watch::Receiver<u64>,
    /// Latest resync revision already applied by the sink (a revision, not a sequence number).
    pub applied: u64,
    /// `true` when this call applied a pending resync and already reset cursors to `0`.
    pub resynced: bool,
}

/// Where KV event batches are admitted and applied.
pub trait KvEventSink: Send + Sync {
    /// The batch as the collector's wire crate defines it; a sink reads of it what its own index
    /// needs.
    type Batch: ?Sized;

    /// The sink's name for what one subscription feeds.
    type Id: Copy + Send + Sync + 'static;

    /// Run one batch of `rank` through its cursor and, when admitted, apply it to the worker's
    /// blocks.
    fn admit(
        &self,
        id: Self::Id,
        rank: u16,
        facts: BatchFacts,
        batch: &Self::Batch,
    ) -> BatchOutcome;

    /// A new stream connection was made for the worker: the first batch on it shows where the
    /// publisher stands.
    fn reconnected(&self, id: Self::Id);

    /// Reset the id's cursors for `reason`: its blocks go with them, and the next stream is taken
    /// from wherever it starts.
    fn resync(&self, id: Self::Id, rank: Option<u16>, reason: ResyncReason);

    /// Applies any pending in-place resync for `id` (the collector runs this on the blocking pool
    /// and reports no freed places) and returns a watch for future requests. When `resynced` is
    /// `true`, cursors must already be reset before returning; once `changes` advances past
    /// `applied`, the next call must report `resynced`. Default `None` opts out silently: wrapper
    /// sinks must forward this method to preserve late-join resyncs.
    #[cfg(feature = "runtime")]
    fn take_resync(&self, _id: Self::Id) -> Option<ResyncWatch> {
        None
    }

    /// The cursor of one rank, when the rank has been heard from.
    fn cursor(&self, id: Self::Id, rank: u16) -> Option<KvCursor>;

    /// A same-key successor is interned only after this returns.
    fn removed(&self, id: Self::Id);

    /// Like [`Self::removed`], returning freed index worker IDs. Default calls `removed` and
    /// returns `1`; override this rather than delegating `removed` to an inherited default.
    fn removed_count(&self, id: Self::Id) -> usize {
        self.removed(id);
        1
    }

    /// The block size of record for a model, once a stored block or a registration named it.
    fn block_size(&self, model: &str) -> Option<u32>;

    /// Name a model's block size at a registration: provisional until a stored block confirms it.
    fn set_block_size(&self, model: &str, size: u32);
}
