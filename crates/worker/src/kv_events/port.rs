//! The port between the KV event collector and the index it feeds: the
//! seven calls of a sink and the facts that cross them. The collector (one
//! subscription task a worker) reads a stream and says what it read; the
//! sink keeps the admission cursor of each rank and applies what the cursor
//! admits. Neither names the other's types: the batch and the id are the
//! sink's own.

/// The header facts of one batch, read by the cursor. The batch itself (the
/// servicer's message) rides beside them as the sink's own `Batch` type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchFacts {
    /// The publisher's sequence number: monotonic per rank, each rank its own counter.
    pub sequence: u64,
    /// The batch carries the engine's own cache clear, wherever among the events. A collector
    /// sets it when a clear is among what it decoded; a sink empties the rank there.
    pub clears: bool,
    /// The batch is one chunk of a relay's state snapshot, not a batch the
    /// publisher sent.
    pub snapshot: Option<SnapshotChunk>,
}

/// One chunk of a relay's in-band snapshot, stamped with a sequence the
/// relay chose so live batches continue after the last one. The collector
/// counts a stream's chunks, so a chunk's place in the count is no fact of
/// the port: see [`ResyncReason::Snapshot`].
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
    /// A gap with no replay asked yet; `expected` is the first sequence the batch's own
    /// rank is missing. Not applied: the collector subscribes again from rank 0's cursor
    /// (servicers replay rank 0's publisher), which resends it. A second gap on the rank
    /// is applied as lost history ([`KvCursor::degraded`]).
    Gap { expected: u64, received: u64 },
}

/// Why a rank's cursor was reset or its blocks replaced, and the label the
/// resync is counted under. This crate's collector says four: `OutOfRange`
/// and `DataLoss` (the server's status codes), `Snapshot` and
/// `SnapshotAbandoned`. A host's sink may find `PublisherRestart` and
/// `GapCleared` with its cursor, and count a `Snapshot` where it clears for one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResyncReason {
    /// The server's history no longer reaches the cursor.
    OutOfRange,
    /// The server lost batches it cannot name.
    DataLoss,
    /// The stream ended or sent a malformed chunk before finishing a snapshot.
    SnapshotAbandoned,
    /// A sequence far below the cursor, or a clear below it: the publisher
    /// started over and its cache is empty.
    PublisherRestart,
    /// A gap the server could not replay, too large to keep the state.
    GapCleared,
    /// A relay served a state snapshot in place of history: its live set replaces the
    /// blocks of every rank of the engine. The collector says it once, before the
    /// admit of the first chunk.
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
    /// The last sequence applied, `0` for none: servers resume strictly
    /// after it.
    pub applied: u64,
    /// A replay was asked for and its batches have not arrived.
    pub replay_pending: bool,
    /// A gap could not be recovered: the rank's blocks are a partial set
    /// until a resync.
    pub degraded: bool,
}

/// Where KV event batches are admitted and applied.
///
/// The cursor rules, per `(worker, rank)`: the first batch sets the cursor
/// wherever it is; a contiguous batch applies; a batch at or below the cursor
/// is a duplicate and is skipped, unless it carries a clear (what it leaves
/// owes nothing to earlier batches), sits a restart window (1,024) or more
/// below, is a counter at its start, or is the first batch of a fresh
/// connection below the cursor, which read as a restarted publisher: the
/// rank's blocks are cleared and the batch applied; a batch past the cursor is
/// a gap answered once by a replay request from the expected sequence; a
/// second gap is lost history, applied with the rank marked degraded (its
/// state kept under 1,024 missed batches, cleared past). A snapshot chunk is
/// applied outside these rules and moves the cursor to its stamp.
///
/// `id` names the sink's unit: the host hands the collector the id with the
/// worker at its subscription, and the collector gives it back on every call.
/// The collector reports to the id what is a stream's: a new connection, a
/// snapshot's start and a snapshot the stream did not finish.
pub trait KvEventSink: Send + Sync {
    /// The batch as the collector's wire crate defines it; a sink reads of
    /// it what its own index needs.
    type Batch: ?Sized;

    /// The sink's name for what one subscription feeds.
    type Id: Copy + Send + Sync + 'static;

    /// Run one batch of `rank` through its cursor and, when admitted, apply
    /// it to the worker's blocks. A load-only batch carries no events and is
    /// not admitted: its record goes to the load sink.
    fn admit(
        &self,
        id: Self::Id,
        rank: u16,
        facts: BatchFacts,
        batch: &Self::Batch,
    ) -> BatchOutcome;

    /// A new stream connection was made for the worker: the first batch on
    /// it shows where the publisher stands.
    fn reconnected(&self, id: Self::Id);

    /// Reset the id's cursors for `reason`: its blocks go with them, and the
    /// next stream is taken from wherever it starts. A `rank` the id does
    /// not stand for resets nothing; `None` asks no check. A sink times a
    /// snapshot's two ends: its start may clear in the first chunk's own
    /// batch, and an abandoned one may keep its blocks for the next snapshot
    /// to replace.
    fn resync(&self, id: Self::Id, rank: Option<u16>, reason: ResyncReason);

    /// The cursor of one rank, when the rank has been heard from.
    fn cursor(&self, id: Self::Id, rank: u16) -> Option<KvCursor>;

    /// The worker left: its blocks out of the index, its cursors gone. A
    /// same-key successor is interned only after this returns.
    fn removed(&self, id: Self::Id);

    /// The block size of record for a model, once a stored block or a
    /// registration named it.
    fn block_size(&self, model: &str) -> Option<u32>;

    /// Name a model's block size at a registration: provisional until a
    /// stored block confirms it.
    fn set_block_size(&self, model: &str, size: u32);
}
