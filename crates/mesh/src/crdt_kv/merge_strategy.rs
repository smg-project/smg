/// Merge strategy for CRDT namespaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeStrategy {
    LastWriterWins,
    /// The put payload must be exactly 16 bytes (u64 BE epoch, i64 BE count); stored and replicated
    /// values are normalized to a larger `RateLimitShard` form.
    EpochMaxWins,
}
