/// The lead a host's adapters write under.
pub trait Lead: Send + Sync + 'static {
    /// The term this replica leads under; `None` while it follows.
    /// Called under a worker object's mutation lock and the store's locks: it must not block or
    /// take a lock held while the registry or store is written.
    fn term(&self) -> Option<u64>;
}

/// The lead of a host with no election: it leads from its start, under one term, and never changes.
#[derive(Clone, Copy, Debug, Default)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct SoleLead;

impl SoleLead {
    /// The one term a host with no election leads under.
    pub const TERM: u64 = 0;
}

impl Lead for SoleLead {
    fn term(&self) -> Option<u64> {
        Some(Self::TERM)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/lead/tests.rs"]
mod tests;
