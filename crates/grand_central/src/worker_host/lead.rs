pub trait Lead: Send + Sync + 'static {
    /// Called under a worker object's mutation lock and the store's locks: it must not block or
    /// take a lock held while the registry or store is written.
    fn term(&self) -> Option<u64>;
}

#[derive(Clone, Copy, Debug, Default)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct SoleLead;

impl SoleLead {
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
