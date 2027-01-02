//! End-to-end cache-hit oracle, prefix-regret, snapshot parity, and fault-recovery suite
//! wired from `mock_worker` through `KvEventRelay` and `KvEventCollector` into `CacheAwarePolicy`.

mod fleet;
mod scenarios;
