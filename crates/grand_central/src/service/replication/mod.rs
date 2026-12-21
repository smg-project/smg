//! The log of the store's replicated writes, which a standby follows to become the leader's twin;
//! who may serve it is the fence's judgment, never the log's.

#[cfg(test)]
#[path = "../../../tests/unit/service/replication/entries.rs"]
mod entries;
mod log;
#[cfg(test)]
#[path = "../../../tests/unit/service/replication/tests.rs"]
mod tests;

pub use log::{AdoptionGuard, Entry, Event, Log, LogPositionLost, NotLeading, ReadStamp};
