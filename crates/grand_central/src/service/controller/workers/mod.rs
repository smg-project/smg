#[cfg(feature = "discovery")]
pub(super) mod discovery;
#[cfg(test)]
#[path = "../../../../tests/unit/service/controller/workers/kv_feed/mod.rs"]
mod kv_feed;
pub(super) mod membership;
pub(super) mod watch_regime;
pub(super) mod watch_workers;
pub(super) mod worker_objects;
pub(crate) mod worker_wire;
