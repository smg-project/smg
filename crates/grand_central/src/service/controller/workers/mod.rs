//! The worker rows under the controller: the membership door, the watch of the
//! rows and of each pool's overload word, their wire form, the replica's worker
//! objects and discovery; a test build adds the cases of the cache-event
//! follow.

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
