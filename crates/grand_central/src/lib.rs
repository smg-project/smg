//! Grand Central's routing [`engine`] runs on the gateway's calling thread or the controller's
//! decider threads. It has no gateway dependency. Its types mirror the wire contracts.
//!
//! - The host builds one bounded view per decision in a reused buffer. The view has no host
//!   handles or callbacks except an optional borrowed hash ring. The decision and sample
//!   clocks stay local. Only durations cross the wire for those clocks.
//! - Validation resolves built-in and registered stage names once per [`spec`]
//!   (`apiVersion: smg.policy/v1`, no `kind`). Read [`document::Needs`] at apply time.
//!   Without `view.routing_key`, use the binding's sessions headers or no key if it has no rule.
//! - Scorers and pickers allocate nothing per decision. A decision alone books nothing; issuing
//!   a pick files its lease and books the first target. A deferred pair decode sent without a
//!   decode call is issued at dispatch on the target actually taken. With a
//!   [`tracking::DecisionGuard`], report the target, dispatch and completion or release.
//! - The [`store`] takes membership, health and leases. The controller lends the engine
//!   per-model KV event indexes. [`service::replication`] logs replicated writes in store order.
//!   Terms only increase. Shards check [`service::elector::Fence`] before sending each decision.
//!
//! `controller` enables the gRPC server and `follower` the gateway side alone. Both enable
//! `protocol`, `worker-host` and `in-process`. `client` enables both sides. A follower can call
//! `InProcess::place_asked` then `Asked::place`. See `Asked::unavailable` for missing answers.
//!
//! Public items normally have one import path. `service::controller` also exports three protocol
//! constants. For one release the old paths still work alongside `spec` for `document`,
//! `plugins::grpc::PluginSpec` for `GrpcPluginSpec`, `service::link_keeper` for `worker_follower`
//! and `LinkKeeperSettings` for `WorkerFollowerSettings` in that module.

// Mark public enums and structs non-exhaustive. Explain closed types at their declarations
// and pending exceptions there or at the module head. Check by hand where lints are silent.
#![warn(clippy::exhaustive_enums, clippy::exhaustive_structs)]

use std::{cell::Cell, collections::hash_map::RandomState, hash::BuildHasher, thread};

#[cfg(feature = "controller")]
mod address;
pub mod document;
pub mod engine;
pub mod load;
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod mirrored;
mod names;
pub mod plugins;
pub mod policies;
pub mod service;
pub mod stages;
pub mod store;
pub mod tracking;
#[cfg(feature = "worker-host")]
pub mod worker_host;

pub use self::document as spec;

/// SplitMix64 is a stage's only randomness, so the trace seed replays the decision.
/// Give each new draw site a distinct stream: [`Draw::new`] is the picker's,
/// [`Draw::for_stage`] a registered filter's or scorer's.
/// - `warmup-slice` has its own mask. When `prefix-affinity` draws among holders under
///   temperature, it mixes each worker ID into its masked seed for one draw per holder.
/// - `count-first` uses the warming-row mask to order alternates with equal counts.
/// - A canary share masks the session key's fingerprint or, without a key, the request seed.
/// - Naming uses separate masks for holders, warming rows and the second read.
#[derive(Clone, Copy, Debug)]
pub struct Draw(u64);

impl Draw {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Using [`Draw::new`] directly on the decision seed would repeat the picker's values and could
    /// couple the worker it picks to the stage's draws.
    #[must_use]
    pub fn for_stage(seed: u64, stage: &str) -> Self {
        Self(seed ^ engine::fingerprint(stage.as_bytes()))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        // For gateway pool sizes the modulo bias is below 2^-32, so no rejection is needed.
        (self.next_u64() % n as u64) as usize
    }

    pub(crate) const fn state(self) -> u64 {
        self.0
    }

    pub(crate) const fn skip(self, count: u64) -> Self {
        Self(
            self.0
                .wrapping_add(count.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        )
    }
}

thread_local! {
    static NEXT: Cell<u64> = Cell::new(RandomState::new().hash_one(thread::current().id()));
}

/// Call on each thread that places, before its first decision; any other thread starts at random.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub fn same_seeds_each_run(stream: u64) {
    NEXT.with(|next| next.set(Draw::new(stream).next_u64()));
}

pub(crate) fn fresh_seed() -> u64 {
    NEXT.with(|next| {
        let mut draw = Draw::new(next.get());
        let seed = draw.next_u64();
        next.set(draw.state());
        seed
    })
}

#[cfg(test)]
#[path = "../tests/unit/tests.rs"]
mod tests;
