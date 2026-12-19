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
#[cfg(any(test, feature = "test-util"))]
use std::{
    hash::{BuildHasherDefault, DefaultHasher},
    sync::atomic::{AtomicBool, Ordering},
};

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
    /// The picker and plugins draw from the decision seed. Continue after the picker's draws
    /// to order the rows or run a full pass if none survive. Below [`engine::DRAW_FROM`] rows,
    /// a draw of two uses a copy to preserve the stream. Success after a rank miss writes
    /// back the advanced state. An engine pick uses the next value to seed ties in that engine.
    ///
    /// A pair plan seeds decode with the first value. After either side retries (e.g. on a
    /// host admission refusal or lost rank), the full pass masks the seed to avoid reusing draws.
    /// Stages use the derived seeds; the trace keeps the original request seed.
    ///
    /// When naming cuts a list at the profile's sample, holders and warming rows draw separately.
    /// If all holders of a full cap fail, a second read may draw from its own stream. It orders
    /// holders at one depth by one draw each from that seed XOR the holder's number or row.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// A registered filter or scorer should use `Draw::for_stage(facts.seed, self.name())`.
    /// Using [`Draw::new`] directly on that seed would repeat the picker's values and could
    /// couple the worker it picks to the stage's draws. Each call restarts the stream.
    ///
    /// [`engine::fingerprint`] never returns zero, so this mask always differs from the
    /// picker's zero mask. [`stages::StageRegistry`] keeps names unique. Only a 64-bit
    /// collision can share a stream with another name or mask. A stage may cache its
    /// name's fingerprint at build time and use `Draw::new(seed ^ fingerprint)`.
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

    /// A uniform index below `n` (`0` when `n` is `0`).
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        // For gateway pool sizes the modulo bias is below 2^-32, so no rejection is needed.
        (self.next_u64() % n as u64) as usize
    }

    /// Pass this state to [`Draw::new`] to resume after the last draw.
    pub(crate) const fn state(self) -> u64 {
        self.0
    }

    /// Skips `count` draws: the state `count` calls to [`Self::next_u64`] leave, without mixing
    /// their values. A stream that skips two draws next the third value of its seed.
    pub(crate) const fn skip(self, count: u64) -> Self {
        Self(
            self.0
                .wrapping_add(count.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        )
    }
}

#[cfg(any(test, feature = "test-util"))]
static SAME_SEEDS_EACH_RUN: AtomicBool = AtomicBool::new(false);

/// Starts the seeds of every thread that has drawn none from its ID alone, so two runs of one
/// program draw alike. A bench that compares two runs calls it first (`test-util`). A serving
/// process keeps the randomized start.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub fn same_seeds_each_run() {
    SAME_SEEDS_EACH_RUN.store(true, Ordering::Relaxed);
}

/// Requests on this thread get distinct seeds, including for a picker placing on its own.
/// A fixed seed would repeat a drawing policy's pick on an unchanged pool. The thread ID's
/// hash varies the starting point across threads, and its random keys across process runs.
pub(crate) fn fresh_seed() -> u64 {
    thread_local! {
        static NEXT: Cell<u64> = Cell::new(first_seed());
    }
    NEXT.with(|next| {
        let mut draw = Draw::new(next.get());
        let seed = draw.next_u64();
        next.set(draw.state());
        seed
    })
}

fn first_seed() -> u64 {
    let id = thread::current().id();
    #[cfg(any(test, feature = "test-util"))]
    if SAME_SEEDS_EACH_RUN.load(Ordering::Relaxed) {
        return BuildHasherDefault::<DefaultHasher>::default().hash_one(id);
    }
    RandomState::new().hash_one(id)
}

#[cfg(test)]
#[path = "../tests/unit/tests.rs"]
mod tests;
