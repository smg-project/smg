//! Grand Central: the engine (contract, framework, built-ins, plugin
//! hosts, schema, operator calls; no gateway dependency) and, in later steps
//! behind a controller feature, the store, ingestion, gRPC API and election.
//!
//! This step carries the engine of the design (`docs/design.md`):
//! one bounded view, one typed decision, one lifecycle, and a filter, score and
//! pick framework under one versioned spec. The same code decides inside a
//! gateway process or in the standalone controller this package's binary
//! becomes, and its types are the in-process form of the design's wire
//! contracts, field for field, so a plugin host needs no second definition.
//! Section by section:
//!
//! - 5.3 and 5.4, the view ([`engine`]): [`RequestFacts`], [`Candidate`] rows
//!   with their [`LoadRow`], the [`AffinityFacts`] column beside the rows,
//!   [`Constraints`] and [`PoolFacts`]. Built once per decision by the host
//!   into a reused buffer; no handle and no callback into the host, but for
//!   the hash ring a host may lend with a request. The values a report
//!   states under a name the document declares stand beside the rows too
//!   ([`load`]): a stage reads one by its [`SignalColumn`].
//! - 5.5, the decision ([`engine`]): an ordered [`Pick`] of up to
//!   [`MAX_TARGETS`] targets, a [`Shed`] with its reason and the stage that
//!   emptied the pool, or a [`Queue`] ticket (specified in v1; no built-in
//!   issues one yet). A decision books nothing by itself: the pick's
//!   lease is filed at the issue, which books the first target, and the
//!   host reports the lifecycle back. One issue books another target: a
//!   pair's decode asked for later and sent with no decode call is issued
//!   at its dispatch, on the target that dispatch took.
//! - 6, the lifecycle ([`tracking`]): the [`Lease`] a decision carries and the
//!   [`Lifecycle`] hooks a stateful stage learns from (issued, dispatched,
//!   completed, released, membership, signal).
//! - 3.5 and 5.6, the framework ([`engine`]): a [`Profile`] runs [`Filter`]s,
//!   weighted [`Scorer`]s and one [`Picker`]; a [`Plan`] sequences profiles for
//!   a request; the [`Engine`] resolves a request to its binding and decides.
//!   A scorer or picker allocates nothing per decision. The consistent-hash
//!   scorer owns its ring ([`policies::consistent_hashing`]), fed by the
//!   membership hooks. The sent-prefix predictor ([`tracking`]) keeps
//!   prefixes sent to a model's workers without cache events. A profile
//!   that reads sent prefixes can read and write that record at two kinds
//!   of decision: one whose column is filled, and under a hash index one
//!   that is named its rows. Under a tree index a decision that is named
//!   its rows reads and writes no record: a tree its host lends names it,
//!   or the index of cache events, or nobody.
//! - 3.5, the stages in code ([`stages`]): the [`StageRegistry`] of the stages
//!   a build knows by name, the stock build's and the ones a host registers. A
//!   document names either kind the same way, and the validator resolves every
//!   name once ([`PolicySpec::validate_in`]).
//! - 3, the schema ([`document`]): [`PolicySpec`] (`apiVersion: smg.policy/v1`,
//!   no `kind`), its validator and the [`Needs`] summary the host reads at
//!   apply, before any request exists. The spec names a request's key
//!   sources in `view.routing_key`, or leaves them to each binding's
//!   sessions rule. One function derives the key ([`document`]).
//!   A gateway's routing settings mean a document too, and
//!   [`document::RoutingSettings`] writes it.
//!
//! - 10.1, the store ingress ([`store`]): the entries through
//!   which the controller's store is fed (membership, health,
//!   leases), each the one-process
//!   [`store::MemoryStore`]'s own, and the contract tests over it. KV
//!   events are the worker host's: they feed the index its tables hold for
//!   each model (`worker_host::KvTables`), which a controller lends its
//!   engine.
//! - 10.1, the election ([`service::elector`]): one [`service::elector::Elector`] over a
//!   [`service::elector::LeaseBackend`] (the lease file and the in-process record
//!   here, the Kubernetes `Lease` next), terms that only grow, and the
//!   [`service::elector::Fence`] a shard thread reads before every decision it sends.
//! - 10.3, replication ([`service::replication`]): the log of the store's replicated
//!   writes (membership and status, a term's start), each at its
//!   position under its term, told by the store through
//!   [`store::Journal`]; the rejoin rule and the bounded read a standby or a watcher of
//!   the rows is served by, and the rows' cut at one position, taken off
//!   the worker objects (`worker_host::Objects::checkpoint`).
//!
//! - 12, the WebAssembly plugin host (the `plugins::wasm` module, behind the
//!   `wasm` feature): user policies as components of the committed `smg:policy`
//!   package, one kept instance per decider, every call under fuel,
//!   bound to a profile as the framework's own stages. What every plugin
//!   kind shares (the breaker, the counters, the stage adapters) is the
//!   `plugins::shared` module.
//! - Behind the `operator` feature, `document::operator::DocumentManager`
//!   applies a host's start document and serves its status, document and dry
//!   run.
//! - The engine ([`engine`]): an embedded host lends its worker lists to
//!   `engine::InProcess` and asks it on the caller's thread. The
//!   standalone controller asks the same engine on its deciders' threads.
//! - The handle ([`tracking`]): one decision held until its request ends.
//!   A host that holds a [`tracking::DecisionGuard`] says the target it took,
//!   the dispatch, and the completion or the release. The handle reports to the
//!   in-process door or, with the `follower` feature, over a link.
//! - Behind the `protocol` feature, the controller's protocol as code: the
//!   contract as generated (`service::proto`) and what its two sides write
//!   by hand over it (`service::protocol`). The `controller` and `follower`
//!   features each turn it on.
//! - Behind the `controller` feature, the standalone controller
//!   (`controller`): the listeners with their credentialed scopes, the
//!   health service on each, the admin endpoints, readiness, the drain and
//!   the load monitor's task. The feature turns on `in-process`, the
//!   engine over worker objects, and `worker-host`, so every controller
//!   keeps its worker objects, probes them and reads cache events.
//! - Behind the `follower` feature, the gateway's side of the controller's
//!   protocol (`client`). `service::client::apply_pushes` has each policy
//!   document a controller pushes put in force on the host's own engine.
//!   The reference client (`service::client::Client`) asks
//!   one request at a time, reports its lifecycle and watches workers'
//!   rows, with a blocking form. A host's requests share `service::client::Link`
//!   for concurrent asks on one decide stream and reports on one session.
//!   The feature builds no part of the controller: a host that follows a
//!   controller and starts none names it alone. `client` turns on
//!   `follower` and `controller` together.
//! - Behind the same feature, a host's one call for a request under a
//!   controller (`engine::InProcess::place_asked`, then
//!   `engine::Asked::place`): a single request, a pair or an encode
//!   request asked over the host's link and placed on the host's own
//!   worker objects, and decided by the host's own engine where the
//!   controller gives no answer, for a cause the host reads
//!   (`engine::Asked::unavailable`). A pair's decode asked again behind its
//!   prefill stands in the same two halves
//!   (`tracking::Placement::decode_asked`, then `decode_placed`).
//! - Behind the same feature, the watcher (`watcher`): a gateway's copy of
//!   the controller's workers. It takes the watch's events in their order
//!   into a [`store::MemoryStore`] of its own, through the holder of the
//!   gateway's worker objects as a standby's applier writes a followed
//!   row, and names the place a watch opened again goes on from.
//! - Behind the same feature, the link keeper
//!   (`service::worker_follower::LinkKeeper`): the task of a gateway under
//!   a controller. It keeps the gateway's one link dialed, waits and dials
//!   it again in place after a session's end, and goes to the leader a
//!   replica names. On the link's channel it keeps the watcher's watch
//!   open, under one session of the gateway's name. It hands the gateway
//!   the cell its requests ask the controller through, and empties it
//!   where it stops (`LinkKeeper::under_controller`).
//!   `service::worker_follower::WorkerFollower` is that keeper under its
//!   older name, with the link kept to itself.
//! - Behind the `worker-host` feature, a replica's worker objects
//!   (`worker_host`): one object of the worker crate for every row of the
//!   membership store, in a registry the host hands in, built, replaced and
//!   dropped as the rows come, change and go. A controller built with it
//!   writes each row through their holder, on a leader and on a standby
//!   alike. It hands each object a gRPC connector: an object connects to
//!   its engine at its first use.
//! - Behind the `in-process` feature, the engine in a gateway's own process
//!   (`engine::InProcess`): it gives the gateway's own placement its pick
//!   over the gateway's worker objects, read in place. It keeps no worker
//!   list, no health and no count of requests in flight, and names nothing
//!   of the store.
//! - Behind the `discovery` feature, worker discovery under the controller:
//!   the binary takes the discovery flags, and the replica that leads runs
//!   the selected provider over the replica's worker objects. A pass asks
//!   the job queue the host was handed, and defers what it found while none
//!   stands.
//!
//! The in-process view carries two host instants (the decision's clock and a
//! report's sample instant); the wire carries durations only.
//!
//! Every public item has one import path. A folder lists the public items of
//! its files, so an item is at its folder: `engine::WorkerId`,
//! `store::MemoryStore`. A module that is a named thing keeps its name in the
//! path: a policy (`policies::least_load::LeastLoad`), a plugin kind
//! (`plugins::wasm::Plugin`), a part of the service
//! (`service::controller::Config`). So does a file whose names read only
//! with its own: `store::pairing::key`.
//! Three constants of the protocol have a second path: `service::protocol`
//! is their home, and `service::controller` names them where they stood.
//! Four names have a newer path beside the one they had: `spec` for
//! `document`, `plugins::grpc::PluginSpec` for `GrpcPluginSpec`,
//! `service::link_keeper` for `service::worker_follower`, and
//! `LinkKeeperSettings` for `WorkerFollowerSettings` in it. The older path
//! of each stays readable for one release.
//!
//! [`RequestFacts`]: engine::RequestFacts
//! [`Candidate`]: engine::Candidate
//! [`LoadRow`]: engine::LoadRow
//! [`AffinityFacts`]: engine::AffinityFacts
//! [`Constraints`]: engine::Constraints
//! [`PoolFacts`]: engine::PoolFacts
//! [`SignalColumn`]: load::SignalColumn
//! [`Pick`]: engine::Pick
//! [`MAX_TARGETS`]: engine::MAX_TARGETS
//! [`Shed`]: engine::Shed
//! [`Queue`]: engine::Queue
//! [`Lease`]: tracking::Lease
//! [`Lifecycle`]: stages::Lifecycle
//! [`Profile`]: engine::Profile
//! [`Filter`]: engine::Filter
//! [`Scorer`]: engine::Scorer
//! [`Picker`]: engine::Picker
//! [`Plan`]: engine::Plan
//! [`Engine`]: engine::Engine
//! [`StageRegistry`]: stages::StageRegistry
//! [`PolicySpec::validate_in`]: document::PolicySpec::validate_in
//! [`PolicySpec`]: document::PolicySpec
//! [`Needs`]: document::Needs
//!

// Every public enum and record written in this crate is marked
// non-exhaustive, or says why it is not: at its declaration where it stays
// closed, and where it waits at its module's head or at its own
// declaration. These two lints hold that under each feature set the crate
// is linted with. Inside a module that says so at its head they are quiet,
// so a mark there is held by review.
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

/// The policy spec's module under the word the pages use for it. `spec` and
/// `document` are one module: the older path stays readable for one release.
pub use self::document as spec;

/// SplitMix64 over a decision's seed: the only randomness a stage gets, so a
/// decision replays from its trace.
///
/// The streams a decision opens are listed here, so that a new site derives
/// one that none of them reads:
///
/// - the seed's own stream: the profile's picker, and a plugin's draws. A
///   picker that draws first reads it too, and whatever follows that draw
///   (the order of the rows drawn, or the whole pass behind a draw that kept
///   nobody) reads it past those values. A pick of two drawn over fewer
///   than sixteen rows reads a copy: what follows it reads the stream as it
///   came, as the whole pass does whose pick of the seed that draw hands
///   out;
/// - the seed under a mask made of a stage's name ([`Draw::for_stage`]): the
///   draws of a filter or a scorer that opens it, the call for one its host
///   registers;
/// - one value of the seed's stream, read behind the draw of a picker whose
///   unit is the engine: the seed of the stream that draws between equal
///   rows of the engine taken;
/// - the seed under the `warmup-slice` scorer's mask: that scorer's draws;
/// - the seed under the `prefix-affinity` scorer's mask and a worker's id:
///   one value a holder, where that scorer draws among the holders under a
///   temperature;
/// - the seed under the alternates' mask: the order of equal counts among
///   the workers the count-first picker passed over;
/// - the first value of the seed's stream: the seed a pair plan hands its
///   decode side, whose stages derive their streams from it as above;
/// - the seed under the three naming masks: where a decision's rows are
///   named and a list is cut at the profile's sample, the holders' draw and
///   the warming rows' draw. And where the pass refuses every holder of a
///   full cap, the draw of the naming's second read: of the stream itself,
///   and of the stream of the seed under each holder's number or row, one
///   value each, for the order one depth's holders are asked in;
/// - the seed under the canary's mask: whether a binding's canary decides
///   a request that carries no session key;
/// - the seed under the refused draw's mask: the seed a pair's whole pass
///   decides under behind a draw of the pair that its host's admission
///   refused, whose stages derive their streams from it as above. The
///   refused draw read the seed's own stream, and that whole pass reads
///   none of its values again. Its trace keeps the request's seed, from
///   which the whole decision replays.
#[derive(Clone, Copy, Debug)]
pub struct Draw(u64);

impl Draw {
    /// A draw sequence from a decision's seed.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// A stage's own stream of the seed it is handed: the seed under a mask
    /// made of `stage`, the name the stage answers by. It is the call for a
    /// filter or a scorer its host registers, where that stage draws:
    /// `Draw::for_stage(facts.seed, self.name())`. The stream of
    /// [`Draw::new`] of the seed is the one the profile's picker reads: a
    /// stage that drew from it would read the picker's values, one for one,
    /// and where the picker draws, the worker it takes would follow what
    /// the stage drew.
    ///
    /// The mask is the fingerprint of the name's bytes
    /// ([`engine::fingerprint`]), which is never zero, so the stream is
    /// never the seed's own. Two names of two fingerprints open two
    /// streams, and a catalog of stages holds a name once
    /// ([`stages::StageRegistry`]). The stream is another of those listed
    /// on [`Draw`] only where two 64-bit values meet.
    ///
    /// The stream is that of
    /// `Draw::new(seed ^ fingerprint(stage.as_bytes()))`: a stage may keep
    /// its name's fingerprint from its build and open its stream with one
    /// exclusive-or at each call. Every call opens the stream at its start:
    /// under one seed and one name it draws the same values every time.
    #[must_use]
    pub fn for_stage(seed: u64, stage: &str) -> Self {
        Self(seed ^ engine::fingerprint(stage.as_bytes()))
    }

    /// The next 64 bits.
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
        // Rejection-free: the bias of a modulo over 64 bits is below 2^-32
        // for any pool a gateway holds.
        (self.next_u64() % n as u64) as usize
    }

    /// The stream's state: [`Draw::new`] of it continues the stream past
    /// the values read.
    pub(crate) const fn state(self) -> u64 {
        self.0
    }
}

/// A seed no other request of this thread was given: the one randomness a
/// stage gets ([`engine::RequestFacts::seed`]), and what a picker
/// that places by itself draws from. Under a constant seed a policy that
/// draws picks the same worker of an unchanged pool every time.
///
/// Each thread walks a draw sequence of its own ([`Draw`]). Its start is
/// the standard library's process-random hash of the thread's id, so two
/// threads and two runs of a process start apart.
pub(crate) fn fresh_seed() -> u64 {
    thread_local! {
        static NEXT: Cell<u64> = Cell::new(RandomState::new().hash_one(thread::current().id()));
    }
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
