//! The engine calls `smg.policy.v1.PolicyPlugin`. Share one [`Runtime`] I/O thread per process.
//! Register the plugin from [`Plugin::load`] with [`crate::stages::StageRegistry::plugin`].
//! At apply, call [`Plugin::warm`] on each deciding thread for its `Decide` stream to the plugin.
//! An `init` failure at load fails apply. The validator rejects stages absent from the load ack
//! for the plugin's lifetime. A bound stage missing from a later ack falls back on that stream
//! with one warning per binding. The first settled `Decide` pins the plugin's version until the
//! last settled one ends. A conflicting ack ends its stream and reports both versions.
//!
//! Use one [`Binder`] per plugin per engine build. Each profile shares one [`PluginBinding`]
//! across that plugin's stages. Both sides can be in flight, one frame per side keyed by decision
//! ID on the stream. Send at decision open to overlap native work, except for pick-only requests
//! sent at pick time with combined scores. Only the first stage needing a reply waits, bounded by
//! the frame deadline and the thread's remaining decision budget shared across plugins and sides.
//! Read available replies even if late. Charge only the wait for a reply or stream break, but the
//! full frame sent for a miss. Fall back on a miss or a stream break during the wait ([`Stats`]).
//! Oversized replies end the stream undecoded. Valid declines keep it open and fall back per stage.
//!
//! Only the binder's first scorer or picker forwards [`GrpcPluginSpec::observes`] events.
//! They queue until the first `Decide` settles. Each subscribed plugin's single `Observe` stream
//! reopens with the last pinned version and restarts on version changes. The I/O thread numbers
//! events per load by send order plus the highest drop count carried so far. In-flight losses
//! leave a gap before the next call's first event. A full queue counts drops without blocking.
//! Events queued before a drop precede its gap. Later ones with old counts may fall on either side.
//! Only a call ending after at least a minute resets the warning per outage and error per panic
//! streak. Panics keep the queue and counts for retry after a pause. The hook logs each to stderr.

pub(crate) mod config;
mod plugin;
mod runtime;
mod unit;
pub(crate) mod view;

/// Alias matching the WebAssembly host's `PluginSpec`. Both gRPC names work for one release.
pub use config::GrpcPluginSpec as PluginSpec;
pub use config::{GrpcPluginSpec, Tls, Transport};
pub use plugin::{Binder, LoadError, Plugin, PluginBinding, Stats};
pub use runtime::Runtime;

use crate::plugins::shared;

pub type GrpcFilter = shared::PluginFilter<PluginBinding>;
pub type GrpcScorer = shared::PluginScorer<PluginBinding>;
pub type GrpcPicker = shared::PluginPicker<PluginBinding>;

/// Highest supported version. Version 2 can report the models a worker left. Version 1 cannot.
pub(crate) const PROTOCOL: u32 = 2;
/// A `Decide` hello offers this minimum through [`PROTOCOL`] while no `Decide` stream is settled,
/// and only the fixed version while a settled `Decide` stream remains.
pub(crate) const PROTOCOL_MIN: u32 = 1;
