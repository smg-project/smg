//! The WebAssembly plugin host: user policies as `smg:policy` components, run as framework stages.
//!
//! A module exports the record world (`smg:policy/policy`) or the packed world
//! (`smg:policy/policy-packed`, the view as the bytes of the WIT's layout table); the host reads
//! which from its exports and accepts `smg:policy@1.x` from [`Abi::FLOOR_MINOR`] up to
//! [`Abi::SUPPORTED_MINOR`] (a spec may pin the version). `examples/wasm/wasm-guest-policy` is a
//! record-world module to copy; `tests/wasm_example.rs` loads what its build line builds. A spec
//! names a loaded plugin ([`StageRegistry::plugin`](crate::stages::StageRegistry::plugin)).
//!
//! A [`Plugin`] keeps one instance per decider (a thread that decides, or a host's named
//! [`DecisionSlot`](crate::engine::decision_slot::DecisionSlot), whose instance is brought to the
//! thread acting as it), made at apply ([`Plugin::warm`]) or, counted, at its first decision. Each
//! profile that binds the plugin holds one [`PluginBinding`] from its build's [`Binder`], opened
//! once per decision (once per side of a pair). `observe` hears the kinds the row lists
//! ([`PluginSpec::observes`]), each call under a frame of its own outside every decision's budget.
//!
//! Every call runs under fuel: the plugin's frame budget clamped to the decision's remainder, one
//! per thread per decision and shared by every plugin and side over the same
//! [`OpenDecisions`](crate::plugins::shared::OpenDecisions). Its bound on the clock, what the
//! decision has left at most the frame, counts its thread's CPU time from a reading
//! (`plugin/clock.rs`), or wall time for an `init` and on a host with no thread clock. A call draws the remainder by the larger of its fuel time and its wall time.
//! The breaker counts one failure a decision at most (`plugins/shared/breaker.rs`): later opens of
//! that decision, and every stage while the breaker is open, fall back without a call
//! ([`Failure`](crate::plugins::shared::Failure)).
//!
//! # Invariants
//! - A guest has no WASI: a component importing a `wasi:` interface, or anything but the package's
//!   `host` and `types`, is refused at load.
//! - Time off the CPU is the host's: a guest of these worlds cannot wait, its imports returning
//!   when the host's code does. One that can (remote; a blocking import) is on the wall clock.
//! - The thread clock is the kernel's account: where it counts no stolen time, the time a VM's
//!   host takes the processor reads as the thread's own, and a call so held is the plugin's.
//! - A `decline` falls back and keeps the instance. A trap, a run-out under the plugin's own bound
//!   or an invalid answer falls back, drops the instance and counts on the breaker.
//! - A run-out the decision's remainder caused, short of the plugin's own bound, drops the instance
//!   and leaves the breaker untouched ([`Stats::budget_spent`]).

mod bindings;
pub(crate) mod config;
mod plugin;
mod view;

pub use config::{Abi, LogLimit, PluginSpec};
pub use plugin::{Binder, LoadError, Plugin, PluginBinding, Runtime, Stats, World};

use crate::plugins::shared;

/// The plugin's `filter` stage: the adapter every plugin kind shares, over
/// this kind's [`PluginBinding`].
pub type WasmFilter = shared::PluginFilter<PluginBinding>;
/// The plugin's `score` stage, over [`PluginBinding`].
pub type WasmScorer = shared::PluginScorer<PluginBinding>;
/// The plugin's `pick` stage, over [`PluginBinding`].
pub type WasmPicker = shared::PluginPicker<PluginBinding>;
