//! The WebAssembly plugin host: user policies as `smg:policy` components, run as framework stages.

mod bindings;
pub(crate) mod config;
mod plugin;
mod view;

pub use config::{Abi, LogLimit, PluginSpec};
pub use plugin::{Binder, LoadError, Plugin, PluginBinding, Runtime, Stats, World};

use crate::plugins::shared;

/// The plugin's `filter` stage: the shared adapter over [`PluginBinding`].
pub type WasmFilter = shared::PluginFilter<PluginBinding>;
pub type WasmScorer = shared::PluginScorer<PluginBinding>;
pub type WasmPicker = shared::PluginPicker<PluginBinding>;
