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
