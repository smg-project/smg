#[cfg(feature = "controller")]
use std::any::Any;

#[cfg(feature = "controller")]
pub mod grpc;
#[cfg(any(feature = "wasm", feature = "controller"))]
pub mod shared;
#[cfg(feature = "wasm")]
pub mod wasm;
pub mod wit;

/// A kind this crate gains must be tried here; otherwise its plugin is shown by name alone, with no
/// digest and every count zero.
#[cfg(feature = "controller")]
pub(crate) fn shown(plugin: &(dyn Any + Send + Sync)) -> Option<shared::Shown> {
    #[cfg(feature = "wasm")]
    if let Some(plugin) = plugin.downcast_ref::<wasm::Plugin>() {
        return Some(plugin.shown());
    }
    plugin
        .downcast_ref::<grpc::Plugin>()
        .map(grpc::Plugin::shown)
}
