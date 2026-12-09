//! User plugins: a policy a user supplies as a WebAssembly component or a gRPC
//! service, and what every plugin kind shares.

#[cfg(feature = "controller")]
use std::any::Any;

#[cfg(feature = "controller")]
pub mod grpc;
#[cfg(any(feature = "wasm", feature = "controller"))]
pub mod shared;
#[cfg(feature = "wasm")]
pub mod wasm;
pub mod wit;

/// What `plugin` shows an operator of itself ([`shared::Shown`]) where it
/// is a loaded plugin of one of this crate's kinds, and `None` of anything
/// else. A stage catalog keeps each plugin its host hands it behind
/// [`Any`], and the controller's snapshot asks here. The kinds are tried by
/// their types, so the trait a catalog takes a plugin by gains no method.
///
/// A plugin of a kind that is not tried here is told by its name alone,
/// with no digest and every count zero. A kind this crate gains is tried
/// here: the case that hands a controller a plugin of each kind fails
/// where one shows nothing.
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
