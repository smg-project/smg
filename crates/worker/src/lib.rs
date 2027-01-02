//! The worker's wire types: what a worker is on the gateway's admin API and in its registry, the
//! model card a worker serves, and the entry a card becomes in a model listing.

#[cfg(feature = "runtime")]
pub(crate) use smg_worker_core::runtime_profile;
#[doc(inline)]
pub use smg_worker_core::{
    metrics_labels, model_card, model_type, models, realtime, UNKNOWN_MODEL_ID,
};

#[cfg(feature = "runtime")]
pub mod connection;
pub mod health;
pub mod identity;
pub mod inference_pool;
#[cfg(feature = "runtime")]
pub mod jobs;
pub mod kv_events;
pub mod labels;
#[cfg(feature = "runtime")]
pub mod load;
#[cfg(feature = "proto")]
mod load_record;
#[cfg(feature = "metrics")]
pub mod metrics;
pub mod pd;
#[cfg(feature = "runtime")]
pub mod periodic_task;
#[cfg(feature = "runtime")]
pub mod registry;
#[cfg(feature = "runtime")]
pub mod runtime;
pub mod settings;
#[cfg(feature = "runtime")]
pub(crate) mod sync_barrier;
#[cfg(all(feature = "runtime", any(test, feature = "test-util")))]
pub mod test_support;
mod value_bounds;
pub mod worker;
#[cfg(feature = "workflow")]
pub mod workflow;

/// The messages every engine's gRPC service shares (`proto/common.proto`, package
/// `smg.grpc.common`).
#[cfg(feature = "proto")]
pub mod common_proto {
    #![allow(
        clippy::all,
        clippy::absolute_paths,
        clippy::trivially_copy_pass_by_ref,
        unused_qualifications
    )]
    include!(concat!(env!("OUT_DIR"), "/smg.grpc.common.rs"));
}

// The README's Rust blocks, run as doc tests. Its host blocks name the
// runtime, so the page is read where the runtime is built.
#[cfg(all(doctest, feature = "runtime"))]
#[doc = include_str!("../README.md")]
mod readme {}
