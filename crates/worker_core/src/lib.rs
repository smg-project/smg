//! `smg-worker-core`: pure worker wire types, settings, and label primitives.
//!
//! Holds the data definitions shared across protocol, router, and worker crates without pulling
//! in the worker runtime, protobuf codegen, or engine connectors. `smg-worker` re-exports every
//! public module and symbol here at its original path.

/// Default model identifier used when no model is specified.
pub const UNKNOWN_MODEL_ID: &str = "unknown";

pub mod health;
pub mod identity;
pub mod inference_pool;
pub mod kv_events;
pub mod labels;
#[cfg(feature = "metrics")]
pub mod metrics;
pub mod metrics_labels;
pub mod model_card;
pub mod model_type;
pub mod models;
pub mod pd;
pub mod realtime;
#[doc(hidden)]
pub mod runtime_profile;
pub mod settings;
#[doc(hidden)]
pub mod value_bounds;
pub mod worker;
