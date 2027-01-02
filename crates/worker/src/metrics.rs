#[cfg(feature = "runtime")]
pub mod series;
#[cfg(feature = "runtime")]
pub mod writers;

#[cfg(test)]
pub(crate) use smg_worker_core::metrics::labels_full;
#[cfg(feature = "runtime")]
pub(crate) use smg_worker_core::metrics::MAX_LABEL_BYTES;
#[doc(inline)]
pub use smg_worker_core::metrics::{handles, intern_model_label, BoundedLabels};
