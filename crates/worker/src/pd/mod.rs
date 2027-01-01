//! Prefill and decode on separate workers: prepared-input capability, the encode handoff, and, with
//! `runtime`, a worker's side of a pair.

#[doc(inline)]
pub use smg_worker_types::pd::encode;
#[cfg(feature = "runtime")]
pub mod pairing;
pub mod prepared_input;
