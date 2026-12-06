//! Prefill and decode on separate workers: the prepared-input capability an
//! encoder, a prefill or a decode reports and its pair rule (always built),
//! and, with `runtime`, what a worker says of its side of a pair.

#[cfg(feature = "runtime")]
pub mod pairing;
pub mod prepared_input;
