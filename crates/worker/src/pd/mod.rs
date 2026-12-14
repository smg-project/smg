//! Prefill and decode on separate workers: the prepared-input capability an
//! encoder, a prefill or a decode reports and its pair rule, a worker's end
//! of the encode handoff (both always built), and, with `runtime`, what a
//! worker says of its side of a pair.

pub mod encode;
#[cfg(feature = "runtime")]
pub mod pairing;
pub mod prepared_input;
