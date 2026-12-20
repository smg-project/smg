//! Metrics tests share one binary because the recorder is installed once per process (a second
//! install panics); a test reads series of its own or holds the `serial` key of a row it shares.

pub use smg_test_harness as common;

mod metrics;
