//! Metrics tests share one binary because the recorder is installed once per process (a second
//! install panics); each test reads series of its own.

pub use smg_test_harness as common;

mod metrics;
