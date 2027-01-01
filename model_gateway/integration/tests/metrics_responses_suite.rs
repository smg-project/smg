//! Metrics and Responses tests share one binary because the Prometheus recorder is installed once
//! per process (a second install panics); tests share `metrics::recorder()`.

pub use smg_test_harness as common;
use smg_test_harness::scripted_worker;

mod metrics;
mod responses;
