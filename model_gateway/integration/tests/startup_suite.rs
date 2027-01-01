//! Process-launch startup integration tests.

pub use smg_test_harness as common;
#[path = "common/gateway_launch.rs"]
pub mod gateway_launch;

mod startup;
