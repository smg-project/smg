//! gRPC integration tests consolidated into one binary.

pub use smg_test_harness as common;
use smg_test_harness::{scripted_tokenizer, scripted_worker};

mod grpc;
mod grpc_pd;

#[path = "grpc_suite/grpc_pd_admission_test.rs"]
mod grpc_pd_admission_test;
#[path = "grpc_suite/grpc_pd_side_failure_codes_test.rs"]
mod grpc_pd_side_failure_codes_test;
#[path = "grpc_suite/grpc_pd_ttft_phases_test.rs"]
mod grpc_pd_ttft_phases_test;
#[path = "grpc_suite/grpc_regular_dispatch_ttft_test.rs"]
mod grpc_regular_dispatch_ttft_test;
#[path = "grpc_suite/grpc_wedge_cold_shape_test.rs"]
mod grpc_wedge_cold_shape_test;
#[path = "grpc_suite/harness_policy_stages_test.rs"]
mod harness_policy_stages_test;
