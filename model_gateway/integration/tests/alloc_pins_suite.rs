//! Allocation-pin integration tests sharing one counting global allocator with no metrics recorder.

#[path = "common/counting_allocator.rs"]
mod counting_allocator;

pub(crate) use counting_allocator::{allocation_calls, allocations_during};

#[path = "alloc_pins/edge_layer_allocation_pins.rs"]
mod edge_layer_allocation_pins;
#[path = "alloc_pins/json_answer_allocation_pins.rs"]
mod json_answer_allocation_pins;
#[path = "alloc_pins/policy_text_question_test.rs"]
mod policy_text_question_test;
#[path = "alloc_pins/rate_limit_allocation_pins.rs"]
mod rate_limit_allocation_pins;
#[path = "alloc_pins/stream_logprobs_delta_allocation_pins.rs"]
mod stream_logprobs_delta_allocation_pins;
#[path = "alloc_pins/tree_sync_allocation_pins.rs"]
mod tree_sync_allocation_pins;
