//! Regular gRPC Router `/v1/responses` endpoint implementation
//!
//! This module handles all responses-specific logic for the regular pipeline.
//!
//! ## Architecture
//!
//! - `handlers` - Entry points: route_responses (thin dispatcher)
//! - `non_streaming` - Non-streaming execution with MCP tool loop
//! - `streaming` - Streaming execution with MCP tool loop
//! - `common` - Shared helpers: ToolLoopState, tool preparation, MCP metadata builders
//! - `conversions` - Request/response conversion between Responses and Chat formats

mod common;
mod conversions;
mod handlers;
mod non_streaming;
mod streaming;

// Public exports
#[cfg(test)]
pub(crate) use conversions::responses_to_chat_in_tool_loop_for;
pub(crate) use handlers::{
    route_responses, route_responses_background, route_responses_background_stream,
};
