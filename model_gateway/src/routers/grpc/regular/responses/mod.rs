//! Regular gRPC router `/v1/responses` endpoint, served by converting to and from the chat
//! pipeline.

mod common;
mod conversions;
mod handlers;
mod non_streaming;
mod streaming;

pub(crate) use common::ResponsesProfile;
#[cfg(test)]
pub(crate) use conversions::responses_to_chat;
pub(crate) use handlers::{
    route_responses, route_responses_background, route_responses_background_stream,
};
