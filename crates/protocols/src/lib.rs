// Re-export pure worker wire types from `smg-worker-types` (`EngineDial` and gRPC transport
// dial types remain in `smg-worker::worker`).
#[doc(inline)]
pub use smg_worker_types::{model_card, model_type, worker, UNKNOWN_MODEL_ID};

pub mod builders;
pub mod chat;
pub mod classify;
pub mod common;
pub mod completion;
pub mod decisions;
pub mod embedding;
pub mod event_types;
pub mod ext;
pub mod generate;
pub mod interactions;
mod kind_read;
pub mod messages;
mod messages_validation;
pub mod models;
pub mod multipart;
pub mod parser;
pub mod profile;
pub mod realtime_conversation;
pub mod realtime_events;
pub mod realtime_response;
pub mod realtime_session;
pub mod rerank;
pub mod responses;
pub mod rl;
mod routing_marker;
pub mod sampling_params;
mod second_send;
mod strict_value;
pub mod systemone;
pub mod tokenize;
pub mod transcription;
pub mod validated;
