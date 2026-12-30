//! Protocol adapters: events to response deltas, with all response policy in one place; each
//! adapter is a pure function over [`Event`](crate::Event)s.

pub mod chat;
mod fold;
pub mod messages;
pub mod responses;
