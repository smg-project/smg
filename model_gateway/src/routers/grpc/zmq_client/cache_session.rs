//! Session ownership for regular TokenSpeed direct-ZMQ generation.
//!
//! `SMG_TOKENSPEED_SESSION_CACHE` defaults to `off`. With `tag`, the gateway
//! forwards `X-Dynamo-Session-ID` as the worker's negotiated `cache_session_id`.
//! With `demote`, it also uses `X-Dynamo-Parent-Session-ID` to send a
//! `demote_sessions` hint for idle children when their parent returns.
//! A trusted ingress must supply IDs unique across the worker's traffic and
//! route each family through the same gateway and worker for idle tracking.

use std::{env::VarError, sync::LazyLock};

use engine_zmq_adapter::TokenSpeedCacheSession;
use http::{header::GetAll, HeaderMap, HeaderName, HeaderValue};
use tonic::Status;

static SESSION: HeaderName = HeaderName::from_static("x-dynamo-session-id");
static PARENT: HeaderName = HeaderName::from_static("x-dynamo-parent-session-id");
const ENV: &str = "SMG_TOKENSPEED_SESSION_CACHE";
const INVALID_MODE: &str = "SMG_TOKENSPEED_SESSION_CACHE must be off, tag or demote";

#[derive(Clone, Copy)]
enum Mode {
    Off,
    Tag,
    Demote,
}

impl Mode {
    fn from_env(value: Result<String, VarError>) -> Result<Self, &'static str> {
        match value.as_deref() {
            Ok("off") | Err(VarError::NotPresent) => Ok(Self::Off),
            Ok("tag") => Ok(Self::Tag),
            Ok("demote") => Ok(Self::Demote),
            _ => Err(INVALID_MODE),
        }
    }

    fn session<'a>(
        self,
        headers: &CacheSessionHeaders<'a>,
    ) -> Result<Option<TokenSpeedCacheSession<'a>>, Status> {
        if matches!(self, Self::Off) {
            return Ok(None);
        }
        let id = header_id(headers.id.as_ref(), &SESSION)?;
        let parent = header_id(headers.parent.as_ref(), &PARENT)?;
        match (id, parent) {
            (None, None) => Ok(None),
            (None, Some(_)) => Err(Status::invalid_argument(
                "parent session requires a session ID",
            )),
            (Some(id), Some(parent)) if id == parent => {
                Err(Status::invalid_argument("session cannot be its own parent"))
            }
            (Some(id), parent) => Ok(Some(if matches!(self, Self::Tag) {
                TokenSpeedCacheSession::Tag(id)
            } else {
                TokenSpeedCacheSession::DemoteIdleChildren { id, parent }
            })),
        }
    }
}

fn header_id<'a>(
    values: Option<&GetAll<'a, HeaderValue>>,
    name: &HeaderName,
) -> Result<Option<&'a str>, Status> {
    let mut values = values.into_iter().flat_map(GetAll::iter);
    let Some(raw) = values.next() else {
        return Ok(None);
    };
    let value = raw
        .to_str()
        .map_err(|_| Status::invalid_argument(name.as_str()))?;
    if values.next().is_some() || value.is_empty() || value.len() > 4096 || value.trim() != value {
        return Err(Status::invalid_argument(format!(
            "expected one nonempty {name} of at most 4096 bytes"
        )));
    }
    Ok(Some(value))
}

/// Only these two HTTP header entries reach a regular generation's submit.
/// Keeping all values lets the TokenSpeed arm reject duplicate IDs.
pub(crate) struct CacheSessionHeaders<'a> {
    id: Option<GetAll<'a, HeaderValue>>,
    parent: Option<GetAll<'a, HeaderValue>>,
}

impl<'a> CacheSessionHeaders<'a> {
    pub(crate) fn new(headers: Option<&'a HeaderMap>) -> Self {
        Self {
            id: headers.map(|h| h.get_all(&SESSION)),
            parent: headers.map(|h| h.get_all(&PARENT)),
        }
    }

    pub(super) fn resolve(
        headers: Option<&Self>,
    ) -> Result<Option<TokenSpeedCacheSession<'a>>, Status> {
        let Some(headers) = headers else {
            return Ok(None);
        };
        static MODE: LazyLock<Result<Mode, &'static str>> =
            LazyLock::new(|| Mode::from_env(std::env::var(ENV)));
        (*MODE)
            .map_err(Status::failed_precondition)?
            .session(headers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(
        mode: Mode,
        headers: &HeaderMap,
    ) -> Result<Option<TokenSpeedCacheSession<'_>>, Status> {
        mode.session(&CacheSessionHeaders::new(Some(headers)))
    }

    #[test]
    fn tags_only_when_requested_and_carries_the_direct_parent() {
        let mut headers = HeaderMap::new();
        assert!(session(Mode::Demote, &headers).unwrap().is_none());
        headers.insert(&SESSION, "c".parse().unwrap());
        assert!(matches!(
            session(Mode::Demote, &headers).unwrap(),
            Some(TokenSpeedCacheSession::DemoteIdleChildren {
                id: "c",
                parent: None
            })
        ));
        headers.insert(&PARENT, "p".parse().unwrap());
        assert!(session(Mode::Off, &headers).unwrap().is_none());
        assert!(matches!(
            session(Mode::Tag, &headers).unwrap(),
            Some(TokenSpeedCacheSession::Tag("c"))
        ));
        assert!(matches!(
            session(Mode::Demote, &headers).unwrap(),
            Some(TokenSpeedCacheSession::DemoteIdleChildren {
                id: "c",
                parent: Some("p")
            })
        ));
        assert!(Mode::from_env(Ok("on".into())).is_err());
    }

    #[test]
    fn rejects_ambiguous_ownership_only_when_opted_in() {
        let mut headers = HeaderMap::new();
        headers.insert(&PARENT, "p".parse().unwrap());
        assert!(session(Mode::Demote, &headers).is_err());
        headers.insert(&SESSION, "p".parse().unwrap());
        assert!(session(Mode::Demote, &headers).is_err());
        headers.insert(&SESSION, "c".parse().unwrap());
        headers.append(&SESSION, "d".parse().unwrap());
        assert!(session(Mode::Tag, &headers).is_err());
        assert!(session(Mode::Off, &headers).unwrap().is_none());
        for invalid in ["".into(), " id".into(), "id ".into(), "s".repeat(4097)] {
            headers.insert(&SESSION, invalid.parse().unwrap());
            assert!(
                matches!(session(Mode::Tag, &headers), Err(status) if status.code() == tonic::Code::InvalidArgument)
            );
        }
        headers.insert(&SESSION, "s".repeat(4096).parse().unwrap());
        assert!(session(Mode::Tag, &headers).unwrap().is_some());
        headers.append(&PARENT, "q".parse().unwrap());
        assert!(session(Mode::Demote, &headers).is_err());
        headers.insert(&PARENT, HeaderValue::from_bytes(b"\xff").unwrap());
        assert!(session(Mode::Tag, &headers).is_err());
    }
}
