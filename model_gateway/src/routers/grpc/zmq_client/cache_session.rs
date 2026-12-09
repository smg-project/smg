//! Session ownership for regular TokenSpeed direct-ZMQ generation.
//!
//! `SMG_TOKENSPEED_SESSION_CACHE` defaults to `off`. With `tag`, the gateway
//! forwards `X-SMG-Session-ID` as the worker's negotiated `cache_session_id`.
//! With `demote`, it also uses `X-SMG-Parent-Session-ID` to send a
//! `demote_sessions` hint for idle children when their parent returns.
//! Override the two names with `SMG_TOKENSPEED_SESSION_ID_HEADER` and
//! `SMG_TOKENSPEED_PARENT_SESSION_ID_HEADER`.
//! A trusted ingress must supply IDs unique across the worker's traffic and
//! route each family through the same gateway and worker for idle tracking.
//! A tagged request requires every rank on the connection to support the
//! session field. Untagged requests can also use older or mixed-version workers.
//! A child becomes eligible for demotion on a successful engine finish. If
//! the gateway matches a stop string and aborts the remaining stream first,
//! that request contributes no completed child for its parent to demote.

use std::{env::VarError, ffi::OsString, sync::LazyLock};

use engine_zmq_adapter::TokenSpeedCacheSession;
use http::{header::GetAll, HeaderMap, HeaderName, HeaderValue};
use smg_grand_central::document::DENIED_HEADERS;
use tonic::Status;

const SESSION: HeaderName = HeaderName::from_static("x-smg-session-id");
const PARENT: HeaderName = HeaderName::from_static("x-smg-parent-session-id");
const ENV: &str = "SMG_TOKENSPEED_SESSION_CACHE";
const INVALID_MODE: &str = "SMG_TOKENSPEED_SESSION_CACHE must be off, tag or demote";

static MODE: LazyLock<Result<Mode, &'static str>> =
    LazyLock::new(|| Mode::from_env(std::env::var(ENV)));
static HEADER_NAMES: LazyLock<Result<(HeaderName, HeaderName), &'static str>> =
    LazyLock::new(|| {
        header_names(
            std::env::var_os("SMG_TOKENSPEED_SESSION_ID_HEADER"),
            std::env::var_os("SMG_TOKENSPEED_PARENT_SESSION_ID_HEADER"),
        )
    });

/// Check process-wide settings before registering a direct TokenSpeed worker.
pub(crate) fn validate_cache_session_config() -> Result<(), &'static str> {
    if !matches!((*MODE)?, Mode::Off) {
        HEADER_NAMES.as_ref().map_err(|&error| error)?;
    }
    Ok(())
}

fn header_names(
    id: Option<OsString>,
    parent: Option<OsString>,
) -> Result<(HeaderName, HeaderName), &'static str> {
    let parse = |value: Option<OsString>, default: &HeaderName| {
        let Some(value) = value else {
            return Some(default.clone());
        };
        let name = HeaderName::from_bytes(value.as_encoded_bytes()).ok()?;
        (!DENIED_HEADERS.contains(&name.as_str())).then_some(name)
    };
    let id = parse(id, &SESSION).ok_or("invalid SMG_TOKENSPEED_SESSION_ID_HEADER")?;
    let parent = parse(parent, &PARENT).ok_or("invalid SMG_TOKENSPEED_PARENT_SESSION_ID_HEADER")?;
    if id == parent {
        return Err("session and parent session header names must differ");
    }
    Ok((id, parent))
}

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
        let (id_name, parent_name) = headers.names.map_err(Status::failed_precondition)?;
        let id = header_id(headers.id.as_ref(), id_name)?;
        let parent = header_id(headers.parent.as_ref(), parent_name)?;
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
    names: Result<&'a (HeaderName, HeaderName), &'static str>,
    id: Option<GetAll<'a, HeaderValue>>,
    parent: Option<GetAll<'a, HeaderValue>>,
}

impl<'a> CacheSessionHeaders<'a> {
    pub(crate) fn new(headers: Option<&'a HeaderMap>) -> Self {
        Self::select(headers, HEADER_NAMES.as_ref().map_err(|&e| e))
    }

    fn select(
        headers: Option<&'a HeaderMap>,
        names: Result<&'a (HeaderName, HeaderName), &'static str>,
    ) -> Self {
        let fields = headers.zip(names.ok());
        Self {
            names,
            id: fields.map(|(h, (id, _))| h.get_all(id)),
            parent: fields.map(|(h, (_, parent))| h.get_all(parent)),
        }
    }

    pub(super) fn resolve(
        headers: Option<&Self>,
    ) -> Result<Option<TokenSpeedCacheSession<'a>>, Status> {
        let Some(headers) = headers else {
            return Ok(None);
        };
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
        static DEFAULT_NAMES: (HeaderName, HeaderName) = (SESSION, PARENT);
        mode.session(&CacheSessionHeaders::select(
            Some(headers),
            Ok(&DEFAULT_NAMES),
        ))
    }

    #[test]
    fn configurable_headers_keep_the_direct_parent() {
        let names = header_names(Some("thread-id".into()), Some("parent-id".into())).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("thread-id", "c".parse().unwrap());
        headers.insert("parent-id", "p".parse().unwrap());
        assert!(matches!(
            Mode::Demote
                .session(&CacheSessionHeaders::select(Some(&headers), Ok(&names)))
                .unwrap(),
            Some(TokenSpeedCacheSession::DemoteIdleChildren {
                id: "c",
                parent: Some("p")
            })
        ));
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
        for invalid in [String::new(), " id".into(), "id ".into(), "s".repeat(4097)] {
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
