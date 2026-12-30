//! `SMG_TOKENSPEED_SESSION_CACHE` (off, tag or demote) defaults to off. A trusted ingress must
//! supply unique IDs with stable parents and route each family through the same gateway and worker.
//! In demote mode a returning parent demotes its idle children. Optionally set
//! `SMG_TOKENSPEED_CHILD_IDLE_TIMEOUT_SECS` to a positive whole number of seconds to also demote
//! any child idle that long after its last in-flight request succeeds. The next session request
//! checks for expiry. Nested requests do not reset their parent's timeout. Late revisits can
//! lose cache hits, including for long prompts.

use std::{env::VarError, ffi::OsString, num::NonZeroU64, sync::LazyLock, time::Duration};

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

static CHILD_IDLE_TIMEOUT: LazyLock<Result<Option<Duration>, &'static str>> = LazyLock::new(|| {
    const INVALID: &str = "SMG_TOKENSPEED_CHILD_IDLE_TIMEOUT_SECS must be a positive integer";
    let secs = match std::env::var("SMG_TOKENSPEED_CHILD_IDLE_TIMEOUT_SECS") {
        Err(VarError::NotPresent) => return Ok(None),
        Err(VarError::NotUnicode(_)) => return Err(INVALID),
        Ok(value) => value.parse::<NonZeroU64>().map_err(|_| INVALID)?,
    };
    Ok(Some(Duration::from_secs(secs.get())))
});

/// Validate the settings and return the optional timeout before connecting a TokenSpeed worker.
pub(crate) fn cache_session_config() -> Result<Option<Duration>, &'static str> {
    let mode = (*MODE)?;
    if !matches!(mode, Mode::Off) {
        HEADER_NAMES.as_ref().map_err(|&error| error)?;
    }
    if matches!(mode, Mode::Demote) {
        return *CHILD_IDLE_TIMEOUT;
    }
    Ok(None)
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
