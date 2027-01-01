//! API-key transport validation shared by [`WorkerSpec`], [`WorkerUpdateRequest`], and the
//! worker runtime's metadata checks.

use std::sync::Arc;

use crate::{
    identity::endpoint::Scheme,
    worker::{ConnectionMode, WorkerSpec, WorkerUpdateRequest},
};

/// Sentinel written in `Debug` output wherever a worker API key is redacted.
pub const REDACTED_API_KEY: &str = "<redacted>";

/// Whether `key` contains bytes that HTTP/2 rejects in a header value (trailing space/tab or
/// control characters other than internal tabs).
pub fn header_rejects(key: &str) -> bool {
    key.ends_with([' ', '\t']) || key.bytes().any(|b| b != b'\t' && (b < 0x20 || b == 0x7f))
}

/// Why a keyed gRPC worker that asks for TLS is refused.
pub const KEYED_GRPC_NEEDS_TLS: &str =
    "the gRPC worker channel does not support authenticated TLS.";

/// A keyed gRPC worker must explicitly select the plaintext worker channel.
pub const KEYED_GRPC_NEEDS_EXPLICIT_URL: &str =
    "a keyed gRPC worker needs an explicit grpc:// URL. The worker channel sends the key in clear text.";

/// Refusal when TLS is supported on the connector but the worker did not supply lowercase `grpcs://`.
pub const KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL: &str =
    "a keyed gRPC worker over TLS needs an explicit lowercase grpcs:// URL.";

/// Refusal when TLS is supported on the connector and the worker must choose explicit `grpcs://` or `grpc://`.
pub const KEYED_GRPC_NEEDS_EXPLICIT_URL_WITH_TLS: &str =
    "a keyed gRPC worker needs an explicit lowercase grpcs:// (TLS) or grpc:// (clear text) URL.";

/// Refusal when a `grpcs://` worker resolves to a plaintext target URL.
pub const KEYED_GRPC_TLS_DOWNGRADE: &str =
    "a keyed gRPC worker with a grpcs:// URL cannot dial a plaintext target.";

/// Refusal when a worker API key cannot be encoded in a gRPC metadata header.
pub const UNSENT_KEY: &str = "the worker's API key cannot travel in a gRPC header";

/// Tracks whether a worker's API key may be sent over its configured or discovered URLs.
#[derive(Clone, Default)]
pub struct WorkerKeyCheck {
    original: Option<Arc<str>>,
    refusal: Option<&'static str>,
}

impl WorkerKeyCheck {
    /// Creates a key check anchored at the original discovered `address`.
    pub fn discovered_at(address: &str) -> Self {
        Self {
            original: Some(Arc::from(address)),
            refusal: None,
        }
    }

    /// Validates `spec`'s API key against its transport and clears withheld discovery keys on refusal.
    pub fn validate_with_tls(&mut self, spec: &mut WorkerSpec, supports_tls: bool) {
        // A withheld discovery key leaves only its refusal until a caller supplies a new key.
        let Some(key) = spec.api_key.as_deref() else {
            return;
        };
        let mode = spec.key_transport();
        self.refusal = self.check_with_tls(spec, mode, key, supports_tls).err();
        if (mode == ConnectionMode::Grpc && key.is_empty())
            || (self.original.is_some() && self.refusal.is_some())
        {
            spec.api_key = None;
        }
    }

    /// Checks whether `key` may be sent for `spec` under `mode` given `supports_tls`.
    pub fn check_with_tls(
        &self,
        spec: &WorkerSpec,
        mode: ConnectionMode,
        key: &str,
        supports_tls: bool,
    ) -> Result<(), &'static str> {
        if mode == ConnectionMode::Grpc && key.is_empty() {
            return Ok(());
        }
        if let Some(original) = &self.original {
            check_worker_key_with_tls(original, Some(mode), true, supports_tls)?;
        }
        check_worker_key_with_tls(&spec.url, Some(mode), true, supports_tls)?;
        if mode == ConnectionMode::Grpc {
            if let Some(original) = self.original.as_deref() {
                check_grpc_tls_match(original, &spec.url)?;
            }
            if let Some(base) = spec.dp_base_url.as_deref() {
                check_worker_key_with_tls(base, Some(mode), true, supports_tls)?;
                check_grpc_tls_match(&spec.url, base)?;
            }
        }
        check_grpc_header(Some(mode), Some(key))
    }

    /// Returns the stored refusal, if any, from the last validation pass.
    pub fn result(&self) -> Result<(), &'static str> {
        self.refusal.map_or(Ok(()), Err)
    }
}

/// Refuses dialing a plaintext `target` when `source` requested `grpcs://`.
pub fn check_grpc_tls_match(source: &str, target: &str) -> Result<(), &'static str> {
    if source.starts_with("grpcs://") && !target.starts_with("grpcs://") {
        return Err(KEYED_GRPC_TLS_DOWNGRADE);
    }
    Ok(())
}

impl ConnectionMode {
    /// Whether this is gRPC with a non-empty key, so the worker cannot be advertised to hosts that
    /// receive no credentials.
    pub fn requires_local_grpc_key(self, key: Option<&str>) -> bool {
        self == Self::Grpc && key.is_some_and(|key| !key.is_empty())
    }
}

/// Validates that `key` can travel in a gRPC metadata header when `mode` is gRPC or unspecified.
pub fn check_grpc_header(
    mode: Option<ConnectionMode>,
    key: Option<&str>,
) -> Result<(), &'static str> {
    let Some(key) = key else {
        return Ok(());
    };
    if matches!(mode, None | Some(ConnectionMode::Grpc)) && header_rejects(key) {
        return Err(UNSENT_KEY);
    }
    Ok(())
}

impl WorkerUpdateRequest {
    /// Check that the key can travel in a gRPC header when `url` is gRPC or has no scheme, since a
    /// bare group can select gRPC ranks even when its plain registration uses HTTP.
    pub fn check_grpc_key(&self, url: &str) -> Result<(), &'static str> {
        let mode = ConnectionMode::from_url(url);
        check_grpc_header(mode, self.api_key.as_deref())
    }
}

/// Check the address and the worker's transport before sending a key, assuming a connector without
/// TLS.
pub fn check_worker_key(
    url: &str,
    mode: Option<ConnectionMode>,
    has_key: bool,
) -> Result<(), &'static str> {
    check_worker_key_with_tls(url, mode, has_key, false)
}

/// Check the address and the worker's transport before sending a key, parameterized by whether the
/// gRPC connector supports authenticated TLS.
pub fn check_worker_key_with_tls(
    url: &str,
    mode: Option<ConnectionMode>,
    has_key: bool,
    supports_tls: bool,
) -> Result<(), &'static str> {
    if !has_key {
        return Ok(());
    }
    if url.starts_with("grpc://") {
        return match mode {
            None | Some(ConnectionMode::Grpc) => Ok(()),
            _ => Err("a grpc:// URL requires gRPC to send the API key."),
        };
    }
    if supports_tls && url.starts_with("grpcs://") {
        return match mode {
            Some(ConnectionMode::Grpc) => Ok(()),
            _ => Err("a grpcs:// URL requires gRPC to send the API key."),
        };
    }
    match (Scheme::split_from(url), mode) {
        (Some((Scheme::Grpcs, _)), _) | (Some((Scheme::Https, _)), Some(ConnectionMode::Grpc)) => {
            Err(if supports_tls {
                KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL
            } else {
                KEYED_GRPC_NEEDS_TLS
            })
        }
        (Some((Scheme::Grpc, _)), _) | (_, Some(ConnectionMode::Grpc)) => Err(if supports_tls {
            KEYED_GRPC_NEEDS_EXPLICIT_URL_WITH_TLS
        } else {
            KEYED_GRPC_NEEDS_EXPLICIT_URL
        }),
        _ => Ok(()),
    }
}

impl WorkerSpec {
    #[doc(hidden)]
    pub fn key_transport(&self) -> ConnectionMode {
        if self.url.starts_with("grpc://") {
            ConnectionMode::Grpc
        } else {
            self.connection_mode
        }
    }

    /// Check that the spec's API key, if any, may be sent over its address and transport, assuming
    /// a connector without TLS; the error says why not.
    pub fn check_key(&self) -> Result<(), &'static str> {
        self.check_key_with_tls(false)
    }

    #[doc(hidden)]
    pub fn check_key_with_tls(&self, supports_tls: bool) -> Result<(), &'static str> {
        let mode = if supports_tls && self.url.starts_with("grpcs://") {
            ConnectionMode::Grpc
        } else {
            self.key_transport()
        };
        self.api_key.as_deref().map_or(Ok(()), |key| {
            WorkerKeyCheck::default().check_with_tls(self, mode, key, supports_tls)
        })
    }
}
