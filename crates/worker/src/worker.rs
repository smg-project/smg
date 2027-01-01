//! Canonical worker types and identity.
//!
//! Pure wire types are defined in [`smg_worker_types::worker`] and re-exported here alongside the
//! engine transport dial types (`EngineDial`, `GrpcSendPolicy`, `EngineConnectError`).

use std::sync::Arc;

use smg_worker_types::identity::key_check::{header_rejects, REDACTED_API_KEY};
#[doc(inline)]
pub use smg_worker_types::worker::*;

/// A retained channel must still have permission to send when it is ready.
pub trait GrpcSendPolicy: Send + Sync {
    fn check(&self) -> Result<(), &'static str>;
}

/// Source attached to a `tonic::Status` when a [`GrpcSendPolicy`] refuses a call before send.
#[derive(Debug, Clone, Copy)]
pub struct GrpcPolicyRefusal(pub &'static str);

impl std::fmt::Display for GrpcPolicyRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for GrpcPolicyRefusal {}

/// Why a gRPC connect failed: refused by this process, or failed dialing or awaiting the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineConnectError {
    /// Refused by this process (before a dial, or by its send policy after one); never charged.
    NotDialed(String),
    /// Failed dialing or awaiting the engine (refused socket, timeout, TLS, transport); charged.
    Failed(String),
}

impl EngineConnectError {
    pub fn not_dialed(reason: impl std::fmt::Display) -> Self {
        Self::NotDialed(reason.to_string())
    }

    pub fn failed(reason: impl std::fmt::Display) -> Self {
        Self::Failed(reason.to_string())
    }

    /// Unwraps a boxed [`EngineConnectError`], or classifies any other error as [`Self::Failed`].
    pub fn from_boxed(error: Box<dyn std::error::Error + Send + Sync>) -> Self {
        error
            .downcast::<Self>()
            .map_or_else(|other| Self::Failed(other.to_string()), |typed| *typed)
    }
}

impl std::fmt::Display for EngineConnectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::NotDialed(reason) | Self::Failed(reason)) = self;
        f.write_str(reason)
    }
}

impl std::error::Error for EngineConnectError {}

/// Primary HTTP/2 transport transitions reported on an [`EngineDial`] channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportState {
    Connected,
    Failed,
}
/// May do only one of the three things that the README lists, then return: "The transport hook of a gRPC channel".
pub type TransportStateHook = Arc<dyn Fn(TransportState) + Send + Sync>;

/// The live transport policy and bearer key for every gRPC call. Debug output masks the key.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct EngineDial {
    api_key: Option<Arc<str>>,
    key_unsent: bool,
    policy: Option<Arc<dyn GrpcSendPolicy>>,
    transport_hook: Option<TransportStateHook>,
}

impl EngineDial {
    pub fn for_key(key: Option<&str>) -> Self {
        key.map_or_else(Self::default, |key| Self::default().with_api_key(key))
    }

    #[must_use]
    pub fn with_policy_guard(mut self, guard: Option<impl GrpcSendPolicy + 'static>) -> Self {
        self.policy = guard.map(|guard| Arc::new(guard) as Arc<dyn GrpcSendPolicy>);
        self
    }

    pub fn policy_guard(&self) -> Option<&Arc<dyn GrpcSendPolicy>> {
        self.policy.as_ref()
    }

    #[must_use]
    pub fn with_transport_hook(mut self, hook: Option<TransportStateHook>) -> Self {
        self.transport_hook = hook;
        self
    }

    pub fn transport_hook(&self) -> Option<&TransportStateHook> {
        self.transport_hook.as_ref()
    }

    /// Empty means no key. A nonempty key that HTTP/2 cannot carry sets `key_unsent`.
    #[must_use]
    pub fn with_api_key(mut self, key: impl AsRef<str>) -> Self {
        let key = key.as_ref();
        self.key_unsent = header_rejects(key);
        let carried = !key.is_empty() && !self.key_unsent;
        self.api_key = carried.then(|| Arc::from(key));
        self
    }

    pub fn shared_api_key(&self) -> Option<&Arc<str>> {
        self.api_key.as_ref()
    }

    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    pub fn key_unsent(&self) -> bool {
        self.key_unsent
    }
}

impl std::fmt::Debug for EngineDial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineDial")
            .field("api_key", &self.api_key.as_ref().map(|_| REDACTED_API_KEY))
            .field("key_unsent", &self.key_unsent)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path};

    use super::{EngineDial, SchedulerLoadSnapshot};

    #[test]
    fn the_snapshot_schema_matches_the_snapshot_type() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("scheduler-load.schema.json");
        let schema = schemars::schema_for!(SchedulerLoadSnapshot);
        let generated = serde_json::to_string_pretty(&schema).unwrap() + "\n";
        if std::env::var_os("WRITE_SCHEDULER_LOAD_SCHEMA").is_some() {
            fs::write(path, generated).unwrap();
        } else {
            assert_eq!(
                fs::read_to_string(path).unwrap(),
                generated,
                "scheduler-load.schema.json is stale; write it again with \
                 WRITE_SCHEDULER_LOAD_SCHEMA=1 cargo test -p smg-worker --all-features \
                 the_snapshot_schema_matches_the_snapshot_type",
            );
        }
    }

    #[test]
    fn an_engine_dial_prints_no_api_key() {
        let marker = "pebble";
        let dial = EngineDial::default().with_api_key(marker);
        assert_eq!(dial.api_key(), Some(marker));
        for text in [format!("{dial:?}"), format!("{dial:#?}")] {
            assert!(!text.contains(marker), "{text}");
            assert!(text.contains("<redacted>"), "{text}");
        }
        let bare = EngineDial::default();
        assert_eq!(bare.api_key(), None);
        assert!(bare.transport_hook().is_none());
        let observed = bare
            .clone()
            .with_transport_hook(Some(std::sync::Arc::new(|_| {})));
        assert!(observed.transport_hook().is_some());
        assert_eq!(
            format!("{observed:?}"),
            "EngineDial { api_key: None, key_unsent: false }"
        );
        assert_eq!(
            format!("{bare:?}"),
            "EngineDial { api_key: None, key_unsent: false }"
        );
        for (key, expected, unsent) in [
            ("", None, false),
            ("made-up-key ", None, true),
            ("made-up-key\t", None, true),
            ("made-up\nkey", None, true),
            ("made-up\u{7f}key", None, true),
            ("made up\tkey", Some("made up\tkey"), false),
        ] {
            let dial = EngineDial::for_key(Some(key));
            assert_eq!(
                (dial.api_key(), dial.key_unsent()),
                (expected, unsent),
                "{key:?}"
            );
        }
    }
}
