use std::sync::Arc;

use axum::http::HeaderMap;
use openai_protocol::worker::ProviderType;

use super::{redacted_url, ExternalWorker, LoadHold};
use crate::test_support::http_client;

#[derive(Debug)]
struct MinimalWorker {
    client: Arc<reqwest::Client>,
}

impl ExternalWorker for MinimalWorker {
    fn url(&self) -> &str {
        "http://127.0.0.1:8000"
    }

    fn redacted_url(&self) -> &str {
        "http://127.0.0.1:8000"
    }

    fn api_key(&self) -> Option<&String> {
        None
    }

    fn model_id(&self) -> &str {
        "m"
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn provider_for_model(&self, _model_id: &str) -> Option<&ProviderType> {
        None
    }

    fn record_outcome(&self, _status_code: u16) {}

    fn http_client(&self) -> Arc<reqwest::Client> {
        Arc::clone(&self.client)
    }

    fn hold_load(&self, _headers: Option<&HeaderMap>) -> LoadHold {
        Box::new(())
    }
}

#[test]
fn external_worker_default_provider_defaults_to_none() {
    let worker = MinimalWorker {
        client: Arc::new(http_client()),
    };
    assert_eq!(worker.default_provider(), None);
}

#[test]
fn a_plain_url_reads_byte_for_byte() {
    for plain in [
        "https://api.example.com",
        "http://127.0.0.1:8000/v1",
        "http://[::1]:8000/v1/messages",
        "http://Worker:3000/",
        "wss://host/v1/realtime",
        "127.0.0.1:8000",
        "",
    ] {
        let shown = redacted_url(plain);
        assert!(matches!(shown, std::borrow::Cow::Borrowed(_)), "{plain}");
        assert_eq!(shown, plain);
    }
}

#[test]
fn a_userinfo_is_masked_whole_and_a_query_is_cut() {
    for (url, masked) in [
        (
            "https://user:secret@127.0.0.1:1/v1/messages",
            "https://***@127.0.0.1:1/v1/messages",
        ),
        ("https://api-token@host:8000", "https://***@host:8000"),
        ("https://tok-123:x-oauth-basic@host", "https://***@host"),
        (
            "wss://user:secret@127.0.0.1:1/v1/realtime?model=m",
            "wss://***@127.0.0.1:1/v1/realtime",
        ),
        ("http://user:secret@host:8000/", "http://***@host:8000"),
        ("http://host:8000/v1?token=secret", "http://host:8000/v1"),
        ("http://host:8000/v1#secret", "http://host:8000/v1"),
        ("http://host:8000/?x=1", "http://host:8000"),
        ("user:secret@host/sse", "***@host/sse"),
        ("host/x?next=http://user:secret@y", "host/x"),
    ] {
        let shown = redacted_url(url);
        assert_eq!(shown, masked, "{url}");
        for credential in ["secret", "user", "api-token", "tok-123", "x-oauth-basic"] {
            assert!(!shown.contains(credential), "{url} -> {shown}");
        }
    }
}
