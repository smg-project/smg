use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use axum::{extract::State, http::StatusCode, routing::get, Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;

use super::{test_support::discovery_server, *};
use crate::jwt::test_support::rsa_components;

#[test]
fn test_cached_jwks_expiration() {
    let mut cached = CachedJwks::new(JwkSet { keys: vec![] }, Duration::from_secs(60));
    cached.fetched_at = Instant::now() - Duration::from_secs(100);
    assert!(cached.is_expired());

    let cached = CachedJwks::new(JwkSet { keys: vec![] }, Duration::from_secs(60));
    assert!(!cached.is_expired());
}

#[test]
fn test_validate_url_https_required() {
    assert!(validate_url("https://example.com/.well-known/jwks.json").is_ok());

    assert!(validate_url("http://example.com/.well-known/jwks.json").is_err());

    assert!(validate_url("http://localhost:8080/jwks").is_ok());
    assert!(validate_url("http://127.0.0.1:8080/jwks").is_ok());

    assert!(validate_url("ftp://example.com/jwks").is_err());
    assert!(validate_url("file:///etc/passwd").is_err());
}

#[test]
fn test_validate_url_blocks_private_ips() {
    assert!(validate_url("https://10.0.0.1/jwks").is_err());
    assert!(validate_url("https://172.16.0.1/jwks").is_err());
    assert!(validate_url("https://192.168.1.1/jwks").is_err());

    assert!(validate_url("https://127.0.0.1/jwks").is_err());

    assert!(validate_url("https://169.254.1.1/jwks").is_err());

    assert!(validate_url("https://169.254.169.254/jwks").is_err());

    assert!(validate_url("https://100.64.0.1/jwks").is_err());
}

#[test]
fn ipv4_mapped_ipv6_jwks_urls_obey_ipv4_address_policy() {
    for (host, blocked) in [
        ("::ffff:127.0.0.1", true),
        ("::ffff:7f00:1", true),
        ("::ffff:10.0.0.1", true),
        ("::ffff:172.16.0.1", true),
        ("::ffff:192.168.1.1", true),
        ("::ffff:169.254.169.254", true),
        ("::ffff:169.254.1.1", true),
        ("::ffff:100.64.0.1", true),
        ("::ffff:192.0.2.1", true),
        ("::ffff:198.51.100.1", true),
        ("::ffff:203.0.113.1", true),
        ("::ffff:0.0.0.0", true),
        ("::ffff:255.255.255.255", true),
        ("::ffff:8.8.8.8", false),
        ("::ffff:1.1.1.1", false),
        ("::1", true),
        ("::", true),
        ("fc00::1", true),
        ("fe80::1", true),
        ("2001:4860:4860::8888", false),
    ] {
        let result = validate_url(&format!("https://[{host}]/jwks"));
        if blocked {
            assert!(
                matches!(result, Err(JwksError::SsrfBlocked(_))),
                "private address {host} must be blocked, got {result:?}"
            );
        } else {
            assert!(result.is_ok(), "public address {host} must remain allowed");
        }
    }
}

#[test]
fn test_validate_url_blocks_internal_hostnames() {
    assert!(validate_url("https://metadata/jwks").is_err());
    assert!(validate_url("https://metadata.google.internal/jwks").is_err());
    assert!(validate_url("https://internal.example.internal/jwks").is_err());
    assert!(validate_url("https://printer.local/jwks").is_err());
}

#[test]
fn validate_url_blocks_trailing_fqdn_dots_and_https_localhost() {
    for url in [
        "https://metadata./jwks",
        "https://metadata../jwks",
        "https://metadata.google.internal./jwks",
        "https://METADATA.GOOGLE.INTERNAL./jwks",
        "https://foo.internal./jwks",
        "https://bar.local./jwks",
        "https://localhost/jwks",
        "https://localhost./jwks",
        "https://sub.localhost/jwks",
        "https://sub.localhost./jwks",
        "https://./jwks",
        "https://.../jwks",
        "https://127.0.0.1./jwks",
        "https://169.254.169.254./jwks",
    ] {
        let result = validate_url(url);
        assert!(
            matches!(result, Err(JwksError::SsrfBlocked(_))),
            "internal or loopback host {url} must be blocked, got {result:?}"
        );
    }

    assert!(is_internal_domain("METADATA."));
    assert!(is_internal_domain("Foo.INTERNAL."));
    assert!(!is_internal_domain("Example.COM."));

    assert!(matches!(
        JwksProvider::new(
            "https://metadata.google.internal./jwks",
            Duration::from_secs(60),
        ),
        Err(JwksError::SsrfBlocked(_))
    ));

    for url in [
        "https://example.com./jwks",
        "https://metadata.example.com/jwks",
        "https://myinternal.com/jwks",
        "https://mylocal.org/jwks",
        "https://notlocalhost.com/jwks",
    ] {
        assert!(
            validate_url(url).is_ok(),
            "public host {url} must remain allowed"
        );
    }
}

#[test]
fn test_is_private_ip() {
    use std::net::Ipv4Addr;

    assert!(is_private_ip(&IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1))));
    assert!(is_private_ip(&IpAddr::V4(Ipv4Addr::new(172, 16, 0, 1))));
    assert!(is_private_ip(&IpAddr::V4(Ipv4Addr::new(192, 168, 1, 1))));

    assert!(is_private_ip(&IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1))));

    assert!(is_private_ip(&IpAddr::V4(Ipv4Addr::new(
        169, 254, 169, 254
    ))));

    assert!(!is_private_ip(&IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))));
    assert!(!is_private_ip(&IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1))));
}

#[derive(Clone)]
struct JwksServer {
    url: String,
    hits: Arc<AtomicUsize>,
    keys: Arc<RwLock<Vec<&'static str>>>,
    failing: Arc<RwLock<bool>>,
}

impl JwksServer {
    #[expect(
        clippy::disallowed_methods,
        reason = "the server lives exactly as long as the test"
    )]
    async fn start(kids: &[&'static str]) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let server = Self {
            url: format!(
                "http://127.0.0.1:{}/jwks.json",
                listener.local_addr().unwrap().port()
            ),
            hits: Arc::default(),
            keys: Arc::new(RwLock::new(kids.to_vec())),
            failing: Arc::default(),
        };
        let app = Router::new()
            .route(
                "/jwks.json",
                get(|State(server): State<Self>| async move { server.respond() }),
            )
            .with_state(server.clone());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        server
    }

    fn respond(&self) -> (StatusCode, Json<Value>) {
        self.hits.fetch_add(1, Ordering::SeqCst);
        if *self.failing.read() {
            return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({})));
        }
        // One real key under every served `kid`: the provider parses each
        // entry at the fetch, so the set must carry parseable components.
        let (n, e) = rsa_components();
        let keys: Vec<Value> = self
            .keys
            .read()
            .iter()
            .map(|kid| {
                json!({ "kty": "RSA", "use": "sig", "alg": "RS256", "kid": kid,
                        "n": n, "e": e })
            })
            .collect();
        (StatusCode::OK, Json(json!({ "keys": keys })))
    }

    fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }

    fn provider(&self) -> JwksProvider {
        JwksProvider::new(self.url.clone(), Duration::from_secs(3600)).unwrap()
    }
}

#[tokio::test]
async fn an_unknown_kid_does_not_refetch_a_recently_fetched_key_set() {
    let server = JwksServer::start(&["k1"]).await;
    let provider = server.provider();

    assert_eq!(
        provider
            .get_key("k1")
            .await
            .unwrap()
            .jwk
            .common
            .key_id
            .as_deref(),
        Some("k1")
    );
    assert_eq!(server.hits(), 1);

    for kid in ["unknown-1", "unknown-2", "unknown-1"] {
        let err = provider.get_key(kid).await.unwrap_err();
        assert!(
            matches!(&err, JwksError::KeyNotFound(k) if k == kid),
            "{err:?}"
        );
    }
    assert_eq!(
        server.hits(),
        1,
        "misses inside the interval must not fetch"
    );
}

#[tokio::test]
async fn a_lookup_shares_the_key_parsed_once_at_the_fetch() {
    let server = JwksServer::start(&["k1"]).await;
    let provider = server.provider();

    let first = provider.get_key("k1").await.unwrap();
    let again = provider.get_key("k1").await.unwrap();

    assert!(Arc::ptr_eq(&first, &again), "two lookups share one entry");
    assert_eq!(first.jwk.common.key_id.as_deref(), Some("k1"));
    let parsed = first.parsed.as_ref().expect("an RSA key parses");
    assert_eq!(parsed.algorithm, Algorithm::RS256);
    assert_eq!(server.hits(), 1);
}

#[tokio::test]
async fn a_rotated_key_is_fetched_once_the_interval_has_passed() {
    let server = JwksServer::start(&["k1"]).await;
    let provider = server.provider();
    provider.get_key("k1").await.unwrap();
    *server.keys.write() = vec!["k2"];

    assert!(matches!(
        provider.get_key("k2").await,
        Err(JwksError::KeyNotFound(_))
    ));
    assert_eq!(server.hits(), 1);

    *provider.last_fetch_attempt.lock() =
        Some(tokio::time::Instant::now() - UNKNOWN_KID_REFRESH_INTERVAL);
    assert_eq!(
        provider
            .get_key("k2")
            .await
            .unwrap()
            .jwk
            .common
            .key_id
            .as_deref(),
        Some("k2")
    );
    assert_eq!(server.hits(), 2);

    assert!(matches!(
        provider.get_key("k3").await,
        Err(JwksError::KeyNotFound(_))
    ));
    assert_eq!(server.hits(), 2);
}

#[tokio::test]
async fn a_failed_refetch_counts_against_the_interval() {
    let server = JwksServer::start(&["k1"]).await;
    let provider = server.provider();
    provider.get_key("k1").await.unwrap();
    *server.failing.write() = true;
    *provider.last_fetch_attempt.lock() =
        Some(tokio::time::Instant::now() - UNKNOWN_KID_REFRESH_INTERVAL);

    assert!(matches!(
        provider.get_key("k2").await,
        Err(JwksError::JwksFetch(_))
    ));
    assert_eq!(server.hits(), 2);

    assert!(matches!(
        provider.get_key("k2").await,
        Err(JwksError::KeyNotFound(_))
    ));
    assert_eq!(server.hits(), 2);
}

#[tokio::test]
async fn lookups_that_miss_together_share_one_fetch() {
    let server = JwksServer::start(&["k1"]).await;
    let provider = server.provider();

    let (a, b, c, d) = tokio::join!(
        provider.get_key("k1"),
        provider.get_key("k1"),
        provider.get_key("k1"),
        provider.get_key("k1"),
    );
    assert!(a.is_ok() && b.is_ok() && c.is_ok() && d.is_ok());
    assert_eq!(server.hits(), 1);
}

#[tokio::test]
async fn lookups_behind_a_failed_fetch_wait_out_a_doubling_wait() {
    let server = JwksServer::start(&["k1"]).await;
    *server.failing.write() = true;
    let provider = server.provider();

    for _ in 0..3 {
        assert!(matches!(
            provider.get_key("k1").await,
            Err(JwksError::JwksFetch(_))
        ));
    }
    let (a, b, c, d) = tokio::join!(
        provider.get_key("k1"),
        provider.get_key("k1"),
        provider.get_key("k1"),
        provider.get_key("k1"),
    );
    assert!(a.is_err() && b.is_err() && c.is_err() && d.is_err());
    assert_eq!(server.hits(), 1, "no fetch inside the wait");

    step_clock(FIRST_RETRY_WAIT).await;
    assert!(provider.get_key("k1").await.is_err());
    assert_eq!(server.hits(), 2);
    step_clock(FIRST_RETRY_WAIT).await;
    assert!(provider.get_key("k1").await.is_err());
    assert_eq!(server.hits(), 2, "no fetch inside the doubled wait");

    step_clock(FIRST_RETRY_WAIT).await;
    *server.failing.write() = false;
    provider.get_key("k1").await.unwrap();
    assert_eq!(server.hits(), 3);
}

#[test]
fn the_wait_behind_a_failed_fetch_doubles_up_to_its_cap() {
    let mut last: Option<FailedFetch> = None;
    let mut waits = Vec::new();
    for _ in 0..9 {
        let wait = FailedFetch::next_wait(last.as_ref());
        waits.push(wait.as_secs());
        last = Some(FailedFetch {
            at: tokio::time::Instant::now(),
            wait,
            error: JwksError::JwksFetch(String::new()),
        });
    }
    assert_eq!(waits, [1, 2, 4, 8, 16, 32, 60, 60, 60]);
}

async fn step_clock(by: Duration) {
    tokio::time::pause();
    tokio::time::advance(by).await;
    tokio::time::resume();
}

#[tokio::test]
async fn an_expiry_refresh_and_an_unknown_kid_refresh_cache_the_fetched_set_alike() {
    let server = JwksServer::start(&["k1"]).await;
    let provider = server.provider();
    let cached_kids = |provider: &JwksProvider| -> Vec<String> {
        let cache = provider.cache.read();
        let cached = cache.as_ref().unwrap();
        assert!(!cached.is_expired());
        let mut kids: Vec<String> = cached.keys.keys().cloned().collect();
        kids.sort();
        kids
    };
    provider.get_key("k1").await.unwrap();
    assert_eq!(cached_kids(&provider), ["k1"]);

    *server.keys.write() = vec!["k2"];
    *provider.last_fetch_attempt.lock() =
        Some(tokio::time::Instant::now() - UNKNOWN_KID_REFRESH_INTERVAL);
    provider.get_key("k2").await.unwrap();
    assert_eq!(cached_kids(&provider), ["k2"]);
    assert_eq!(server.hits(), 2);

    *server.keys.write() = vec!["k3"];
    provider.cache.write().as_mut().unwrap().fetched_at =
        Instant::now() - TTL - Duration::from_secs(1);
    provider.get_key("k3").await.unwrap();
    assert_eq!(cached_kids(&provider), ["k3"]);
    assert_eq!(server.hits(), 3);
}

const TTL: Duration = Duration::from_secs(3600);

/// A refusal within one chunk past the limit shows the body was stopped as it was read; a
/// read-then-check would report the whole body.
#[expect(
    clippy::disallowed_methods,
    reason = "the server lives exactly as long as the test"
)]
async fn chunked_server(chunks: usize) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut head = vec![0u8; 4096];
        let _ = socket.read(&mut head).await;
        let _ = socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n",
            )
            .await;
        let chunk = vec![b'['; 64 * 1024];
        for _ in 0..chunks {
            if socket
                .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                .await
                .is_err()
                || socket.write_all(&chunk).await.is_err()
                || socket.write_all(b"\r\n").await.is_err()
            {
                return;
            }
        }
        let _ = socket.write_all(b"0\r\n\r\n").await;
    });
    origin
}

#[tokio::test]
async fn a_chunked_key_set_past_the_limit_is_refused_as_it_is_read() {
    let origin = chunked_server(20).await; // 1.25 MiB over a 1 MiB limit
    let provider = JwksProvider::new(format!("{origin}/jwks.json"), TTL).unwrap();
    let err = provider.get_key("k1").await.unwrap_err();
    assert!(
        matches!(err, JwksError::ResponseTooLarge(read, max) if read > max && read <= max + 64 * 1024 && max == MAX_JWKS_RESPONSE_SIZE),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_chunked_discovery_document_past_the_limit_is_refused_as_it_is_read() {
    let origin = chunked_server(20).await;
    let Err(err) = JwksProvider::from_issuer(&origin, TTL).await else {
        panic!("a chunked discovery document past the limit must be refused");
    };
    assert!(
        matches!(err, JwksError::ResponseTooLarge(read, max) if read > max && read <= max + 64 * 1024 && max == MAX_JWKS_RESPONSE_SIZE),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_discovery_document_for_another_issuer_is_refused() {
    let origin = discovery_server(|origin| format!("{origin}/another-tenant")).await;
    let other = format!("{origin}/another-tenant");

    let Err(err) = JwksProvider::from_issuer(&origin, TTL).await else {
        panic!("a discovery document for another issuer must be refused");
    };

    assert!(
        matches!(
            &err,
            JwksError::IssuerMismatch { configured, discovered }
                if configured == &origin && discovered == &other
        ),
        "{err:?}"
    );
    let message = err.to_string();
    assert!(
        message.contains(&format!("{other:?}")) && message.contains(&format!("{origin:?}")),
        "{message}"
    );
}

#[tokio::test]
async fn a_discovery_document_for_the_configured_issuer_is_accepted() {
    let origin = discovery_server(str::to_string).await;

    let provider = JwksProvider::from_issuer(&origin, TTL).await.unwrap();

    assert_eq!(provider.jwks_uri, format!("{origin}/jwks.json"));
}

#[tokio::test]
async fn an_issuer_with_a_terminating_slash_is_compared_as_configured() {
    let origin = discovery_server(|origin| format!("{origin}/")).await;

    let provider = JwksProvider::from_issuer(&format!("{origin}/"), TTL)
        .await
        .unwrap();
    assert_eq!(provider.jwks_uri, format!("{origin}/jwks.json"));

    let Err(err) = JwksProvider::from_issuer(&origin, TTL).await else {
        panic!("a document naming the issuer with a slash is not for the issuer without it");
    };
    assert!(matches!(err, JwksError::IssuerMismatch { .. }), "{err:?}");
}

/// Without the `identity` header the server sends a gzip body, which the client, built without
/// decoders, cannot parse.
#[tokio::test]
async fn the_client_names_identity_so_a_server_compressing_unasked_answers_in_the_clear() {
    use axum::{
        http::{
            header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE},
            HeaderMap,
        },
        response::{IntoResponse, Response},
    };
    const GZIPPED_KEY_SET: &[u8] = &[
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xab, 0x56, 0xca, 0x4e, 0xad,
        0x2c, 0x56, 0xb2, 0x8a, 0x8e, 0xad, 0x05, 0x00, 0xef, 0x67, 0x88, 0x2a, 0x0b, 0x00, 0x00,
        0x00,
    ];
    fn respond(headers: HeaderMap) -> Response {
        let names_identity = headers
            .get(ACCEPT_ENCODING)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| {
                value
                    .split(',')
                    .any(|coding| coding.trim().eq_ignore_ascii_case("identity"))
            });
        if names_identity {
            let (n, e) = rsa_components();
            return Json(json!({ "keys": [
                { "kty": "RSA", "use": "sig", "alg": "RS256", "kid": "k1", "n": n, "e": e }
            ] }))
            .into_response();
        }
        (
            [
                (CONTENT_TYPE, "application/json"),
                (CONTENT_ENCODING, "gzip"),
            ],
            GZIPPED_KEY_SET,
        )
            .into_response()
    }
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "http://127.0.0.1:{}/jwks.json",
        listener.local_addr().unwrap().port()
    );
    let app = Router::new().route(
        "/jwks.json",
        get(|headers: HeaderMap| async move { respond(headers) }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "the server lives exactly as long as the test"
    )]
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let provider = JwksProvider::new(url, Duration::from_secs(3600)).unwrap();
    let key = provider.get_key("k1").await.unwrap();
    assert_eq!(key.jwk.common.key_id.as_deref(), Some("k1"));
}

#[test]
fn decoding_key_rejects_unknown_or_malformed_jwk_key_type() {
    for (raw, expected_kty) in [
        (
            json!({ "kty": "AKP", "kid": "unknown-1", "alg": "RS256" }),
            "AKP",
        ),
        (
            json!({ "kty": "RSA", "kid": "malformed-rsa", "alg": "RS256", "n": "abc" }),
            "RSA",
        ),
    ] {
        let jwk: Jwk = serde_json::from_value(raw).unwrap();
        assert!(
            matches!(jwk.algorithm, AlgorithmParameters::Other(_)),
            "expected AlgorithmParameters::Other for {expected_kty}, got {:?}",
            jwk.algorithm
        );

        let err = decoding_key(&jwk).unwrap_err();
        assert!(
            matches!(&err, JwtValidatorError::ValidationFailed(msg) if msg.contains(expected_kty)),
            "expected ValidationFailed naming {expected_kty}, got {err:?}"
        );
    }
}
