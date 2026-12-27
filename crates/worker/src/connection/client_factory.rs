//! reqwest's `rustls-no-provider` feature makes a client build panic when no provider is installed;
//! the direct constructors are disallowed by `clippy.toml` everywhere but here.

use reqwest::header::{HeaderMap, HeaderValue, ACCEPT_ENCODING};
use rustls::crypto::{ring, CryptoProvider};

/// Installs `ring` as the process-level rustls crypto provider, unless one is installed already.
pub fn install_crypto_provider() {
    if CryptoProvider::get_default().is_none() {
        // An error here means another thread installed one in between, which is the outcome wanted.
        let _ = ring::default_provider().install_default();
    }
}

/// The relays pass a body through and drop `content-encoding`, and the client has no decoders, so a
/// coded body would arrive unlabelled (RFC 9110, section 12.5.3).
fn default_request_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(ACCEPT_ENCODING, HeaderValue::from_static("identity"));
    headers
}

/// Panics where the environment holds no root certificate; such a caller builds through
/// [`build_client`](super::http_client::build_client).
#[expect(
    clippy::panic,
    reason = "the same panic as `reqwest::Client::new`: the form admits no error, and a host with no root certificate builds no client"
)]
pub fn http_client() -> reqwest::Client {
    match http_client_builder().build() {
        Ok(client) => client,
        Err(error) => panic!("the HTTP client with the defaults did not build: {error}"),
    }
}

/// A client builder that asks for uncoded bodies (`accept-encoding: identity`), with the process
/// crypto provider installed.
#[expect(
    clippy::disallowed_methods,
    reason = "the crate's one direct client construction; the process TLS crypto provider is installed first"
)]
pub fn http_client_builder() -> reqwest::ClientBuilder {
    install_crypto_provider();
    reqwest::Client::builder().default_headers(default_request_headers())
}

/// A client builder that asks for uncoded bodies and follows no redirect, for a client of a worker
/// or an upstream.
pub fn worker_client_builder() -> reqwest::ClientBuilder {
    http_client_builder().redirect(reqwest::redirect::Policy::none())
}

/// A blocking client with reqwest's defaults, the process provider installed.
#[expect(
    clippy::disallowed_methods,
    reason = "the crate's one direct client construction; the process TLS crypto provider is installed first"
)]
pub fn blocking_http_client() -> reqwest::blocking::Client {
    install_crypto_provider();
    reqwest::blocking::Client::new()
}

#[cfg(test)]
mod tests {
    use tokio::sync::mpsc;

    use super::*;

    #[tokio::test]
    async fn every_client_names_identity_as_its_accepted_content_coding() {
        let (tx, mut rx) = mpsc::unbounded_channel::<HeaderMap>();
        let app = axum::Router::new().route(
            "/",
            axum::routing::get(move |headers: HeaderMap| {
                let tx = tx.clone();
                async move {
                    let _ = tx.send(headers);
                    "ok"
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let with_timeout = http_client_builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap();
        for client in [http_client(), with_timeout] {
            let response = client.get(format!("http://{addr}/")).send().await.unwrap();
            assert_eq!(response.status(), 200);
            let seen = rx.recv().await.unwrap();
            assert_eq!(
                seen.get(ACCEPT_ENCODING).map(|v| v.to_str().unwrap()),
                Some("identity")
            );
        }
    }
}
