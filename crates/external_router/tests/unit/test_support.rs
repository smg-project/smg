use std::{
    fmt,
    net::{Ipv4Addr, SocketAddr},
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use axum::{
    body::to_bytes,
    http::{header::CONTENT_TYPE, HeaderMap, StatusCode},
    response::Response,
    Router,
};
use openai_protocol::worker::ProviderType;
use rustls::crypto::ring::default_provider;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

use crate::{
    error,
    worker::{self, ExternalWorker, LoadHold, SelectWorkerRequest, WorkerSource, WorkerStats},
    RetryConfig,
};

/// A worker URL with credentials, at a port nobody listens on: a request to it fails at the
/// connection, and every line written on the way must show the address as [`MASKED_WORKER_URL`].
pub(crate) const CREDENTIALED_WORKER_URL: &str = "https://user:secret@127.0.0.1:1";

pub(crate) const MASKED_WORKER_URL: &str = "https://***@127.0.0.1:1";

/// For `logs_assert`: one line at `level` holds every one of `parts`.
pub(crate) fn a_line_holds<'a>(
    level: &'a str,
    parts: &'a [&str],
) -> impl Fn(&[&str]) -> Result<(), String> + 'a {
    move |lines| {
        let found = lines.iter().any(|line| {
            line.contains(&format!(" {level} ")) && parts.iter().all(|part| line.contains(part))
        });
        found
            .then_some(())
            .ok_or_else(|| format!("no {level} line holds {parts:?}"))
    }
}

/// For `logs_assert`: a line quotes `text`, and every line that does is at DEBUG.
pub(crate) fn only_debug_quotes(text: &str) -> impl Fn(&[&str]) -> Result<(), String> + '_ {
    move |lines| {
        let mut quoting = lines.iter().filter(|line| line.contains(text)).peekable();
        if quoting.peek().is_none() {
            return Err(format!("no line quotes {text:?}"));
        }
        match quoting.find(|line| !line.contains(" DEBUG ")) {
            Some(line) => Err(format!("a line above DEBUG quotes {text:?}: {line}")),
            None => Ok(()),
        }
    }
}

pub(crate) mod realtime_frames {
    pub(crate) const ERROR_FRAME: &str = r#"{"type":"error","event_id":"event_1","error":{"type":"invalid_request_error","code":"rate_limit_exceeded","message":"Rate limit reached for realtime-model in organization org-abc123 project proj_xyz789 on tokens per min (TPM): Limit 40000, Used 39500, Requested 1000.","param":null,"event_id":null}}"#;

    pub(crate) const RELAYED_ERROR_FRAME: &str = r#"{"type":"error","event_id":"event_1","error":{"type":"invalid_request_error","code":"rate_limit_exceeded","message":"Rate limit reached for realtime-model in on tokens per min (TPM): Limit 40000, Used 39500, Requested 1000.","param":null,"event_id":null}}"#;

    pub(crate) const PLAIN_ERROR_FRAME: &str = r#"{"type":"error","event_id":"event_3","error":{"type":"invalid_request_error","code":"invalid_event","message":"The 'type' field is missing.","param":null,"event_id":"event_567"}}"#;

    pub(crate) const TRANSCRIPTION_FAILED_FRAME: &str = r#"{"type":"conversation.item.input_audio_transcription.failed","event_id":"event_4","item_id":"item_2","content_index":0,"error":{"type":"transcription_error","code":"rate_limit_exceeded","message":"Rate limit reached for transcription-model in organization org-abc123 project proj_xyz789 on requests per min (RPM): Limit 50, Used 50, Requested 1.","param":null}}"#;

    pub(crate) const RELAYED_TRANSCRIPTION_FAILED_FRAME: &str = r#"{"type":"conversation.item.input_audio_transcription.failed","event_id":"event_4","item_id":"item_2","content_index":0,"error":{"type":"transcription_error","code":"rate_limit_exceeded","message":"Rate limit reached for transcription-model in on requests per min (RPM): Limit 50, Used 50, Requested 1.","param":null}}"#;

    pub(crate) const DELTA_FRAME: &str = r#"{"type":"response.output_text.delta","event_id":"event_2","response_id":"resp_1","item_id":"item_1","output_index":0,"content_index":0,"delta":"in organization org-abc123 project proj_xyz789"}"#;
}

pub(crate) fn http_client() -> reqwest::Client {
    http_client_with_deadline(Duration::from_secs(5))
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test binary's client factory; the process TLS crypto provider is installed first"
)]
pub(crate) fn http_client_with_deadline(deadline: Duration) -> reqwest::Client {
    let _ = default_provider().install_default();
    reqwest::Client::builder()
        .timeout(deadline)
        .build()
        .expect("a client")
}

pub(crate) fn upstream(
    status: u16,
    content_type: Option<&str>,
    body: impl Into<reqwest::Body>,
) -> reqwest::Response {
    let mut builder = http::Response::builder().status(status);
    if let Some(ct) = content_type {
        builder = builder.header(CONTENT_TYPE, ct);
    }
    reqwest::Response::from(builder.body(body.into()).expect("a response"))
}

pub(crate) async fn text_of(response: Response) -> String {
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("a body");
    String::from_utf8(bytes.to_vec()).expect("utf-8")
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
pub(crate) async fn answering(status: u16, body: &'static str, cut_short: bool) -> SocketAddr {
    let status = StatusCode::from_u16(status).expect("a status code");
    let declared = body.len() + usize::from(cut_short);
    let answer = format!(
        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\n\
         content-length: {declared}\r\nconnection: close\r\n\r\n{body}"
    );
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("the bound address");
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut request = [0_u8; 4096];
            // The answer follows the request and the close follows the client's: closing over
            // unread bytes resets the connection and may lose the answer.
            if stream.read(&mut request).await.is_ok()
                && stream.write_all(answer.as_bytes()).await.is_ok()
                && stream.shutdown().await.is_ok()
            {
                while stream.read(&mut request).await.is_ok_and(|read| read > 0) {}
            }
        }
    });
    addr
}

/// One credential case for a worker's provider, a card provider, and the path.
#[cfg(feature = "openai")]
pub(crate) struct CredentialCase {
    pub(crate) worker: Option<ProviderType>,
    pub(crate) card: Option<ProviderType>,
    pub(crate) path: &'static str,
    pub(crate) lone_gemini_key: bool,
    pub(crate) expected: &'static str,
}

#[cfg(feature = "openai")]
impl CredentialCase {
    pub(crate) fn headers(&self) -> HeaderMap {
        let mut headers = HeaderMap::from_iter([(
            http::HeaderName::from_static("x-goog-api-key"),
            http::HeaderValue::from_static("native-key"),
        )]);
        if !self.lone_gemini_key {
            headers.insert(
                http::header::AUTHORIZATION,
                http::HeaderValue::from_static("Bearer caller-key"),
            );
        }
        headers
    }
}

#[cfg(feature = "openai")]
pub(crate) fn credential_cases() -> Vec<CredentialCase> {
    vec![
        CredentialCase {
            worker: Some(ProviderType::OpenAI),
            card: None,
            path: "/anthropic",
            lone_gemini_key: false,
            expected: "authorization: Bearer caller-key",
        },
        CredentialCase {
            worker: Some(ProviderType::OpenAI),
            card: None,
            path: "/googleapis.com",
            lone_gemini_key: true,
            expected: "authorization: Bearer worker-key",
        },
        CredentialCase {
            worker: Some(ProviderType::XAI),
            card: None,
            path: "/anthropic",
            lone_gemini_key: false,
            expected: "authorization: Bearer caller-key",
        },
        CredentialCase {
            worker: Some(ProviderType::Custom("own".to_owned())),
            card: None,
            path: "/anthropic",
            lone_gemini_key: false,
            expected: "authorization: Bearer caller-key",
        },
        CredentialCase {
            worker: Some(ProviderType::Anthropic),
            card: Some(ProviderType::OpenAI),
            path: "",
            lone_gemini_key: false,
            expected: "authorization: Bearer caller-key",
        },
        CredentialCase {
            worker: Some(ProviderType::Gemini),
            card: Some(ProviderType::OpenAI),
            path: "/googleapis.com",
            lone_gemini_key: true,
            expected: "x-goog-api-key: native-key",
        },
        CredentialCase {
            worker: None,
            card: Some(ProviderType::Anthropic),
            path: "",
            lone_gemini_key: false,
            expected: "authorization: Bearer caller-key",
        },
        CredentialCase {
            worker: None,
            card: Some(ProviderType::Gemini),
            path: "/googleapis.com",
            lone_gemini_key: false,
            expected: "x-goog-api-key: native-key",
        },
    ]
}

/// An upstream that answers `answer` to every request and keeps the credential headers of each.
#[cfg_attr(
    not(feature = "openai"),
    expect(dead_code, reason = "read by the OpenAI paths' tests alone")
)]
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
pub(crate) async fn keeping_credentials(
    answer: &'static str,
) -> (SocketAddr, Arc<Mutex<Vec<String>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let keep = Arc::clone(&seen);
    let app = Router::new().fallback(move |headers: HeaderMap| {
        for name in ["authorization", "x-api-key", "x-goog-api-key"] {
            for value in headers.get_all(name) {
                let value = value.to_str().expect("an ascii credential");
                keep.lock()
                    .expect("the credentials")
                    .push(format!("{name}: {value}"));
            }
        }
        async move { answer }
    });
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("the bound address");
    tokio::spawn(async move { axum::serve(listener, app).await.expect("the stub serves") });
    (addr, seen)
}

pub(crate) struct StubWorker {
    url: String,
    redacted: String,
    healthy: bool,
    client: Arc<reqwest::Client>,
    api_key: Option<String>,
    worker_provider: Option<ProviderType>,
    card_provider: Option<ProviderType>,
}

impl StubWorker {
    pub(crate) fn at(url: &str) -> Arc<dyn ExternalWorker> {
        Self::with_client(url, http_client())
    }

    pub(crate) fn with_client(url: &str, client: reqwest::Client) -> Arc<dyn ExternalWorker> {
        Arc::new(Self {
            url: url.to_string(),
            redacted: worker::redacted_url(url).into_owned(),
            healthy: true,
            client: Arc::new(client),
            api_key: None,
            worker_provider: None,
            card_provider: None,
        })
    }

    #[cfg(feature = "openai")]
    pub(crate) fn for_case(url: &str, case: &CredentialCase) -> Arc<dyn ExternalWorker> {
        Arc::new(Self {
            url: url.to_string(),
            redacted: worker::redacted_url(url).into_owned(),
            healthy: true,
            client: Arc::new(http_client()),
            api_key: Some("worker-key".to_owned()),
            worker_provider: case.worker.clone(),
            card_provider: case.card.clone(),
        })
    }

    #[cfg_attr(
        not(feature = "openai"),
        expect(dead_code, reason = "read by the health answers' tests alone")
    )]
    pub(crate) fn unhealthy_at(url: &str) -> Arc<dyn ExternalWorker> {
        Arc::new(Self {
            url: url.to_string(),
            redacted: worker::redacted_url(url).into_owned(),
            healthy: false,
            client: Arc::new(http_client()),
            api_key: None,
            worker_provider: None,
            card_provider: None,
        })
    }
}

impl fmt::Debug for StubWorker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StubWorker")
            .field("url", &self.url)
            .field("healthy", &self.healthy)
            .finish()
    }
}

impl ExternalWorker for StubWorker {
    fn url(&self) -> &str {
        &self.url
    }

    fn redacted_url(&self) -> &str {
        &self.redacted
    }

    fn api_key(&self) -> Option<&String> {
        self.api_key.as_ref()
    }

    fn model_id(&self) -> &str {
        "m"
    }

    fn is_healthy(&self) -> bool {
        self.healthy
    }

    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType> {
        self.card_provider
            .as_ref()
            .filter(|_| model_id == "m")
            .or(self.worker_provider.as_ref())
    }

    fn default_provider(&self) -> Option<&ProviderType> {
        self.worker_provider.as_ref()
    }

    fn record_outcome(&self, _status_code: u16) {}

    fn http_client(&self) -> Arc<reqwest::Client> {
        Arc::clone(&self.client)
    }

    fn hold_load(&self, _headers: Option<&HeaderMap>) -> LoadHold {
        Box::new(())
    }
}

#[cfg_attr(
    not(any(feature = "anthropic", feature = "openai", feature = "gemini")),
    expect(
        dead_code,
        reason = "read by the health answers', the Gemini step's and the Messages tool loop's tests alone"
    )
)]
#[derive(Debug, Default)]
pub(crate) struct StubWorkers(pub(crate) Vec<Arc<dyn ExternalWorker>>);

#[async_trait]
impl WorkerSource for StubWorkers {
    async fn select(
        &self,
        _req: &SelectWorkerRequest<'_>,
    ) -> Result<Arc<dyn ExternalWorker>, Response> {
        Err(error::service_unavailable(
            "service_unavailable",
            "No worker selected",
        ))
    }

    fn retry_config(&self, _model_id: &str) -> Option<RetryConfig> {
        None
    }

    fn stats(&self) -> WorkerStats {
        WorkerStats::default()
    }

    fn external_workers(&self) -> Vec<Arc<dyn ExternalWorker>> {
        self.0.clone()
    }
}

/// Holds both ends of a connection to the port, so it stays taken while nothing listens there.
#[must_use = "the address is refused only while this value lives"]
pub(crate) struct RefusedAddress {
    _connection: (std::net::TcpStream, std::net::TcpStream),
    addr: SocketAddr,
}

impl RefusedAddress {
    pub(crate) fn reserve() -> Self {
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .expect("a loopback port of the system's choice");
        let addr = listener.local_addr().expect("the bound address");
        let dialed = std::net::TcpStream::connect(addr).expect("the listener answers");
        let (accepted, _) = listener.accept().expect("the listener accepts");
        Self {
            _connection: (dialed, accepted),
            addr,
        }
    }

    pub(crate) fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub(crate) fn port(&self) -> u16 {
        self.addr.port()
    }
}

#[cfg(test)]
mod tests {
    use std::io::ErrorKind;

    use tokio::net::TcpSocket;

    use super::RefusedAddress;

    #[test]
    fn the_held_port_is_one_a_listener_may_bind_beside() {
        let refused = RefusedAddress::reserve();
        let socket = TcpSocket::new_v4().expect("a TCP socket");
        socket.set_reuseaddr(true).expect("address reuse");
        socket.bind(refused.addr()).expect(
            "only a port a bind owns takes this: a dial never picks such a port as its own source",
        );
    }

    #[test]
    fn the_address_keeps_its_port() {
        let refused = RefusedAddress::reserve();
        let taken = TcpSocket::new_v4()
            .expect("a TCP socket")
            .bind(refused.addr())
            .expect_err("the port is held");
        assert_eq!(taken.kind(), ErrorKind::AddrInUse, "{taken}");
        assert_eq!(refused.addr().port(), refused.port());
    }

    #[test]
    fn the_address_refuses_connections() {
        let refused = RefusedAddress::reserve();
        let error =
            std::net::TcpStream::connect(refused.addr()).expect_err("nothing answers there");
        assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");
    }
}

pub(crate) mod counting_alloc {
    #![expect(
        unsafe_code,
        reason = "a counting global allocator is the only way to see what a call allocated; test builds only"
    )]

    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
    };

    thread_local! {
        static CALLS: Cell<usize> = const { Cell::new(0) };
        static BYTES: Cell<usize> = const { Cell::new(0) };
    }

    pub(crate) fn calls() -> usize {
        CALLS.with(Cell::get)
    }

    pub(crate) fn bytes() -> usize {
        BYTES.with(Cell::get)
    }

    fn count(bytes: usize) {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        BYTES.with(|total| total.set(total.get() + bytes));
    }

    struct Counting;

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            count(layout.size());
            // SAFETY: the caller's layout contract, forwarded to the system allocator.
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: `ptr` came from `alloc` or `realloc` with this layout.
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            count(new_size.saturating_sub(layout.size()));
            // SAFETY: `ptr` came from this allocator with `layout`; the new size is the caller's.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static GLOBAL: Counting = Counting;

    #[test]
    fn the_count_follows_this_threads_allocation_calls() {
        let before = calls();
        let before_bytes = bytes();
        let mut bytes_held: Vec<u8> = Vec::with_capacity(8);
        assert_eq!(calls() - before, 1, "one allocation");
        assert_eq!(bytes() - before_bytes, 8, "the allocation's bytes");
        bytes_held.extend(std::iter::repeat_n(0u8, 64));
        assert_eq!(calls() - before, 2, "one reallocation on top");
        assert_eq!(bytes() - before_bytes, 64, "the reallocation's growth once");
        drop(bytes_held);
        assert_eq!(calls() - before, 2, "a free is not counted");
        assert_eq!(bytes() - before_bytes, 64, "a free takes nothing back");
    }
}
