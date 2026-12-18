#[cfg(unix)]
use std::os::unix::fs::{symlink, PermissionsExt};
#[cfg(unix)]
use std::path::Component;
use std::{
    fmt, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::Context;
use hf_hub::{
    api::tokio::{Api, ApiBuilder, ApiError, ApiRepo},
    Cache, CacheRepo,
};

const HF_TOKEN_ENV: &str = "HF_TOKEN";

/// The Hub client has no timeout of its own; a failure is not cached, so a bound under a slow Hub's
/// cold fetch would refuse every request for that model.
const HUB_FETCH_TIMEOUT: Duration = Duration::from_secs(30);

/// Above this announced size the fetch fails, nothing downloaded or cached.
const MAX_HUB_FILE_BYTES: usize = 64 << 20;

/// Resolve a model source to a local directory containing `config.json` (or
/// `tekken.json` for Mistral-native checkpoints that ship no `config.json`).
///
/// A local directory with `config.json` or `tekken.json` is returned as-is.
/// A file (a tokenizer file) resolves to its directory when either config file
/// is beside it. Any other source that names a path fails as a
/// [`LocalSourceWithoutConfig`]; the Hub is never asked for a path.
/// Otherwise the source is a HuggingFace model ID: `config.json` and the processor configs the
/// checkpoint ships are downloaded to the local HF cache. When the Hub answers 404 for
/// `config.json`, `tekken.json` is fetched instead. A processor config the Hub answers 404
/// for is one the checkpoint does not ship, and the directory is complete without it. Any other
/// failure (no answer, a 5xx, a denied token) fails the resolution, so the caller never reads an
/// incomplete directory as a checkpoint without the file.
pub async fn resolve_model_config_dir(source: &str) -> anyhow::Result<PathBuf> {
    resolve_within(source, HUB_FETCH_TIMEOUT).await
}

fn has_local_model_config(dir: &Path) -> bool {
    dir.join("config.json").exists() || dir.join("tekken.json").exists()
}

/// [`resolve_model_config_dir`] with each Hub fetch under `bound`.
async fn resolve_within(source: &str, bound: Duration) -> anyhow::Result<PathBuf> {
    let path = Path::new(source);
    if has_local_model_config(path) {
        return Ok(path.to_path_buf());
    }
    let beside = path
        .parent()
        .filter(|dir| path.is_file() && has_local_model_config(dir));
    if let Some(dir) = beside {
        return Ok(dir.to_path_buf());
    }
    if is_local_source(source) {
        return Err(LocalSourceWithoutConfig {
            source: source.to_string(),
            present: path.exists(),
        }
        .into());
    }

    let hub = HubRepo::open(source)?;

    let config_path = match tokio::time::timeout(bound, hub.fetch("config.json")).await {
        Ok(Ok(path)) => path,
        Ok(Err(error)) if is_absent(&error) => {
            // Mistral-native checkpoints ship `tekken.json` without `config.json`.
            // Fall back only when the Hub confirms `config.json` is absent (404).
            match tokio::time::timeout(bound, hub.fetch("tekken.json")).await {
                Ok(Ok(path)) => {
                    return path.parent().map(Path::to_path_buf).ok_or_else(|| {
                        anyhow::anyhow!("Invalid HF cache path for model '{source}'")
                    });
                }
                Ok(Err(tekken_error)) if is_absent(&tekken_error) || is_refused(&tekken_error) => {
                    return Err(unreadable(source, "config.json", error));
                }
                Ok(Err(tekken_error)) => {
                    return Err(HubFetchError::failed(source, "tekken.json", &tekken_error).into());
                }
                Err(_) => return Err(HubFetchError::elapsed(source, "tekken.json", bound).into()),
            }
        }
        // The Hub's 401/403 without access (repository missing or gated) is a
        // checkpoint this caller cannot read: the request's error, not a Hub failure.
        Ok(Err(error)) if is_refused(&error) => {
            return Err(unreadable(source, "config.json", error));
        }
        Ok(Err(error)) => return Err(HubFetchError::failed(source, "config.json", &error).into()),
        Err(_) => return Err(HubFetchError::elapsed(source, "config.json", bound).into()),
    };

    // Processor configs: a checkpoint ships those of its modalities; the Hub's 404 means this one
    // is not shipped, which the processor takes as absent. A 401/403 is the caller's missing
    // access (the Hub answers it for every file of a gated repository, and a cached config.json
    // proves nothing about access): the request's error, as on config.json. Any other failure,
    // an elapsed bound included, leaves the directory incomplete and fails the resolution; the
    // next one fetches the file again, the files already fetched coming from the cache.
    for config_file in [
        "preprocessor_config.json",
        "image_preprocessing.json",
        "video_preprocessor_config.json",
        "processor_config.json",
    ] {
        match tokio::time::timeout(bound, hub.fetch(config_file)).await {
            Ok(Ok(_)) => {}
            Ok(Err(error)) if is_absent(&error) => {}
            Ok(Err(error)) if is_refused(&error) => {
                return Err(unreadable(source, config_file, error));
            }
            Ok(Err(error)) => return Err(HubFetchError::failed(source, config_file, &error).into()),
            Err(_) => return Err(HubFetchError::elapsed(source, config_file, bound).into()),
        }
    }

    config_path
        .parent()
        .map(|p| p.to_path_buf())
        .ok_or_else(|| anyhow::anyhow!("Invalid HF cache path for model '{source}'"))
}

fn is_local_source(source: &str) -> bool {
    let path = Path::new(source);
    path.is_absolute()
        || source.starts_with("./")
        || source.starts_with("../")
        || source.starts_with('~')
        || source.matches('/').count() > 1
        || path.exists()
}

struct HubRepo {
    api: Api,
    repo: ApiRepo,
    cache: CacheRepo,
}

impl HubRepo {
    /// The Hub client from the environment (`HF_ENDPOINT`, `HF_HOME`, the
    /// cache's token file, `HF_TOKEN` over it) and the checkpoint `source`'s
    /// repository on it and in the cache.
    fn open(source: &str) -> anyhow::Result<Self> {
        let mut builder = ApiBuilder::from_env();
        if let Ok(token) = std::env::var(HF_TOKEN_ENV) {
            if !token.is_empty() {
                builder = builder.with_token(Some(token));
            }
        }
        let api = builder
            .build()
            .context("Failed to build HuggingFace API client")?;
        let repo = api.model(source.to_string());
        // The client keeps its cache to itself; this one is the same cache,
        // read from `HF_HOME` the way the client reads it.
        let cache = Cache::from_env().model(source.to_string());
        Ok(Self { api, repo, cache })
    }

    /// The local path of `filename`: the cached file (no request), else the file fetched into the
    /// cache as the client lays it out. Both requests are awaited here, not in the client's
    /// download, which detaches a task per chunk: a fetch dropped at its bound leaves no task
    /// behind. A size announced above [`MAX_HUB_FILE_BYTES`] fails before the body GET; the body
    /// is read at most one byte past the announced size, and a body of another length fails with
    /// nothing written (a cut close-delimited answer would be cached under the etag).
    async fn fetch(&self, filename: &str) -> Result<PathBuf, ApiError> {
        if let Some(path) = self.cache.get(filename) {
            return Ok(path);
        }
        let url = self.repo.url(filename);
        let metadata = self.api.metadata(&url).await?;
        if metadata.size() > MAX_HUB_FILE_BYTES {
            return Err(io::Error::other(format!(
                "{filename}: the Hub announced {} bytes, above the {MAX_HUB_FILE_BYTES} \
                 bytes of the ceiling",
                metadata.size()
            ))
            .into());
        }
        let mut response = self
            .api
            .client()
            .get(&url)
            .send()
            .await?
            .error_for_status()?;
        let limit = metadata.size() + 1;
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            body.extend_from_slice(&chunk[..chunk.len().min(limit - body.len())]);
            if body.len() == limit {
                break;
            }
        }
        if body.len() > metadata.size() {
            return Err(io::Error::other(format!(
                "{filename}: the Hub sent more than the {} bytes it announced",
                metadata.size()
            ))
            .into());
        }
        if body.len() != metadata.size() {
            return Err(io::Error::other(format!(
                "{filename}: the Hub sent {} of {} bytes",
                body.len(),
                metadata.size()
            ))
            .into());
        }
        let blob = self.cache.blob_path(metadata.etag());
        write_whole(&blob, &body)?;
        let pointer = self
            .cache
            .pointer_path(metadata.commit_hash())
            .join(filename);
        link_pointer(&pointer, &blob)?;
        self.cache.create_ref(metadata.commit_hash())?;
        Ok(pointer)
    }
}

/// Writes `content` to `path` whole or not at all: a temporary file beside
/// it, renamed into place, so a reader of the cache (another process
/// resolving the same checkpoint) never sees a partial blob.
fn write_whole(path: &Path, content: &[u8]) -> io::Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::other("a blob path has no directory"))?;
    fs::create_dir_all(dir)?;
    // The mode a created file gets (0o666 under the umask), as the client's own blobs have: the
    // cache is read by every user of it.
    #[cfg(unix)]
    let mut file = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o666))
        .tempfile_in(dir)?;
    #[cfg(not(unix))]
    let mut file = tempfile::Builder::new().tempfile_in(dir)?;
    file.write_all(content)?;
    file.persist(path).map_err(|error| error.error)?;
    Ok(())
}

fn link_pointer(pointer: &Path, blob: &Path) -> io::Result<()> {
    let dir = pointer
        .parent()
        .ok_or_else(|| io::Error::other("a snapshot path has no directory"))?;
    fs::create_dir_all(dir)?;
    if pointer.exists() {
        return Ok(());
    }
    #[cfg(unix)]
    let linked = symlink(relative_path(blob, dir), pointer);
    #[cfg(not(unix))]
    let linked = fs::hard_link(blob, pointer);
    match linked {
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        linked => linked,
    }
}

#[cfg(unix)]
fn relative_path(target: &Path, from: &Path) -> PathBuf {
    let mut target = target.components().peekable();
    let mut from = from.components().peekable();
    while target.peek().is_some() && target.peek() == from.peek() {
        target.next();
        from.next();
    }
    let mut relative: PathBuf = from.map(|_| Component::ParentDir).collect();
    relative.extend(target);
    relative
}

/// The message names the model, the file and the cause (URL included) for the log; a client is told
/// only that the model's configuration could not be fetched.
#[derive(Debug)]
pub struct HubFetchError {
    pub model: String,
    pub file: &'static str,
    pub cause: String,
}

impl HubFetchError {
    fn failed(model: &str, file: &'static str, error: &ApiError) -> Self {
        Self {
            model: model.to_string(),
            file,
            cause: describe(error),
        }
    }

    fn elapsed(model: &str, file: &'static str, bound: Duration) -> Self {
        Self {
            model: model.to_string(),
            file,
            cause: format!("no answer within {}s", bound.as_secs()),
        }
    }

    /// Whether `error` is, or wraps, a file the Hub failed to serve.
    pub fn is(error: &anyhow::Error) -> bool {
        error.chain().any(|cause| cause.is::<HubFetchError>())
    }
}

impl fmt::Display for HubFetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Failed to download {} for model '{}': {}",
            self.file, self.model, self.cause
        )
    }
}

impl std::error::Error for HubFetchError {}

/// Error for a source that names a local path, not a repository id, where this host finds no
/// `config.json`.
#[derive(Debug)]
pub struct LocalSourceWithoutConfig {
    source: String,
    present: bool,
}

impl LocalSourceWithoutConfig {
    /// Whether `error` is, or wraps, a local source without `config.json`.
    pub fn is(error: &anyhow::Error) -> bool {
        error
            .chain()
            .any(|cause| cause.is::<LocalSourceWithoutConfig>())
    }
}

impl fmt::Display for LocalSourceWithoutConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.present {
            write!(
                f,
                "no config.json in '{}', a path of this host: the Hub is not asked for it",
                self.source
            )
        } else {
            write!(
                f,
                "'{}' is not on this host: the Hub is not asked for a path",
                self.source
            )
        }
    }
}

impl std::error::Error for LocalSourceWithoutConfig {}

fn is_absent(error: &ApiError) -> bool {
    matches!(
        error,
        ApiError::RequestError(request)
            if request.status().is_some_and(|status| status.as_u16() == 404)
    )
}

/// Without access the Hub answers 401/403 for every file of a missing or gated repository, whether
/// or not the file exists: the caller's error, not a Hub failure.
fn is_refused(error: &ApiError) -> bool {
    matches!(
        error,
        ApiError::RequestError(request)
            if request
                .status()
                .is_some_and(|status| matches!(status.as_u16(), 401 | 403))
    )
}

fn unreadable(model: &str, file: &str, error: ApiError) -> anyhow::Error {
    anyhow::Error::new(error).context(format!("Failed to download {file} for model '{model}'"))
}

/// Each `ApiError` variant embeds its source's message, as `io::Error` does, so a plain walk of the
/// chain would write those twice.
fn describe(error: &ApiError) -> String {
    let mut message = error.to_string();
    let mut cause = std::error::Error::source(error);
    while let Some(next) = cause {
        let text = next.to_string();
        if !message.ends_with(&text) {
            message.push_str(": ");
            message.push_str(&text);
        }
        cause = next.source();
    }
    message
}

#[cfg(test)]
mod tests {
    use std::{
        ffi::OsString,
        io::{self, Read, Write},
        net::{TcpListener, TcpStream},
        path::Path,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc, Mutex, MutexGuard,
        },
        thread,
        time::{Duration, Instant},
    };

    use hf_hub::api::tokio::ApiError;

    #[cfg(unix)]
    use super::relative_path;
    use super::{
        describe, is_absent, is_refused, resolve_within, HubFetchError, MAX_HUB_FILE_BYTES,
    };

    /// hf-hub runs `error_for_status` on the answer.
    fn hub_answer(status: u16) -> ApiError {
        let answer = http::Response::builder()
            .status(status)
            .body("")
            .expect("a valid status code");
        let error = reqwest_hub::Response::from(answer)
            .error_for_status()
            .expect_err("a 4xx or 5xx answer is an error");
        ApiError::RequestError(error)
    }

    #[test]
    fn a_404_answer_is_an_absent_file() {
        assert!(is_absent(&hub_answer(404)));
    }

    #[test]
    fn a_401_or_403_is_a_refusal_and_nothing_else_is() {
        for status in [401, 403] {
            assert!(is_refused(&hub_answer(status)), "status {status}");
            assert!(!is_absent(&hub_answer(status)), "status {status}");
        }
        for status in [404, 429, 500, 502, 503, 504] {
            assert!(!is_refused(&hub_answer(status)), "status {status}");
        }
        assert!(!is_refused(&ApiError::IoError(io::Error::other(
            "connection reset"
        ))));
    }

    #[test]
    fn every_other_failure_is_a_fetch_that_failed() {
        for status in [429, 500, 502, 503, 504] {
            assert!(!is_absent(&hub_answer(status)), "status {status}");
            assert!(!is_refused(&hub_answer(status)), "status {status}");
        }
        assert!(!is_absent(&ApiError::IoError(io::Error::other(
            "connection reset"
        ))));
        assert!(!is_absent(&ApiError::TooManyRetries(Box::new(hub_answer(
            503
        )))));
    }

    #[test]
    fn a_file_the_hub_failed_to_serve_is_found_through_the_chain() {
        let failed = anyhow::Error::from(HubFetchError {
            model: "org/name".to_string(),
            file: "preprocessor_config.json",
            cause: "request error: HTTP status server error (503 Service Unavailable)".to_string(),
        })
        .context("Failed to resolve model config directory for 'org/name'");
        assert!(HubFetchError::is(&failed));
        assert_eq!(
            failed.root_cause().to_string(),
            "Failed to download preprocessor_config.json for model 'org/name': request error: \
             HTTP status server error (503 Service Unavailable)"
        );
        assert!(!HubFetchError::is(&anyhow::anyhow!("decode failed")));
    }

    #[derive(Debug)]
    struct Layered(&'static str, Option<Box<Layered>>);

    impl std::fmt::Display for Layered {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.0)
        }
    }

    impl std::error::Error for Layered {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.1
                .as_deref()
                .map(|cause| cause as &(dyn std::error::Error + 'static))
        }
    }

    #[test]
    fn the_description_writes_each_cause_once() {
        let status = describe(&hub_answer(503));
        assert!(status.starts_with("request error: "), "{status}");
        assert_eq!(
            status.matches("HTTP status server error (503").count(),
            1,
            "{status}"
        );

        let retries = describe(&ApiError::TooManyRetries(Box::new(hub_answer(503))));
        assert!(
            retries.starts_with("Too many retries: request error: "),
            "{retries}"
        );
        assert_eq!(retries.matches("503").count(), 1, "{retries}");

        let os = Layered("Connection refused (os error 111)", None);
        let connect = Layered(
            "tcp connect error: Connection refused (os error 111)",
            Some(Box::new(os)),
        );
        let client = Layered("client error (Connect)", Some(Box::new(connect)));
        let io = ApiError::IoError(io::Error::other(client));
        assert_eq!(
            describe(&io),
            "I/O error client error (Connect): tcp connect error: Connection refused (os error 111)"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_pointer_links_to_its_blob_relative_to_its_snapshot() {
        let repo = Path::new("/cache/hub/models--org--name");
        assert_eq!(
            relative_path(&repo.join("blobs/e1"), &repo.join("snapshots/c1")),
            Path::new("../../blobs/e1")
        );
        assert_eq!(
            relative_path(&repo.join("blobs/e1"), &repo.join("snapshots/c1/sub")),
            Path::new("../../../blobs/e1")
        );
    }

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const ETAG: &str = "etag-of-the-withheld-file";
    const ANNOUNCED_LEN: usize = 42;

    #[derive(Clone, Copy)]
    enum Body {
        Withheld,
        /// A close-delimited answer cut short, then closed: the client reads it as a complete body.
        Cut,
        Long,
    }

    struct StubHub {
        endpoint: String,
        requested: Arc<AtomicBool>,
        closed: Arc<AtomicBool>,
    }

    impl StubHub {
        fn start(body: Body, announced: usize) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            let endpoint = format!("http://{}", listener.local_addr().expect("local addr"));
            let requested = Arc::new(AtomicBool::new(false));
            let closed = Arc::new(AtomicBool::new(false));
            let flags = (requested.clone(), closed.clone());
            thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let (requested, closed) = flags.clone();
                    thread::spawn(move || answer(stream, body, announced, &requested, &closed));
                }
            });
            Self {
                endpoint,
                requested,
                closed,
            }
        }
    }

    fn answer(
        mut stream: TcpStream,
        body: Body,
        announced: usize,
        requested: &AtomicBool,
        closed: &AtomicBool,
    ) {
        let head = request_head(&mut stream);
        if head.contains("bytes=0-0\r\n") {
            let answer = format!(
                "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {COMMIT}\r\netag: \"{ETAG}\"\r\n\
                 content-range: bytes 0-0/{announced}\r\ncontent-length: 1\r\n\
                 connection: close\r\n\r\n{{"
            );
            let _ = stream.write_all(answer.as_bytes());
            return;
        }
        requested.store(true, Ordering::SeqCst);
        match body {
            Body::Withheld => {
                let answer = format!("HTTP/1.1 200 OK\r\ncontent-length: {announced}\r\n\r\n");
                let _ = stream.write_all(answer.as_bytes());
                let mut buf = [0u8; 256];
                while matches!(stream.read(&mut buf), Ok(read) if read > 0) {}
                closed.store(true, Ordering::SeqCst);
            }
            Body::Cut => {
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nconnection: close\r\n\r\n");
                let _ = stream.write_all(&vec![b'{'; announced / 4]);
            }
            Body::Long => {
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nconnection: close\r\n\r\n");
                let _ = stream.write_all(&vec![b'{'; announced * 2]);
                let mut buf = [0u8; 256];
                while matches!(stream.read(&mut buf), Ok(read) if read > 0) {}
            }
        }
    }

    fn request_head(stream: &mut TcpStream) -> String {
        let mut head = Vec::new();
        let mut buf = [0u8; 1024];
        while !head.windows(4).any(|window| window == b"\r\n\r\n") {
            match stream.read(&mut buf) {
                Ok(read) if read > 0 => head.extend_from_slice(&buf[..read]),
                _ => break,
            }
        }
        String::from_utf8_lossy(&head).into_owned()
    }

    /// The variables are process-wide: the tests that set them take turns.
    struct HubEnv {
        previous: Vec<(&'static str, Option<OsString>)>,
        _turn: MutexGuard<'static, ()>,
    }

    static HUB_ENV_TURN: Mutex<()> = Mutex::new(());

    impl HubEnv {
        fn set(home: &Path, endpoint: &str) -> Self {
            let turn = HUB_ENV_TURN
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let previous = ["HF_HOME", "HF_ENDPOINT"]
                .into_iter()
                .map(|name| (name, std::env::var_os(name)))
                .collect();
            std::env::set_var("HF_HOME", home);
            std::env::set_var("HF_ENDPOINT", endpoint);
            Self {
                previous,
                _turn: turn,
            }
        }
    }

    impl Drop for HubEnv {
        fn drop(&mut self) {
            for (name, value) in self.previous.drain(..) {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
    }

    /// The client closes a dropped request's connection from a task of its own, which needs the
    /// runtime.
    async fn holds_within(wait: Duration, mut condition: impl FnMut() -> bool) -> bool {
        let until = Instant::now() + wait;
        loop {
            if condition() {
                return true;
            }
            if Instant::now() >= until {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn a_fetch_whose_body_the_hub_withholds_ends_at_its_bound_with_nothing_behind() {
        let hub = StubHub::start(Body::Withheld, ANNOUNCED_LEN);
        let home = tempfile::tempdir().expect("a cache directory");
        let _env = HubEnv::set(home.path(), &hub.endpoint);
        let metrics = tokio::runtime::Handle::current().metrics();
        let tasks = metrics.num_alive_tasks();

        let bound = Duration::from_secs(2);
        let failed = resolve_within("cell/withheld", bound)
            .await
            .expect_err("the body never comes");
        let message = format!("{failed:#}");
        assert!(
            hub.requested.load(Ordering::SeqCst),
            "the Hub had the file's request before the bound elapsed: {message}"
        );
        assert!(HubFetchError::is(&failed), "{message}");
        assert!(
            message.contains("config.json") && message.contains("no answer within 2s"),
            "the error names the file and the elapsed bound: {message}"
        );

        let grace = Duration::from_secs(5);
        let closed = holds_within(grace, || hub.closed.load(Ordering::SeqCst)).await;
        assert!(
            closed,
            "the Hub still holds the fetch's connection {grace:?} after the bound, \
             with {} task(s) alive on the runtime against {tasks} before the fetch",
            metrics.num_alive_tasks()
        );
        assert!(
            holds_within(grace, || metrics.num_alive_tasks() == tasks).await,
            "{} task(s) alive on the runtime {grace:?} after the bound, {tasks} before the fetch",
            metrics.num_alive_tasks()
        );
        assert!(
            !home
                .path()
                .join("hub/models--cell--withheld/snapshots")
                .exists(),
            "nothing of the file is in the cache; the next resolution fetches it again"
        );
    }

    #[tokio::test]
    async fn a_body_cut_short_of_the_announced_size_is_not_cached() {
        let hub = StubHub::start(Body::Cut, ANNOUNCED_LEN);
        let home = tempfile::tempdir().expect("a cache directory");
        let _env = HubEnv::set(home.path(), &hub.endpoint);

        let failed = resolve_within("cell/cut", Duration::from_secs(30))
            .await
            .expect_err("a cut body is not the file");
        let message = format!("{failed:#}");
        assert!(hub.requested.load(Ordering::SeqCst), "{message}");
        assert!(HubFetchError::is(&failed), "{message}");
        assert!(
            message.contains("config.json") && message.contains("the Hub sent 10 of 42 bytes"),
            "the error names the file and the sizes: {message}"
        );
        let repo = home.path().join("hub/models--cell--cut");
        assert!(
            !repo.join("blobs").exists() && !repo.join("snapshots").exists(),
            "nothing of the file is in the cache"
        );
    }

    #[tokio::test]
    async fn a_body_longer_than_announced_fails_past_the_announced_size() {
        let hub = StubHub::start(Body::Long, ANNOUNCED_LEN);
        let home = tempfile::tempdir().expect("a cache directory");
        let _env = HubEnv::set(home.path(), &hub.endpoint);

        let failed = resolve_within("cell/long", Duration::from_secs(30))
            .await
            .expect_err("a longer body is not the file");
        let message = format!("{failed:#}");
        assert!(HubFetchError::is(&failed), "{message}");
        assert!(
            message.contains("config.json")
                && message.contains("the Hub sent more than the 42 bytes it announced"),
            "the error names the file and the announced size: {message}"
        );
        let repo = home.path().join("hub/models--cell--long");
        assert!(
            !repo.join("blobs").exists() && !repo.join("snapshots").exists(),
            "nothing of the file is in the cache"
        );
    }

    #[tokio::test]
    async fn a_file_announced_above_the_ceiling_is_refused_before_its_request() {
        let announced = MAX_HUB_FILE_BYTES + 1;
        let hub = StubHub::start(Body::Withheld, announced);
        let home = tempfile::tempdir().expect("a cache directory");
        let _env = HubEnv::set(home.path(), &hub.endpoint);

        let failed = resolve_within("cell/oversized", Duration::from_secs(2))
            .await
            .expect_err("a file above the ceiling is not fetched");
        let message = format!("{failed:#}");
        assert!(
            !hub.requested.load(Ordering::SeqCst),
            "the Hub never had the file's request: {message}"
        );
        assert!(HubFetchError::is(&failed), "{message}");
        assert!(
            message.contains("config.json")
                && message.contains(&format!("the Hub announced {announced} bytes")),
            "the error names the file and the announced size: {message}"
        );
        let repo = home.path().join("hub/models--cell--oversized");
        assert!(
            !repo.join("blobs").exists() && !repo.join("snapshots").exists(),
            "nothing of the file is in the cache"
        );
    }

    #[tokio::test]
    async fn a_source_that_is_a_file_resolves_to_its_directory() {
        let model = tempfile::tempdir().expect("a model directory");
        std::fs::write(model.path().join("config.json"), "{}").expect("a config");
        let tokenizer = model.path().join("tokenizer.json");
        std::fs::write(&tokenizer, "{}").expect("a tokenizer file");

        let resolved = resolve_within(&tokenizer.to_string_lossy(), Duration::from_secs(1))
            .await
            .expect("the configuration beside the file");

        assert_eq!(resolved, model.path());

        let lone = tempfile::tempdir().expect("a directory");
        let tokenizer = lone.path().join("tokenizer.json");
        std::fs::write(&tokenizer, "{}").expect("a tokenizer file");

        let failed = resolve_within(&tokenizer.to_string_lossy(), Duration::from_secs(1))
            .await
            .expect_err("no config.json beside the file");

        assert!(super::LocalSourceWithoutConfig::is(&failed));
    }

    /// A local directory or tokenizer file whose checkpoint ships `tekken.json`
    /// without `config.json` resolves to that directory.
    #[tokio::test]
    async fn a_local_tekken_source_without_config_json_resolves_to_its_directory() {
        let model = tempfile::tempdir().expect("a model directory");
        let tekken = model.path().join("tekken.json");
        std::fs::write(&tekken, "{}").expect("a tekken file");

        let from_dir = resolve_within(&model.path().to_string_lossy(), Duration::from_secs(1))
            .await
            .expect("directory with tekken.json resolves");
        assert_eq!(from_dir, model.path());

        let from_file = resolve_within(&tekken.to_string_lossy(), Duration::from_secs(1))
            .await
            .expect("tekken.json file path resolves to its directory");
        assert_eq!(from_file, model.path());
    }

    /// A Hub repository whose `config.json` returns 404 and whose `tekken.json`
    /// is served resolves to the snapshot directory containing `tekken.json`.
    #[tokio::test]
    async fn a_hub_repo_without_config_json_falls_back_to_tekken_json() {
        let body =
            br#"{"image":{"image_patch_size":14,"max_image_size":1540,"spatial_merge_size":2}}"#;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("local addr"));
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let head = request_head(&mut stream);
                if head.contains("/config.json ") {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                } else if head.contains("/tekken.json ") && head.contains("bytes=0-0\r\n") {
                    let answer = format!(
                        "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {COMMIT}\r\netag: \"tekken-etag\"\r\n\
                         content-range: bytes 0-0/{}\r\ncontent-length: 1\r\nconnection: close\r\n\r\n{{",
                        body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                } else if head.contains("/tekken.json ") {
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                    let _ = stream.write_all(body);
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                }
            }
        });
        let home = tempfile::tempdir().expect("a cache directory");
        let _env = HubEnv::set(home.path(), &endpoint);

        let dir = resolve_within("mistralai/tekken-only", Duration::from_secs(5))
            .await
            .expect("tekken.json fallback resolves");
        assert!(
            dir.join("tekken.json").is_file(),
            "resolved snapshot must contain tekken.json: {}",
            dir.display()
        );
        assert!(
            !dir.join("config.json").exists(),
            "config.json remains absent"
        );
    }
}
