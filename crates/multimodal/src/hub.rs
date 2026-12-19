//! HuggingFace Hub integration: downloads a model's `config.json` and processor configs.
//!
//! For a HuggingFace model ID (e.g. `Qwen/Qwen3-VL-8B-Instruct`) rather than a local
//! directory, the files go to the local HF cache and the resolved path is returned.

#[cfg(unix)]
use std::os::unix::fs::{symlink, PermissionsExt};
use std::{
    fmt, fs,
    io::{self, Write},
    path::{Component, Path, PathBuf},
    time::Duration,
};

use anyhow::Context;
use hf_hub::{
    api::tokio::{Api, ApiBuilder, ApiError, ApiRepo},
    Cache, CacheRepo, Repo, RepoType,
};

const HF_TOKEN_ENV: &str = "HF_TOKEN";

/// Bound on one Hub object fetch of this crate (metadata request and download). The Hub client
/// has no timeout of its own. Sized like a cold fetch (the order of the gateway's start-up and
/// health bounds), not a few seconds: a failure is not cached, so a bound under a slow Hub's
/// cold fetch would refuse every request for that model while the Hub stays slow.
/// An elapsed bound drops the fetch, and with it the request in flight and its connection.
const HUB_FETCH_TIMEOUT: Duration = Duration::from_secs(30);

/// Ceiling on the size a Hub file's metadata announces: above it the fetch fails, nothing
/// downloaded or cached. Each file is JSON, far below it.
const MAX_HUB_FILE_BYTES: usize = 64 << 20;

/// Processor configs a checkpoint may ship beside `config.json`; each one is optional.
const PROCESSOR_CONFIG_FILES: [&str; 4] = [
    "preprocessor_config.json",
    "image_preprocessing.json",
    "video_preprocessor_config.json",
    "processor_config.json",
];

/// Resolve a model source to a local directory containing `config.json` (or
/// `tekken.json` for Mistral-native checkpoints that ship no `config.json`).
///
/// A local directory with `config.json` or `tekken.json` is returned as-is.
/// A file (a tokenizer file) resolves to its directory when `config.json` is
/// beside it, or when the file itself is `tekken.json`. Any other source that
/// names a path fails as a [`LocalSourceWithoutConfig`]; the Hub is never asked
/// for a path. Otherwise the source is a HuggingFace model ID: `config.json`
/// and the processor configs the checkpoint ships are downloaded to the local
/// HF cache. When the Hub answers 404 for `config.json`, the resolver pins the
/// repository's current commit SHA and checks `config.json` at that commit
/// first, falling back to `tekken.json` only when that pinned `config.json`
/// lookup also returns 404. A processor config the Hub answers 404 for is one
/// the checkpoint does not ship, and the directory is complete without it. Any
/// other failure (no answer, a 5xx, a denied token) fails the resolution, so
/// the caller never reads an incomplete directory as a checkpoint without the
/// file.
pub async fn resolve_model_config_dir(source: &str) -> anyhow::Result<PathBuf> {
    resolve_within(source, HUB_FETCH_TIMEOUT).await
}

/// Resolve a model source to a local directory containing `config.json`,
/// without falling back to `tekken.json`. Used when tokenizer registration
/// resolved `config.json` (which wins over a sibling `tekken.json`) or a
/// non-Tekken tokenizer so lazy resolution never derives from `tekken.json`.
pub async fn resolve_model_config_json_dir(source: &str) -> anyhow::Result<PathBuf> {
    resolve_within_mode(source, HUB_FETCH_TIMEOUT, false).await
}

/// Resolve a Hub checkpoint's `config.json` and optional processor configs from
/// `subdir` (`""` for the repository root) at the pinned commit `revision`.
///
/// Reuses files already standing under `snapshots/<revision>/<subdir>` (such as
/// `config.json` fetched during tokenizer registration) without touching
/// `refs/main`, and downloads any missing files from `/resolve/<revision>/...`.
pub async fn resolve_pinned_model_config_dir(
    source: &str,
    revision: &str,
    subdir: &str,
) -> anyhow::Result<PathBuf> {
    resolve_pinned_within(source, revision, subdir, HUB_FETCH_TIMEOUT).await
}

fn has_local_model_config(dir: &Path, allow_tekken_fallback: bool) -> bool {
    dir.join("config.json").exists() || (allow_tekken_fallback && dir.join("tekken.json").exists())
}

fn has_local_file_config(file: &Path, dir: &Path, allow_tekken_fallback: bool) -> bool {
    dir.join("config.json").exists()
        || (allow_tekken_fallback
            && file.file_name().and_then(|name| name.to_str()) == Some("tekken.json")
            && dir.join("tekken.json").exists())
}

fn rfilename_in(subdir: &str, filename: &str) -> String {
    if subdir.is_empty() {
        filename.to_string()
    } else {
        format!("{subdir}/{filename}")
    }
}

/// [`resolve_pinned_model_config_dir`] with each Hub fetch under `bound`.
async fn resolve_pinned_within(
    source: &str,
    revision: &str,
    subdir: &str,
    bound: Duration,
) -> anyhow::Result<PathBuf> {
    if revision.is_empty() || !revision.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        anyhow::bail!("Invalid pinned revision '{revision}' for model '{source}'");
    }
    if !subdir.is_empty()
        && !Path::new(subdir)
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
    {
        anyhow::bail!("Invalid config subdirectory '{subdir}' for model '{source}'");
    }

    let api = build_api()?;
    let pinned = Repo::with_revision(source.to_string(), RepoType::Model, revision.to_string());
    let cache = Cache::from_env();
    let snapshot_root = cache
        .path()
        .join(pinned.folder_name())
        .join("snapshots")
        .join(revision);
    let repo = api.repo(pinned.clone());
    let cache_repo = cache.repo(pinned);

    let fetch_pinned = |rfilename: String| {
        let api = &api;
        let repo = &repo;
        let cache_repo = &cache_repo;
        let snapshot_root = &snapshot_root;
        async move {
            let direct = snapshot_root.join(&rfilename);
            if direct.is_file() {
                return Ok(direct);
            }
            fetch_into(api, repo, cache_repo, &rfilename).await
        }
    };

    let config_rfilename = rfilename_in(subdir, "config.json");
    let config_path = match tokio::time::timeout(bound, fetch_pinned(config_rfilename)).await {
        Ok(Ok(path)) => path,
        Ok(Err(error)) if is_absent(&error) || is_refused(&error) => {
            return Err(unreadable(source, "config.json", error));
        }
        Ok(Err(error)) => return Err(HubFetchError::failed(source, "config.json", &error).into()),
        Err(_) => return Err(HubFetchError::elapsed(source, "config.json", bound).into()),
    };

    for config_file in PROCESSOR_CONFIG_FILES {
        let rfilename = rfilename_in(subdir, config_file);
        match tokio::time::timeout(bound, fetch_pinned(rfilename)).await {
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
        .map(Path::to_path_buf)
        .ok_or_else(|| anyhow::anyhow!("Invalid HF cache path for model '{source}'"))
}

/// [`resolve_model_config_dir`] with each Hub fetch under `bound`.
async fn resolve_within(source: &str, bound: Duration) -> anyhow::Result<PathBuf> {
    resolve_within_mode(source, bound, true).await
}

async fn resolve_within_mode(
    source: &str,
    bound: Duration,
    allow_tekken_fallback: bool,
) -> anyhow::Result<PathBuf> {
    let path = Path::new(source);
    if path.is_dir() && has_local_model_config(path, allow_tekken_fallback) {
        return Ok(path.to_path_buf());
    }
    let beside = path
        .parent()
        .filter(|dir| path.is_file() && has_local_file_config(path, dir, allow_tekken_fallback));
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
        Ok(Err(error)) if is_absent(&error) && allow_tekken_fallback => {
            // Mistral-native checkpoints ship `tekken.json` without `config.json`.
            // Pin the Hub's current commit SHA and check `config.json` at that
            // same commit before falling back to `tekken.json`.
            return hub.fetch_pinned_fallback(source, bound).await;
        }
        // The Hub's 404 (when Tekken fallback is disabled) or 401/403 without
        // access (repository missing or gated) is a checkpoint this caller
        // cannot read: the request's error, not a Hub failure.
        Ok(Err(error)) if is_absent(&error) || is_refused(&error) => {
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
    for config_file in PROCESSOR_CONFIG_FILES {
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

/// Whether `source` names a path rather than a repository id:
/// absolute or explicitly relative, more than one separator (a repository id
/// is `owner/name`), or present on disk.
fn is_local_source(source: &str) -> bool {
    let path = Path::new(source);
    path.is_absolute()
        || source.starts_with("./")
        || source.starts_with("../")
        || source.starts_with('~')
        || source.matches('/').count() > 1
        || path.exists()
}

/// A checkpoint's repository on the Hub and in the local Hub cache, as this
/// crate's resolution reads it.
struct HubRepo {
    api: Api,
    repo: ApiRepo,
    cache: CacheRepo,
}

fn build_api() -> anyhow::Result<Api> {
    let mut builder = ApiBuilder::from_env();
    if let Ok(token) = std::env::var(HF_TOKEN_ENV) {
        if !token.is_empty() {
            builder = builder.with_token(Some(token));
        }
    }
    builder
        .build()
        .context("Failed to build HuggingFace API client")
}

impl HubRepo {
    /// The Hub client from the environment (`HF_ENDPOINT`, `HF_HOME`, the
    /// cache's token file, `HF_TOKEN` over it) and the checkpoint `source`'s
    /// repository on it and in the cache.
    fn open(source: &str) -> anyhow::Result<Self> {
        let api = build_api()?;
        let repo = api.model(source.to_string());
        // The client keeps its cache to itself; this one is the same cache,
        // read from `HF_HOME` the way the client reads it.
        let cache = Cache::from_env().model(source.to_string());
        Ok(Self { api, repo, cache })
    }

    /// The local path of `filename`: the cached file (no request), else the file fetched into the
    /// cache as the client lays it out.
    async fn fetch(&self, filename: &str) -> Result<PathBuf, ApiError> {
        fetch_into(&self.api, &self.repo, &self.cache, filename).await
    }

    /// Pin the Hub's current commit SHA (`info.sha`) and resolve `config.json`
    /// and `tekken.json` at that single commit without reading or writing
    /// `refs/main`. If `config.json` exists at `sha` (for example when `main`
    /// advanced after the unpinned 404), load `config.json` and its processor
    /// configs from `sha`; fall back to `tekken.json` only when the pinned
    /// `config.json` lookup itself returns 404.
    async fn fetch_pinned_fallback(
        &self,
        source: &str,
        bound: Duration,
    ) -> anyhow::Result<PathBuf> {
        let info = match tokio::time::timeout(bound, self.repo.info()).await {
            Ok(Ok(info)) => info,
            Ok(Err(error)) if is_absent(&error) || is_refused(&error) => {
                return Err(unreadable(source, "config.json", error));
            }
            Ok(Err(error)) => {
                return Err(HubFetchError::failed(source, "tekken.json", &error).into());
            }
            Err(_) => return Err(HubFetchError::elapsed(source, "tekken.json", bound).into()),
        };
        let sha = info.sha;
        if sha.is_empty() || !sha.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            let error = ApiError::IoError(io::Error::other(format!(
                "invalid commit sha '{sha}' returned by Hub"
            )));
            return Err(HubFetchError::failed(source, "tekken.json", &error).into());
        }
        let pinned = Repo::with_revision(source.to_string(), RepoType::Model, sha.clone());
        let cache = Cache::from_env();
        let snapshot_dir = cache
            .path()
            .join(pinned.folder_name())
            .join("snapshots")
            .join(&sha);
        let pinned_repo = self.api.repo(pinned.clone());
        let pinned_cache = cache.repo(pinned);

        let fetch_pinned = |filename: &'static str| {
            let api = &self.api;
            let pinned_repo = &pinned_repo;
            let pinned_cache = &pinned_cache;
            let snapshot_dir = &snapshot_dir;
            async move {
                let direct = snapshot_dir.join(filename);
                if direct.is_file() {
                    return Ok(direct);
                }
                fetch_into(api, pinned_repo, pinned_cache, filename).await
            }
        };

        let config_error = match tokio::time::timeout(bound, fetch_pinned("config.json")).await {
            // `main` advanced past the 404 to a commit that ships `config.json`:
            // resolve it and its processor configs at that commit.
            Ok(Ok(_)) => return resolve_pinned_within(source, &sha, "", bound).await,
            Ok(Err(error)) if is_absent(&error) => error,
            Ok(Err(error)) if is_refused(&error) => {
                return Err(unreadable(source, "config.json", error));
            }
            Ok(Err(error)) => {
                return Err(HubFetchError::failed(source, "config.json", &error).into());
            }
            Err(_) => return Err(HubFetchError::elapsed(source, "config.json", bound).into()),
        };

        match tokio::time::timeout(bound, fetch_pinned("tekken.json")).await {
            Ok(Ok(path)) => path
                .parent()
                .map(Path::to_path_buf)
                .ok_or_else(|| anyhow::anyhow!("Invalid HF cache path for model '{source}'")),
            Ok(Err(tekken_error)) if is_absent(&tekken_error) => {
                Err(unreadable(source, "config.json", config_error))
            }
            Ok(Err(tekken_error)) if is_refused(&tekken_error) => {
                Err(unreadable(source, "tekken.json", tekken_error))
            }
            Ok(Err(tekken_error)) => {
                Err(HubFetchError::failed(source, "tekken.json", &tekken_error).into())
            }
            Err(_) => Err(HubFetchError::elapsed(source, "tekken.json", bound).into()),
        }
    }
}

/// The local path of `filename` in `repo`: the file in `cache` (no request), else the file
/// fetched into the cache as the client lays it out. Both requests are awaited here, not in the
/// client's download, which detaches a task per chunk: a fetch dropped at its bound leaves no task
/// behind. A size announced above [`MAX_HUB_FILE_BYTES`] fails before the body GET; the body is
/// read at most one byte past the announced size, and a body of another length fails with nothing
/// written (a cut close-delimited answer would be cached under the etag).
async fn fetch_into(
    api: &Api,
    repo: &ApiRepo,
    cache: &CacheRepo,
    filename: &str,
) -> Result<PathBuf, ApiError> {
    if let Some(path) = cache.get(filename) {
        return Ok(path);
    }
    let url = repo.url(filename);
    let metadata = api.metadata(&url).await?;
    if metadata.size() > MAX_HUB_FILE_BYTES {
        return Err(io::Error::other(format!(
            "{filename}: the Hub announced {} bytes, above the {MAX_HUB_FILE_BYTES} \
             bytes of the ceiling",
            metadata.size()
        ))
        .into());
    }
    let mut response = api.client().get(&url).send().await?.error_for_status()?;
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
    let blob = cache.blob_path(metadata.etag());
    write_whole(&blob, &body)?;
    let pointer = cache.pointer_path(metadata.commit_hash()).join(filename);
    link_pointer(&pointer, &blob)?;
    cache.create_ref(metadata.commit_hash())?;
    Ok(pointer)
}

/// Writes `content` to `path` whole or not at all: a temporary file beside
/// it, renamed into place, so a reader of the cache (another process
/// resolving the same checkpoint) never sees a partial blob.
fn write_whole(path: &Path, content: &[u8]) -> io::Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::other("a blob path has no directory"))?;
    fs::create_dir_all(dir)?;
    // The mode a created file gets (0o666 under the umask), as the client's
    // own blobs have, not a temporary file's owner-only one: the cache is
    // read by every user of it.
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

/// Links `pointer`, a file of a snapshot directory, to `blob` by a relative
/// path, as the Hub cache keeps its snapshots; a pointer already there (the
/// file linked by an earlier fetch of this snapshot, or by another process
/// now) stays.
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

/// `target` relative to the directory `from`: a step up for each component
/// of `from` below their common ancestor, then the rest of `target`.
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

/// A file of a checkpoint the Hub failed to serve: no answer, a 5xx, a 429, a transport failure,
/// a size announced above `MAX_HUB_FILE_BYTES` or a body of another length than announced. Never
/// its 404 (the checkpoint does not ship the file) nor a 401/403 (see `is_refused`). The message
/// names the model, the file and the cause (the Hub's answer or the transport failure, URL
/// included) for the log; a client is told only that the model's configuration could not be
/// fetched. Nothing is kept, so the next resolution asks again: a passing fault may clear, while
/// a file announced above the ceiling is refused the same way.
#[derive(Debug)]
pub struct HubFetchError {
    /// The checkpoint, as the source named it.
    pub model: String,
    /// The file the Hub did not serve.
    pub file: &'static str,
    /// The failure with its causes, each written once.
    pub cause: String,
}

impl HubFetchError {
    /// The Hub answered the fetch of `file` with `error`, which is not its 404
    /// nor a 401/403.
    fn failed(model: &str, file: &'static str, error: &ApiError) -> Self {
        Self {
            model: model.to_string(),
            file,
            cause: describe(error),
        }
    }

    /// The fetch of `file` outlived `bound`.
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

/// A source that names a path, not a repository id, and has no `config.json`
/// on this host: a directory here without the file, or a path this host does
/// not have. The message names the path for the log; a client is told only
/// that the model's local source has no `config.json`.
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

/// `true` when the Hub answered that the file is not in the repository (HTTP
/// 404): the expected answer of a checkpoint without that processor config.
/// A 401/403 is [`is_refused`]'s; every other failure (no answer, a 5xx, a
/// proxy error) is a fetch that should have succeeded.
fn is_absent(error: &ApiError) -> bool {
    matches!(
        error,
        ApiError::RequestError(request)
            if request.status().is_some_and(|status| status.as_u16() == 404)
    )
}

/// `true` when the Hub refused the request (HTTP 401 or 403). Without access the Hub answers every
/// file of a repository that does not exist or is gated with one of these, whether or not the file
/// exists: a checkpoint the caller cannot read, not a Hub failure, and no retry mends it. (The
/// client keeps the status but not the header that tells a missing repository from a bad token.)
fn is_refused(error: &ApiError) -> bool {
    matches!(
        error,
        ApiError::RequestError(request)
            if request
                .status()
                .is_some_and(|status| matches!(status.as_u16(), 401 | 403))
    )
}

/// The plain error of a file this caller cannot read (the Hub's 404 on
/// `config.json`, a 401/403 on any file): the request's error, with the
/// Hub's answer in its chain.
fn unreadable(model: &str, file: &str, error: ApiError) -> anyhow::Error {
    anyhow::Error::new(error).context(format!("Failed to download {file} for model '{model}'"))
}

/// The error's own message followed by the causes below it that the message does not already end
/// with: each `ApiError` variant embeds its source's message (`request error: {0}`), as
/// `io::Error` does, so a plain walk of the chain would write those twice; the deeper causes (the
/// connect error, the OS error) are what the description is for.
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
        describe, is_absent, is_refused, resolve_pinned_within, resolve_within, HubFetchError,
        MAX_HUB_FILE_BYTES,
    };

    /// The error `repo.get` returns when the Hub answers `status` to the
    /// file's request (hf-hub runs `error_for_status` on the answer).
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

    /// The refusal that picks the plain error over the retryable typed one on
    /// every file: the 401 of a repository that does not exist or is gated,
    /// the 403 of a gate without access; nothing else.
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

    /// The typed failure is found through the contexts a caller wraps it in,
    /// and its message names the file, the model and the cause.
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

    /// An error whose message is its own and whose cause is the next one
    /// down: the shape of a connect failure's chain, without a network.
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

    /// Each message of the chain is written once: a cause already at the end of the message is not
    /// repeated, every deeper cause is (hf-hub, `io::Error` and connect errors embed theirs).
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

    /// The relative link a snapshot's file gets to its blob: up out of the
    /// snapshot directory (and the file's own directories) to the
    /// repository's, then into its blobs.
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

    /// The commit and etag the stub Hub names, and the length it announces
    /// for the file (never sent whole) where a case names no other.
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const ETAG: &str = "etag-of-the-withheld-file";
    const ANNOUNCED_LEN: usize = 42;

    /// What the stub Hub makes of the file's own request.
    #[derive(Clone, Copy)]
    enum Body {
        /// The status line and the announced length, then nothing: the
        /// connection stays open until the client closes it.
        Withheld,
        /// A close-delimited answer (no length) cut after a quarter of the announced bytes, then
        /// closed: the client reads it as a complete body.
        Cut,
        /// A close-delimited answer twice the announced bytes long, then
        /// nothing: the connection stays open until the client closes it.
        Long,
    }

    /// A Hub on loopback that answers a file's metadata request (`Range:
    /// bytes=0-0`) with the commit, etag and content range the client reads
    /// (the file `announced` long), and the file's own request as `body`
    /// says; it records the file's request arriving and, for a withheld body,
    /// the client closing the connection.
    struct StubHub {
        endpoint: String,
        /// The file's request arrived.
        requested: Arc<AtomicBool>,
        /// The client closed the connection a withheld body was on.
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

    /// One connection's answer: the metadata, or the file's `body`.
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

    /// A request's head off `stream`, up to and including the blank line.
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

    /// `HF_HOME` and `HF_ENDPOINT` pointed at a test's cache and Hub while
    /// this lives, then put back. The variables are process-wide: the tests
    /// that set them take turns.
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

    /// Whether `condition` holds within `wait`, the runtime running meanwhile
    /// (the client closes a dropped request's connection from a task of its
    /// own, which needs the runtime).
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

    /// A Hub that answers the metadata request and withholds the body holds the fetch for its bound
    /// only: the request drops with it, the Hub sees the close, no task remains, nothing is cached.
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

    /// A close-delimited answer cut short of the announced size is a failed fetch naming the sizes;
    /// nothing is written, so the next resolution asks again instead of serving the cut file.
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

    /// A body that runs past the announced size, its connection held open, fails once it passes
    /// that size, with an error naming it, not at the bound; nothing is cached.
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

    /// A file announced above the ceiling is a failed fetch before its own request: the Hub never
    /// sees the file's request, and nothing is cached.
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

    /// A tokenizer source may be a file: the model's `config.json` is the one
    /// beside it. A file with none beside it is a local source without one.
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

    /// A local directory or `tekken.json` file whose checkpoint ships
    /// `tekken.json` without `config.json` resolves to that directory, while an
    /// explicit non-Tekken file beside `tekken.json` fails as
    /// `LocalSourceWithoutConfig`.
    #[tokio::test]
    async fn a_local_tekken_source_without_config_json_resolves_to_its_directory() {
        let model = tempfile::tempdir().expect("a model directory");
        let tekken = model.path().join("tekken.json");
        let tokenizer_json = model.path().join("tokenizer.json");
        std::fs::write(&tekken, "{}").expect("a tekken file");
        std::fs::write(&tokenizer_json, "{}").expect("a tokenizer file");

        let from_dir = resolve_within(&model.path().to_string_lossy(), Duration::from_secs(1))
            .await
            .expect("directory with tekken.json resolves");
        assert_eq!(from_dir, model.path());

        let from_file = resolve_within(&tekken.to_string_lossy(), Duration::from_secs(1))
            .await
            .expect("tekken.json file path resolves to its directory");
        assert_eq!(from_file, model.path());

        let from_other = resolve_within(&tokenizer_json.to_string_lossy(), Duration::from_secs(1))
            .await
            .expect_err("non-tekken file must not match sibling tekken.json");
        assert!(super::LocalSourceWithoutConfig::is(&from_other));
    }

    /// A Hub repository whose `config.json` returns 404 and whose `tekken.json`
    /// is served resolves to the pinned commit snapshot directory containing `tekken.json`.
    #[tokio::test]
    async fn a_hub_repo_without_config_json_falls_back_to_tekken_json() {
        let body =
            br#"{"image":{"image_patch_size":14,"max_image_size":1540,"spatial_merge_size":2}}"#;
        let info_body =
            format!(r#"{{"sha":"{COMMIT}","siblings":[{{"rfilename":"tekken.json"}}]}}"#);
        let pinned_path = format!("/resolve/{COMMIT}/tekken.json ");
        let saw_pinned = Arc::new(AtomicBool::new(false));
        let saw_pinned_bg = Arc::clone(&saw_pinned);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("local addr"));
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let head = request_head(&mut stream);
                if head.contains("/api/models/") {
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        info_body.len(),
                        info_body
                    );
                    let _ = stream.write_all(answer.as_bytes());
                } else if head.contains("/config.json ") {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                } else if head.contains(&pinned_path) && head.contains("bytes=0-0\r\n") {
                    saw_pinned_bg.store(true, Ordering::SeqCst);
                    let answer = format!(
                        "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {COMMIT}\r\netag: \"tekken-etag\"\r\n\
                         content-range: bytes 0-0/{}\r\ncontent-length: 1\r\nconnection: close\r\n\r\n{{",
                        body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                } else if head.contains(&pinned_path) {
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
            saw_pinned.load(Ordering::SeqCst),
            "fallback must request tekken.json at the pinned commit sha"
        );
        assert!(
            dir.ends_with(COMMIT),
            "resolved snapshot must be the pinned commit dir: {}",
            dir.display()
        );
        assert!(
            dir.join("tekken.json").is_file(),
            "resolved snapshot must contain tekken.json: {}",
            dir.display()
        );
        assert!(
            !dir.join("config.json").exists(),
            "config.json remains absent"
        );
        assert!(
            !home
                .path()
                .join("hub/models--mistralai--tekken-only/refs/main")
                .exists(),
            "pinned tekken.json fetch must not write refs/main"
        );
    }

    /// A Hub repository whose `config.json` returns 404 and whose `tekken.json` is refused (403)
    /// fails naming `tekken.json`, the file that was denied, not the missing `config.json`.
    #[tokio::test]
    async fn a_refused_tekken_json_fallback_names_tekken_json() {
        let info_body =
            format!(r#"{{"sha":"{COMMIT}","siblings":[{{"rfilename":"tekken.json"}}]}}"#);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("local addr"));
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let head = request_head(&mut stream);
                if head.contains("/api/models/") {
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        info_body.len(),
                        info_body
                    );
                    let _ = stream.write_all(answer.as_bytes());
                } else if head.contains("/tekken.json ") {
                    let _ = stream.write_all(
                        b"HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                }
            }
        });
        let home = tempfile::tempdir().expect("a cache directory");
        let _env = HubEnv::set(home.path(), &endpoint);

        let error = resolve_within("mistralai/tekken-refused", Duration::from_secs(5))
            .await
            .expect_err("a refused tekken.json must fail");
        let message = format!("{error:#}");
        assert!(
            message.contains("Failed to download tekken.json"),
            "the error must name the refused tekken.json: {message}"
        );
        // A refusal is the request's error (400), not the hub's fault (a retryable 502).
        assert!(!HubFetchError::is(&error), "{message}");
        assert!(
            message.contains("403"),
            "the chain keeps the 403: {message}"
        );
    }

    /// A stale `refs/main` cache entry for `tekken.json` is ignored by the
    /// fallback: resolution pins to the Hub's current `info.sha`, reusing a
    /// cached `snapshots/<sha>/tekken.json` without re-fetching it or
    /// downloading from `/resolve/<sha>/tekken.json` when absent.
    #[tokio::test]
    async fn tekken_fallback_ignores_stale_main_ref_and_uses_pinned_revision() {
        const OLD_COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const NEW_COMMIT: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

        let stale_body =
            br#"{"image":{"image_patch_size":16,"max_image_size":1024,"spatial_merge_size":1}}"#;
        let fresh_body =
            br#"{"image":{"image_patch_size":14,"max_image_size":1540,"spatial_merge_size":2}}"#;
        let info_body =
            format!(r#"{{"sha":"{NEW_COMMIT}","siblings":[{{"rfilename":"tekken.json"}}]}}"#);
        let pinned_path = format!("/resolve/{NEW_COMMIT}/tekken.json ");
        let fetched_tekken = Arc::new(AtomicBool::new(false));
        let fetched_tekken_bg = Arc::clone(&fetched_tekken);

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("local addr"));
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let head = request_head(&mut stream);
                if head.contains("/api/models/") {
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        info_body.len(),
                        info_body
                    );
                    let _ = stream.write_all(answer.as_bytes());
                } else if head.contains("/config.json ") {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                } else if head.contains(&pinned_path) && head.contains("bytes=0-0\r\n") {
                    fetched_tekken_bg.store(true, Ordering::SeqCst);
                    let answer = format!(
                        "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {NEW_COMMIT}\r\netag: \"fresh-etag\"\r\n\
                         content-range: bytes 0-0/{}\r\ncontent-length: 1\r\nconnection: close\r\n\r\n{{",
                        fresh_body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                } else if head.contains(&pinned_path) {
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        fresh_body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                    let _ = stream.write_all(fresh_body);
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                }
            }
        });

        let home = tempfile::tempdir().expect("a cache directory");
        let _env = HubEnv::set(home.path(), &endpoint);

        // Seed stale refs/main -> OLD_COMMIT with an outdated tekken.json.
        let repo_root = home.path().join("hub/models--mistralai--tekken-updated");
        let old_snap = repo_root.join("snapshots").join(OLD_COMMIT);
        std::fs::create_dir_all(&old_snap).unwrap();
        std::fs::create_dir_all(repo_root.join("refs")).unwrap();
        std::fs::write(old_snap.join("tekken.json"), stale_body).unwrap();
        std::fs::write(repo_root.join("refs/main"), OLD_COMMIT).unwrap();

        // Case 1: NEW_COMMIT is not cached yet; fallback downloads NEW_COMMIT, not stale refs/main.
        let dir = resolve_within("mistralai/tekken-updated", Duration::from_secs(5))
            .await
            .expect("pinned tekken.json resolves");
        assert!(fetched_tekken.load(Ordering::SeqCst));
        assert!(dir.ends_with(NEW_COMMIT), "{}", dir.display());
        assert_eq!(std::fs::read(dir.join("tekken.json")).unwrap(), fresh_body);
        assert_eq!(
            std::fs::read_to_string(repo_root.join("refs/main")).unwrap(),
            OLD_COMMIT,
            "stale refs/main is untouched"
        );

        // Case 2: NEW_COMMIT already stands in snapshots/<sha> without refs/<sha>
        // (as written by tokenizer registration); fallback reuses it without re-fetching.
        let _ = std::fs::remove_file(repo_root.join("refs").join(NEW_COMMIT));
        fetched_tekken.store(false, Ordering::SeqCst);
        let dir_cached = resolve_within("mistralai/tekken-updated", Duration::from_secs(5))
            .await
            .expect("already-cached pinned snapshot resolves");
        assert_eq!(dir_cached, dir);
        assert!(
            !fetched_tekken.load(Ordering::SeqCst),
            "cached snapshots/<sha>/tekken.json must be reused directly"
        );
    }

    /// Resolving a pinned subdirectory reuses an already-cached nested
    /// `config.json`, fetches nested processor configs at `/resolve/<sha>/<subdir>/...`,
    /// ignores root 404s, and leaves `refs/main` untouched.
    #[tokio::test]
    async fn pinned_subdir_resolution_fetches_nested_config_and_processor_configs_at_pinned_commit()
    {
        let pp_body = br#"{"size":{"longest_edge":1024},"patch_size":16}"#;
        let pp_path = format!("/resolve/{COMMIT}/tokenizer/preprocessor_config.json ");
        let fetched_pp = Arc::new(AtomicBool::new(false));
        let fetched_pp_bg = Arc::clone(&fetched_pp);
        let fetched_cfg = Arc::new(AtomicBool::new(false));
        let fetched_cfg_bg = Arc::clone(&fetched_cfg);

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("local addr"));
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let head = request_head(&mut stream);
                if head.contains("/config.json ") {
                    fetched_cfg_bg.store(true, Ordering::SeqCst);
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                } else if head.contains(&pp_path) && head.contains("bytes=0-0\r\n") {
                    fetched_pp_bg.store(true, Ordering::SeqCst);
                    let answer = format!(
                        "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {COMMIT}\r\netag: \"pp-etag\"\r\n\
                         content-range: bytes 0-0/{}\r\ncontent-length: 1\r\nconnection: close\r\n\r\n{{",
                        pp_body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                } else if head.contains(&pp_path) {
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        pp_body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                    let _ = stream.write_all(pp_body);
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                }
            }
        });

        let home = tempfile::tempdir().expect("a cache directory");
        let _env = HubEnv::set(home.path(), &endpoint);

        // Seed tokenizer/config.json in the pinned snapshot (as written by tokenizer registration).
        let nested = home
            .path()
            .join("hub/models--mistralai--nested-vision/snapshots")
            .join(COMMIT)
            .join("tokenizer");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("config.json"), r#"{"model_type":"mistral3"}"#).unwrap();

        let dir = resolve_pinned_within(
            "mistralai/nested-vision",
            COMMIT,
            "tokenizer",
            Duration::from_secs(5),
        )
        .await
        .expect("pinned subdir resolves");
        assert_eq!(dir, nested);
        assert!(
            !fetched_cfg.load(Ordering::SeqCst),
            "already-cached nested config.json must be reused"
        );
        assert!(
            fetched_pp.load(Ordering::SeqCst),
            "nested preprocessor_config.json must be fetched at pinned commit"
        );
        assert_eq!(
            std::fs::read(dir.join("preprocessor_config.json")).unwrap(),
            pp_body
        );
        assert!(
            !home
                .path()
                .join("hub/models--mistralai--nested-vision/refs/main")
                .exists(),
            "pinned subdir fetch must not write refs/main"
        );
    }

    /// When `main` returns 404 for `config.json` and advances before `info()`
    /// runs to a commit that ships both `config.json` and `tekken.json`, the
    /// pinned fallback checks `config.json` at that same commit first and loads
    /// `config.json` plus its processor configs instead of deriving from Tekken.
    #[tokio::test]
    async fn a_pinned_fallback_loads_config_json_when_pinned_commit_ships_it_after_main_404() {
        const COMMIT_B: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";

        let config_body = br#"{"model_type":"mistral3","spatial_merge_size":2}"#;
        let pp_body = br#"{"size":{"longest_edge":1024},"patch_size":16}"#;
        let tekken_body =
            br#"{"image":{"image_patch_size":14,"max_image_size":1540,"spatial_merge_size":2}}"#;
        let info_body = format!(
            r#"{{"sha":"{COMMIT_B}","siblings":[{{"rfilename":"config.json"}},{{"rfilename":"tekken.json"}}]}}"#
        );
        let pinned_cfg = format!("/resolve/{COMMIT_B}/config.json ");
        let pinned_pp = format!("/resolve/{COMMIT_B}/preprocessor_config.json ");
        let pinned_tekken = format!("/resolve/{COMMIT_B}/tekken.json ");
        let fetched_tekken = Arc::new(AtomicBool::new(false));
        let fetched_tekken_bg = Arc::clone(&fetched_tekken);

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("local addr"));
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let head = request_head(&mut stream);
                if head.contains("/api/models/") {
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        info_body.len(),
                        info_body
                    );
                    let _ = stream.write_all(answer.as_bytes());
                } else if head.contains("/resolve/main/config.json ") {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                } else if head.contains(&pinned_cfg) && head.contains("bytes=0-0\r\n") {
                    let answer = format!(
                        "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {COMMIT_B}\r\netag: \"cfg-b\"\r\n\
                         content-range: bytes 0-0/{}\r\ncontent-length: 1\r\nconnection: close\r\n\r\n{{",
                        config_body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                } else if head.contains(&pinned_cfg) {
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        config_body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                    let _ = stream.write_all(config_body);
                } else if head.contains(&pinned_pp) && head.contains("bytes=0-0\r\n") {
                    let answer = format!(
                        "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {COMMIT_B}\r\netag: \"pp-b\"\r\n\
                         content-range: bytes 0-0/{}\r\ncontent-length: 1\r\nconnection: close\r\n\r\n{{",
                        pp_body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                } else if head.contains(&pinned_pp) {
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        pp_body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                    let _ = stream.write_all(pp_body);
                } else if head.contains(&pinned_tekken) {
                    fetched_tekken_bg.store(true, Ordering::SeqCst);
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        tekken_body.len()
                    );
                    let _ = stream.write_all(answer.as_bytes());
                    let _ = stream.write_all(tekken_body);
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                }
            }
        });

        let home = tempfile::tempdir().expect("a cache directory");
        let _env = HubEnv::set(home.path(), &endpoint);

        let dir = resolve_within("mistralai/main-raced", Duration::from_secs(5))
            .await
            .expect("pinned commit B config.json resolves");
        assert!(dir.ends_with(COMMIT_B), "{}", dir.display());
        assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), config_body);
        assert_eq!(
            std::fs::read(dir.join("preprocessor_config.json")).unwrap(),
            pp_body
        );
        assert!(
            !fetched_tekken.load(Ordering::SeqCst),
            "tekken.json must not be fetched when pinned commit ships config.json"
        );
        assert!(!dir.join("tekken.json").exists());
    }
}
