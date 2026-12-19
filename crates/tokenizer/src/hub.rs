use std::{
    collections::HashSet,
    path::{Component, Path, PathBuf},
};

use hf_hub::{
    api::{
        tokio::{Api, ApiBuilder, ApiError, ApiRepo},
        Siblings,
    },
    Cache, Repo, RepoType,
};

use crate::factory::Readings;

/// Environment variable for HuggingFace token
/// Note: The hf-hub crate's from_env() doesn't read HF_TOKEN directly,
/// it only reads from the token file. We explicitly read this env var
/// to support CI environments where the token is set as an environment variable.
const HF_TOKEN_ENV: &str = "HF_TOKEN";

/// Build an ApiBuilder with token from HF_TOKEN environment variable if set
fn build_api() -> anyhow::Result<Api> {
    let mut builder = ApiBuilder::from_env().with_progress(true);

    // Only override token if HF_TOKEN env var is set and non-empty
    if let Ok(token) = std::env::var(HF_TOKEN_ENV) {
        if !token.is_empty() {
            builder = builder.with_token(Some(token));
        }
    }

    Ok(builder.build()?)
}

const IGNORED: [&str; 5] = [
    ".gitattributes",
    "LICENSE",
    "LICENSE.txt",
    "README.md",
    "USE_POLICY.md",
];

/// The most files one snapshot of a tokenizer fetches from the Hub. The
/// bundle a worker serves is held to the same value.
const MAX_TOKENIZER_FILES: usize = 50;

/// The most bytes the files of one snapshot of a tokenizer may announce
/// together. The bundle a worker serves is held to the same value.
const MAX_TOKENIZER_BYTES: u64 = 500 * 1024 * 1024;

/// The config files a snapshot fetches by name beside the tokenizer files.
const CONFIG_FILES: [&str; 2] = ["config.json", "generation_config.json"];

/// Checks if a file is a model weight file
fn is_weight_file(filename: &str) -> bool {
    filename.ends_with(".bin")
        || filename.ends_with(".safetensors")
        || filename.ends_with(".h5")
        || filename.ends_with(".msgpack")
        || filename.ends_with(".ckpt.index")
}

/// Checks if a file is an image file
fn is_image(filename: &str) -> bool {
    let lower = filename.to_lowercase();
    lower.ends_with(".png") || lower.ends_with(".jpg") || lower.ends_with(".jpeg")
}

/// Checks if a file is a tokenizer file. `pub` so that the Python binding
/// fingerprints a checkpoint by the files this download fetches.
pub fn is_tokenizer_file(filename: &str) -> bool {
    filename.ends_with("tokenizer.json")
        || filename.ends_with("tokenizer_config.json")
        || filename.ends_with("special_tokens_map.json")
        || filename.ends_with("added_tokens.json")
        || filename.ends_with("vocab.json")
        || filename.ends_with("vocab.txt")
        || filename.ends_with("merges.txt")
        || filename.ends_with(".model")  // SentencePiece models
        || filename.ends_with(".tiktoken")
        || filename.ends_with("tekken.json") // the tekken vocabulary file
        || is_chat_template_file(filename) // Include chat template files
}

/// Checks if a file is a chat template file
fn is_chat_template_file(filename: &str) -> bool {
    filename.ends_with(".jinja")  // Direct Jinja files
        || filename == "chat_template.json" // JSON file containing Jinja template
}

/// Attempt to download tokenizer files from Hugging Face
/// Returns the directory containing the downloaded tokenizer files
pub async fn download_tokenizer_from_hf(model_id: impl AsRef<Path>) -> anyhow::Result<PathBuf> {
    Ok(
        download_tokenizer_snapshot(model_id.as_ref(), Readings::Released)
            .await?
            .dir,
    )
}

/// The tokenizer files and code come from the same Hub commit. Keep the
/// repository listing so Python modules can be fetched only when needed.
pub(crate) struct TokenizerSnapshot {
    pub(crate) dir: PathBuf,
    /// Pinned Hub commit SHA (`info.sha`).
    pub(crate) revision: String,
    /// Relative POSIX directory inside the snapshot root where `config.json`
    /// lives (`Some("")` for the repo root, `Some(subdir)` for a config beside
    /// a nested tokenizer directory, `None` when neither ships `config.json`).
    pub(crate) config_subdir: Option<String>,
    repo: ApiRepo,
    files: Vec<Siblings>,
}

impl TokenizerSnapshot {
    pub(crate) async fn download_python_modules(&self) -> anyhow::Result<()> {
        use anyhow::Context as _;

        for file in &self.files {
            if file.rfilename.ends_with(".py") {
                snapshot_file(&self.repo, Some(&self.dir), &file.rfilename)
                    .await
                    .with_context(|| {
                        format!(
                            "failed to fetch Python tokenizer module '{}'",
                            file.rfilename
                        )
                    })?;
            }
        }
        Ok(())
    }
}

pub(crate) async fn download_tokenizer_snapshot(
    model_id: &Path,
    readings: Readings,
) -> anyhow::Result<TokenizerSnapshot> {
    let cache = Cache::from_env();
    snapshot_from(build_api()?, cache.path(), model_id, readings).await
}

/// The snapshot of `model_id` through `api`, reading a pinned snapshot that
/// stands under the cache root `cache` from there.
async fn snapshot_from(
    api: Api,
    cache: &Path,
    model_id: &Path,
    readings: Readings,
) -> anyhow::Result<TokenizerSnapshot> {
    let model_name = model_id.display().to_string();
    let info = match api.model(model_name.clone()).info().await {
        Ok(info) => info,
        Err(e) => {
            return Err(anyhow::anyhow!(
                "Failed to fetch model '{model_name}' from HuggingFace: {e}. Is this a valid HuggingFace ID?"
            ));
        }
    };

    if info.siblings.is_empty() {
        return Err(anyhow::anyhow!(
            "Model '{model_name}' exists but contains no downloadable files."
        ));
    }

    let revision_sha = info.sha.clone();
    let pinned = Repo::with_revision(model_name.clone(), RepoType::Model, info.sha);
    // Other Hub clients may leave the snapshot and refs/main without
    // writing refs/<commit>, which the Rust client's get() requires.
    let revision = pinned.revision();
    let cached_snapshot = (!revision.is_empty()
        && revision.bytes().all(|byte| byte.is_ascii_hexdigit()))
    .then(|| {
        cache
            .join(pinned.folder_name())
            .join("snapshots")
            .join(revision)
    });
    let repo = api.repo(pinned);
    let mut cache_dir = None;

    // First, identify all tokenizer files to download
    let tokenizer_files: Vec<_> = info
        .siblings
        .iter()
        .filter(|sib| {
            !IGNORED.contains(&sib.rfilename.as_str())
                && !is_image(&sib.rfilename)
                && !is_weight_file(&sib.rfilename)
                && is_tokenizer_file(&sib.rfilename)
        })
        .collect();
    let tokenizer_files = without_nested_copies(tokenizer_files);

    if tokenizer_files.is_empty() {
        return Err(anyhow::anyhow!(
            "No tokenizer files found for model '{model_name}'."
        ));
    }

    let subdir = tokenizer_subdir(
        cached_snapshot.as_deref(),
        tokenizer_files.iter().map(|sib| sib.rfilename.as_str()),
        readings,
    );
    let has_file_in = |folder: &str, filename: &str, disk_root: Option<&Path>| {
        let rfilename = adjacent_rfilename(folder, filename);
        info.siblings.iter().any(|file| file.rfilename == rfilename)
            || disk_root.is_some_and(|root| cached_file(root, &rfilename).is_some())
    };
    // For `config.json`, prefer the copy adjacent to a nested tokenizer
    // directory and fall back to the repository root so a root model config is
    // never hidden. For `generation_config.json`, EOS loaders read only the
    // selected tokenizer directory (`subdir`), so fetch it only from `subdir`.
    let config_files: Vec<String> = CONFIG_FILES
        .into_iter()
        .map(|file| {
            let folder = if file == "config.json"
                && !subdir.is_empty()
                && !has_file_in(&subdir, file, cached_snapshot.as_deref())
            {
                ""
            } else {
                subdir.as_str()
            };
            adjacent_rfilename(folder, file)
        })
        .collect();

    hold_to_bounds(
        &api,
        &repo,
        cached_snapshot.as_deref(),
        &tokenizer_files,
        &config_files,
        &model_name,
    )
    .await?;

    // Download all tokenizer files
    for sib in &tokenizer_files {
        match snapshot_file(&repo, cached_snapshot.as_deref(), &sib.rfilename).await {
            Ok(path) => {
                if cache_dir.is_none() {
                    // A matched file may be nested (for example
                    // additional_chat_templates/tool_use.jinja).
                    cache_dir = path
                        .ancestors()
                        .nth(Path::new(&sib.rfilename).components().count())
                        .map(Path::to_path_buf);
                }
            }
            Err(e) => {
                return Err(anyhow::anyhow!(
                    "Failed to download tokenizer file '{}' from model '{}': {}",
                    sib.rfilename,
                    model_name,
                    e
                ));
            }
        }
    }

    // The config files the loaders read beside the selected tokenizer directory
    // (or at the repository root when no adjacent config exists): the model
    // type of the pipeline rule, the EOS ids. A repository shipped as its
    // tokenizer files alone has neither (the Hub answers 404), and the loaders
    // take a missing file as absent. A size request that failed for any other
    // cause has already refused the snapshot in `hold_to_bounds`, so this loop
    // logs only a failure of the fetch itself, and a tokenizer loaded as if
    // the file were absent can be traced to that fetch. Downloaded separately
    // by name to avoid matching unrelated nested files like 1_Pooling/config.json
    // that would break cache_dir resolution.
    for config_file in &config_files {
        if let Err(error) = snapshot_file(&repo, cache_dir.as_deref(), config_file).await {
            if !is_absent(&error) {
                tracing::warn!(
                    model = %model_name,
                    file = %config_file,
                    error = %describe(&error),
                    "config file not fetched; the tokenizer loads as if the file were absent"
                );
            }
        }
    }

    let root = cache_dir
        .ok_or_else(|| anyhow::anyhow!("Invalid HF cache path for model '{model_name}'"))?;
    let config_subdir = if !subdir.is_empty() && has_file_in(&subdir, "config.json", Some(&root)) {
        Some(subdir.clone())
    } else if has_file_in("", "config.json", Some(&root)) {
        Some(String::new())
    } else {
        None
    };
    let dir = if subdir.is_empty() {
        root
    } else {
        root.join(&subdir)
    };
    Ok(TokenizerSnapshot {
        dir,
        revision: revision_sha,
        config_subdir,
        repo,
        files: info.siblings,
    })
}

/// Hub `rfilename` for a file adjacent to `subdir` (`""` for the snapshot root).
fn adjacent_rfilename(subdir: &str, filename: &str) -> String {
    if subdir.is_empty() {
        filename.to_string()
    } else {
        format!("{subdir}/{filename}")
    }
}

/// Relative POSIX subfolder inside the snapshot root selected for this load
/// (`""` for the root). A load with [`Readings::Released`] whose root holds
/// neither `tokenizer.json` nor `tokenizer_config.json` reads the folder of
/// the first listed file that is not a chat template instead (the folder above
/// it where that one is `original`).
fn tokenizer_subdir<'a>(
    cached_root: Option<&Path>,
    listed: impl IntoIterator<Item = &'a str>,
    readings: Readings,
) -> String {
    if readings == Readings::Current {
        return String::new();
    }
    let mut first_non_template = None;
    for name in listed {
        if name == "tokenizer.json" || name == "tokenizer_config.json" {
            return String::new();
        }
        if first_non_template.is_none() && !is_chat_template_file(name) {
            first_non_template = Some(name);
        }
    }
    if cached_root.is_some_and(|root| {
        ["tokenizer.json", "tokenizer_config.json"]
            .iter()
            .any(|name| root.join(name).exists())
    }) {
        return String::new();
    }
    let folder = first_non_template
        .and_then(|name| Path::new(name).parent())
        .map(|folder| match folder.file_name() {
            Some(name) if name == "original" => folder.parent().unwrap_or(folder),
            _ => folder,
        });
    match folder {
        Some(folder) if !folder.as_os_str().is_empty() => folder
            .components()
            .filter_map(|component| match component {
                Component::Normal(part) => part.to_str(),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("/"),
        _ => String::new(),
    }
}

/// The folder the loaders read: the snapshot `root`, or its selected subfolder
/// (see [`tokenizer_subdir`]).
#[cfg(test)]
fn tokenizer_dir<'a>(
    root: PathBuf,
    listed: impl IntoIterator<Item = &'a str>,
    readings: Readings,
) -> PathBuf {
    let subdir = tokenizer_subdir(Some(&root), listed, readings);
    if subdir.is_empty() {
        root
    } else {
        root.join(subdir)
    }
}

/// `files` without the nested copies of the tokenizer: where the root lists
/// `tokenizer.json` or `tokenizer_config.json`, every load reads the root
/// (see [`tokenizer_subdir`]), so a file below a subfolder that lists one of
/// them itself (a checkpoint folder, say) is read by none and not fetched.
fn without_nested_copies(files: Vec<&Siblings>) -> Vec<&Siblings> {
    let own: HashSet<&Path> = files
        .iter()
        .copied()
        .map(|sib| Path::new(sib.rfilename.as_str()))
        .filter(|path| {
            path.file_name()
                .is_some_and(|name| name == "tokenizer.json" || name == "tokenizer_config.json")
        })
        .filter_map(Path::parent)
        .collect();
    if !own.contains(Path::new("")) {
        return files;
    }
    files
        .into_iter()
        .filter(|sib| {
            !Path::new(sib.rfilename.as_str())
                .ancestors()
                .skip(1)
                .any(|folder| !folder.as_os_str().is_empty() && own.contains(folder))
        })
        .collect()
}

async fn snapshot_file(
    repo: &ApiRepo,
    dir: Option<&Path>,
    filename: &str,
) -> Result<PathBuf, ApiError> {
    if let Some(file) = dir.and_then(|dir| cached_file(dir, filename)) {
        return Ok(file);
    }
    repo.get(filename).await
}

/// The file `filename` names under the snapshot folder `dir`, where it
/// stands there and its name holds no step out of the folder.
fn cached_file(dir: &Path, filename: &str) -> Option<PathBuf> {
    let relative = Path::new(filename);
    let inside = relative
        .components()
        .all(|component| matches!(component, Component::Normal(_)));
    let file = dir.join(relative);
    (inside && file.is_file()).then_some(file)
}

/// Holds what a snapshot is about to fetch to [`MAX_TOKENIZER_FILES`] and
/// [`MAX_TOKENIZER_BYTES`] before a byte of any file is fetched: the count of
/// the tokenizer files, and the sizes the Hub announces for them and for the
/// config files beside them. A file that stands in the cached snapshot folder
/// `cached` counts its size on the disk, and the Hub is asked only for the
/// files the snapshot fetches. A config file the Hub answers 404 for counts
/// nothing (the repository does not ship it); any other failure of a size
/// request fails the snapshot, since the file's fetch would stand outside
/// the bounds.
async fn hold_to_bounds(
    api: &Api,
    repo: &ApiRepo,
    cached: Option<&Path>,
    files: &[&Siblings],
    config_files: &[String],
    model_name: &str,
) -> anyhow::Result<()> {
    if files.len() > MAX_TOKENIZER_FILES {
        return Err(anyhow::anyhow!(
            "Model '{model_name}' lists more tokenizer files than one snapshot fetches"
        ));
    }
    let listed = files.iter().map(|sib| (sib.rfilename.as_str(), true));
    let beside = config_files.iter().map(|file| (file.as_str(), false));
    let mut announced: u64 = 0;
    for (file, selected) in listed.chain(beside) {
        let on_disk = cached
            .and_then(|dir| cached_file(dir, file))
            .and_then(|path| std::fs::metadata(path).ok());
        let size = match on_disk {
            Some(metadata) => Ok(metadata.len()),
            None => api
                .metadata(&repo.url(file))
                .await
                .map(|metadata| u64::try_from(metadata.size()).unwrap_or(u64::MAX)),
        };
        let size = match size {
            Ok(size) => size,
            Err(error) if !selected && is_absent(&error) => 0,
            Err(error) => {
                return Err(anyhow::anyhow!(
                    "Failed to read the size of '{file}' from model '{model_name}': {}",
                    describe(&error)
                ));
            }
        };
        announced = announced.saturating_add(size);
        if announced > MAX_TOKENIZER_BYTES {
            return Err(anyhow::anyhow!(
                "Model '{model_name}' announces more bytes than one snapshot fetches"
            ));
        }
    }
    Ok(())
}

/// `true` when the Hub answered that the file is not in the repository (HTTP
/// 404): the expected answer of a repository shipped as its tokenizer files
/// alone. Every other failure (no answer, a 5xx, a proxy error, a denied
/// token) is a fetch that should have succeeded.
fn is_absent(error: &ApiError) -> bool {
    matches!(
        error,
        ApiError::RequestError(request) if request.status().is_some_and(|status| status.as_u16() == 404)
    )
}

/// The error's own message followed by the causes below it that the message
/// does not already end with: each `ApiError` variant embeds its source's
/// message in its own (`request error: {0}`), as `io::Error` does for the
/// error it wraps, so a plain walk of the chain would write those twice while
/// the deeper causes (the connect error, the OS error) are what the line is
/// for.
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

/// One file of a Hub repository: served from the local HF cache when it is
/// there (no network), fetched into it otherwise. Returns the file's path.
pub async fn fetch_file(model_id: &str, filename: &str) -> anyhow::Result<PathBuf> {
    let api = build_api()?;
    let path = api.model(model_id.to_string()).get(filename).await?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use std::{
        io,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
    };

    use hf_hub::api::tokio::{ApiBuilder, ApiError};

    use super::{
        describe, is_absent, is_chat_template_file, is_tokenizer_file, is_weight_file,
        snapshot_from, tokenizer_dir, Readings, MAX_TOKENIZER_BYTES, MAX_TOKENIZER_FILES,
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

    #[test]
    fn every_other_failure_is_a_fetch_that_failed() {
        for status in [401, 403, 429, 500, 502, 503, 504] {
            assert!(!is_absent(&hub_answer(status)), "status {status}");
        }
        assert!(!is_absent(&ApiError::IoError(io::Error::other(
            "connection reset"
        ))));
        assert!(!is_absent(&ApiError::TooManyRetries(Box::new(hub_answer(
            503
        )))));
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

    /// The logged description writes each message of the chain once: hf-hub's
    /// variant embeds its source's message, `io::Error` embeds the error it
    /// wraps, and a connect error embeds the OS error, so the causes already
    /// at the end of the message are not written again while every deeper
    /// cause is.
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

    #[test]
    fn test_is_tokenizer_file() {
        assert!(is_tokenizer_file("tokenizer.json"));
        assert!(is_tokenizer_file("tokenizer_config.json"));
        assert!(is_tokenizer_file("special_tokens_map.json"));
        assert!(is_tokenizer_file("vocab.json"));
        assert!(is_tokenizer_file("merges.txt"));
        assert!(is_tokenizer_file("tekken.json"));
        assert!(is_tokenizer_file("spiece.model"));
        assert!(is_tokenizer_file("chat_template.jinja"));
        assert!(is_tokenizer_file("template.jinja"));
        assert!(!is_tokenizer_file("model.bin"));
        assert!(!is_tokenizer_file("README.md"));
    }

    #[test]
    fn test_is_chat_template_file() {
        assert!(is_chat_template_file("chat_template.jinja"));
        assert!(is_chat_template_file("template.jinja"));
        assert!(is_chat_template_file("any_file.jinja"));
        assert!(is_chat_template_file("chat_template.json"));
        assert!(!is_chat_template_file("tokenizer.json"));
        assert!(!is_chat_template_file("other_file.json"));
        assert!(!is_chat_template_file("chat_template"));
        assert!(!is_chat_template_file("README.md"));
    }

    #[test]
    fn test_is_weight_file() {
        assert!(is_weight_file("model.bin"));
        assert!(is_weight_file("model.safetensors"));
        assert!(is_weight_file("pytorch_model.bin"));
        assert!(!is_weight_file("tokenizer.json"));
        assert!(!is_weight_file("config.json"));
    }

    /// A snapshot folder holding these files, all empty.
    fn snapshot(files: &[&str]) -> tempfile::TempDir {
        let root = tempfile::tempdir().expect("a temporary folder");
        for file in files {
            let path = root.path().join(file);
            std::fs::create_dir_all(path.parent().expect("a file has a folder"))
                .expect("the folders of the snapshot");
            std::fs::write(&path, "").expect("a file of the snapshot");
        }
        root
    }

    #[test]
    fn a_repository_with_its_tokenizer_in_a_subfolder_is_read_from_that_folder() {
        let listed = [
            "tokenizer/chat_template.jinja",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ];
        let snapshot = snapshot(&listed);
        let root = snapshot.path().to_path_buf();

        assert_eq!(
            tokenizer_dir(root.clone(), listed, Readings::Released),
            root.join("tokenizer")
        );
    }

    /// A load with remote code reads the snapshot root of such a repository,
    /// as before; the folder rule is the reading of a load without it.
    #[test]
    fn a_load_with_remote_code_reads_the_snapshot_root_of_a_subfolder_repository() {
        let listed = [
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ];
        let snapshot = snapshot(&listed);
        let root = snapshot.path().to_path_buf();

        assert_eq!(tokenizer_dir(root.clone(), listed, Readings::Current), root);
        assert_eq!(
            tokenizer_dir(root.clone(), listed, Readings::Released),
            root.join("tokenizer")
        );
    }

    #[test]
    fn a_nested_template_listed_first_leaves_the_snapshot_root() {
        let listed = ["additional_chat_templates/tool_use.jinja", "tokenizer.json"];
        let snapshot = snapshot(&listed);
        let root = snapshot.path().to_path_buf();

        assert_eq!(
            tokenizer_dir(root.clone(), listed, Readings::Released),
            root
        );
    }

    #[test]
    fn a_nested_template_listed_first_beside_a_root_model_file_leaves_the_root() {
        let listed = [
            "additional_chat_templates/tool_use.jinja",
            "tokenizer.model",
        ];
        let snapshot = snapshot(&listed);
        let root = snapshot.path().to_path_buf();

        assert_eq!(
            tokenizer_dir(root.clone(), listed, Readings::Released),
            root
        );
    }

    #[test]
    fn a_tokenizer_under_original_is_read_from_the_folder_above() {
        let listed = ["original/tokenizer.model"];
        let snapshot = snapshot(&listed);
        let root = snapshot.path().to_path_buf();

        assert_eq!(
            tokenizer_dir(root.clone(), listed, Readings::Released),
            root
        );
    }

    /// The requests a stub Hub on the loopback address answered: size
    /// requests (a range of one byte) and every other file request.
    struct StubHub {
        endpoint: String,
        size_requests: Arc<AtomicUsize>,
        file_requests: Arc<AtomicUsize>,
    }

    /// A Hub that lists `files` for any repository, announces `announced`
    /// bytes for every file and answers 404 to any other file request.
    fn stub_hub(files: &[String], announced: u64) -> StubHub {
        stub_hub_failing(files, announced, None)
    }

    /// [`stub_hub`], answering 503 to the size request of `failing`.
    fn stub_hub_failing(files: &[String], announced: u64, failing: Option<&str>) -> StubHub {
        use std::io::Write;

        let failing = failing.map(|file| format!("/{file} http/1.1"));

        const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
        let siblings: Vec<_> = files
            .iter()
            .map(|file| serde_json::json!({ "rfilename": file }))
            .collect();
        let listing = serde_json::json!({ "sha": COMMIT, "siblings": siblings }).to_string();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port");
        let endpoint = format!("http://{}", listener.local_addr().expect("its address"));
        let size_requests = Arc::new(AtomicUsize::new(0));
        let file_requests = Arc::new(AtomicUsize::new(0));
        let (sizes, others) = (Arc::clone(&size_requests), Arc::clone(&file_requests));
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                let head = read_head(&mut stream).to_ascii_lowercase();
                let answer = if head.starts_with("get /api/models/") {
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{listing}",
                        listing.len()
                    )
                } else if head.contains("\r\nrange: bytes=0-0\r\n") {
                    sizes.fetch_add(1, Ordering::SeqCst);
                    if failing.as_deref().is_some_and(|path| head.contains(path)) {
                        let _ = stream.write_all(
                            b"HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                        );
                        continue;
                    }
                    format!(
                        "HTTP/1.1 206 Partial Content\r\netag: \"stub\"\r\nx-repo-commit: {COMMIT}\r\ncontent-range: bytes 0-0/{announced}\r\ncontent-length: 1\r\nconnection: close\r\n\r\nx"
                    )
                } else {
                    others.fetch_add(1, Ordering::SeqCst);
                    "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                        .to_string()
                };
                let _ = stream.write_all(answer.as_bytes());
            }
        });
        StubHub {
            endpoint,
            size_requests,
            file_requests,
        }
    }

    fn read_head(stream: &mut std::net::TcpStream) -> String {
        use std::io::Read;

        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            match stream.read(&mut byte) {
                Ok(1) => head.push(byte[0]),
                _ => break,
            }
        }
        String::from_utf8_lossy(&head).into_owned()
    }

    /// The snapshot of a repository of the stub, its cache in a fresh folder.
    async fn snapshot_of(
        hub: &StubHub,
        cache: &tempfile::TempDir,
    ) -> anyhow::Result<super::TokenizerSnapshot> {
        let api = ApiBuilder::new()
            .with_endpoint(hub.endpoint.clone())
            .with_cache_dir(cache.path().to_path_buf())
            .with_token(None)
            .with_progress(false)
            .build()
            .expect("an API client for the stub");
        snapshot_from(
            api,
            cache.path(),
            std::path::Path::new("stub/repo"),
            Readings::Current,
        )
        .await
    }

    #[tokio::test]
    async fn a_snapshot_of_more_files_than_the_bound_is_refused_before_any_fetch() {
        let files: Vec<String> = (0..=MAX_TOKENIZER_FILES)
            .map(|n| format!("part{n}/tokenizer.json"))
            .collect();
        let hub = stub_hub(&files, 1);
        let cache = tempfile::tempdir().expect("a cache folder");

        let error = snapshot_of(&hub, &cache).await.err().expect("refused");

        assert!(
            error.to_string().contains("more tokenizer files"),
            "{error}"
        );
        let ordering = Ordering::SeqCst;
        assert_eq!(hub.size_requests.load(ordering), 0);
        assert_eq!(hub.file_requests.load(ordering), 0);
    }

    #[tokio::test]
    async fn a_snapshot_announcing_more_bytes_than_the_bound_is_refused_before_any_fetch() {
        let files = [
            "tokenizer.json".to_string(),
            "tokenizer_config.json".to_string(),
        ];
        let hub = stub_hub(&files, MAX_TOKENIZER_BYTES / 2 + 1);
        let cache = tempfile::tempdir().expect("a cache folder");

        let error = snapshot_of(&hub, &cache).await.err().expect("refused");

        assert!(error.to_string().contains("more bytes"), "{error}");
        let ordering = Ordering::SeqCst;
        assert_eq!(hub.size_requests.load(ordering), 2);
        assert_eq!(hub.file_requests.load(ordering), 0);
    }

    /// A config file whose size request fails for a cause other than its
    /// absence fails the snapshot before any fetch.
    #[tokio::test]
    async fn a_config_file_whose_size_request_fails_refuses_the_snapshot_before_any_fetch() {
        let files = ["tokenizer.json".to_string()];
        let hub = stub_hub_failing(&files, 1, Some("config.json"));
        let cache = tempfile::tempdir().expect("a cache folder");

        let error = snapshot_of(&hub, &cache).await.err().expect("refused");

        assert!(error.to_string().contains("'config.json'"), "{error}");
        assert_eq!(hub.file_requests.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_snapshot_whose_files_stand_in_the_cache_asks_no_size_request() {
        let files = [
            "tokenizer.json".to_string(),
            "tokenizer_config.json".to_string(),
        ];
        let hub = stub_hub(&files, MAX_TOKENIZER_BYTES);
        let cache = tempfile::tempdir().expect("a cache folder");
        let snapshot = cache
            .path()
            .join("models--stub--repo")
            .join("snapshots")
            .join("0123456789abcdef0123456789abcdef01234567");
        std::fs::create_dir_all(&snapshot).expect("the snapshot folder");
        for file in files.iter().map(String::as_str).chain(super::CONFIG_FILES) {
            std::fs::write(snapshot.join(file), "{}").expect("a cached file");
        }

        drop(snapshot_of(&hub, &cache).await);

        let ordering = Ordering::SeqCst;
        assert_eq!(hub.size_requests.load(ordering), 0);
        assert_eq!(hub.file_requests.load(ordering), 0);
    }

    /// A copy of the tokenizer in each checkpoint folder of a repository
    /// whose root holds the tokenizer is read by no load: the snapshot
    /// counts and fetches the files of the root alone.
    #[tokio::test]
    async fn a_repository_with_tokenizer_copies_in_its_subfolders_loads_from_its_root() {
        let names = [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "added_tokens.json",
            "chat_template.jinja",
        ];
        let copies = (1..=8).flat_map(|n| names.map(|name| format!("checkpoint-{n}/{name}")));
        let files: Vec<String> = names.map(String::from).into_iter().chain(copies).collect();
        assert!(files.len() > MAX_TOKENIZER_FILES);
        let hub = stub_hub(&files, 1);
        let cache = tempfile::tempdir().expect("a cache folder");
        let snapshot = cache
            .path()
            .join("models--stub--repo")
            .join("snapshots")
            .join("0123456789abcdef0123456789abcdef01234567");
        std::fs::create_dir_all(&snapshot).expect("the snapshot folder");
        for file in names.into_iter().chain(super::CONFIG_FILES) {
            std::fs::write(snapshot.join(file), "{}").expect("a cached file");
        }

        let loaded = snapshot_of(&hub, &cache).await.expect("the root loads");

        assert_eq!(loaded.dir, snapshot);
        let ordering = Ordering::SeqCst;
        assert_eq!(hub.size_requests.load(ordering), 0);
        assert_eq!(hub.file_requests.load(ordering), 0);
    }

    /// A nested checkpoint (`tokenizer/tekken.json` beside `tokenizer/config.json`)
    /// under `Readings::Released` checks the listing relative to the selected
    /// tokenizer directory and fetches `tokenizer/config.json` at the pinned
    /// commit SHA, so cold and warm caches agree on `ships_config_json` and keep
    /// `config.json` on disk beside `tekken.json`.
    #[tokio::test]
    async fn a_nested_tokenizer_dir_checks_and_fetches_its_adjacent_config_on_cold_and_warm_caches()
    {
        use std::{collections::HashMap, io::Write};

        const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

        let start_hub = |served: Vec<(&'static str, &'static [u8])>| {
            let siblings: Vec<_> = served
                .iter()
                .map(|(name, _)| serde_json::json!({ "rfilename": name }))
                .collect();
            let listing = serde_json::json!({ "sha": COMMIT, "siblings": siblings }).to_string();
            let bodies: HashMap<String, (&'static str, &'static [u8])> = served
                .into_iter()
                .map(|(name, body)| (format!("/resolve/{COMMIT}/{name}"), (name, body)))
                .collect();
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port");
            let endpoint = format!("http://{}", listener.local_addr().expect("its address"));
            let file_requests = Arc::new(AtomicUsize::new(0));
            let requests = Arc::clone(&file_requests);
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { return };
                    let head = read_head(&mut stream);
                    let first_line = head.lines().next().unwrap_or("");
                    let path = first_line.split_whitespace().nth(1).unwrap_or("");
                    let lower = head.to_ascii_lowercase();
                    if path.starts_with("/api/models/") {
                        let answer = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{listing}",
                            listing.len()
                        );
                        let _ = stream.write_all(answer.as_bytes());
                        continue;
                    }
                    let matched = bodies
                        .iter()
                        .find(|(suffix, _)| path.ends_with(suffix.as_str()))
                        .map(|(_, entry)| *entry);
                    let Some((name, body)) = matched else {
                        let _ = stream.write_all(
                            b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                        );
                        continue;
                    };
                    if lower.contains("\r\nrange: bytes=0-0\r\n") {
                        let etag = name.replace('/', "-");
                        let answer = format!(
                            "HTTP/1.1 206 Partial Content\r\netag: \"{etag}\"\r\nx-repo-commit: {COMMIT}\r\n\
                             content-range: bytes 0-0/{}\r\ncontent-length: 1\r\nconnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(answer.as_bytes());
                        let _ = stream.write_all(&body[..1]);
                    } else {
                        requests.fetch_add(1, Ordering::SeqCst);
                        let answer = format!(
                            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(answer.as_bytes());
                        let _ = stream.write_all(body);
                    }
                }
            });
            (endpoint, file_requests)
        };

        // 1. Nested tokenizer/tekken.json beside tokenizer/config.json:
        // cold cache fetches both at the pinned revision and reports
        // config_subdir == Some("tokenizer"); warm cache reuses both and agrees.
        let (endpoint, file_requests) = start_hub(vec![
            ("tokenizer/tekken.json", br#"{"vocab":[]}"#),
            ("tokenizer/config.json", br#"{"model_type":"mistral3"}"#),
        ]);
        let cache = tempfile::tempdir().expect("a cache folder");
        let build_api = |ep: &str| {
            ApiBuilder::new()
                .with_endpoint(ep.to_string())
                .with_cache_dir(cache.path().to_path_buf())
                .with_token(None)
                .with_progress(false)
                .build()
                .expect("an API client")
        };

        let cold = snapshot_from(
            build_api(&endpoint),
            cache.path(),
            std::path::Path::new("stub/nested-with-config"),
            Readings::Released,
        )
        .await
        .expect("cold nested snapshot loads");
        assert!(cold.dir.ends_with("tokenizer"), "{}", cold.dir.display());
        assert_eq!(cold.revision, COMMIT);
        assert!(
            cold.dir.join("tekken.json").is_file(),
            "tekken.json fetched into nested tokenizer dir"
        );
        assert!(
            cold.dir.join("config.json").is_file(),
            "adjacent tokenizer/config.json fetched on cold cache at pinned commit"
        );
        assert_eq!(
            cold.config_subdir.as_deref(),
            Some("tokenizer"),
            "cold cache records adjacent tokenizer/config.json subdir"
        );

        let before_warm = file_requests.load(Ordering::SeqCst);
        let warm = snapshot_from(
            build_api(&endpoint),
            cache.path(),
            std::path::Path::new("stub/nested-with-config"),
            Readings::Released,
        )
        .await
        .expect("warm nested snapshot loads");
        assert_eq!(warm.dir, cold.dir);
        assert_eq!(
            warm.config_subdir.as_deref(),
            Some("tokenizer"),
            "warm cache agrees with cold cache on config_subdir"
        );
        assert_eq!(
            file_requests.load(Ordering::SeqCst),
            before_warm,
            "warm cache reuses cached nested tokenizer and adjacent config"
        );

        // 2. Nested tokenizer/tekken.json with root config.json AND adjacent
        // tokenizer/generation_config.json (no tokenizer/config.json): falls
        // back to root config.json while still fetching adjacent
        // tokenizer/generation_config.json beside the vocabulary on cold cache
        // and reusing both on warm cache.
        let (endpoint_root_cfg, root_requests) = start_hub(vec![
            ("tokenizer/tekken.json", br#"{"vocab":[]}"#),
            (
                "tokenizer/generation_config.json",
                br#"{"eos_token_id":[2,36]}"#,
            ),
            ("config.json", br#"{"model_type":"mistral3"}"#),
        ]);
        let root_cold = snapshot_from(
            build_api(&endpoint_root_cfg),
            cache.path(),
            std::path::Path::new("stub/nested-with-root-config"),
            Readings::Released,
        )
        .await
        .expect("nested tokenizer with root config loads");
        assert!(root_cold.dir.ends_with("tokenizer"));
        assert!(!root_cold.dir.join("config.json").exists());
        assert!(
            root_cold
                .dir
                .parent()
                .unwrap()
                .join("config.json")
                .is_file(),
            "root config.json fetched at pinned commit as fallback"
        );
        assert_eq!(
            std::fs::read_to_string(root_cold.dir.join("generation_config.json")).unwrap(),
            r#"{"eos_token_id":[2,36]}"#,
            "adjacent tokenizer/generation_config.json preserved beside the vocabulary"
        );
        assert_eq!(
            root_cold.config_subdir.as_deref(),
            Some(""),
            "cold cache falls back to root config.json"
        );
        let before_root_warm = root_requests.load(Ordering::SeqCst);
        let root_warm = snapshot_from(
            build_api(&endpoint_root_cfg),
            cache.path(),
            std::path::Path::new("stub/nested-with-root-config"),
            Readings::Released,
        )
        .await
        .expect("warm nested tokenizer with root config loads");
        assert_eq!(root_warm.config_subdir.as_deref(), Some(""));
        assert_eq!(
            root_requests.load(Ordering::SeqCst),
            before_root_warm,
            "warm cache reuses nested tokenizer, adjacent generation_config and root config"
        );

        // 3. Size check in `hold_to_bounds` covers adjacent
        // `tokenizer/generation_config.json` independently of root `config.json`.
        let failing_gen = stub_hub_failing(
            &[
                "tokenizer/tekken.json".to_string(),
                "tokenizer/generation_config.json".to_string(),
                "config.json".to_string(),
            ],
            1,
            Some("tokenizer/generation_config.json"),
        );
        let gen_cache = tempfile::tempdir().expect("a cache folder");
        let gen_api = ApiBuilder::new()
            .with_endpoint(failing_gen.endpoint.clone())
            .with_cache_dir(gen_cache.path().to_path_buf())
            .with_token(None)
            .with_progress(false)
            .build()
            .expect("an API client");
        let gen_err = snapshot_from(
            gen_api,
            gen_cache.path(),
            std::path::Path::new("stub/nested-gen-size-fail"),
            Readings::Released,
        )
        .await
        .err()
        .expect("503 on tokenizer/generation_config.json size check must refuse snapshot");
        assert!(
            gen_err
                .to_string()
                .contains("'tokenizer/generation_config.json'"),
            "{gen_err}"
        );
        assert_eq!(
            failing_gen.file_requests.load(Ordering::SeqCst),
            0,
            "no file fetched after failed size check"
        );

        // 4. Root `generation_config.json` is never fetched or size-checked
        // for a nested tokenizer (EOS loaders read only the nested dir).
        let (endpoint_root_gen, _) = start_hub(vec![
            ("tokenizer/tekken.json", br#"{"vocab":[]}"#),
            ("tokenizer/config.json", br#"{"model_type":"mistral3"}"#),
            ("generation_config.json", br#"{"eos_token_id":[2,99]}"#),
        ]);
        let nested_root_gen = snapshot_from(
            build_api(&endpoint_root_gen),
            cache.path(),
            std::path::Path::new("stub/nested-ignores-root-gen"),
            Readings::Released,
        )
        .await
        .expect("nested snapshot ignoring root generation_config loads");
        assert!(nested_root_gen.dir.ends_with("tokenizer"));
        assert!(
            !nested_root_gen
                .dir
                .parent()
                .unwrap()
                .join("generation_config.json")
                .exists(),
            "root generation_config.json must not be fetched for a nested tokenizer"
        );
        assert!(
            !nested_root_gen.dir.join("generation_config.json").exists(),
            "absent adjacent generation_config.json stays absent"
        );

        // 5. Nested tokenizer/tekken.json with neither adjacent nor root
        // config.json (even when another unrelated subfolder has config.json):
        // config_subdir == None.
        let (endpoint_no_cfg, _) = start_hub(vec![
            ("tokenizer/tekken.json", br#"{"vocab":[]}"#),
            ("other/config.json", br#"{"model_type":"other"}"#),
        ]);
        let no_cfg = snapshot_from(
            build_api(&endpoint_no_cfg),
            cache.path(),
            std::path::Path::new("stub/nested-no-config"),
            Readings::Released,
        )
        .await
        .expect("nested tekken-only snapshot loads");
        assert!(no_cfg.dir.ends_with("tokenizer"));
        assert!(!no_cfg.dir.join("config.json").exists());
        assert_eq!(
            no_cfg.config_subdir, None,
            "unrelated subfolder config.json does not count as adjacent or root"
        );
    }
}
