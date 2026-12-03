use std::path::{Component, Path, PathBuf};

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
    let api = build_api()?;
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

    let pinned = Repo::with_revision(model_name.clone(), RepoType::Model, info.sha);
    // Other Hub clients may leave the snapshot and refs/main without
    // writing refs/<commit>, which the Rust client's get() requires.
    let revision = pinned.revision();
    let cached_snapshot = (!revision.is_empty()
        && revision.bytes().all(|byte| byte.is_ascii_hexdigit()))
    .then(|| {
        Cache::from_env()
            .path()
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

    if tokenizer_files.is_empty() {
        return Err(anyhow::anyhow!(
            "No tokenizer files found for model '{model_name}'."
        ));
    }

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

    // The config files the loaders read beside the tokenizer (the model type
    // of the pipeline rule, the EOS ids), best-effort: a repository shipped
    // as its tokenizer files alone has neither, and the loaders take a missing
    // file as absent. Any other failure is logged, so a tokenizer loaded as if
    // the file were absent can be traced to the fetch that failed.
    // Downloaded separately by name to avoid matching nested files like
    // 1_Pooling/config.json that would break cache_dir resolution.
    for config_file in ["config.json", "generation_config.json"] {
        if let Err(error) = snapshot_file(&repo, cache_dir.as_deref(), config_file).await {
            if !is_absent(&error) {
                tracing::warn!(
                    model = %model_name,
                    file = config_file,
                    error = %describe(&error),
                    "config file not fetched; the tokenizer loads as if the file were absent"
                );
            }
        }
    }

    let dir = cache_dir
        .ok_or_else(|| anyhow::anyhow!("Invalid HF cache path for model '{model_name}'"))?;
    let dir = tokenizer_dir(
        dir,
        tokenizer_files.iter().map(|sib| sib.rfilename.as_str()),
        readings,
    );
    Ok(TokenizerSnapshot {
        dir,
        repo,
        files: info.siblings,
    })
}

/// The folder the loaders read: the snapshot `root`. A load with
/// [`Readings::Released`] whose `root` holds neither `tokenizer.json` nor
/// `tokenizer_config.json` reads the folder of the first listed file that is
/// not a chat template instead (the folder above it where that one is
/// `original`), as the release did for a repository that keeps its tokenizer
/// files in a subfolder.
fn tokenizer_dir<'a>(
    root: PathBuf,
    listed: impl IntoIterator<Item = &'a str>,
    readings: Readings,
) -> PathBuf {
    if readings == Readings::Current
        || ["tokenizer.json", "tokenizer_config.json"]
            .iter()
            .any(|name| root.join(name).exists())
    {
        return root;
    }
    let folder = listed
        .into_iter()
        .find(|name| !is_chat_template_file(name))
        .and_then(|name| Path::new(name).parent())
        .map(|folder| match folder.file_name() {
            Some(name) if name == "original" => folder.parent().unwrap_or(folder),
            _ => folder,
        });
    match folder {
        Some(folder) if !folder.as_os_str().is_empty() => root.join(folder),
        _ => root,
    }
}

async fn snapshot_file(
    repo: &ApiRepo,
    dir: Option<&Path>,
    filename: &str,
) -> Result<PathBuf, ApiError> {
    if let Some(dir) = dir {
        let relative = Path::new(filename);
        if relative
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
        {
            let file = dir.join(relative);
            if file.is_file() {
                return Ok(file);
            }
        }
    }
    repo.get(filename).await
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
    use std::io;

    use hf_hub::api::tokio::ApiError;

    use super::{
        describe, is_absent, is_chat_template_file, is_tokenizer_file, is_weight_file,
        tokenizer_dir, Readings,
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
}
