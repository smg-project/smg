use std::{
    fs::{self, File},
    io::{ErrorKind, Read},
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Error, Result};
use tracing::debug;

use crate::{
    chat_template::{
        load_chat_template_from_file, ChatTemplateLoadError, ChatTemplateState,
        ConfigChatTemplates, PythonChatFailure,
    },
    hub::{download_tokenizer_snapshot, TokenizerSnapshot},
    huggingface::HuggingFaceTokenizer,
    python_chat::{NoCustomRenderer, PythonChatRenderer},
    tekken,
    tiktoken::{has_tiktoken_file, is_tiktoken_file, TiktokenTokenizer},
    traits,
};

/// Represents the type of tokenizer being used
#[derive(Debug, Clone)]
pub enum TokenizerType {
    HuggingFace(String),
    Mock,
    Tiktoken(String),
    // Future: SentencePiece, GGUF
}

/// Create a tokenizer from a file path to a tokenizer file.
/// The file extension is used to determine the tokenizer type.
/// Supported file types are:
/// - json: HuggingFace tokenizer
/// - tekken.json: a tekken vocabulary, through the tiktoken backend
/// - For testing: can return mock tokenizer
///
/// It reads the files beside the tokenizer as `Readings::Released`: its
/// callers run no remote code.
pub fn create_tokenizer_from_file(file_path: &str) -> Result<Arc<dyn traits::Tokenizer>> {
    create_tokenizer_reading(file_path, None, Readings::Released)
}

/// Create a tokenizer from a file path with an optional chat template.
///
/// It reads the files beside the tokenizer as a gateway that runs remote code
/// does (`Readings::Current`): the worker bundle of such a gateway loads
/// through it. Its siblings `create_tokenizer_from_file`, `create_tokenizer`,
/// `create_tokenizer_async`, `create_tokenizer_async_with_chat_template` and
/// `create_tokenizer_with_chat_template_blocking` read them as released
/// (`Readings::Released`).
pub fn create_tokenizer_with_chat_template(
    file_path: &str,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn traits::Tokenizer>> {
    create_tokenizer_reading(file_path, chat_template_path, Readings::Current)
}

/// What a load reads of the files beside a tokenizer where no template path
/// is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Readings {
    Current,
    /// As the release before the Python chat renderer read them, for a
    /// gateway started without remote code: no template file beside a
    /// `tokenizer.json` named by its path, no split pattern key of a tiktoken
    /// configuration, a discovered tiktoken template that does not load
    /// leaves the tokenizer without one, and a Hub repository that keeps its
    /// tokenizer files in a subfolder is read from that folder.
    Released,
}

pub(crate) fn create_tokenizer_reading(
    file_path: &str,
    chat_template_path: Option<&str>,
    readings: Readings,
) -> Result<Arc<dyn traits::Tokenizer>> {
    create_tokenizer_reading_selected(file_path, chat_template_path, readings)
        .map(|(tokenizer, _)| tokenizer)
}

/// [`create_tokenizer_reading`], also returning the exact Tekken file opened
/// when the tokenizer was loaded from a Tekken vocabulary file.
fn create_tokenizer_reading_selected(
    file_path: &str,
    chat_template_path: Option<&str>,
    readings: Readings,
) -> Result<(Arc<dyn traits::Tokenizer>, Option<PathBuf>)> {
    // Special case for testing
    if file_path == "mock" || file_path == "test" {
        return Ok((Arc::new(super::mock::MockTokenizer::new()), None));
    }

    let path = Path::new(file_path);

    // Check if file exists
    if !path.exists() {
        return Err(Error::msg(format!("File not found: {file_path}")));
    }

    // If path is a directory, search for tokenizer files
    if path.is_dir() {
        // A tekken.json vocabulary outranks the tokenizer.json a checkpoint
        // may ship beside it: the file is what the family's reference reads
        // (BOS on request, every special id by its spelling), and the
        // conversion carries no frame. The loader reads tokenizer_config.json
        // beside the file; the chat template resolves as it does for the
        // conversion (the caller's path, else the directory's).
        if tekken::has_tekken_file(path) {
            let tekken_path = path.join(tekken::FILE_NAME);
            let final_chat_template =
                resolve_and_log_chat_template(chat_template_path, path, file_path);
            return Ok((
                Arc::new(TiktokenTokenizer::from_tekken_file_with_chat_template(
                    &tekken_path,
                    final_chat_template.as_deref(),
                )?),
                Some(tekken_path),
            ));
        }

        let tokenizer_json = path.join("tokenizer.json");
        if tokenizer_json.exists() {
            // Resolve chat template: provided path takes precedence over auto-discovery
            let final_chat_template =
                resolve_and_log_chat_template(chat_template_path, path, file_path);
            let tokenizer_path_str = tokenizer_json.to_str().ok_or_else(|| {
                Error::msg(format!(
                    "Tokenizer path is not valid UTF-8: {tokenizer_json:?}"
                ))
            })?;
            return create_tokenizer_reading_selected(
                tokenizer_path_str,
                final_chat_template.as_deref(),
                readings,
            );
        }

        let has_vocab_and_merges =
            path.join("vocab.json").is_file() && path.join("merges.txt").is_file();

        // Priority 2: Hugging Face Qwen2-style byte-level BPE files. Some
        // official checkpoints (including Qwen3-ASR) intentionally omit
        // tokenizer.json and ship only vocab.json + merges.txt.
        if has_vocab_and_merges && has_qwen2_tokenizer_class(path) {
            let final_chat_template =
                resolve_and_log_chat_template(chat_template_path, path, file_path);
            return Ok((
                Arc::new(
                    HuggingFaceTokenizer::from_vocab_and_merges_dir_with_chat_template(
                        path,
                        final_chat_template.as_deref(),
                    )?,
                ),
                None,
            ));
        }

        // Priority 3: tiktoken.model / *.tiktoken
        // Only forward the user's explicit chat_template_path — tiktoken handles
        // its own config/discovery (tokenizer_config.json → directory discovery).
        if has_tiktoken_file(path) {
            return Ok((
                Arc::new(TiktokenTokenizer::from_dir_reading(
                    path,
                    chat_template_path,
                    readings,
                )?),
                None,
            ));
        }

        // Preserve the specific validation error for vocab + merges layouts
        // when there is no supported tokenizer to fall back to.
        if has_vocab_and_merges {
            let final_chat_template =
                resolve_and_log_chat_template(chat_template_path, path, file_path);
            return Ok((
                Arc::new(
                    HuggingFaceTokenizer::from_vocab_and_merges_dir_with_chat_template(
                        path,
                        final_chat_template.as_deref(),
                    )?,
                ),
                None,
            ));
        }

        return Err(Error::msg(format!(
            "Directory '{file_path}' does not contain a valid tokenizer file (tekken.json, tokenizer.json, tiktoken.model, *.tiktoken, or vocab.json)"
        )));
    }

    // Try to determine tokenizer type from extension
    let extension = path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(|s| s.to_lowercase());

    let result = match extension.as_deref() {
        Some("json") if tekken::is_tekken_file(path) => Ok((
            Arc::new(TiktokenTokenizer::from_tekken_file_reading(
                path,
                chat_template_path,
                readings,
            )?) as Arc<dyn traits::Tokenizer>,
            Some(path.to_path_buf()),
        )),
        Some("json") if readings == Readings::Released => Ok((
            Arc::new(HuggingFaceTokenizer::from_file_with_chat_template(
                file_path,
                chat_template_path,
            )?) as Arc<dyn traits::Tokenizer>,
            None,
        )),
        Some("json") => {
            create_huggingface_tokenizer(file_path, chat_template_path).map(|t| (t, None))
        }
        Some("model") | Some("tiktoken") => {
            // Check if it's a tiktoken file (tiktoken.model / *.tiktoken) before assuming SentencePiece
            if is_tiktoken_file(path) {
                Ok((
                    Arc::new(TiktokenTokenizer::load_from_path(
                        path,
                        chat_template_path,
                        readings,
                    )?) as Arc<dyn traits::Tokenizer>,
                    None,
                ))
            } else {
                Err(Error::msg("SentencePiece models not yet supported"))
            }
        }
        Some("gguf") => {
            // GGUF format
            Err(Error::msg("GGUF format not yet supported"))
        }
        _ => {
            // Try to auto-detect by reading file content
            auto_detect_tokenizer(file_path, chat_template_path).map(|t| (t, None))
        }
    };

    result
}

fn has_qwen2_tokenizer_class(dir: &Path) -> bool {
    fs::read_to_string(dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|content| serde_json::from_str::<serde_json::Value>(&content).ok())
        .and_then(|config| {
            config
                .get("tokenizer_class")
                .and_then(serde_json::Value::as_str)
                .map(|class| matches!(class, "Qwen2Tokenizer" | "Qwen2TokenizerFast"))
        })
        .unwrap_or(false)
}

/// Auto-detect tokenizer type by examining file content
fn auto_detect_tokenizer(
    file_path: &str,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn traits::Tokenizer>> {
    let mut file = File::open(file_path)?;
    let mut buffer = vec![0u8; 512]; // Read first 512 bytes for detection
    let bytes_read = file.read(&mut buffer)?;
    buffer.truncate(bytes_read);

    // Check for JSON (HuggingFace format)
    if is_likely_json(&buffer) {
        return create_huggingface_tokenizer(file_path, chat_template_path);
    }

    // Check for GGUF magic number
    if buffer.len() >= 4 && &buffer[0..4] == b"GGUF" {
        return Err(Error::msg("GGUF format detected but not yet supported"));
    }

    // Check for SentencePiece model
    if is_likely_sentencepiece(&buffer) {
        return Err(Error::msg(
            "SentencePiece model detected but not yet supported",
        ));
    }

    Err(Error::msg(format!(
        "Unable to determine tokenizer type for file: {file_path}"
    )))
}

fn create_huggingface_tokenizer(
    file_path: &str,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn traits::Tokenizer>> {
    let tokenizer = match chat_template_path {
        Some(path) => HuggingFaceTokenizer::from_file_with_chat_template(file_path, Some(path))?,
        None => HuggingFaceTokenizer::from_file(file_path)?,
    };
    Ok(Arc::new(tokenizer))
}

/// Check if the buffer likely contains JSON data
fn is_likely_json(buffer: &[u8]) -> bool {
    // Skip UTF-8 BOM if present
    let content = if buffer.len() >= 3 && buffer[0..3] == [0xEF, 0xBB, 0xBF] {
        &buffer[3..]
    } else {
        buffer
    };

    // Find first non-whitespace character without allocation
    if let Some(first_byte) = content.iter().find(|&&b| !b.is_ascii_whitespace()) {
        *first_byte == b'{' || *first_byte == b'['
    } else {
        false
    }
}

/// Check if the buffer likely contains a SentencePiece model
fn is_likely_sentencepiece(buffer: &[u8]) -> bool {
    // SentencePiece models often start with specific patterns
    // This is a simplified check
    if buffer.len() < 12 {
        return false;
    }

    // Check header patterns first (cheap)
    if buffer.starts_with(b"\x0a\x09") || buffer.starts_with(b"\x08\x00") {
        return true;
    }

    // Single-pass scan for special token markers
    // Instead of multiple windows() calls, scan once looking for all patterns
    let patterns: &[&[u8]] = &[b"<unk", b"<s>", b"</s>"];
    for window in buffer.windows(4) {
        for pattern in patterns {
            if window.starts_with(pattern) {
                return true;
            }
        }
    }
    false
}

/// The chat template file beside a tokenizer, resolved as the engine's own
/// tokenizer resolves it: `chat_template.jinja` outranks the `chat_template`
/// field of `tokenizer_config.json`, which transformers' tokenizer reads next.
/// `chat_template.json` is the processor's legacy template file, which that
/// tokenizer never reads: a checkpoint may ship it beside a config template
/// and the two can differ, so it serves only a config without one here, and
/// the renderer holds it for the tool-less requests the engine's server
/// renders through the processor's template
/// ([`discover_processor_chat_template_in_dir`]). Any other `.jinja` file
/// comes last. `None` leaves the config's template, or none.
pub fn discover_chat_template_in_dir(dir: &Path) -> Option<String> {
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let jinja_path = dir.join("chat_template.jinja");
    if jinja_path.exists() {
        return jinja_path.to_str().map(|s| s.to_string());
    }

    if config_has_chat_template(dir) {
        return None;
    }

    let json_template_path = dir.join("chat_template.json");
    if json_template_path.exists() {
        return json_template_path.to_str().map(|s| s.to_string());
    }

    // Any .jinja file (for models with non-standard naming)
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if name.ends_with(".jinja") {
                    return entry.path().to_str().map(|s| s.to_string());
                }
            }
        }
    }

    None
}

/// The processor's chat template file beside a tokenizer, `chat_template.json`,
/// when the checkpoint ships one: the legacy file transformers' processor
/// reads before any `chat_template.jinja`, and the template the engine's
/// server renders a request without tools through when the checkpoint has a
/// processor (its second choice, after the request's own template and before
/// the tokenizer's). The tokenizer's own template stays the one for requests
/// with tools, so the loaders hold both (see
/// `ChatTemplateState::from_checkpoint`); `None` when the checkpoint ships no
/// such file.
pub fn discover_processor_chat_template_in_dir(dir: &Path) -> Option<String> {
    let json_template_path = dir.join("chat_template.json");
    json_template_path
        .is_file()
        .then(|| json_template_path.to_str().map(str::to_string))
        .flatten()
}

/// The processor's legacy template file beside the tokenizer files, for the
/// requests without tools the engine's server renders through it (see
/// `ChatTemplateState::from_checkpoint`): read when the template in use is
/// the checkpoint's own (the configuration's, or the sibling
/// `chat_template.jinja` the discovery prefers); a template file given from
/// elsewhere is the operator's and stands alone, as the request's own
/// template outranks the processor's in the engine's server. A file that
/// does not parse is no processor template: the engine's processor does not
/// load then, and its server falls back to the tokenizer's template. One
/// read for both backends.
pub(crate) fn processor_chat_template(
    dir: Option<&Path>,
    chat_template_path: Option<&str>,
) -> Option<String> {
    let checkpoints_own_template = chat_template_path.is_none_or(|path| {
        dir.is_some_and(|dir| Path::new(path) == dir.join("chat_template.jinja"))
    });
    dir.filter(|_| checkpoints_own_template)
        .and_then(discover_processor_chat_template_in_dir)
        .and_then(|path| match load_chat_template_from_file(&path) {
            Ok(template) => template,
            Err(e) => {
                debug!("the processor's chat template at {path} does not load: {e}");
                None
            }
        })
}

/// Whether `tokenizer_config.json` in `dir` carries a `chat_template` the
/// loaders read: a string, or a list of named templates (see
/// `ConfigChatTemplates`). The file fallbacks serve a config without one.
fn config_has_chat_template(dir: &Path) -> bool {
    fs::read_to_string(dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|content| serde_json::from_str::<serde_json::Value>(&content).ok())
        .is_some_and(|config| ConfigChatTemplates::read(config.get("chat_template")).is_some())
}

/// Helper function to resolve and log chat template selection
///
/// Resolves the final chat template to use by prioritizing provided path over auto-discovery,
/// and logs the source for debugging purposes.
fn resolve_and_log_chat_template(
    provided_path: Option<&str>,
    discovery_dir: &Path,
    model_name: &str,
) -> Option<String> {
    let final_chat_template = provided_path
        .map(|s| s.to_string())
        .or_else(|| discover_chat_template_in_dir(discovery_dir));

    match (&provided_path, &final_chat_template) {
        (Some(provided), _) => {
            debug!("Using provided chat template: {}", provided);
        }
        (None, Some(discovered)) => {
            debug!(
                "Auto-discovered chat template in '{}': {}",
                discovery_dir.display(),
                discovered
            );
        }
        (None, None) => {
            debug!(
                "No chat template provided or discovered for model: {}",
                model_name
            );
        }
    }

    final_chat_template
}

/// Factory function to create tokenizer from a model name or path (async version)
pub async fn create_tokenizer_async(
    model_name_or_path: &str,
) -> Result<Arc<dyn traits::Tokenizer>> {
    create_tokenizer_async_with_chat_template(model_name_or_path, None).await
}

/// Check if a model name looks like an OpenAI model that should use tiktoken.
///
/// Uses targeted patterns to minimise false positives.  False negatives are
/// acceptable — the caller falls back to HuggingFace Hub download, which
/// handles non-OpenAI models correctly.  False positives waste time by
/// trying tiktoken for a model that doesn't support it.
///
/// Matched model families:
///   gpt-4, gpt-4o, gpt-4-turbo, gpt-4-32k, gpt-4o-mini, gpt-4.5-preview,
///   gpt-3.5-turbo, gpt-3.5-turbo-16k, gpt-3.5-turbo-instruct,
///   chatgpt-4o-latest,
///   o1, o1-mini, o1-preview, o3, o3-mini, o3-pro, o4-mini,
///   text-davinci-003, code-davinci-002, davinci,
///   text-curie-001, curie, text-babbage-001, babbage,
///   text-ada-001, text-embedding-ada-002, ada
///
/// `pub` so that a caller that resolves a Hub model id itself (the Python
/// binding, which keeps the snapshot directory it loads) tries tiktoken on
/// the names the factory tries it on. The guess alone does not say which
/// names tiktoken loads: the factory downloads a name it accepts that
/// tiktoken does not know (`org/gpt-2-small`) like any other Hub id.
pub fn is_likely_openai_model(name: &str) -> bool {
    let bare = name.rsplit('/').next().unwrap_or(name);

    // GPT family: gpt-4*, gpt-3.5*, chatgpt-*
    // Require "gpt-" followed by a digit to avoid false positives like "gpt-oss-20b"
    if bare.starts_with("gpt-") && bare.as_bytes().get(4).is_some_and(|b| b.is_ascii_digit()) {
        return true;
    }
    if bare.starts_with("chatgpt-") {
        return true;
    }

    // Reasoning model family (o1, o1-mini, o1-preview, o3, o3-mini, o3-pro, o4-mini, …)
    // Pattern: "o" + digit, optionally followed by "-suffix"
    if bare.starts_with('o')
        && bare.as_bytes().get(1).is_some_and(|b| b.is_ascii_digit())
        && bare.as_bytes().get(2).is_none_or(|b| *b == b'-')
    {
        return true;
    }

    // Legacy completion / embedding / edit models.
    // Use prefix-based checks ("text-", "code-") or exact-match for bare
    // names to avoid matching unrelated models (e.g. "adapter-v2" for "ada",
    // "turbo-llama" for "turbo").
    matches!(bare, "davinci" | "curie" | "babbage" | "ada")
        || bare.starts_with("text-davinci")
        || bare.starts_with("code-davinci")
        || bare.starts_with("text-curie")
        || bare.starts_with("text-babbage")
        || bare.starts_with("text-ada")
        || bare.starts_with("text-embedding-ada")
        || bare.starts_with("code-cushman")
}

/// Where a loaded checkpoint's multimodal configuration comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelConfigSource {
    /// A Hub checkpoint ships `config.json` at `subdir` (`""` for the
    /// repository root, or a nested subdirectory such as `"tokenizer"`) at the
    /// pinned commit `revision`. Lazy multimodal loading must resolve
    /// `config.json` and processor configs from `subdir` at `revision`. A
    /// nested `subdir` is reported whatever `revision` looks like; the caller
    /// that needs a commit refuses one that is not.
    PinnedHubConfig { revision: String, subdir: String },
    /// A local `config.json` applies (or a Hub root `config.json` at a
    /// revision that is not a hex commit SHA); standard resolution loads it
    /// with precedence over `tekken.json`.
    ConfigJson,
    /// No `config.json` applies (neither adjacent nor at the Hub root), and the
    /// tokenizer was opened from this exact Tekken file: derive multimodal
    /// settings from it rather than guessing a sibling filename.
    TekkenFile(PathBuf),
    /// Neither `config.json` nor a Tekken vocabulary file applies.
    None,
}

/// A loaded tokenizer paired with where its multimodal configuration comes from.
pub struct LoadedTokenizer {
    pub tokenizer: Arc<dyn traits::Tokenizer>,
    pub config_source: ModelConfigSource,
}

/// Determine the [`ModelConfigSource`] for a local tokenizer `source` path
/// (directory or explicit file) using the same selection rules as the factory.
pub fn local_model_config_source(source: &str) -> ModelConfigSource {
    let path = Path::new(source);
    if path.is_dir() {
        if path.join("config.json").exists() {
            ModelConfigSource::ConfigJson
        } else if tekken::has_tekken_file(path) {
            ModelConfigSource::TekkenFile(path.join(tekken::FILE_NAME))
        } else {
            ModelConfigSource::None
        }
    } else if path.is_file() {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if dir.join("config.json").exists() {
            ModelConfigSource::ConfigJson
        } else if tekken::is_tekken_file(path) {
            ModelConfigSource::TekkenFile(path.to_path_buf())
        } else {
            ModelConfigSource::None
        }
    } else {
        ModelConfigSource::None
    }
}

/// Factory function to create tokenizer with optional chat template (async
/// version). It loads as the release before the Python chat renderer did (see
/// `Readings::Released`): its callers run no remote code.
pub async fn create_tokenizer_async_with_chat_template(
    model_name_or_path: &str,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn traits::Tokenizer>> {
    create_tokenizer_async_with_chat_template_and_config_source(
        model_name_or_path,
        chat_template_path,
    )
    .await
    .map(|loaded| loaded.tokenizer)
}

/// [`create_tokenizer_async_with_chat_template`], also returning where the
/// loaded checkpoint's multimodal configuration comes from.
pub async fn create_tokenizer_async_with_chat_template_and_config_source(
    model_name_or_path: &str,
    chat_template_path: Option<&str>,
) -> Result<LoadedTokenizer> {
    load_tokenizer(
        model_name_or_path,
        chat_template_path,
        None,
        Readings::Released,
    )
    .await
}

/// Load a registered checkpoint and allow a Python renderer according to the
/// gateway's remote-code policy.
pub async fn create_registered_tokenizer(
    model_name_or_path: &str,
    chat_template_path: Option<&str>,
    trust_remote_code: bool,
) -> Result<Arc<dyn traits::Tokenizer>> {
    create_registered_tokenizer_with_config_source(
        model_name_or_path,
        chat_template_path,
        trust_remote_code,
    )
    .await
    .map(|loaded| loaded.tokenizer)
}

/// [`create_registered_tokenizer`], also returning where the loaded
/// checkpoint's multimodal configuration comes from.
pub async fn create_registered_tokenizer_with_config_source(
    model_name_or_path: &str,
    chat_template_path: Option<&str>,
    trust_remote_code: bool,
) -> Result<LoadedTokenizer> {
    load_tokenizer(
        model_name_or_path,
        chat_template_path,
        Some(trust_remote_code),
        Readings::Current,
    )
    .await
}

async fn load_tokenizer(
    model_name_or_path: &str,
    chat_template_path: Option<&str>,
    registration_trust_remote_code: Option<bool>,
    readings: Readings,
) -> Result<LoadedTokenizer> {
    // Parse off the runtime. Await the download here so it stops when this future is dropped.
    let path = Path::new(model_name_or_path);
    if is_local_tokenizer(model_name_or_path)? {
        let (source, chat_template) = (
            model_name_or_path.to_owned(),
            chat_template_path.map(str::to_owned),
        );
        let (tokenizer, tekken_file) = off_the_runtime(move || {
            create_tokenizer_reading_selected(&source, chat_template.as_deref(), readings)
        })
        .await?;
        let dir = if path.is_dir() {
            path
        } else {
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
        };
        if let Some(trust_remote_code) = registration_trust_remote_code {
            load_python_fallback(&*tokenizer, dir, None, trust_remote_code).await;
        }
        let config_source = if dir.join("config.json").exists() {
            ModelConfigSource::ConfigJson
        } else if let Some(tekken_path) = tekken_file {
            ModelConfigSource::TekkenFile(tekken_path)
        } else {
            ModelConfigSource::None
        };
        return Ok(LoadedTokenizer {
            tokenizer,
            config_source,
        });
    }

    // Check if it's a GPT model name that should use Tiktoken
    if is_likely_openai_model(model_name_or_path) {
        // Try tiktoken first, but fall back to HuggingFace if it fails
        let name = model_name_or_path.to_owned();
        match off_the_runtime(move || TiktokenTokenizer::from_model_name(&name)).await {
            Ok(tokenizer) => {
                return Ok(LoadedTokenizer {
                    tokenizer: Arc::new(tokenizer),
                    config_source: ModelConfigSource::None,
                });
            }
            Err(e) => {
                debug!(
                    "Tiktoken failed for '{}': {}, falling back to HuggingFace",
                    model_name_or_path, e
                );
            }
        }
    }

    // Try to download tokenizer files from HuggingFace
    match download_tokenizer_snapshot(path, readings).await {
        Ok(snapshot) => {
            let (cache_dir, name, chat_template) = (
                snapshot.dir.clone(),
                model_name_or_path.to_owned(),
                chat_template_path.map(str::to_owned),
            );
            let (tokenizer, tekken_file) = off_the_runtime(move || {
                create_tokenizer_from_downloaded_dir(
                    &cache_dir,
                    &name,
                    chat_template.as_deref(),
                    readings,
                )
            })
            .await?;
            if let Some(trust_remote_code) = registration_trust_remote_code {
                load_python_fallback(
                    &*tokenizer,
                    &snapshot.dir,
                    Some(&snapshot),
                    trust_remote_code,
                )
                .await;
            }
            let valid_sha = !snapshot.revision.is_empty()
                && snapshot
                    .revision
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit());
            // The factory reports what it found; a nested subdirectory at a revision that is
            // not a commit is the gateway's to refuse, as only its lazy media load needs one.
            let config_source = match snapshot.config_subdir {
                Some(subdir) if valid_sha || !subdir.is_empty() => {
                    ModelConfigSource::PinnedHubConfig {
                        revision: snapshot.revision,
                        subdir,
                    }
                }
                Some(_) => ModelConfigSource::ConfigJson,
                None => match tekken_file {
                    Some(path) => ModelConfigSource::TekkenFile(path),
                    None => ModelConfigSource::None,
                },
            };
            Ok(LoadedTokenizer {
                tokenizer,
                config_source,
            })
        }
        Err(e) => Err(Error::msg(format!(
            "Failed to download tokenizer from HuggingFace: {e}"
        ))),
    }
}

/// `parse` on the blocking pool of the runtime that drives the caller: a
/// parse of hundreds of milliseconds holds no runtime worker from the tasks
/// it serves. A parse that panics unwinds the caller, as it did inline; with
/// no runtime to hand it to, the parse runs inline as before.
async fn off_the_runtime<T: Send + 'static>(parse: impl FnOnce() -> T + Send + 'static) -> T {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return parse();
    };
    match runtime.spawn_blocking(parse).await {
        Ok(parsed) => parsed,
        Err(ended) => std::panic::resume_unwind(ended.into_panic()),
    }
}

fn missing_chat_renderer(tokenizer: &dyn traits::Tokenizer) -> Option<&ChatTemplateState> {
    if let Some(hf) = tokenizer.as_any().downcast_ref::<HuggingFaceTokenizer>() {
        hf.missing_chat_renderer()
    } else {
        tokenizer
            .as_any()
            .downcast_ref::<TiktokenTokenizer>()?
            .missing_chat_renderer()
    }
}

async fn load_python_fallback(
    tokenizer: &dyn traits::Tokenizer,
    dir: &Path,
    snapshot: Option<&TokenizerSnapshot>,
    trust_remote_code: bool,
) {
    let Some(state) = missing_chat_renderer(tokenizer) else {
        return;
    };
    if !trust_remote_code {
        state.set_python_fallback(Err(PythonChatFailure::Unavailable(
            "Python chat rendering requires --trust-remote-code and the startup tokenizer source (set by --tokenizer-path or --model-path)"
                .to_string(),
        )));
        return;
    }
    let template_dir = dir.to_path_buf();
    let result = async {
        off_the_runtime(move || confirm_jinja_absent(&template_dir)).await?;
        let checkpoint = std::path::absolute(dir)?;
        if !checkpoint.join("tokenizer_config.json").is_file()
            && !checkpoint.join("config.json").is_file()
        {
            return Err(NoCustomRenderer(
                "checkpoint has no tokenizer or model configuration for AutoTokenizer".to_string(),
            )
            .into());
        }
        if let Some(snapshot) = snapshot {
            snapshot.download_python_modules().await?;
        }
        PythonChatRenderer::load(&checkpoint).await
    }
    .await;
    match &result {
        Ok(_) => tracing::info!(source = %dir.display(), "loaded Python chat renderer"),
        Err(error) if error.is::<NoCustomRenderer>() => {
            tracing::debug!(source = %dir.display(), %error, "no custom Python chat renderer");
        }
        Err(error) => {
            tracing::warn!(source = %dir.display(), error = %format!("{error:#}"), "could not load Python chat renderer");
        }
    }
    // The tokenizer remains available for plain encoding.
    state.set_python_fallback(result.map_err(|error| {
        let message = format!("{error:#}");
        if error.is::<NoCustomRenderer>() || error.is::<ChatTemplateLoadError>() {
            PythonChatFailure::Unavailable(message)
        } else {
            PythonChatFailure::Startup(message)
        }
    }));
}

/// Only a checkpoint with no Jinja can attempt Python. A configured value
/// the existing loaders cannot use, including a named template with an
/// unrecognized name, is still a template.
fn confirm_jinja_absent(dir: &Path) -> Result<()> {
    match fs::read_to_string(dir.join("tokenizer_config.json")) {
        Ok(content) => {
            let config: serde_json::Value = serde_json::from_str(&content).map_err(|error| {
                ChatTemplateLoadError::new(format!(
                    "Failed to parse tokenizer_config.json: {error}"
                ))
            })?;
            if config
                .get("chat_template")
                .is_some_and(|value| !value.is_null())
            {
                return Err(ChatTemplateLoadError::new(
                    "tokenizer_config.json has no supported chat_template entry",
                )
                .into());
            }
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => {
            return Err(ChatTemplateLoadError::new(format!(
                "Failed to read tokenizer_config.json: {error}"
            ))
            .into());
        }
    }
    for directory in [dir.to_path_buf(), dir.join("additional_chat_templates")] {
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if directory != dir && error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(ChatTemplateLoadError::new(format!(
                    "Failed to check checkpoint for chat templates: {error}"
                ))
                .into())
            }
        };
        for entry in entries {
            let path = entry?.path();
            if path
                .extension()
                .is_some_and(|extension| extension == "jinja")
                || path
                    .file_name()
                    .is_some_and(|name| name == "chat_template.json")
            {
                return Err(ChatTemplateLoadError::new(format!(
                    "Checkpoint chat template has no usable entry: {}",
                    path.display()
                ))
                .into());
            }
        }
    }
    Ok(())
}

/// Bundles on the worker RPC carry tokenizer data and Jinja, but no Python modules.
pub fn note_worker_bundle(tokenizer: &dyn traits::Tokenizer, dir: &Path) {
    if let Some(state) = missing_chat_renderer(tokenizer) {
        let reason = match confirm_jinja_absent(dir) {
            Ok(()) => "worker tokenizer bundles do not carry Python modules; make the checkpoint available to the gateway".to_string(),
            Err(error) => error.to_string(),
        };
        state.set_python_fallback(Err(PythonChatFailure::Unavailable(reason)));
    }
}

fn is_local_tokenizer(name: &str) -> Result<bool> {
    let exists = Path::new(name)
        .try_exists()
        .with_context(|| format!("Failed to check tokenizer path: {name}"))?;
    if !exists && names_a_path(name) {
        return Err(Error::msg(format!("File not found: {name}")));
    }
    Ok(exists)
}

/// Whether `name` can only be a path, never a repository id (`owner/name`):
/// absolute, relative to `.` or `~`, or more than one separator. The Python
/// binding's loader holds the same rule; the gateway's `names_a_local_path`
/// is close to it.
fn names_a_path(name: &str) -> bool {
    starts_as_a_path(name) || name.matches('/').count() > 1
}

/// Whether `name` starts as only a path does: absolute, or relative to `.`
/// or `~`. No repository id and no model name starts so, and the guess of an
/// OpenAI model reads the last segment alone: such a name is not guessed.
fn starts_as_a_path(name: &str) -> bool {
    Path::new(name).is_absolute() || name.starts_with(['.', '~'])
}

/// The tokenizer of a checkpoint downloaded from the Hub, from the files in
/// its cache directory: `tekken.json`, else `tokenizer.json`, else a tiktoken
/// vocabulary, else the layouts the directory loader knows (`vocab.json` +
/// `merges.txt`), together with the exact Tekken file opened when loaded via
/// `tekken.json`.
fn create_tokenizer_from_downloaded_dir(
    cache_dir: &Path,
    model_name_or_path: &str,
    chat_template_path: Option<&str>,
    readings: Readings,
) -> Result<(Arc<dyn traits::Tokenizer>, Option<PathBuf>)> {
    if tekken::has_tekken_file(cache_dir) {
        let tekken_path = cache_dir.join(tekken::FILE_NAME);
        // The chat template resolves as it does for the conversion below.
        let final_chat_template =
            resolve_and_log_chat_template(chat_template_path, cache_dir, model_name_or_path);
        return Ok((
            Arc::new(TiktokenTokenizer::from_tekken_file_with_chat_template(
                &tekken_path,
                final_chat_template.as_deref(),
            )?),
            Some(tekken_path),
        ));
    }
    // Look for tokenizer.json in the cache directory
    let tokenizer_path = cache_dir.join("tokenizer.json");
    if tokenizer_path.exists() {
        // Resolve chat template: provided path takes precedence over auto-discovery
        let final_chat_template =
            resolve_and_log_chat_template(chat_template_path, cache_dir, model_name_or_path);

        let tokenizer_path_str = tokenizer_path.to_str().ok_or_else(|| {
            Error::msg(format!(
                "Tokenizer path is not valid UTF-8: {tokenizer_path:?}"
            ))
        })?;
        create_tokenizer_reading_selected(
            tokenizer_path_str,
            final_chat_template.as_deref(),
            readings,
        )
    } else if has_tiktoken_file(cache_dir) {
        Ok((
            Arc::new(TiktokenTokenizer::from_dir_reading(
                cache_dir,
                chat_template_path,
                readings,
            )?),
            None,
        ))
    } else {
        // A checkpoint that ships neither, such as the vocab.json + merges.txt
        // pair of the Qwen2 family, is the directory loader's: it gets the
        // directory, not one of the files (a tokenizer_config.json is not a
        // tokenizer), and names the layouts it accepts when none is there.
        let cache_dir_str = cache_dir
            .to_str()
            .ok_or_else(|| Error::msg(format!("Cache path is not valid UTF-8: {cache_dir:?}")))?;
        create_tokenizer_reading_selected(cache_dir_str, chat_template_path, readings)
    }
}

/// Factory function to create tokenizer from a model name or path (blocking version)
///
/// This delegates to `create_tokenizer_with_chat_template_blocking` with no chat template,
/// which handles both local files and HuggingFace Hub downloads uniformly.
pub fn create_tokenizer(model_name_or_path: &str) -> Result<Arc<dyn traits::Tokenizer>> {
    create_tokenizer_with_chat_template_blocking(model_name_or_path, None)
}

/// Factory function to create tokenizer with optional chat template (blocking version).
///
/// A local path and a Hub id both read as `Readings::Released`: its callers
/// run no remote code.
pub fn create_tokenizer_with_chat_template_blocking(
    model_name_or_path: &str,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn traits::Tokenizer>> {
    if is_local_tokenizer(model_name_or_path)? {
        return create_tokenizer_reading(
            model_name_or_path,
            chat_template_path,
            Readings::Released,
        );
    }

    // Check if it's a GPT model name that should use Tiktoken
    // Try tiktoken first, but fall back to HuggingFace if it fails
    if is_likely_openai_model(model_name_or_path) {
        match TiktokenTokenizer::from_model_name(model_name_or_path) {
            Ok(tokenizer) => return Ok(Arc::new(tokenizer)),
            Err(e) => {
                debug!(
                    "Tiktoken failed for '{}': {}, falling back to HuggingFace",
                    model_name_or_path, e
                );
            }
        }
    }

    // Fall back to HuggingFace Hub download (requires tokio runtime)
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        tokio::task::block_in_place(|| {
            handle.block_on(create_tokenizer_async_with_chat_template(
                model_name_or_path,
                chat_template_path,
            ))
        })
    } else {
        let rt = tokio::runtime::Runtime::new()?;
        rt.block_on(create_tokenizer_async_with_chat_template(
            model_name_or_path,
            chat_template_path,
        ))
    }
}

/// Get information about a tokenizer file
pub fn get_tokenizer_info(file_path: &str) -> Result<TokenizerType> {
    let path = Path::new(file_path);

    if !path.exists() {
        return Err(Error::msg(format!("File not found: {file_path}")));
    }

    let extension = path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(|s| s.to_lowercase());

    match extension.as_deref() {
        Some("json") if tekken::is_tekken_file(path) => {
            Ok(TokenizerType::Tiktoken(file_path.to_string()))
        }
        Some("json") => Ok(TokenizerType::HuggingFace(file_path.to_string())),
        _ => {
            // Try auto-detection
            use std::{fs::File, io::Read};

            let mut file = File::open(file_path)?;
            let mut buffer = vec![0u8; 512];
            let bytes_read = file.read(&mut buffer)?;
            buffer.truncate(bytes_read);

            if is_likely_json(&buffer) {
                Ok(TokenizerType::HuggingFace(file_path.to_string()))
            } else {
                Err(Error::msg("Unknown tokenizer type"))
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::print_stdout,
    reason = "diagnostic output in tests for CI skip messages and download results"
)]
mod tests {
    use serde_json::json;

    use super::{
        create_tokenizer, create_tokenizer_async, create_tokenizer_from_downloaded_dir,
        create_tokenizer_from_file, get_tokenizer_info, is_likely_json, is_likely_openai_model,
        Readings, TokenizerType,
    };
    use crate::huggingface::QWEN2_PRETOKENIZE_REGEX;

    /// A checkpoint that ships `tekken.json` loads it ahead of the
    /// `tokenizer.json` conversion beside it, from a directory, from a Hub
    /// download and as the file itself; the file alone loads too.
    #[test]
    fn a_checkpoint_that_ships_tekken_json_loads_it_ahead_of_tokenizer_json() {
        use crate::{tekken::testing, tiktoken::TiktokenTokenizer};
        let dir = testing::dir_with(&testing::minimal());
        let path = dir.path();
        let alone = create_tokenizer(path.to_str().unwrap())
            .unwrap_or_else(|e| panic!("tekken.json alone does not load: {e:#}"));
        assert_eq!(alone.encode("hello", true).unwrap().token_ids(), [1, 262]);

        // The conversion beside it: a word-level file whose `hello` is id 0.
        std::fs::write(
            path.join("tokenizer.json"),
            r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
                "decoder": null, "model": {"type": "WordLevel", "vocab": {"hello": 0, "<unk>": 1},
                "unk_token": "<unk>"}}"#,
        )
        .unwrap();
        let conversion = create_tokenizer(path.join("tokenizer.json").to_str().unwrap()).unwrap();
        assert_eq!(conversion.encode("hello", false).unwrap().token_ids(), [0]);
        for loaded in [
            create_tokenizer(path.to_str().unwrap()).unwrap(),
            create_tokenizer_from_downloaded_dir(path, "org/model", None, Readings::Current)
                .unwrap()
                .0,
            create_tokenizer_from_file(path.join("tekken.json").to_str().unwrap()).unwrap(),
        ] {
            assert!(loaded
                .as_any()
                .downcast_ref::<TiktokenTokenizer>()
                .is_some());
            assert_eq!(loaded.encode("hello", false).unwrap().token_ids(), [262]);
            assert_eq!(loaded.encode("hello", true).unwrap().token_ids(), [1, 262]);
        }
        assert!(matches!(
            get_tokenizer_info(path.join("tekken.json").to_str().unwrap()).unwrap(),
            TokenizerType::Tiktoken(_)
        ));
        assert!(matches!(
            get_tokenizer_info(path.join("tokenizer.json").to_str().unwrap()).unwrap(),
            TokenizerType::HuggingFace(_)
        ));
    }

    /// A `tekken.json` named by its own path loads as released by the file
    /// entry: a template file beside it that does not load fails no load. The
    /// public constructor, as a load with remote code, fails on it.
    #[test]
    fn a_tekken_file_named_by_its_path_loads_beside_a_template_that_does_not_load() {
        use crate::{tekken::testing, tiktoken::TiktokenTokenizer};
        let dir = testing::dir_with(&testing::minimal());
        std::fs::write(dir.path().join("chat_template.json"), "{ not json").unwrap();
        let file = dir.path().join("tekken.json");

        let loaded = create_tokenizer_from_file(file.to_str().unwrap());

        assert!(loaded.is_ok(), "{:?}", loaded.err());
        assert!(TiktokenTokenizer::from_tekken_file(&file).is_err());
    }

    /// A checkpoint that ships both files renders the chat template the
    /// conversion beside it would: the caller's template path first, else
    /// the one the directory holds, resolved the same way by every arm
    /// (the directory and the Hub download). The directory also names a
    /// template in `tokenizer_config.json`: an arm that hands the loader no
    /// path lets the loader take that one and renders `config` here, the
    /// resolving arms render the `.jinja` beside it as the conversion does.
    #[test]
    fn a_checkpoint_that_ships_both_files_resolves_its_chat_template_like_the_conversion() {
        use std::sync::Arc;

        use crate::{chat_template::ChatTemplateParams, tekken::testing, traits::Tokenizer};
        let dir = testing::dir_with(&testing::minimal());
        let path = dir.path();
        std::fs::write(
            path.join("tokenizer_config.json"),
            r#"{"chat_template": "config"}"#,
        )
        .unwrap();
        std::fs::write(
            path.join("tokenizer.json"),
            r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
                "decoder": null, "model": {"type": "WordLevel", "vocab": {"hello": 0, "<unk>": 1},
                "unk_token": "<unk>"}}"#,
        )
        .unwrap();
        std::fs::write(
            path.join("chat_template.jinja"),
            "{% for message in messages %}[{{ message['role'] }}]{{ message['content'] }}{% endfor %}",
        )
        .unwrap();
        let other = path.join("other.jinja");
        std::fs::write(&other, "{{ messages[0]['content'] }}!").unwrap();
        let messages = [json!({"role": "user", "content": "hello"})];
        let render = |tokenizer: Arc<dyn Tokenizer>| {
            tokenizer
                .apply_chat_template(&messages, ChatTemplateParams::default())
                .unwrap()
        };
        // The directory's template, from the directory and from a download.
        for loaded in [
            create_tokenizer(path.to_str().unwrap()).unwrap(),
            create_tokenizer_from_downloaded_dir(path, "org/model", None, Readings::Current)
                .unwrap()
                .0,
        ] {
            assert_eq!(render(loaded), "[user]hello");
        }
        // The caller's path first, by both arms.
        for loaded in [
            super::create_tokenizer_with_chat_template(path.to_str().unwrap(), other.to_str())
                .unwrap(),
            create_tokenizer_from_downloaded_dir(
                path,
                "org/model",
                other.to_str(),
                Readings::Current,
            )
            .unwrap()
            .0,
        ] {
            assert_eq!(render(loaded), "hello!");
        }
    }

    /// A checkpoint that ships both files and a processor template
    /// (`chat_template.json` beside a configuration template) renders a
    /// request without tools through the processor's template, as the
    /// conversion beside it does, and a request with tools through the
    /// configuration's.
    #[test]
    fn a_checkpoint_that_ships_both_files_reads_the_processor_template_like_the_conversion() {
        use crate::{
            chat_template::ChatTemplateParams, huggingface::HuggingFaceTokenizer, tekken::testing,
            traits::Tokenizer,
        };
        let dir = testing::dir_with(&testing::minimal());
        let path = dir.path();
        std::fs::write(
            path.join("tokenizer_config.json"),
            r#"{"chat_template": "config"}"#,
        )
        .unwrap();
        std::fs::write(
            path.join("chat_template.json"),
            r#"{"chat_template": "processor"}"#,
        )
        .unwrap();
        std::fs::write(
            path.join("tokenizer.json"),
            r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
                "decoder": null, "model": {"type": "WordLevel", "vocab": {"hello": 0, "<unk>": 1},
                "unk_token": "<unk>"}}"#,
        )
        .unwrap();
        let messages = [json!({"role": "user", "content": "hello"})];
        let tools = [json!({"type": "function", "function": {"name": "f", "parameters": {}}})];
        let loader = create_tokenizer(path.to_str().unwrap()).unwrap();
        let conversion = HuggingFaceTokenizer::from_file_with_chat_template(
            path.join("tokenizer.json").to_str().unwrap(),
            None,
        )
        .unwrap();
        let arms: [(&str, &dyn Tokenizer); 2] =
            [("loader", loader.as_ref()), ("conversion", &conversion)];
        for (arm, tokenizer) in arms {
            let without_tools = tokenizer
                .apply_chat_template(&messages, ChatTemplateParams::default())
                .unwrap();
            assert_eq!(without_tools, "processor", "{arm}");
            let with_tools = ChatTemplateParams {
                tools: Some(tools.as_slice()),
                ..ChatTemplateParams::default()
            };
            let with_tools = tokenizer
                .apply_chat_template(&messages, with_tools)
                .unwrap();
            assert_eq!(with_tools, "config", "{arm}");
        }
    }

    /// A downloaded checkpoint that ships `vocab.json` + `merges.txt` and no
    /// `tokenizer.json` (Qwen3-Omni) loads from its cache directory, and gives
    /// the ids of a `tokenizer.json` holding the same vocabulary, merges and
    /// added tokens with the family's normalizer and pre-tokenizer.
    #[test]
    fn a_downloaded_vocab_and_merges_pair_loads_like_its_tokenizer_json() {
        let vocab = json!({
            "H": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "w": 5, "r": 6, "d": 7, "!": 8,
            "ll": 9, "He": 10, "Hell": 11, "Hello": 12,
            "Ġw": 13, "Ġwo": 14, "Ġwor": 15, "Ġworl": 16, "Ġworld": 17
        });
        let merges = [
            ["l", "l"],
            ["H", "e"],
            ["He", "ll"],
            ["Hell", "o"],
            ["Ġ", "w"],
            ["Ġw", "o"],
            ["Ġwo", "r"],
            ["Ġwor", "l"],
            ["Ġworl", "d"],
        ];
        let added = |id: u32, content: &str, special: bool| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": special})
        };

        let downloaded = tempfile::tempdir().unwrap();
        std::fs::write(
            downloaded.path().join("vocab.json"),
            serde_json::to_vec(&vocab).unwrap(),
        )
        .unwrap();
        let mut merges_txt = String::from("#version: 0.2\n");
        for [left, right] in &merges {
            merges_txt += &format!("{left} {right}\n");
        }
        std::fs::write(downloaded.path().join("merges.txt"), merges_txt).unwrap();
        std::fs::write(
            downloaded.path().join("tokenizer_config.json"),
            serde_json::to_vec(&json!({
                "tokenizer_class": "Qwen2Tokenizer",
                "add_prefix_space": false,
                "added_tokens_decoder": {
                    "18": added(18, "<|im_start|>", true),
                    "19": added(19, "<tool_call>", false)
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let as_json = tempfile::tempdir().unwrap();
        std::fs::write(
            as_json.path().join("tokenizer.json"),
            serde_json::to_vec(&json!({
                "version": "1.0",
                "added_tokens": [added(18, "<|im_start|>", true), added(19, "<tool_call>", false)],
                "normalizer": {"type": "NFC"},
                "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                    {"type": "Split",
                     "pattern": {"Regex": QWEN2_PRETOKENIZE_REGEX},
                     "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                     "use_regex": false}
                ]},
                "post_processor": {"type": "ByteLevel", "add_prefix_space": true,
                                   "trim_offsets": false, "use_regex": true},
                "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true,
                            "use_regex": true},
                "model": {"type": "BPE", "dropout": null, "unk_token": null,
                          "continuing_subword_prefix": "", "end_of_word_suffix": "",
                          "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                          "vocab": vocab, "merges": merges}
            }))
            .unwrap(),
        )
        .unwrap();

        let (pair, _) = create_tokenizer_from_downloaded_dir(
            downloaded.path(),
            "org/model",
            None,
            Readings::Current,
        )
        .unwrap_or_else(|e| panic!("the downloaded pair does not load: {e}"));
        let reference = create_tokenizer(as_json.path().to_str().unwrap()).unwrap();
        assert_eq!(
            pair.encode("Hello world!", false).unwrap().token_ids(),
            [12, 17, 8]
        );
        for text in [
            "Hello world!",
            "<|im_start|>Hello<tool_call> world",
            "Hello  world\n\n!",
            "",
        ] {
            assert_eq!(
                pair.encode(text, false).unwrap().token_ids(),
                reference.encode(text, false).unwrap().token_ids(),
                "{text:?}"
            );
        }
    }

    #[test]
    fn test_json_detection() {
        assert!(is_likely_json(b"{\"test\": \"value\"}"));
        assert!(is_likely_json(b"  \n\t{\"test\": \"value\"}"));
        assert!(is_likely_json(b"[1, 2, 3]"));
        assert!(!is_likely_json(b"not json"));
        assert!(!is_likely_json(b""));
    }

    #[test]
    fn test_mock_tokenizer_creation() {
        let tokenizer = create_tokenizer_from_file("mock").unwrap();
        assert_eq!(tokenizer.vocab_size(), 14); // Mock tokenizer has 14 tokens
    }

    #[test]
    fn test_file_not_found() {
        let result = create_tokenizer_from_file("/nonexistent/file.json");
        assert!(result.is_err());
        if let Err(e) = result {
            assert!(e.to_string().contains("File not found"));
        }
    }

    #[test]
    fn test_create_tiktoken_tokenizer() {
        let tokenizer = create_tokenizer("gpt-4").unwrap();
        assert!(tokenizer.vocab_size() > 0);

        let text = "Hello, world!";
        let encoding = tokenizer.encode(text, false).unwrap();
        let decoded = tokenizer.decode(encoding.token_ids(), false).unwrap();
        assert_eq!(decoded, text);
    }

    /// A path that is not on this host is no repository id: the load fails
    /// as a missing file, and the Hub is not asked for it.
    #[tokio::test]
    async fn a_path_that_does_not_exist_is_not_asked_of_the_hub() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing");
        for name in [missing.to_str().unwrap(), "./owner/name"] {
            let error = create_tokenizer_async(name)
                .await
                .err()
                .expect("nothing to load")
                .to_string();
            assert_eq!(error, format!("File not found: {name}"));
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_path_that_does_not_exist_is_not_read_as_an_openai_model_name() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let missing = dir.path().join("gpt-4o");
        for name in ["models/local/gpt-4o", missing.to_str().expect("UTF-8 path")] {
            for result in [create_tokenizer(name), create_tokenizer_async(name).await] {
                let error = result
                    .err()
                    .unwrap_or_else(|| panic!("loaded {name} as an OpenAI model"));
                assert_eq!(error.to_string(), format!("File not found: {name}"));
            }
        }
    }

    #[tokio::test]
    async fn a_path_lookup_error_does_not_select_an_openai_model() {
        use std::io;

        let name = "org\0/gpt-4o";
        for result in [create_tokenizer(name), create_tokenizer_async(name).await] {
            let error = result.err().expect("invalid tokenizer path");
            let cause = error.downcast_ref::<io::Error>().expect("I/O error");
            assert_eq!(cause.kind(), io::ErrorKind::InvalidInput);
            assert!(error.to_string().contains(name), "{error:#}");
        }
    }

    #[tokio::test]
    async fn a_repository_id_can_select_an_openai_model() {
        let name = "org/gpt-4o";
        for result in [create_tokenizer(name), create_tokenizer_async(name).await] {
            let tokenizer = result.expect("built-in GPT-4o tokenizer");
            assert_eq!(tokenizer.vocab_size(), 200_019);
        }
    }

    #[tokio::test]
    async fn test_download_tokenizer_from_hf() {
        // Skip this test if HF_TOKEN is not set and we're in CI
        if std::env::var("CI").is_ok() && std::env::var("HF_TOKEN").is_err() {
            println!("Skipping HF download test in CI without HF_TOKEN");
            return;
        }

        // Try to create tokenizer for a known small model
        let result = create_tokenizer_async("bert-base-uncased").await;

        // The test might fail due to network issues or rate limiting
        // so we just check that the function executes without panic
        match result {
            Ok(tokenizer) => {
                assert!(tokenizer.vocab_size() > 0);
                println!("Successfully downloaded and created tokenizer");
            }
            Err(e) => {
                println!("Download failed (this might be expected): {e}");
                // Don't fail the test - network issues shouldn't break CI
            }
        }
    }

    #[test]
    fn test_is_likely_openai_model_positives() {
        // GPT-4 family
        assert!(is_likely_openai_model("gpt-4"));
        assert!(is_likely_openai_model("gpt-4o"));
        assert!(is_likely_openai_model("gpt-4o-mini"));
        assert!(is_likely_openai_model("gpt-4-turbo"));
        assert!(is_likely_openai_model("gpt-4-32k"));
        assert!(is_likely_openai_model("gpt-4.5-preview"));

        // GPT-3.5 family
        assert!(is_likely_openai_model("gpt-3.5-turbo"));
        assert!(is_likely_openai_model("gpt-3.5-turbo-16k"));
        assert!(is_likely_openai_model("gpt-3.5-turbo-instruct"));

        // ChatGPT
        assert!(is_likely_openai_model("chatgpt-4o-latest"));

        // Reasoning models
        assert!(is_likely_openai_model("o1"));
        assert!(is_likely_openai_model("o1-mini"));
        assert!(is_likely_openai_model("o1-preview"));
        assert!(is_likely_openai_model("o3"));
        assert!(is_likely_openai_model("o3-mini"));
        assert!(is_likely_openai_model("o3-pro"));
        assert!(is_likely_openai_model("o4-mini"));

        // Legacy models
        assert!(is_likely_openai_model("davinci"));
        assert!(is_likely_openai_model("text-davinci-003"));
        assert!(is_likely_openai_model("code-davinci-002"));
        assert!(is_likely_openai_model("curie"));
        assert!(is_likely_openai_model("text-curie-001"));
        assert!(is_likely_openai_model("babbage"));
        assert!(is_likely_openai_model("text-babbage-001"));
        assert!(is_likely_openai_model("ada"));
        assert!(is_likely_openai_model("text-ada-001"));
        assert!(is_likely_openai_model("text-embedding-ada-002"));
        assert!(is_likely_openai_model("code-cushman-001"));

        // With org prefix
        assert!(is_likely_openai_model("openai/gpt-4"));
        assert!(is_likely_openai_model("openai/o1-mini"));
        assert!(is_likely_openai_model("openai/davinci"));
    }

    #[test]
    fn test_is_likely_openai_model_negatives() {
        // HuggingFace models that should NOT match
        assert!(!is_likely_openai_model("openai/gpt-oss-20b"));
        assert!(!is_likely_openai_model("meta-llama/Llama-3-8B"));
        assert!(!is_likely_openai_model("mistralai/Mistral-7B"));
        assert!(!is_likely_openai_model("bert-base-uncased"));

        // Names that previously caused false positives
        assert!(!is_likely_openai_model("turbo-llama"));
        assert!(!is_likely_openai_model("adapter-v2"));
        assert!(!is_likely_openai_model("oracle-7b"));
        assert!(!is_likely_openai_model("open-llama"));
    }

    /// A checkpoint may ship the processor's legacy `chat_template.json`
    /// beside a `tokenizer_config.json` template, and the two can differ: the
    /// tokenizer's own template is what the engine's tokenizer renders with, a
    /// `chat_template.jinja` outranks it, and the legacy file serves a config
    /// without one.
    #[test]
    fn discovery_prefers_the_tokenizer_s_own_template_over_the_legacy_processor_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let discover = |path: &std::path::Path| super::discover_chat_template_in_dir(path);
        std::fs::write(
            path.join("chat_template.json"),
            r#"{"chat_template": "processor"}"#,
        )
        .unwrap();
        std::fs::write(
            path.join("tokenizer_config.json"),
            r#"{"chat_template": "tokenizer"}"#,
        )
        .unwrap();
        assert_eq!(discover(path), None);

        std::fs::write(path.join("chat_template.jinja"), "file").unwrap();
        assert_eq!(
            discover(path).as_deref(),
            path.join("chat_template.jinja").to_str()
        );

        std::fs::remove_file(path.join("chat_template.jinja")).unwrap();
        std::fs::write(
            path.join("tokenizer_config.json"),
            r#"{"tokenizer_class": "PreTrainedTokenizerFast"}"#,
        )
        .unwrap();
        assert_eq!(
            discover(path).as_deref(),
            path.join("chat_template.json").to_str()
        );

        // A named-template list in the config is the tokenizer's own template
        // too (default / tool_use), so the legacy file does not replace it.
        std::fs::write(
            path.join("tokenizer_config.json"),
            r#"{"chat_template": [{"name": "default", "template": "a"}, {"name": "tool_use", "template": "b"}]}"#,
        )
        .unwrap();
        assert_eq!(discover(path), None);

        // The processor's file is found beside the tokenizer's template for
        // the tool-less requests, and only when the checkpoint ships it.
        assert_eq!(
            super::discover_processor_chat_template_in_dir(path).as_deref(),
            path.join("chat_template.json").to_str()
        );
        std::fs::remove_file(path.join("chat_template.json")).unwrap();
        assert_eq!(super::discover_processor_chat_template_in_dir(path), None);
    }

    /// A parse that panics on the pool unwinds the caller, as it did when it
    /// ran inline: the panic is not turned into a failed load.
    #[tokio::test]
    #[should_panic(expected = "the parse panicked")]
    async fn a_parse_that_panics_unwinds_the_caller() {
        super::off_the_runtime(|| panic!("the parse panicked")).await;
    }

    /// With no runtime to hand the parse to, it runs inline as before: the
    /// future is ready at its first poll.
    #[test]
    fn a_parse_with_no_runtime_runs_inline() {
        use std::{
            future::Future,
            task::{Context, Poll, Waker},
        };

        let parse = std::pin::pin!(super::off_the_runtime(|| 7));
        let ready = parse.poll(&mut Context::from_waker(Waker::noop()));
        assert_eq!(ready, Poll::Ready(7));
    }
}
