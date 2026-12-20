/// The tokenizer crate's tests carry this file too, byte for byte (a parity test checks).
pub mod hub_fetch;

use std::{fs, path::PathBuf};

use crate::server::blocking_http_client;

/// Names a directory with the DeepSeek-V4.1 tokenizer files; when set, nothing is fetched.
pub const DEEPSEEK_V41_MODEL_DIR_ENV: &str = "DEEPSEEK_V41_MODEL_DIR";
/// Names a directory with the Kimi-K3 tokenizer files; when set, nothing is fetched.
pub const KIMI_K3_TOKENIZER_DIR_ENV: &str = "SMG_KIMI_K3_TOKENIZER_DIR";

struct CheckpointTokenizer {
    label: &'static str,
    override_env: &'static str,
    repo: &'static str,
    cache_dir: &'static str,
    files: &'static [(&'static str, usize)],
    /// Renderer detection reads the architecture from it, the multimodal registry the image token.
    config_json: &'static str,
}

const DEEPSEEK_V41: CheckpointTokenizer = CheckpointTokenizer {
    label: "DeepSeek-V4.1",
    override_env: DEEPSEEK_V41_MODEL_DIR_ENV,
    repo: "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main",
    cache_dir: ".tokenizer_cache/deepseek_v41",
    files: &[
        ("tokenizer.json", 1_000_000),
        ("tokenizer_config.json", 500),
    ],
    config_json: r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41","image_token_id":129264}"#,
};

const KIMI_K3: CheckpointTokenizer = CheckpointTokenizer {
    label: "Kimi-K3",
    override_env: KIMI_K3_TOKENIZER_DIR_ENV,
    repo: "https://huggingface.co/moonshotai/Kimi-K3/resolve/main",
    cache_dir: ".tokenizer_cache/kimi_k3",
    files: &[
        ("tiktoken.model", 1_000_000),
        ("tokenizer_config.json", 500),
    ],
    config_json: r#"{"architectures":["KimiK3ForConditionalGeneration"],"model_type":"kimi_k3"}"#,
};

/// The DeepSeek-V4.1 tokenizer directory, from `DEEPSEEK_V41_MODEL_DIR` or fetched once; `None`
/// when the hub never answered.
pub fn ensure_deepseek_v41_cached() -> Option<PathBuf> {
    DEEPSEEK_V41.ensure_cached()
}

/// The Kimi-K3 tokenizer directory, from `SMG_KIMI_K3_TOKENIZER_DIR` or fetched once; `None` when
/// the hub never answered.
pub fn ensure_kimi_k3_cached() -> Option<PathBuf> {
    KIMI_K3.ensure_cached()
}

impl CheckpointTokenizer {
    /// `None` only when the hub never answered and no override is set, so an offline box skips; a
    /// hub that answers wrongly or an unwritable cache panics.
    #[expect(
        clippy::panic,
        clippy::print_stdout,
        reason = "a test helper: a download that goes wrong fails loudly, a skipped one is said"
    )]
    fn ensure_cached(&self) -> Option<PathBuf> {
        if let Some(dir) = std::env::var_os(self.override_env) {
            return Some(PathBuf::from(dir));
        }
        let _guard = hub_fetch::download_lock();
        let dir = PathBuf::from(self.cache_dir);
        fs::create_dir_all(&dir)
            .unwrap_or_else(|error| panic!("cannot create {}: {error}", dir.display()));
        let client = blocking_http_client();
        for &(file, min_bytes) in self.files {
            let path = dir.join(file);
            if path.is_file() {
                continue;
            }
            let url = format!("{}/{file}", self.repo);
            println!("Downloading {} {file} from {url}...", self.label);
            let answer = match hub_fetch::fetch(&client, &url) {
                Ok(answer) => answer,
                Err(error) if !hub_fetch::answered(&error) => {
                    println!(
                        "{} {file}: the hub did not answer ({error}); nothing cached",
                        self.label
                    );
                    return None;
                }
                Err(error) => panic!("GET {url}: {error}"),
            };
            assert!(
                answer.status.is_success(),
                "GET {url}: HTTP {}",
                answer.status
            );
            assert!(
                answer.body.len() >= min_bytes,
                "GET {url}: {} bytes, expected at least {min_bytes}",
                answer.body.len()
            );
            // Named for this process: the lock is per process; another renames its own whole file.
            let mut part = path.clone().into_os_string();
            part.push(format!(".{}.part", std::process::id()));
            let part = PathBuf::from(part);
            fs::write(&part, &answer.body)
                .unwrap_or_else(|error| panic!("cannot write {}: {error}", part.display()));
            fs::rename(&part, &path).unwrap_or_else(|error| {
                panic!("cannot rename {} into place: {error}", part.display())
            });
            println!("Cached {} ({} bytes)", path.display(), answer.body.len());
        }
        let config = dir.join("config.json");
        if !config.is_file() {
            fs::write(&config, self.config_json)
                .unwrap_or_else(|error| panic!("cannot write {}: {error}", config.display()));
        }
        Some(dir)
    }
}
