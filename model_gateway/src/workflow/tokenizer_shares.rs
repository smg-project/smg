//! Sharing a tokenizer across names avoids parsing and storing a large vocabulary twice.
//! Each name keeps its registry entry, ID and optional cache wrapper. Weak references let
//! the tokenizer drop when its last owner releases it.

use std::{
    fs,
    future::Future,
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Weak},
    time::UNIX_EPOCH,
};

use dashmap::DashMap;
use llm_tokenizer::traits::Tokenizer;
use tokio::sync::Mutex;

/// Limit total file bytes hashed. Larger files (often model weights) contribute only path,
/// size and modification time, so a rewrite preserving all three can go undetected.
const HASHED_BYTES: u64 = 64 * 1024 * 1024;

/// Count files and directories at every depth.
const MAX_ENTRIES: usize = 256;

/// Hash the exact source spelling because it affects loading. Include the whole source
/// directory (or the source file's parent tree) since the loader may read adjacent or nested
/// files. Hash each file's path, size, modification time and bytes subject to [`HASHED_BYTES`].
/// An explicit chat template counts as an extra file, so different template paths stay separate.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct FilesRead([u8; blake3::OUT_LEN]);

impl FilesRead {
    /// On `None` the loader runs independently and reports its own errors. This can happen for
    /// nonlocal sources such as Hub IDs, read errors or trees over [`MAX_ENTRIES`].
    /// Before opening files, skip sharing if their combined size exceeds [`HASHED_BYTES`],
    /// excluding files individually over that limit.
    pub(super) fn of(source: &str, chat_template: Option<&str>) -> Option<Self> {
        let given = Path::new(source);
        // Resolve the directory once. The loader looks beside a file symlink, not its target.
        let dir = if fs::metadata(given).ok()?.is_dir() {
            given
        } else {
            let dir = given.parent()?;
            if dir.as_os_str().is_empty() {
                Path::new(".")
            } else {
                dir
            }
        };

        let mut dirs = vec![fs::canonicalize(dir).ok()?];
        let mut files = Vec::new();
        let mut entries = 0_usize;
        while let Some(next) = dirs.pop() {
            for entry in fs::read_dir(next).ok()? {
                entries += 1;
                if entries > MAX_ENTRIES {
                    return None;
                }
                let path = entry.ok()?.path();
                // Through a link, as the load reads it.
                let Ok(metadata) = fs::metadata(&path) else {
                    continue;
                };
                if metadata.is_dir() {
                    dirs.push(path);
                } else if metadata.is_file() {
                    files.push((path, metadata));
                }
            }
        }
        files.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
        let below = files.len();
        if let Some(template) = chat_template {
            files.push((PathBuf::from(template), regular_file(template)?));
        }
        let to_hash: u64 = files
            .iter()
            .map(|(_, metadata)| metadata.len())
            .filter(|len| *len <= HASHED_BYTES)
            .sum();
        if to_hash > HASHED_BYTES {
            return None;
        }

        let mut hasher = blake3::Hasher::new();
        hasher.update(&(source.len() as u64).to_le_bytes());
        hasher.update(source.as_bytes());
        hasher.update(&(below as u64).to_le_bytes());
        for (path, metadata) in &files {
            let name = path.as_os_str().as_encoded_bytes();
            hasher.update(&(name.len() as u64).to_le_bytes());
            hasher.update(name);
            let modified = metadata.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
            hasher.update(&modified.as_nanos().to_le_bytes());
            let len = metadata.len();
            hasher.update(&len.to_le_bytes());
            if len <= HASHED_BYTES {
                // Read exactly the size counted above. Reject a short read if the file shrank.
                let mut bytes = fs::File::open(path).ok()?.take(len);
                hasher.update_reader(&mut bytes).ok()?;
                if bytes.limit() != 0 {
                    return None;
                }
            }
        }
        Some(Self(*hasher.finalize().as_bytes()))
    }

    /// A worker's bundle, by the digest of its files and the chat template file loaded over it.
    /// The key context keeps it apart from every hash of [`Self::of`].
    pub(super) fn of_bundle(content: &str, chat_template: Option<&str>) -> Option<Self> {
        let mut hasher = blake3::Hasher::new_derive_key("smg worker tokenizer bundle");
        hasher.update(content.as_bytes());
        if let Some(template) = chat_template {
            regular_file(template)?;
            hasher.update(blake3::hash(&fs::read(template).ok()?).as_bytes());
            hasher.update(template.as_bytes());
        }
        Some(Self(*hasher.finalize().as_bytes()))
    }
}

/// Anything else, such as a pipe, may give its bytes only once: they are left to the loader.
fn regular_file(path: &str) -> Option<fs::Metadata> {
    fs::metadata(path).ok().filter(fs::Metadata::is_file)
}

/// Hold the mutex through the load so concurrent callers can reuse the same tokenizer.
type Slot = Arc<Mutex<Option<Weak<dyn Tokenizer>>>>;

#[derive(Default)]
pub(super) struct TokenizerShares {
    slots: DashMap<FilesRead, Slot>,
}

/// Share across registries only within one remote-code policy. `None` selects the factory's
/// `Readings::Released` rules for gateways started without remote code.
pub(super) fn shares(trust_remote_code: Option<bool>) -> &'static TokenizerShares {
    static TRUSTED: LazyLock<TokenizerShares> = LazyLock::new(TokenizerShares::default);
    static UNTRUSTED: LazyLock<TokenizerShares> = LazyLock::new(TokenizerShares::default);
    static RELEASED: LazyLock<TokenizerShares> = LazyLock::new(TokenizerShares::default);
    match trust_remote_code {
        Some(true) => &TRUSTED,
        Some(false) => &UNTRUSTED,
        None => &RELEASED,
    }
}

impl TokenizerShares {
    /// Reuse a live tokenizer for the same [`FilesRead`] unless Python chat startup failed or
    /// its renderer closed. On a miss, record a successful load only if both reads return the
    /// same hash. A detected rewrite or `None` from either read prevents recording.
    pub(super) async fn load<R, F, Fut, E>(&self, read: R, load: F) -> Result<Arc<dyn Tokenizer>, E>
    where
        R: Fn() -> Option<FilesRead> + Send + Sync + 'static,
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Arc<dyn Tokenizer>, E>>,
    {
        let read = Arc::new(read);
        let Some(files) = off_the_runtime(&read).await else {
            return load().await;
        };

        // Rewrites can leave stale keys. Remove a slot only after its tokenizer and loads are gone.
        self.slots.retain(|_, slot| {
            Arc::strong_count(slot) > 1
                || slot.try_lock().map_or(true, |held| {
                    held.as_ref().is_some_and(|held| held.strong_count() > 0)
                })
        });

        let slot = Arc::clone(&self.slots.entry(files.clone()).or_default());
        let mut held = slot.lock().await;
        if let Some(tokenizer) = held.as_ref().and_then(Weak::upgrade).filter(|tokenizer| {
            !tokenizer.python_chat_startup_failed()
                && tokenizer
                    .python_chat_renderer()
                    .is_none_or(|renderer| !renderer.is_closed())
        }) {
            return Ok(tokenizer);
        }

        let tokenizer = load().await?;
        if off_the_runtime(&read).await.as_ref() == Some(&files) {
            *held = Some(Arc::downgrade(&tokenizer));
        }
        Ok(tokenizer)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.slots.len()
    }
}

/// Use the blocking pool because walking and hashing can stall requests for tens of milliseconds.
/// A read that fails to finish due to panic or runtime shutdown counts as `None`.
async fn off_the_runtime<R>(read: &Arc<R>) -> Option<FilesRead>
where
    R: Fn() -> Option<FilesRead> + Send + Sync + 'static,
{
    let read = Arc::clone(read);
    tokio::task::spawn_blocking(move || read())
        .await
        .ok()
        .flatten()
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/tokenizer_shares/tests.rs"]
mod tests;
