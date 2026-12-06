//! One tokenizer for the names that load the same files
//!
//! The registry keys a tokenizer by name, so two model names whose
//! tokenizers load from one directory each parsed it and each held its
//! tables: tens of megabytes resident a name for a large vocabulary. The
//! registration's loader asks here first: a load handed the same source,
//! whose files read the same as those of a tokenizer still held, takes that
//! tokenizer. Each name keeps its own registry entry and id, and its own
//! cache wrapper around the shared tokenizer; a chat template file a name
//! hands in is part of what was read, so names with different templates
//! share nothing.
//!
//! Only weak references are kept: a tokenizer lives as long as an entry
//! holds it and no longer.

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

/// The bytes one [`FilesRead`] hashes at most. A file longer than this
/// enters by path, size and modification time alone: model weights sit
/// beside the tokenizer files, which are far smaller (such a file rewritten
/// in place under the same size and time reads the same). A tree whose
/// other files sum to more is not read for sharing: the sum is taken from
/// the sizes, before any file is opened.
const HASHED_BYTES: u64 = 64 * 1024 * 1024;

/// A tree with more entries than this, files and directories at any depth,
/// is not read for sharing.
const MAX_ENTRIES: usize = 256;

/// What a load from files reads, as one hash: the source as the load was
/// handed it, every file below the directory that holds the tokenizer (the
/// source itself, or the directory beside a source file) by path, size,
/// modification time and bytes, and the chat template file handed in, as one
/// more file. A load reads files beside the one it is pointed at (the
/// tokenizer's config, a template) and in a directory below, so the whole
/// tree stands in; and it reads how its source is spelled, so two spellings
/// of one directory are two sources.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct FilesRead([u8; blake3::OUT_LEN]);

impl FilesRead {
    /// `None` where the load runs alone and reports its own error: a source
    /// that is no path on this host (a hub id), a file or a directory that
    /// cannot be read, a tree beyond [`MAX_ENTRIES`] or [`HASHED_BYTES`].
    pub(super) fn of(source: &str, chat_template: Option<&str>) -> Option<Self> {
        let given = Path::new(source);
        // A load reads beside the path it is pointed at, not beside what a
        // link to a file resolves to: the directory part alone is resolved,
        // once, so one read walks one place.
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
            files.push((PathBuf::from(template), fs::metadata(template).ok()?));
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
                // No more than the size summed above, and no less: a file
                // that shrank under the read is not what was summed.
                let mut bytes = fs::File::open(path).ok()?.take(len);
                hasher.update_reader(&mut bytes).ok()?;
                if bytes.limit() != 0 {
                    return None;
                }
            }
        }
        Some(Self(*hasher.finalize().as_bytes()))
    }
}

/// The tokenizer last loaded for one [`FilesRead`]; the mutex is held
/// through a load, so two loads of the same files are one.
type Slot = Arc<Mutex<Option<Weak<dyn Tokenizer>>>>;

/// The tokenizers loaded from files and still held, by what was read.
#[derive(Default)]
pub(super) struct TokenizerShares {
    slots: DashMap<FilesRead, Slot>,
}

/// Share a tokenizer across registries with the same remote-code policy:
/// `None` is a gateway started without remote code, whose loads read the
/// files as the release did.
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
    /// The tokenizer of the files `read` names: the living tokenizer loaded
    /// for the same files, else the one `load` makes.
    ///
    /// `read` runs before the load and again behind it: the tokenizer is
    /// recorded only where both agree, so one loaded while its files were
    /// rewritten is never handed to a later load. A `read` of `None` (see
    /// [`FilesRead::of`]) loads alone and records nothing. Each `read` runs
    /// on the blocking pool (see [`off_the_runtime`]).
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

        // A key whose tokenizer is gone and that no load holds is forgotten:
        // a rewritten file leaves its old key behind otherwise.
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

/// One `read` on the blocking pool: it walks a tree and hashes up to
/// [`HASHED_BYTES`], tens of milliseconds a runtime worker would be held
/// from the requests it serves. A read that did not end (it panicked, or
/// the runtime is shutting down) is a read of `None`.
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
