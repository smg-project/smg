//! Selection, entry names, compression and chunk size follow the Python servicers'
//! `build_tokenizer_zip` and `CHUNK_SIZE`, so the Router's bundle loader sees the same thing.

use std::{
    fs::{self, File},
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use futures::stream;
use sha2::{Digest, Sha256};
use smg_grpc_client::{common_proto::GetTokenizerChunk, tokenizer_bundle as tb};
use tokio::task::spawn_blocking;
use tonic::Status;
use tracing::{info, warn};
use zip::{result::ZipError, write::SimpleFileOptions, CompressionMethod, ZipWriter};

use crate::BoxStream;

/// Bytes per streamed chunk (the Python servicers' `CHUNK_SIZE`).
pub(crate) const CHUNK_SIZE: usize = 64 * 1024;

/// Exact file names, in bundle order (the Python `TOKENIZER_FILES`).
const TOKENIZER_FILES: [&str; 17] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "tiktoken.model",
    "tekken.json",
    "chat_template.json",
    "chat_template.jinja",
    "tokenizer-compat/chat_template.jinja",
    "preprocessor_config.json",
    "image_preprocessing.json",
    "processor_config.json",
    "video_preprocessor_config.json",
];

/// Name suffixes added after the exact names, one family at a time in this
/// order (the Python `TOKENIZER_GLOBS`: `*.tiktoken`, `*.jinja`, `*.model`).
const TOKENIZER_SUFFIXES: [&str; 3] = [".tiktoken", ".jinja", ".model"];

/// Suffix families are sorted by name where Python takes directory order; a missing directory
/// selects nothing, as `Path.glob` does.
fn select_files_capped(dir: &Path, max_entries: usize) -> io::Result<Vec<(String, PathBuf)>> {
    let mut selected: Vec<(String, PathBuf)> = TOKENIZER_FILES
        .into_iter()
        .map(|name| (name.to_string(), dir.join(name)))
        .filter(|(_, path)| path.is_file())
        .collect();
    if selected.len() > max_entries {
        let (d, n) = (dir.display(), selected.len());
        return Err(invalid(format!("{d}: {n} > {max_entries} tokenizer files")));
    }
    let mut names = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        let mut iter = entries.filter_map(Result::ok).filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let ok = TOKENIZER_SUFFIXES.iter().any(|s| name.ends_with(s))
                && !TOKENIZER_FILES.contains(&name.as_str())
                && entry.path().is_file();
            ok.then_some(name)
        });
        names.extend(iter.by_ref().take(max_entries - selected.len()));
        if iter.next().is_some() {
            let d = dir.display();
            return Err(invalid(format!("{d}: > {max_entries} tokenizer files")));
        }
    }
    names.sort_unstable();
    for suffix in TOKENIZER_SUFFIXES {
        for name in names.iter().filter(|name| name.ends_with(suffix)) {
            selected.push((name.clone(), dir.join(name)));
        }
    }
    Ok(selected)
}

#[derive(Clone, Copy)]
struct Limits {
    entries: usize,
    uncompressed: u64,
    compressed: usize,
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

struct BoundedCursor {
    inner: Cursor<Vec<u8>>,
    limit: usize,
}

impl Write for BoundedCursor {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let end = self.inner.position().saturating_add(buf.len() as u64);
        if end > self.limit as u64 {
            return Err(invalid(format!(
                "compressed bundle {end} B > {} B",
                self.limit
            )));
        }
        self.inner.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Seek for BoundedCursor {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

#[derive(Debug)]
pub(super) struct TokenizerBundle {
    pub(super) zip: Vec<u8>,
    pub(super) sha256: String,
}

impl TokenizerBundle {
    pub(super) fn build(dir: &Path) -> io::Result<Self> {
        Self::build_with_limits(
            dir,
            Limits {
                entries: tb::MAX_ZIP_ENTRIES,
                uncompressed: tb::MAX_UNCOMPRESSED_SIZE,
                compressed: tb::MAX_STREAM_BUNDLE_SIZE,
            },
        )
    }

    fn build_with_limits(dir: &Path, limits: Limits) -> io::Result<Self> {
        let files = select_files_capped(dir, limits.entries)?;
        if files.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("No tokenizer files found in {}", dir.display()),
            ));
        }
        let options = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Deflated)
            .unix_permissions(0o644);
        let zip_err = |e| match e {
            ZipError::Io(e) => e,
            e => io::Error::other(e),
        };
        let mut writer = ZipWriter::new(BoundedCursor {
            inner: Cursor::new(Vec::new()),
            limit: limits.compressed,
        });
        let mut rem = limits.uncompressed;
        for (name, path) in &files {
            writer.start_file(name.as_str(), options).map_err(zip_err)?;
            let copied = io::copy(
                &mut File::open(path)?.take(rem.saturating_add(1)),
                &mut writer,
            )?;
            if copied > rem {
                let (d, lim) = (dir.display(), limits.uncompressed);
                return Err(invalid(format!("'{name}' in {d}: > {lim} B uncompressed")));
            }
            rem -= copied;
        }
        let zip = writer.finish().map_err(zip_err)?.inner.into_inner();
        let sha256 = hex_lower(&Sha256::digest(&zip));
        Ok(Self { zip, sha256 })
    }

    pub(super) fn into_chunks(self) -> impl Iterator<Item = GetTokenizerChunk> {
        let Self { zip, sha256 } = self;
        let total = zip.len();
        let count = total.div_ceil(CHUNK_SIZE).max(1);
        (0..count).map(move |index| {
            let start = index * CHUNK_SIZE;
            let end = total.min(start + CHUNK_SIZE);
            GetTokenizerChunk {
                data: zip[start..end].to_vec(),
                sha256: if index + 1 == count {
                    sha256.clone()
                } else {
                    String::new()
                },
            }
        })
    }
}

/// digest 0.11's output has no `LowerHex`, so the hex is formatted by hand.
fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        })
}

pub(crate) async fn get_tokenizer(
    tokenizer_dir: Option<String>,
) -> Result<BoxStream<GetTokenizerChunk>, Status> {
    let Some(dir) = tokenizer_dir else {
        return Err(Status::failed_precondition(
            "Tokenizer path is not configured on this server.",
        ));
    };
    let bundle = spawn_blocking(move || TokenizerBundle::build(Path::new(&dir)))
        .await
        .map_err(|error| Status::internal(format!("tokenizer bundle task failed: {error}")))?
        .map_err(|error| {
            warn!(%error, "failed to build the tokenizer bundle");
            Status::internal(error.to_string())
        })?;
    info!(
        bytes = bundle.zip.len(),
        sha256 = %bundle.sha256,
        "streaming tokenizer bundle"
    );
    Ok(Box::pin(stream::iter(bundle.into_chunks().map(Ok))))
}

#[cfg(test)]
#[path = "../tests/unit/tokenizer_bundle/tests.rs"]
mod tests;
