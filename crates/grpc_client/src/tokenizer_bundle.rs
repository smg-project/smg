use std::{
    future::Future,
    io::{self, BufReader, Read, Seek, SeekFrom, Write},
    path::{Component, Path},
    pin::pin,
    sync::{Mutex, MutexGuard},
    time::Duration,
};

use futures::{stream, Stream, StreamExt};
use sha2::{Digest, Sha256};
use tempfile::{SpooledTempFile, TempDir};
use tokio::{runtime::Handle, task::JoinHandle};
use tracing::{debug, warn};
use zip::ZipArchive;

pub const MAX_ZIP_ENTRIES: usize = 50;
pub const MAX_UNCOMPRESSED_SIZE: u64 = 500 * 1024 * 1024;
pub const MAX_STREAM_BUNDLE_SIZE: usize = 200 * 1024 * 1024;
/// Bundles larger than this spill from memory to an anonymous temporary file.
pub const SPOOL_MEMORY_THRESHOLD: usize = 64 * 1024;
/// It also bounds the wait for the response, while a servicer zips its tokenizer directory: 8 to
/// 20 s at the caps above.
pub const MAX_STREAM_SILENCE: Duration = Duration::from_secs(30);

#[derive(Debug)]
pub struct StreamBundle {
    pub sha256: String,
    computed_sha256: String,
    len: usize,
    spooled_to_disk: bool,
    data: Mutex<SpooledTempFile>,
}

impl StreamBundle {
    fn from_spool(
        spool: SpooledTempFile,
        len: usize,
        sha256: String,
        computed_sha256: String,
    ) -> Self {
        let spooled_to_disk = spool.is_rolled();
        Self {
            sha256,
            computed_sha256,
            len,
            spooled_to_disk,
            data: Mutex::new(spool),
        }
    }

    pub fn from_bytes(bytes: &[u8], sha256: String) -> io::Result<Self> {
        let mut spool = SpooledTempFile::new(SPOOL_MEMORY_THRESHOLD);
        spool.write_all(bytes)?;
        spool.seek(SeekFrom::Start(0))?;
        Ok(Self::from_spool(
            spool,
            bytes.len(),
            sha256,
            hex_lower(&Sha256::digest(bytes)),
        ))
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_spooled_to_disk(&self) -> bool {
        self.spooled_to_disk
    }

    /// Holds the bytes to the fingerprint the stream sent, where it sent one.
    fn check_fingerprint(&self) -> Result<(), String> {
        if self.sha256.is_empty() || self.computed_sha256.eq_ignore_ascii_case(&self.sha256) {
            return Ok(());
        }
        Err(format!(
            "Bundle fingerprint mismatch: expected {}, got {}",
            self.sha256, self.computed_sha256
        ))
    }

    fn open_reader(&self) -> io::Result<LockedSpool<'_>> {
        let mut guard = self
            .data
            .lock()
            .map_err(|_| io::Error::other("stream bundle reader lock poisoned"))?;
        guard.seek(SeekFrom::Start(0))?;
        Ok(LockedSpool(guard))
    }

    /// Reads the whole bundle into memory.
    pub fn read_bytes(&self) -> io::Result<Vec<u8>> {
        let mut reader = self.open_reader()?;
        let mut bytes = Vec::with_capacity(self.len);
        reader.read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    /// SHA-256 over the name and the bytes of each file, in name order: equal for two archives of
    /// the same files, where [`Self::sha256`] changes with the time they were packed at.
    pub fn content_sha256(&self) -> io::Result<String> {
        let reader = BufReader::new(self.open_reader()?);
        let mut archive = validate_zip_archive(reader).map_err(io::Error::other)?;
        Self::hash_archive(&mut archive, MAX_UNCOMPRESSED_SIZE)
    }

    fn hash_archive<R: Read + Seek>(archive: &mut ZipArchive<R>, limit: u64) -> io::Result<String> {
        let mut files = Vec::with_capacity(archive.len());
        let mut buffer = vec![0; SPOOL_MEMORY_THRESHOLD];
        let mut remaining = limit;
        for index in 0..archive.len() {
            let file = archive.by_index(index)?;
            let name = file.name()?.into_owned();
            let mut bytes = Sha256::new();
            let mut limited = file.take(remaining.saturating_add(1));
            loop {
                let read = limited.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                spend_budget(&mut remaining, read as u64, limit).map_err(io::Error::other)?;
                bytes.update(&buffer[..read]);
            }
            files.push((name, bytes.finalize()));
        }
        files.sort_unstable();
        let mut all = Sha256::new();
        for (name, bytes) in files {
            all.update((name.len() as u64).to_le_bytes());
            all.update(name);
            all.update(bytes);
        }
        Ok(hex_lower(&all.finalize()))
    }
}

struct LockedSpool<'a>(MutexGuard<'a, SpooledTempFile>);

impl Read for LockedSpool<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}

impl Seek for LockedSpool<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.0.seek(pos)
    }
}

struct BundleWriter {
    spool: SpooledTempFile,
    hasher: Sha256,
    len: usize,
}

impl BundleWriter {
    fn write_chunk(&mut self, data: &[u8]) -> Result<(), String> {
        self.spool
            .write_all(data)
            .map_err(|e| format!("Failed to spool stream bundle chunk: {e}"))?;
        self.hasher.update(data);
        self.len += data.len();
        Ok(())
    }

    fn finish(mut self, sha256: String) -> Result<StreamBundle, String> {
        self.spool
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("Failed to rewind spooled stream bundle: {e}"))?;
        Ok(StreamBundle::from_spool(
            self.spool,
            self.len,
            sha256,
            hex_lower(&self.hasher.finalize()),
        ))
    }
}

/// Temporary extracted bundle directory with explicit cleanup support.
pub struct ExtractedArchiveDir {
    temp_dir: TempDir,
}

impl ExtractedArchiveDir {
    pub fn path(&self) -> &Path {
        self.temp_dir.path()
    }

    pub fn cleanup(self) -> Result<(), String> {
        let path = self.temp_dir.path().to_string_lossy().into_owned();
        self.temp_dir
            .close()
            .map_err(|e| format!("failed to cleanup temp dir '{path}': {e}"))
    }
}

struct AbortOnDrop<T>(JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn write_bundle_chunk(
    mut writer: BundleWriter,
    chunk_data: Vec<u8>,
) -> Result<BundleWriter, String> {
    let needs_disk = writer.spool.is_rolled()
        || writer.len.saturating_add(chunk_data.len()) > SPOOL_MEMORY_THRESHOLD;
    if needs_disk {
        if let Ok(runtime) = Handle::try_current() {
            let mut handle = AbortOnDrop(runtime.spawn_blocking(move || {
                writer.write_chunk(&chunk_data)?;
                Ok(writer)
            }));
            return match (&mut handle.0).await {
                Ok(result) => result,
                Err(err) if err.is_panic() => std::panic::resume_unwind(err.into_panic()),
                Err(err) => Err(format!("Stream bundle write task cancelled: {err}")),
            };
        }
    }
    writer.write_chunk(&chunk_data)?;
    Ok(writer)
}

async fn collect_stream_bundle_with_spool<S, C, E, F>(
    stream: &mut S,
    extract: F,
    spool: SpooledTempFile,
) -> Result<StreamBundle, String>
where
    S: Stream<Item = Result<C, E>> + Unpin,
    E: std::fmt::Display,
    F: Fn(C) -> (Vec<u8>, String),
{
    let mut sha256 = String::new();
    let mut writer = BundleWriter {
        spool,
        hasher: Sha256::new(),
        len: 0,
    };
    let mut saw_chunk = false;
    let mut last_chunk_had_sha = false;

    while let Some(result) = stream.next().await {
        let chunk = result.map_err(|e| format!("Stream error: {e}"))?;
        let (chunk_data, chunk_sha) = extract(chunk);
        saw_chunk = true;

        last_chunk_had_sha = !chunk_sha.is_empty();
        if last_chunk_had_sha {
            sha256 = chunk_sha;
        }

        let new_total = writer
            .len
            .checked_add(chunk_data.len())
            .ok_or_else(|| "Stream bundle size overflow".to_string())?;
        if new_total > MAX_STREAM_BUNDLE_SIZE {
            return Err(format!(
                "Stream bundle exceeds maximum size limit ({new_total} bytes > {MAX_STREAM_BUNDLE_SIZE} bytes)"
            ));
        }

        if !chunk_data.is_empty() {
            writer = write_bundle_chunk(writer, chunk_data).await?;
        }
    }

    if !saw_chunk {
        return Err("Empty stream: no chunks received".to_string());
    }

    if !last_chunk_had_sha {
        return Err("Stream ended without terminal sha256 fingerprint".to_string());
    }

    if writer.len == 0 {
        return Err("Received empty stream bundle".to_string());
    }

    let bundle = writer.finish(sha256)?;
    debug!(
        "Stream bundle received: {} bytes, sha256={}",
        bundle.len(),
        bundle.sha256
    );

    Ok(bundle)
}

pub async fn collect_stream_bundle<S, C, E, F>(
    stream: &mut S,
    extract: F,
) -> Result<StreamBundle, String>
where
    S: Stream<Item = Result<C, E>> + Unpin,
    E: std::fmt::Display,
    F: Fn(C) -> (Vec<u8>, String),
{
    collect_stream_bundle_with_spool(
        stream,
        extract,
        SpooledTempFile::new(SPOOL_MEMORY_THRESHOLD),
    )
    .await
}

async fn unless_silent<T>(wait: impl Future<Output = T>) -> Result<T, String> {
    let silent = MAX_STREAM_SILENCE.as_secs();
    tokio::time::timeout(MAX_STREAM_SILENCE, wait)
        .await
        .map_err(|_| format!("get_tokenizer sent nothing for {silent}s"))
}

/// A call that falls silent ends at [`MAX_STREAM_SILENCE`]; one that keeps sending has the whole
/// timeout.
pub async fn collect_bundle_from_rpc<S, C, E, F>(
    rpc_future: impl Future<Output = Result<tonic::Response<S>, tonic::Status>>,
    extract: F,
    timeout_duration: Duration,
) -> Result<StreamBundle, Box<dyn std::error::Error + Send + Sync>>
where
    S: Stream<Item = Result<C, E>> + Unpin,
    E: std::fmt::Display,
    F: Fn(C) -> (Vec<u8>, String),
{
    tokio::time::timeout(timeout_duration, async {
        let stream = unless_silent(rpc_future).await??.into_inner();
        let chunks = stream::unfold(stream, |mut stream| async move {
            let next = unless_silent(stream.next()).await.transpose()?;
            let chunk = next.and_then(|chunk| chunk.map_err(|e| e.to_string()));
            Some((chunk, stream))
        });
        collect_stream_bundle(&mut pin!(chunks), extract)
            .await
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })
    })
    .await
    .map_err(|_| -> Box<dyn std::error::Error + Send + Sync> {
        format!(
            "get_tokenizer timed out after {}s",
            timeout_duration.as_secs()
        )
        .into()
    })?
}

// digest 0.11's `Output` is a `hybrid_array::Array` without `LowerHex`, so format bytes ourselves.
fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut acc, b| {
            let _ = write!(acc, "{b:02x}");
            acc
        })
}

pub fn validate_bundle_sha256(bundle: &StreamBundle) -> Result<(), String> {
    bundle.check_fingerprint()
}

fn checked_add_uncompressed_size(total: u64, entry_size: u64) -> Result<u64, String> {
    total
        .checked_add(entry_size)
        .ok_or_else(|| "Zip archive total uncompressed size overflowed u64".to_string())
}

fn spend_budget(remaining: &mut u64, n: u64, limit: u64) -> Result<(), String> {
    *remaining = remaining
        .checked_sub(n)
        .ok_or_else(|| format!("Zip archive uncompressed size exceeded {limit} bytes"))?;
    Ok(())
}

pub fn validate_zip_archive<R: Read + Seek>(reader: R) -> Result<ZipArchive<R>, String> {
    let mut archive =
        ZipArchive::new(reader).map_err(|e| format!("Failed to open zip archive: {e}"))?;

    if archive.len() > MAX_ZIP_ENTRIES {
        return Err(format!(
            "Zip archive has too many entries ({} > {})",
            archive.len(),
            MAX_ZIP_ENTRIES
        ));
    }

    let mut total_uncompressed: u64 = 0;
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|e| format!("Failed to read zip entry {i}: {e}"))?;
        let path = entry
            .name()
            .map_err(|e| format!("Failed to read the name of zip entry {i}: {e}"))?;
        if entry.is_symlink() {
            return Err(format!("Zip archive contains symlink entry: {path}"));
        }
        let has_traversal = Path::new(&*path).components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        });
        if has_traversal || entry.enclosed_name().is_none() {
            return Err(format!("Zip archive contains unsafe path: {path}"));
        }
        total_uncompressed = checked_add_uncompressed_size(total_uncompressed, entry.size())?;
    }

    if total_uncompressed > MAX_UNCOMPRESSED_SIZE {
        return Err(format!(
            "Zip archive uncompressed size too large ({total_uncompressed} bytes > {MAX_UNCOMPRESSED_SIZE} bytes)"
        ));
    }

    Ok(archive)
}

fn extract_archive(
    archive: &mut ZipArchive<impl Read + Seek>,
    dest: &Path,
    limit: u64,
) -> Result<(), String> {
    let fail = |e: io::Error| format!("archive extraction failed: {e}");
    let mut remaining = limit;
    for i in 0..archive.len() {
        let entry = archive.by_index(i).map_err(|e| fail(io::Error::other(e)))?;
        if entry.is_symlink() {
            return Err(format!("archive extraction rejected symlink at entry {i}"));
        }
        let rel = entry
            .enclosed_name()
            .ok_or_else(|| format!("archive extraction rejected unsafe path at entry {i}"))?;
        let out_path = dest.join(rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path).map_err(fail)?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).map_err(fail)?;
        }
        let mut out = std::fs::File::create(&out_path).map_err(fail)?;
        let copied =
            io::copy(&mut entry.take(remaining.saturating_add(1)), &mut out).map_err(fail)?;
        spend_budget(&mut remaining, copied, limit)?;
    }
    Ok(())
}

pub fn extract_bundle_to_tempdir(bundle: &StreamBundle) -> Result<ExtractedArchiveDir, String> {
    let reader = bundle
        .open_reader()
        .map_err(|e| format!("failed to read stream bundle: {e}"))?;
    let mut archive = validate_zip_archive(BufReader::new(reader))?;
    let dir = tempfile::tempdir().map_err(|e| format!("failed to create temp dir: {e}"))?;
    extract_archive(&mut archive, dir.path(), MAX_UNCOMPRESSED_SIZE)?;

    Ok(ExtractedArchiveDir { temp_dir: dir })
}

pub fn with_extracted_bundle<R>(
    bundle: &StreamBundle,
    operation: impl FnOnce(&Path) -> Result<R, String>,
) -> Result<R, String> {
    let extracted = extract_bundle_to_tempdir(bundle)?;
    let result = operation(extracted.path());

    if let Err(e) = extracted.cleanup() {
        warn!("Bundle extraction tempdir cleanup failed: {}", e);
    }

    result
}

#[cfg(test)]
mod tests {
    use std::{
        collections::VecDeque,
        fs,
        future::poll_fn,
        io::{Cursor, Write},
        pin::Pin,
        sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            mpsc, Arc,
        },
        task::{Context, Poll},
    };

    use futures::{executor::block_on, stream};
    use sha2::{Digest, Sha256};
    use tokio::sync::{mpsc as tokio_mpsc, oneshot, Notify};
    use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};

    use super::*;

    fn identity(chunk: (Vec<u8>, String)) -> (Vec<u8>, String) {
        chunk
    }

    type ChunkResult = Result<(Vec<u8>, String), &'static str>;

    fn build_test_zip(entry_count: usize, payload: &[u8]) -> Vec<u8> {
        let cursor = Cursor::new(Vec::new());
        let mut writer = ZipWriter::new(cursor);

        for i in 0..entry_count {
            writer
                .start_file(format!("file-{i}.txt"), SimpleFileOptions::default())
                .unwrap();
            writer.write_all(payload).unwrap();
        }

        writer.finish().unwrap().into_inner()
    }

    fn build_stored_zip(payload: &[u8]) -> Vec<u8> {
        let cursor = Cursor::new(Vec::new());
        let mut writer = ZipWriter::new(cursor);
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        writer.start_file("file-0.txt", options).unwrap();
        writer.write_all(payload).unwrap();
        writer.finish().unwrap().into_inner()
    }

    fn make_bundle(compressed_data: Vec<u8>, sha256: String) -> StreamBundle {
        StreamBundle::from_bytes(&compressed_data, sha256).unwrap()
    }

    #[cfg(target_os = "linux")]
    fn open_temp_fds_in(dir: &Path) -> usize {
        let canonical = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        let Ok(entries) = fs::read_dir("/proc/self/fd") else {
            return 0;
        };
        entries
            .filter_map(Result::ok)
            .filter_map(|entry| fs::read_link(entry.path()).ok())
            .filter(|target| target.starts_with(&canonical))
            .count()
    }

    #[cfg(target_os = "linux")]
    fn open_temp_file_in(dir: &Path) -> fs::File {
        let canonical = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        let fd_path = fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(Result::ok)
            .find(|entry| {
                fs::read_link(entry.path())
                    .map(|target| target.starts_with(&canonical))
                    .unwrap_or(false)
            })
            .expect("expected an open temp fd in spool dir")
            .path();
        fs::File::open(fd_path).unwrap()
    }

    fn assert_spool_dir_clean(dir: &Path) {
        assert_eq!(fs::read_dir(dir).unwrap().count(), 0);
        #[cfg(target_os = "linux")]
        assert_eq!(open_temp_fds_in(dir), 0);
    }

    struct ParkAfterChunks {
        chunks: VecDeque<ChunkResult>,
        parked: Arc<Notify>,
        notified: bool,
    }

    impl Stream for ParkAfterChunks {
        type Item = ChunkResult;

        fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            if let Some(item) = self.chunks.pop_front() {
                return Poll::Ready(Some(item));
            }
            if !self.notified {
                self.notified = true;
                self.parked.notify_one();
            }
            Poll::Pending
        }
    }

    #[test]
    fn collect_single_chunk() {
        let mut s = stream::iter(vec![
            Ok((b"zipdata".to_vec(), "abc123".to_string())) as ChunkResult
        ]);

        let bundle = block_on(collect_stream_bundle(&mut s, identity)).unwrap();
        assert_eq!(bundle.read_bytes().unwrap(), b"zipdata");
        assert_eq!(bundle.sha256, "abc123");
    }

    #[test]
    fn collect_multiple_chunks() {
        let mut s = stream::iter(vec![
            Ok((b"abc".to_vec(), String::new())) as ChunkResult,
            Ok((b"def".to_vec(), String::new())),
            Ok((b"ghi".to_vec(), "sha".to_string())),
        ]);

        let bundle = block_on(collect_stream_bundle(&mut s, identity)).unwrap();
        assert_eq!(bundle.read_bytes().unwrap(), b"abcdefghi");
        assert_eq!(bundle.sha256, "sha");
    }

    #[test]
    fn collect_uses_last_non_empty_sha256() {
        let mut s = stream::iter(vec![
            Ok((b"abc".to_vec(), "sha-old".to_string())) as ChunkResult,
            Ok((b"def".to_vec(), String::new())),
            Ok((b"ghi".to_vec(), "sha-new".to_string())),
        ]);

        let bundle = block_on(collect_stream_bundle(&mut s, identity)).unwrap();
        assert_eq!(bundle.read_bytes().unwrap(), b"abcdefghi");
        assert_eq!(bundle.sha256, "sha-new");
    }

    #[test]
    fn collect_rejects_missing_terminal_sha256() {
        let mut s = stream::iter(vec![
            Ok((b"abc".to_vec(), "sha-old".to_string())) as ChunkResult,
            Ok((b"def".to_vec(), String::new())),
        ]);

        let err = block_on(collect_stream_bundle(&mut s, identity)).unwrap_err();
        assert!(err.contains("without terminal sha256"));
    }

    #[test]
    fn collect_empty_stream() {
        let mut s = stream::iter(Vec::<ChunkResult>::new());

        let err = block_on(collect_stream_bundle(&mut s, identity)).unwrap_err();
        assert!(err.contains("no chunks received"));
    }

    #[test]
    fn collect_stream_error() {
        let mut s = stream::iter(vec![
            Ok((b"abc".to_vec(), String::new())),
            Err("socket closed"),
        ]);

        let err = block_on(collect_stream_bundle(&mut s, identity)).unwrap_err();
        assert!(err.contains("Stream error: socket closed"));
    }

    #[test]
    fn collect_exceeds_max_size() {
        let oversized = vec![0u8; MAX_STREAM_BUNDLE_SIZE + 1];
        let mut s = stream::iter(vec![Ok((oversized, String::new())) as ChunkResult]);

        let err = block_on(collect_stream_bundle(&mut s, identity)).unwrap_err();
        assert!(err.contains("exceeds maximum size limit"));
    }

    #[test]
    fn collect_rejects_no_sha256() {
        let mut s = stream::iter(vec![Ok((b"data".to_vec(), String::new())) as ChunkResult]);

        let err = block_on(collect_stream_bundle(&mut s, identity)).unwrap_err();
        assert!(err.contains("without terminal sha256"));
    }

    #[tokio::test]
    async fn collect_large_bundle_spools_to_disk_validates_and_extracts_repeatedly() {
        let spool_dir = tempfile::tempdir().unwrap();
        let payload: Vec<u8> = (0..(SPOOL_MEMORY_THRESHOLD * 3))
            .map(|i| (i % 251) as u8)
            .collect();
        let zip_bytes = build_stored_zip(&payload);
        let sha256 = hex_lower(&Sha256::digest(&zip_bytes));

        let mut chunks: Vec<ChunkResult> = zip_bytes
            .chunks(SPOOL_MEMORY_THRESHOLD / 2)
            .map(|part| Ok((part.to_vec(), String::new())))
            .collect();
        if let Some(Ok((_, last_sha))) = chunks.last_mut() {
            *last_sha = sha256.clone();
        }
        let mut s = stream::iter(chunks);

        let bundle = collect_stream_bundle_with_spool(
            &mut s,
            identity,
            SpooledTempFile::new_in(SPOOL_MEMORY_THRESHOLD, spool_dir.path()),
        )
        .await
        .unwrap();

        assert!(bundle.is_spooled_to_disk());
        assert_eq!(bundle.len(), zip_bytes.len());
        assert_eq!(bundle.read_bytes().unwrap(), zip_bytes);
        validate_bundle_sha256(&bundle).unwrap();
        #[cfg(target_os = "linux")]
        assert_eq!(open_temp_fds_in(spool_dir.path()), 1);

        // Extracting twice from &StreamBundle verifies rewind on the spooled file.
        for _ in 0..2 {
            let extracted = extract_bundle_to_tempdir(&bundle).unwrap();
            assert_eq!(
                fs::read(extracted.path().join("file-0.txt")).unwrap(),
                payload
            );
            extracted.cleanup().unwrap();
        }

        drop(bundle);
        assert_spool_dir_clean(spool_dir.path());
    }

    #[tokio::test]
    async fn collect_spooled_bundle_rejects_hash_mismatch() {
        let spool_dir = tempfile::tempdir().unwrap();
        let mut s = stream::iter(vec![
            Ok((vec![b'a'; SPOOL_MEMORY_THRESHOLD], String::new())) as ChunkResult,
            Ok((vec![b'b'; SPOOL_MEMORY_THRESHOLD], "deadbeef".to_string())),
        ]);

        let bundle = collect_stream_bundle_with_spool(
            &mut s,
            identity,
            SpooledTempFile::new_in(SPOOL_MEMORY_THRESHOLD, spool_dir.path()),
        )
        .await
        .unwrap();
        assert!(bundle.is_spooled_to_disk());

        let err = validate_bundle_sha256(&bundle).unwrap_err();
        assert!(err.contains("Bundle fingerprint mismatch"));
        drop(bundle);
        assert_spool_dir_clean(spool_dir.path());
    }

    #[tokio::test]
    async fn collect_size_cap_rejection_cleans_up_spooled_file() {
        let spool_dir = tempfile::tempdir().unwrap();
        let first_len = SPOOL_MEMORY_THRESHOLD + 1024;
        let second_len = MAX_STREAM_BUNDLE_SIZE - SPOOL_MEMORY_THRESHOLD;
        let mut s = stream::iter(vec![
            Ok((vec![b'x'; first_len], String::new())) as ChunkResult,
            Ok((vec![0u8; second_len], "sha".to_string())),
        ]);

        let err = collect_stream_bundle_with_spool(
            &mut s,
            identity,
            SpooledTempFile::new_in(SPOOL_MEMORY_THRESHOLD, spool_dir.path()),
        )
        .await
        .unwrap_err();
        assert!(err.contains("exceeds maximum size limit"));
        assert_spool_dir_clean(spool_dir.path());
    }

    #[tokio::test]
    async fn collect_truncated_spooled_stream_cleans_up_temp_file() {
        let spool_dir = tempfile::tempdir().unwrap();
        let mut no_sha = stream::iter(vec![
            Ok((vec![1u8; SPOOL_MEMORY_THRESHOLD], String::new())) as ChunkResult,
            Ok((vec![2u8; SPOOL_MEMORY_THRESHOLD], String::new())),
        ]);
        let err = collect_stream_bundle_with_spool(
            &mut no_sha,
            identity,
            SpooledTempFile::new_in(SPOOL_MEMORY_THRESHOLD, spool_dir.path()),
        )
        .await
        .unwrap_err();
        assert!(err.contains("without terminal sha256"));
        assert_spool_dir_clean(spool_dir.path());

        let mut errored = stream::iter(vec![
            Ok((vec![1u8; SPOOL_MEMORY_THRESHOLD], String::new())) as ChunkResult,
            Ok((vec![2u8; SPOOL_MEMORY_THRESHOLD], String::new())),
            Err("connection reset"),
        ]);
        let err = collect_stream_bundle_with_spool(
            &mut errored,
            identity,
            SpooledTempFile::new_in(SPOOL_MEMORY_THRESHOLD, spool_dir.path()),
        )
        .await
        .unwrap_err();
        assert!(err.contains("Stream error: connection reset"));
        assert_spool_dir_clean(spool_dir.path());
    }

    #[tokio::test]
    async fn collect_cancellation_cleans_up_spooled_temp_file() {
        let spool_dir = tempfile::tempdir().unwrap();
        let parked = Arc::new(Notify::new());
        let mut s = ParkAfterChunks {
            chunks: VecDeque::from(vec![
                Ok((vec![1u8; SPOOL_MEMORY_THRESHOLD], String::new())),
                Ok((vec![2u8; SPOOL_MEMORY_THRESHOLD], String::new())),
            ]),
            parked: Arc::clone(&parked),
            notified: false,
        };

        let mut collect_fut = Box::pin(collect_stream_bundle_with_spool(
            &mut s,
            identity,
            SpooledTempFile::new_in(SPOOL_MEMORY_THRESHOLD, spool_dir.path()),
        ));

        tokio::select! {
            biased;
            () = parked.notified() => {}
            result = &mut collect_fut => panic!("stalled stream unexpectedly finished: {result:?}"),
        }

        #[cfg(target_os = "linux")]
        assert_eq!(open_temp_fds_in(spool_dir.path()), 1);

        drop(collect_fut);
        assert_spool_dir_clean(spool_dir.path());
    }

    #[test]
    fn collect_cancellation_aborts_queued_blocking_write() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();

        runtime.block_on(async {
            let spool_dir = tempfile::tempdir().unwrap();
            let first_len = SPOOL_MEMORY_THRESHOLD + 1024;
            let second_len = 4096;

            let (chunk_tx, mut chunk_rx) = tokio_mpsc::unbounded_channel::<ChunkResult>();
            let after_first = Arc::new(Notify::new());
            let after_first_poll = Arc::clone(&after_first);
            let yielded = Arc::new(AtomicUsize::new(0));
            let yielded_poll = Arc::clone(&yielded);
            let mut s = stream::poll_fn(move |cx| match chunk_rx.poll_recv(cx) {
                Poll::Ready(item) => {
                    yielded_poll.fetch_add(1, Ordering::SeqCst);
                    Poll::Ready(item)
                }
                Poll::Pending => {
                    if yielded_poll.load(Ordering::SeqCst) == 1 {
                        after_first_poll.notify_one();
                    }
                    Poll::Pending
                }
            });

            chunk_tx
                .send(Ok((vec![1u8; first_len], String::new())))
                .unwrap();

            let mut collect_fut = Box::pin(collect_stream_bundle_with_spool(
                &mut s,
                identity,
                SpooledTempFile::new_in(SPOOL_MEMORY_THRESHOLD, spool_dir.path()),
            ));

            tokio::select! {
                biased;
                () = after_first.notified() => {}
                result = &mut collect_fut => {
                    panic!("stream unexpectedly finished after chunk 1: {result:?}")
                }
            }

            #[cfg(target_os = "linux")]
            let spool_file = {
                let file = open_temp_file_in(spool_dir.path());
                assert_eq!(file.metadata().unwrap().len(), first_len as u64);
                file
            };

            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = mpsc::channel::<()>();
            let blocker = tokio::task::spawn_blocking(move || {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
            });
            entered_rx.await.unwrap();

            chunk_tx
                .send(Ok((vec![2u8; second_len], "sha".to_string())))
                .unwrap();
            poll_fn(|cx| {
                assert!(collect_fut.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;

            drop(collect_fut);
            drop(s);
            assert_eq!(yielded.load(Ordering::SeqCst), 2);

            release_tx.send(()).unwrap();
            blocker.await.unwrap();
            tokio::task::spawn_blocking(|| ()).await.unwrap();

            #[cfg(target_os = "linux")]
            {
                assert_eq!(
                    spool_file.metadata().unwrap().len(),
                    first_len as u64,
                    "queued blocking write must not execute after cancellation"
                );
                drop(spool_file);
            }
            assert_spool_dir_clean(spool_dir.path());
        });
    }

    #[test]
    fn abort_on_drop_cancels_queued_blocking_task() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();

        runtime.block_on(async {
            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = mpsc::channel::<()>();
            let blocker = tokio::task::spawn_blocking(move || {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
            });
            entered_rx.await.unwrap();

            let ran = Arc::new(AtomicBool::new(false));
            let ran_task = Arc::clone(&ran);
            let queued = AbortOnDrop(tokio::task::spawn_blocking(move || {
                ran_task.store(true, Ordering::SeqCst);
            }));
            drop(queued);

            release_tx.send(()).unwrap();
            blocker.await.unwrap();
            tokio::task::spawn_blocking(|| ()).await.unwrap();

            assert!(!ran.load(Ordering::SeqCst));
        });
    }

    const NEVER: u64 = u64::MAX;

    async fn rpc_sending(
        response: u64,
        chunks: Vec<(u64, &'static str)>,
    ) -> Result<tonic::Response<impl Stream<Item = ChunkResult> + Unpin>, tonic::Status> {
        tokio::time::sleep(Duration::from_secs(response)).await;
        let sent = stream::iter(chunks).then(|(seconds, sha256)| async move {
            tokio::time::sleep(Duration::from_secs(seconds)).await;
            Ok((b"part".to_vec(), sha256.to_string()))
        });
        Ok(tonic::Response::new(Box::pin(sent)))
    }

    async fn collected<S: Stream<Item = ChunkResult> + Unpin>(
        rpc: impl Future<Output = Result<tonic::Response<S>, tonic::Status>>,
    ) -> (u64, Result<Vec<u8>, String>) {
        let began = tokio::time::Instant::now();
        let bundle = collect_bundle_from_rpc(rpc, identity, Duration::from_secs(120)).await;
        let bundle = bundle.map(|bundle| bundle.read_bytes().unwrap());
        (began.elapsed().as_secs(), bundle.map_err(|e| e.to_string()))
    }

    #[tokio::test(start_paused = true)]
    async fn collect_bundle_from_rpc_gives_up_a_call_that_never_answers() {
        assert_eq!(
            collected(rpc_sending(NEVER, vec![])).await,
            (30, Err("get_tokenizer sent nothing for 30s".to_string()))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn collect_bundle_from_rpc_gives_up_a_stream_that_stops_in_its_middle() {
        let rpc = rpc_sending(0, vec![(10, ""), (10, ""), (NEVER, "")]);
        assert_eq!(
            collected(rpc).await,
            (
                50,
                Err("Stream error: get_tokenizer sent nothing for 30s".to_string())
            )
        );
    }

    /// The bound starts again at the response and at each chunk: a call that sends one of
    /// them every 29 s keeps its whole timeout.
    #[tokio::test(start_paused = true)]
    async fn collect_bundle_from_rpc_keeps_a_stream_that_sends_slowly() {
        let rpc = rpc_sending(29, vec![(29, ""), (29, ""), (29, "sha")]);
        assert_eq!(collected(rpc).await, (116, Ok(b"partpartpart".to_vec())));
    }

    #[tokio::test(start_paused = true)]
    async fn collect_bundle_from_rpc_enforces_absolute_timeout() {
        let rpc = rpc_sending(0, vec![(29, ""); 8]);
        assert_eq!(
            collected(rpc).await,
            (120, Err("get_tokenizer timed out after 120s".to_string()))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn collect_bundle_from_rpc_reports_an_error_the_stream_sends() {
        let sent: Vec<ChunkResult> = vec![
            Ok((b"part".to_vec(), String::new())),
            Err("connection reset"),
        ];
        let rpc = async { Ok::<_, tonic::Status>(tonic::Response::new(stream::iter(sent))) };
        assert_eq!(
            collected(rpc).await,
            (0, Err("Stream error: connection reset".to_string()))
        );
    }

    /// A call the worker refuses keeps its status: the gateway reads `Unimplemented` there.
    #[tokio::test]
    async fn collect_bundle_from_rpc_keeps_the_status_of_a_refused_call() {
        let refused = tonic::Status::unimplemented("no tokenizer bundle");
        let rpc = async { Err::<tonic::Response<stream::Empty<ChunkResult>>, _>(refused) };
        let err = collect_bundle_from_rpc(rpc, identity, Duration::from_secs(120))
            .await
            .unwrap_err();
        let code = err.downcast_ref::<tonic::Status>().map(tonic::Status::code);
        assert_eq!(code, Some(tonic::Code::Unimplemented));
    }

    #[test]
    fn validate_sha256_accepts_matching_fingerprint() {
        let compressed_data = b"test-bundle".to_vec();
        let sha256 = hex_lower(&Sha256::digest(&compressed_data));
        let bundle = make_bundle(compressed_data, sha256);

        validate_bundle_sha256(&bundle).unwrap();
    }

    #[test]
    fn validate_sha256_accepts_uppercase_fingerprint() {
        let compressed_data = b"test-bundle".to_vec();
        let sha256 = hex_lower(&Sha256::digest(&compressed_data)).to_uppercase();
        let bundle = make_bundle(compressed_data, sha256);

        validate_bundle_sha256(&bundle).unwrap();
    }

    #[test]
    fn validate_sha256_rejects_mismatch() {
        let bundle = make_bundle(b"test-bundle".to_vec(), "deadbeef".to_string());

        let err = validate_bundle_sha256(&bundle).unwrap_err();
        assert!(err.contains("fingerprint mismatch"));
    }

    #[test]
    fn validate_sha256_allows_missing_fingerprint() {
        let bundle = make_bundle(b"test-bundle".to_vec(), String::new());
        validate_bundle_sha256(&bundle).unwrap();
    }

    #[test]
    fn validate_zip_accepts_valid_zip() {
        let zip_bytes = build_test_zip(1, b"hello");
        let archive = validate_zip_archive(Cursor::new(zip_bytes)).unwrap();
        assert_eq!(archive.len(), 1);
    }

    #[test]
    fn validate_zip_rejects_invalid_data() {
        let err = validate_zip_archive(Cursor::new(vec![1, 2, 3, 4])).unwrap_err();
        assert!(err.contains("Failed to open zip archive"));
    }

    #[test]
    fn validate_zip_rejects_too_many_entries() {
        let zip_bytes = build_test_zip(MAX_ZIP_ENTRIES + 1, b"x");
        let err = validate_zip_archive(Cursor::new(zip_bytes)).unwrap_err();
        assert!(err.contains("too many entries"));
    }

    #[test]
    fn validate_zip_rejects_unsafe_paths() {
        let cursor = Cursor::new(Vec::new());
        let mut writer = ZipWriter::new(cursor);
        writer
            .start_file("../evil.txt", SimpleFileOptions::default())
            .unwrap();
        writer.write_all(b"x").unwrap();
        let zip_bytes = writer.finish().unwrap().into_inner();

        let err = validate_zip_archive(Cursor::new(zip_bytes)).unwrap_err();
        assert!(err.contains("unsafe path"));
    }

    #[test]
    fn checked_add_rejects_u64_overflow() {
        let err = checked_add_uncompressed_size(u64::MAX, 1).unwrap_err();
        assert!(err.contains("overflowed u64"));
    }

    #[test]
    fn the_content_digest_reads_the_files_and_not_the_packing() {
        let packed = |year: u16, method, files: &[(&str, &str)]| {
            let time = zip::DateTime::from_date_and_time(year, 1, 1, 0, 0, 0).unwrap();
            let options = SimpleFileOptions::default()
                .last_modified_time(time)
                .compression_method(method);
            let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
            for (name, bytes) in files {
                writer.start_file(*name, options).unwrap();
                writer.write_all(bytes.as_bytes()).unwrap();
            }
            make_bundle(writer.finish().unwrap().into_inner(), String::new())
        };
        let (stored, deflated) = (CompressionMethod::Stored, CompressionMethod::Deflated);
        let digest = |bundle: StreamBundle| bundle.content_sha256().unwrap();
        let first = packed(2020, stored, &[("a", "one"), ("b", "two")]);
        let again = packed(2021, deflated, &[("b", "two"), ("a", "one")]);
        assert_ne!(first.computed_sha256, again.computed_sha256);
        let first = digest(first);
        assert_eq!(first, digest(again));
        for other in [
            [("a", "one"), ("b", "2")],
            [("a", "one"), ("c", "two")],
            [("a", "two"), ("b", "one")],
        ] {
            assert_ne!(first, digest(packed(2020, stored, &other)));
        }
        assert!(make_bundle(vec![0; 8], String::new())
            .content_sha256()
            .is_err());
    }

    #[test]
    fn extract_bundle_extracts_files() {
        let zip_bytes = build_test_zip(1, b"hello");
        let sha256 = hex_lower(&Sha256::digest(&zip_bytes));
        let bundle = make_bundle(zip_bytes, sha256);

        let extracted = extract_bundle_to_tempdir(&bundle).unwrap();
        let file_path = extracted.path().join("file-0.txt");
        let content = fs::read(file_path).unwrap();
        assert_eq!(content, b"hello");
        extracted.cleanup().unwrap();
    }

    fn patch_zip_uncompressed_size(zip_bytes: &mut [u8], declared: u32) {
        let le = declared.to_le_bytes();
        let mut local_patched = 0usize;
        let mut central_patched = 0usize;
        for i in 0..zip_bytes.len().saturating_sub(28) {
            if &zip_bytes[i..i + 4] == b"PK\x03\x04" {
                zip_bytes[i + 22..i + 26].copy_from_slice(&le);
                local_patched += 1;
            } else if &zip_bytes[i..i + 4] == b"PK\x01\x02" {
                zip_bytes[i + 24..i + 28].copy_from_slice(&le);
                central_patched += 1;
            }
        }
        assert!(local_patched > 0 && local_patched == central_patched);
    }

    #[test]
    fn validate_and_extract_reject_symlink_entries() {
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        writer
            .add_symlink("escape.txt", "/etc/passwd", SimpleFileOptions::default())
            .unwrap();
        let zip_bytes = writer.finish().unwrap().into_inner();

        let err = validate_zip_archive(Cursor::new(zip_bytes.clone())).unwrap_err();
        assert!(err.contains("symlink"), "unexpected error: {err}");

        let bundle = make_bundle(zip_bytes, String::new());
        let err = bundle
            .content_sha256()
            .expect_err("content_sha256 must reject symlink");
        assert!(
            err.to_string().contains("symlink"),
            "unexpected error: {err}"
        );

        let err = extract_bundle_to_tempdir(&bundle)
            .err()
            .expect("must reject symlink");
        assert!(err.contains("symlink"), "unexpected error: {err}");

        let dir = tempfile::tempdir().unwrap();
        let mut raw_symlink = ZipArchive::new(Cursor::new(bundle.read_bytes().unwrap())).unwrap();
        let err = extract_archive(&mut raw_symlink, dir.path(), 1_024).unwrap_err();
        assert!(err.contains("symlink"), "unexpected error: {err}");

        let mut bad = ZipWriter::new(Cursor::new(Vec::new()));
        bad.start_file("../escape.txt", SimpleFileOptions::default())
            .unwrap();
        bad.write_all(b"x").unwrap();
        let mut raw_bad = ZipArchive::new(Cursor::new(bad.finish().unwrap().into_inner())).unwrap();
        let err = extract_archive(&mut raw_bad, dir.path(), 1_024).unwrap_err();
        assert!(err.contains("unsafe path"), "unexpected error: {err}");
    }

    #[test]
    fn validate_rejects_absolute_and_nul_paths_and_allows_exact_entry_cap() {
        for bad_path in ["/etc/passwd", "dir/../escape.txt", "bad\0name.txt"] {
            let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
            writer
                .start_file(bad_path, SimpleFileOptions::default())
                .unwrap();
            writer.write_all(b"x").unwrap();
            let zip_bytes = writer.finish().unwrap().into_inner();
            let err = validate_zip_archive(Cursor::new(zip_bytes)).unwrap_err();
            assert!(
                err.contains("unsafe path"),
                "expected unsafe path for {bad_path:?}, got: {err}"
            );
        }

        let at_entry_cap = build_test_zip(MAX_ZIP_ENTRIES, b"x");
        assert_eq!(
            validate_zip_archive(Cursor::new(at_entry_cap))
                .unwrap()
                .len(),
            MAX_ZIP_ENTRIES
        );
    }

    #[test]
    fn decompressed_byte_cap_enforced_across_single_multi_and_lying_header_archives() {
        let deflate = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        writer.start_file("big.txt", deflate).unwrap();
        writer.write_all(&[b'A'; 200]).unwrap();
        let single_zip = writer.finish().unwrap().into_inner();

        let mut single_archive = ZipArchive::new(Cursor::new(single_zip.clone())).unwrap();
        let err = StreamBundle::hash_archive(&mut single_archive, 100).unwrap_err();
        assert!(
            err.to_string().contains("uncompressed size exceeded"),
            "unexpected error: {err}"
        );
        let dir = tempfile::tempdir().unwrap();
        let mut single_archive = ZipArchive::new(Cursor::new(single_zip.clone())).unwrap();
        let err = extract_archive(&mut single_archive, dir.path(), 100).unwrap_err();
        assert!(
            err.contains("uncompressed size exceeded"),
            "unexpected error: {err}"
        );

        let mut lying_zip = single_zip;
        patch_zip_uncompressed_size(&mut lying_zip, 10);
        assert_eq!(
            validate_zip_archive(Cursor::new(lying_zip.clone()))
                .unwrap()
                .len(),
            1
        );
        let lying_bundle = make_bundle(lying_zip, String::new());
        assert!(lying_bundle.content_sha256().is_err());
        assert!(extract_bundle_to_tempdir(&lying_bundle).is_err());

        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        writer.start_file("part-a.txt", deflate).unwrap();
        writer.write_all(&[b'B'; 60]).unwrap();
        writer.start_file("part-b.txt", deflate).unwrap();
        writer.write_all(&[b'C'; 60]).unwrap();
        let multi_zip = writer.finish().unwrap().into_inner();

        let mut multi_archive = ZipArchive::new(Cursor::new(multi_zip.clone())).unwrap();
        let err = StreamBundle::hash_archive(&mut multi_archive, 100).unwrap_err();
        assert!(
            err.to_string().contains("uncompressed size exceeded"),
            "unexpected error: {err}"
        );
        let dir2 = tempfile::tempdir().unwrap();
        let mut multi_archive = ZipArchive::new(Cursor::new(multi_zip)).unwrap();
        let err = extract_archive(&mut multi_archive, dir2.path(), 100).unwrap_err();
        assert!(
            err.contains("uncompressed size exceeded"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn valid_nested_bundle_respects_exact_cap_and_extracts_dirs_and_files() {
        let deflate = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        writer.add_directory("nested/", deflate).unwrap();
        writer.add_directory("empty_dir/", deflate).unwrap();
        writer.start_file("nested/a.txt", deflate).unwrap();
        writer.write_all(&[b'x'; 40]).unwrap();
        writer.start_file("deep/sub/b.json", deflate).unwrap();
        writer.write_all(&[b'y'; 60]).unwrap();
        writer.start_file("empty.txt", deflate).unwrap();
        let zip_bytes = writer.finish().unwrap().into_inner();

        assert_eq!(
            validate_zip_archive(Cursor::new(zip_bytes.clone()))
                .unwrap()
                .len(),
            5
        );

        let bundle = make_bundle(zip_bytes.clone(), String::new());
        let mut exact_archive = ZipArchive::new(Cursor::new(zip_bytes.clone())).unwrap();
        let digest_at_cap = StreamBundle::hash_archive(&mut exact_archive, 100).unwrap();
        assert_eq!(digest_at_cap, bundle.content_sha256().unwrap());
        let mut tight_archive = ZipArchive::new(Cursor::new(zip_bytes.clone())).unwrap();
        assert!(StreamBundle::hash_archive(&mut tight_archive, 99).is_err());

        let extracted = extract_bundle_to_tempdir(&bundle).unwrap();
        assert!(extracted.path().join("nested").is_dir());
        assert!(extracted.path().join("empty_dir").is_dir());
        assert_eq!(
            fs::read(extracted.path().join("nested/a.txt")).unwrap(),
            vec![b'x'; 40]
        );
        assert_eq!(
            fs::read(extracted.path().join("deep/sub/b.json")).unwrap(),
            vec![b'y'; 60]
        );
        assert_eq!(
            fs::read(extracted.path().join("empty.txt")).unwrap(),
            Vec::<u8>::new()
        );
        extracted.cleanup().unwrap();

        let exact_dir = tempfile::tempdir().unwrap();
        let mut exact_archive = ZipArchive::new(Cursor::new(zip_bytes.clone())).unwrap();
        extract_archive(&mut exact_archive, exact_dir.path(), 100).unwrap();
        assert_eq!(
            fs::read(exact_dir.path().join("deep/sub/b.json")).unwrap(),
            vec![b'y'; 60]
        );
        let tight_dir = tempfile::tempdir().unwrap();
        let mut tight_archive = ZipArchive::new(Cursor::new(zip_bytes)).unwrap();
        assert!(extract_archive(&mut tight_archive, tight_dir.path(), 99).is_err());
    }
}
