//! Heap allocation bounds for streaming `GetTokenizer` bundles.
//!
//! A separate test binary so it can install a counting global allocator and
//! prove that streaming and holding large bundles keeps heap use bounded
//! instead of scaling linearly with bundle size.

#![expect(
    clippy::print_stderr,
    reason = "print measured peak and retained heap bytes for the test plan"
)]
#![expect(
    unsafe_code,
    reason = "a counting global allocator needs the unsafe GlobalAlloc trait"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    sync::atomic::{AtomicIsize, Ordering},
};

use futures::{executor::block_on, future::try_join_all, stream, Stream};
use sha2::{Digest, Sha256};
use smg_grpc_client::tokenizer_bundle::{
    collect_stream_bundle, validate_bundle_sha256, with_extracted_bundle,
};
use tempfile::NamedTempFile;
use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};

const CHUNK_SIZE: usize = 64 * 1024;
const BUNDLE_PAYLOAD_SIZE: usize = 4 * 1024 * 1024;
const MAX_PEAK_DELTA: isize = 512 * 1024;
const MAX_RETAINED_DELTA: isize = 64 * 1024;
const MAX_CONCURRENT_PEAK_DELTA: isize = 2 * 1024 * 1024;

static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);
static PEAK_BYTES: AtomicIsize = AtomicIsize::new(0);

fn record_delta(delta: isize) {
    let live = LIVE_BYTES.fetch_add(delta, Ordering::SeqCst) + delta;
    PEAK_BYTES.fetch_max(live, Ordering::SeqCst);
}

struct Counting;

// SAFETY: forwards every allocation call unchanged to the system allocator and
// updates lock-free atomic counters without allocating.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: caller upholds `GlobalAlloc::alloc` contract.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_delta(layout.size() as isize);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: caller upholds `GlobalAlloc::alloc_zeroed` contract.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_delta(layout.size() as isize);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_delta(-(layout.size() as isize));
        // SAFETY: `ptr` was returned by `System` for `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: caller upholds `GlobalAlloc::realloc` contract.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            record_delta(new_size as isize - layout.size() as isize);
        }
        new_ptr
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

fn sha256_file(file: &mut File) -> io::Result<(usize, String)> {
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; CHUNK_SIZE];
    let mut total = 0;
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
        total += read;
    }
    file.seek(SeekFrom::Start(0))?;
    Ok((total, hex_lower(&hasher.finalize())))
}

/// Builds a valid stored zip archive of `BUNDLE_PAYLOAD_SIZE` bytes in a temp
/// file so concurrent readers can stream chunks without holding the archive in RAM.
fn build_source_zip_file() -> io::Result<(NamedTempFile, usize, String, String)> {
    let temp = NamedTempFile::new()?;
    let mut writer = ZipWriter::new(temp.reopen()?);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    writer.start_file("tokenizer.json", options)?;

    let mut payload_hasher = Sha256::new();
    let mut block = [0u8; CHUNK_SIZE];
    for index in 0..(BUNDLE_PAYLOAD_SIZE / CHUNK_SIZE) {
        block.fill((index & 0xff) as u8);
        writer.write_all(&block)?;
        payload_hasher.update(block);
    }

    let mut file = writer.finish()?;
    let (zip_len, zip_sha256) = sha256_file(&mut file)?;
    let payload_sha256 = hex_lower(&payload_hasher.finalize());
    Ok((temp, zip_len, zip_sha256, payload_sha256))
}

fn chunk_stream(
    mut file: File,
    total_len: usize,
    sha256: String,
) -> io::Result<impl Stream<Item = io::Result<(Vec<u8>, String)>> + Unpin> {
    file.seek(SeekFrom::Start(0))?;
    Ok(Box::pin(stream::unfold(
        (file, 0usize, total_len, sha256),
        |(mut file, mut sent, total, sha)| async move {
            if sent >= total {
                return None;
            }
            let take = CHUNK_SIZE.min(total - sent);
            let mut buf = vec![0u8; take];
            if let Err(err) = file.read_exact(&mut buf) {
                return Some((Err(err), (file, total, total, sha)));
            }
            sent += take;
            let terminal_sha = if sent == total {
                sha.clone()
            } else {
                String::new()
            };
            Some((Ok((buf, terminal_sha)), (file, sent, total, sha)))
        },
    )))
}

#[test]
fn streaming_and_holding_large_bundles_keeps_heap_bounded() {
    let (source_file, zip_len, zip_sha256, payload_sha256) = build_source_zip_file().unwrap();
    assert!(zip_len >= BUNDLE_PAYLOAD_SIZE);

    // Part 1: single 4 MiB bundle via futures::executor::block_on (no Tokio runtime).
    let mut s = chunk_stream(source_file.reopen().unwrap(), zip_len, zip_sha256.clone()).unwrap();
    let baseline = LIVE_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(baseline, Ordering::SeqCst);

    let bundle = block_on(collect_stream_bundle(&mut s, |chunk| chunk)).unwrap();
    drop(s);

    let peak_delta = PEAK_BYTES.load(Ordering::SeqCst) - baseline;
    let retained_delta = LIVE_BYTES.load(Ordering::SeqCst) - baseline;
    eprintln!(
        "single 4 MiB bundle: zip_len={zip_len} peak_delta={peak_delta} retained_delta={retained_delta}"
    );
    assert!(
        retained_delta <= MAX_RETAINED_DELTA,
        "retained heap bytes {retained_delta} exceeded {MAX_RETAINED_DELTA} for a {zip_len}-byte bundle"
    );
    assert!(
        peak_delta <= MAX_PEAK_DELTA,
        "peak heap bytes {peak_delta} exceeded {MAX_PEAK_DELTA} for a {zip_len}-byte bundle"
    );

    let extract_baseline = LIVE_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(extract_baseline, Ordering::SeqCst);

    validate_bundle_sha256(&bundle).unwrap();
    let extracted_sha = with_extracted_bundle(&bundle, |dir| {
        let mut extracted = File::open(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        Ok(sha256_file(&mut extracted).map_err(|e| e.to_string())?.1)
    })
    .unwrap();
    let extract_peak_delta = PEAK_BYTES.load(Ordering::SeqCst) - extract_baseline;
    eprintln!(
        "single 4 MiB bundle validate+extract: zip_len={zip_len} extract_peak_delta={extract_peak_delta}"
    );
    assert!(
        extract_peak_delta <= MAX_PEAK_DELTA,
        "validation/extraction peak heap bytes {extract_peak_delta} exceeded {MAX_PEAK_DELTA} for a {zip_len}-byte bundle"
    );
    assert_eq!(extracted_sha, payload_sha256);
    drop(bundle);

    // Part 2: 4 concurrent 4 MiB bundles (16 MiB total) streamed and held simultaneously
    // on a multi-thread Tokio runtime, mimicking concurrent AddTokenizer registrations.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let warmups: Vec<_> = (0..4).map(|_| tokio::task::spawn_blocking(|| ())).collect();
        for task in warmups {
            task.await.unwrap();
        }
    });

    let multi_baseline = LIVE_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(multi_baseline, Ordering::SeqCst);
    let bundles = runtime.block_on(async {
        let tasks = (0..4).map(|_| {
            let file = source_file.reopen().unwrap();
            let sha = zip_sha256.clone();
            async move {
                let mut s = chunk_stream(file, zip_len, sha).unwrap();
                collect_stream_bundle(&mut s, |chunk| chunk).await
            }
        });
        try_join_all(tasks).await.unwrap()
    });
    let concurrent_peak = PEAK_BYTES.load(Ordering::SeqCst) - multi_baseline;
    let held_delta = LIVE_BYTES.load(Ordering::SeqCst) - multi_baseline;
    eprintln!(
        "4 concurrent 4 MiB bundles ({} bytes total): peak_delta={concurrent_peak} retained_delta={held_delta}",
        zip_len * 4
    );
    assert!(
        concurrent_peak <= MAX_CONCURRENT_PEAK_DELTA,
        "peak heap bytes {concurrent_peak} for 4 concurrent bundles exceeded {MAX_CONCURRENT_PEAK_DELTA}"
    );
    assert!(
        held_delta <= MAX_RETAINED_DELTA * 4,
        "retained heap bytes {held_delta} for 4 held bundles exceeded {}",
        MAX_RETAINED_DELTA * 4
    );
    for bundle in &bundles {
        validate_bundle_sha256(bundle).unwrap();
    }
    drop(bundles);
}
