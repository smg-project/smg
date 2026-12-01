//! The shared-memory side of the multimodal payloads: the `/dev/shm`
//! segments a request's tensors ride in (write, reserve, name, probe and
//! sweep), the handles collected from a request so the segments are unlinked
//! once the engine has read them, and the request-finish paths that do the
//! unlinking. Moved out of `proto_wrapper.rs` as is; the timing wrapper and
//! the payload builder that reads it live in the multimodal module.

use std::{
    fs::{read_dir, remove_file, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process,
    sync::{
        atomic::{AtomicU64, Ordering},
        OnceLock,
    },
    time::{SystemTime, UNIX_EPOCH},
};

use memmap2::MmapOptions;
#[cfg(target_os = "linux")]
use rustix::fs::FallocateFlags;
use smg_grpc_client::{common_proto as common, tokenspeed_proto as tokenspeed, vllm_proto as vllm};

use super::{
    ProtoGenerateRequest, TokenSpeedMultimodalItem, TokenSpeedTensor, TokenSpeedTensorStorage,
};

static TOKENSPEED_SHM_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(super) fn write_tokenspeed_shm(data: &[u8]) -> std::io::Result<common::ShmHandle> {
    write_tokenspeed_shm_with(data.len(), |output| {
        output.copy_from_slice(data);
        Ok(())
    })
}

/// Whether SMG can actually create+write files under `/dev/shm`. Probed once;
/// when false the SHM transport cannot work, so `auto`/`shm` must stay inline.
pub fn mm_shm_dev_writable() -> bool {
    static WRITABLE: OnceLock<bool> = OnceLock::new();
    *WRITABLE.get_or_init(|| {
        let name = format!("smg-tokenspeed-probe-{}", process::id());
        let path = tokenspeed_shm_path(&name);
        // `create_new` (no clobber) + owner-only mode: /dev/shm is world-writable,
        // so plain create(truncate) is open to symlink/clobber attacks and the
        // file would otherwise inherit umask and be world-readable.
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let ok = opts
            .open(&path)
            .and_then(|mut file| file.write_all(b"x"))
            .is_ok();
        let _ = remove_file(&path);
        if !ok {
            tracing::warn!(
                path = %path.display(),
                "/dev/shm is not writable; TokenSpeed SHM tensor transport will fall back to inline"
            );
        }
        ok
    })
}

/// Best-effort, run-once sweep of `/dev/shm` for TokenSpeed payload files left
/// behind by a *previous* SMG process that crashed between writing a segment and
/// the consumer unlinking it. Files are named `smg-tokenspeed-<pid>-...`; we only
/// remove those whose producer pid is no longer alive (and never our own).
/// Minimum age before a `/proc/<pid>`-missing `/dev/shm` segment is treated as orphaned,
/// preventing cross-PID-namespace (`--ipc=host` / `hostIPC`) neighbors from unlinking live
/// in-flight segments belonging to another container.
const ORPHAN_SHM_MIN_AGE: std::time::Duration = std::time::Duration::from_secs(600);

/// Rate-limited sweep of orphaned `/dev/shm` segments for `prefix`, running at most once
/// every `ORPHAN_SHM_MIN_AGE` seconds so quick crash-restarts still reclaim orphans once
/// they age past the cross-namespace safety window.
fn sweep_orphans_in_dir(
    dir: &Path,
    prefix: &str,
    last_sweep_secs: &AtomicU64,
    now: SystemTime,
    label: &str,
) -> bool {
    let now_secs = now
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let min_interval = ORPHAN_SHM_MIN_AGE.as_secs();
    let prev = last_sweep_secs.load(Ordering::Relaxed);
    if prev != 0 && now_secs.saturating_sub(prev) < min_interval {
        return false;
    }
    let claim = now_secs.max(1);
    if last_sweep_secs
        .compare_exchange(prev, claim, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return false;
    }
    let Ok(entries) = read_dir(dir) else {
        return true;
    };
    let my_pid = process::id();
    let mut removed = 0u32;
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let Some(rest) = name.strip_prefix(prefix) else {
            continue;
        };
        // pid is the first '-'-separated field after the prefix.
        let Some(pid) = rest.split('-').next().and_then(|p| p.parse::<u32>().ok()) else {
            continue;
        };
        // Skip our own files and any still-live producer (pid recycling is a
        // safe miss: we just keep the file rather than risk deleting a live one).
        if pid == my_pid || Path::new(&format!("/proc/{pid}")).exists() {
            continue;
        }
        // In shared `/dev/shm` across PID namespaces (`--ipc=host` / k8s `hostIPC`),
        // a live sibling container's PID is absent from our `/proc`; skip recent files.
        let stale = entry
            .metadata()
            .ok()
            .and_then(|meta| meta.modified().ok())
            .and_then(|mtime| now.duration_since(mtime).ok())
            .is_some_and(|age| age >= ORPHAN_SHM_MIN_AGE);
        if !stale {
            continue;
        }
        if remove_file(dir.join(name)).is_ok() {
            removed += 1;
        }
    }
    if removed > 0 {
        tracing::warn!(
            count = removed,
            kind = label,
            "Swept orphaned SHM files from dead producer processes"
        );
    }
    true
}

fn sweep_orphan_tokenspeed_shm() {
    static LAST_SWEEP_SECS: AtomicU64 = AtomicU64::new(0);
    sweep_orphans_in_dir(
        Path::new("/dev/shm"),
        TOKENSPEED_SHM_NAME_PREFIX,
        &LAST_SWEEP_SECS,
        SystemTime::now(),
        "tokenspeed",
    );
}

/// Create `name` under `/dev/shm` as a new owner-only file of `nbytes`, hand
/// its mapping to `write_fn` and answer its path. The file is removed where
/// the reservation or the write fails. The one mapping of this module:
/// every writer of a payload file goes through it.
#[expect(
    unsafe_code,
    reason = "mapping a new, exclusively owned, fixed-length SHM file"
)]
fn write_new_shm_file(
    name: &str,
    nbytes: usize,
    write_fn: impl FnOnce(&mut [u8]) -> std::io::Result<()>,
) -> std::io::Result<PathBuf> {
    let path = tokenspeed_shm_path(name);
    // create_new (no clobber) + owner-only mode in world-writable /dev/shm.
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(&path)?;
    let result = if nbytes == 0 {
        write_fn(&mut [])
    } else {
        reserve_tokenspeed_shm_file(&file, nbytes).and_then(|()| {
            // SAFETY: this process exclusively owns the newly created file,
            // reserves its full length before mapping, and does not expose or
            // truncate it until the callback and mapping have both dropped.
            let mut mapping = unsafe { MmapOptions::new().len(nbytes).map_mut(&file)? };
            write_fn(&mut mapping)
        })
    };
    if let Err(error) = result {
        let _ = remove_file(&path);
        return Err(error);
    }
    Ok(path)
}

// TODO: pack all of a request's tensors (encoder_input + model_specific) into
// ONE /dev/shm segment at running offsets instead of one file per tensor
// (ShmHandle.offset already exists, always 0 here). Needs consumer
// ShmTensorHandle offset support + a per-segment refcount so the segment is
// unlinked exactly once after all its tensors are consumed. Cleanliness / fewer
// files, not a measured speed win (tmpfs makes per-file syscalls negligible).
pub fn write_tokenspeed_shm_with(
    nbytes: usize,
    write_fn: impl FnOnce(&mut [u8]) -> std::io::Result<()>,
) -> std::io::Result<common::ShmHandle> {
    sweep_orphan_tokenspeed_shm();
    let name = next_tokenspeed_shm_name();
    write_new_shm_file(&name, nbytes, write_fn)?;
    Ok(common::ShmHandle {
        name,
        offset: 0,
        nbytes: nbytes as u64,
        owner_id: format!("smg:{}", process::id()),
    })
}

#[cfg(target_os = "linux")]
fn reserve_tokenspeed_shm_file(file: &std::fs::File, nbytes: usize) -> std::io::Result<()> {
    match rustix::fs::fallocate(file, FallocateFlags::empty(), 0, nbytes as u64) {
        Ok(()) => Ok(()),
        Err(error)
            if error == rustix::io::Errno::OPNOTSUPP || error == rustix::io::Errno::NOSYS =>
        {
            file.set_len(nbytes as u64)
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(not(target_os = "linux"))]
fn reserve_tokenspeed_shm_file(file: &std::fs::File, nbytes: usize) -> std::io::Result<()> {
    file.set_len(nbytes as u64)
}

pub fn collect_tokenspeed_multimodal_inputs_shm_handles(
    inputs: &tokenspeed::MultimodalInputs,
) -> Vec<common::ShmHandle> {
    let mut handles = Vec::new();
    for item in &inputs.items {
        collect_optional_tokenspeed_tensor_shm_handles(item.encoder_input.as_ref(), &mut handles);
        for tensor in item.model_specific_tensors.values() {
            collect_tokenspeed_tensor_shm_handles(tensor, &mut handles);
        }
    }
    handles
}

pub fn collect_tokenspeed_generate_request_shm_handles(
    request: &tokenspeed::GenerateRequest,
) -> Vec<common::ShmHandle> {
    request
        .mm_inputs
        .as_ref()
        .map(collect_tokenspeed_multimodal_inputs_shm_handles)
        .unwrap_or_default()
}

pub fn cleanup_mm_shm_handles(handles: &[common::ShmHandle]) {
    for handle in handles {
        let Some(name) = validate_tokenspeed_shm_name_for_cleanup(&handle.name) else {
            tracing::warn!(
                name = %handle.name,
                "Skipping cleanup for invalid TokenSpeed SHM name"
            );
            continue;
        };
        let path = tokenspeed_shm_path(name);
        match remove_file(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                tracing::warn!(
                    ?error,
                    path = %path.display(),
                    "Failed to cleanup TokenSpeed SHM file"
                );
            }
        }
    }
}

/// Unlink the `/dev/shm` segments a generate request references, for a
/// request the send path refuses before any worker receives it. The wires
/// whose payloads never ride shared memory have nothing to unlink.
pub(crate) fn cleanup_generate_request_shm(request: &ProtoGenerateRequest) {
    let handles = match request {
        ProtoGenerateRequest::Vllm(request) => collect_vllm_generate_request_shm_handles(request),
        ProtoGenerateRequest::TokenSpeed(request) => {
            collect_tokenspeed_generate_request_shm_handles(request)
        }
        ProtoGenerateRequest::Sglang(_)
        | ProtoGenerateRequest::Trtllm(_)
        | ProtoGenerateRequest::Mlx(_) => return,
    };
    cleanup_mm_shm_handles(&handles);
}

/// Build a TokenSpeed proto `GenerateRequest` from the already-converted
/// multimodal proto, unlinking any `/dev/shm` segments it references if `build`
/// fails — so a build error doesn't leak SHM files before the send-path cleanup
/// can run. Keeping this engine-specific SHM lifecycle in the protocol layer
/// lets the per-engine dispatch in `client.rs` stay a thin, neutral wrapper.
pub(crate) fn finish_tokenspeed_request(
    tokenspeed_mm: Option<tokenspeed::MultimodalInputs>,
    build: impl FnOnce(
        Option<tokenspeed::MultimodalInputs>,
    ) -> Result<tokenspeed::GenerateRequest, String>,
) -> Result<ProtoGenerateRequest, String> {
    let shm_handles = tokenspeed_mm
        .as_ref()
        .map(collect_tokenspeed_multimodal_inputs_shm_handles)
        .unwrap_or_default();
    match build(tokenspeed_mm) {
        Ok(req) => Ok(ProtoGenerateRequest::TokenSpeed(Box::new(req))),
        Err(error) => {
            cleanup_mm_shm_handles(&shm_handles);
            Err(error)
        }
    }
}

/// Build a vLLM generate request, cleaning up any `/dev/shm` segments backing
/// `vllm_mm` if the build fails. `into_proto` may write SHM files before the
/// request is fully assembled (sampling/tool validation), so a build error must
/// unlink them or the worker — which never receives the request — leaks them.
pub(crate) fn finish_vllm_request(
    vllm_mm: Option<(vllm::MultimodalInputs, Vec<vllm::MultimodalInputs>)>,
    build: impl FnOnce(Option<vllm::MultimodalInputs>) -> Result<vllm::GenerateRequest, String>,
) -> Result<ProtoGenerateRequest, String> {
    let (primary, extra) = match vllm_mm {
        Some((primary, extra)) => (Some(primary), extra),
        None => (None, Vec::new()),
    };
    let shm_handles: Vec<_> = primary
        .iter()
        .chain(&extra)
        .flat_map(collect_vllm_multimodal_inputs_shm_handles)
        .collect();
    match build(primary) {
        Ok(mut req) => {
            req.extra_mm_inputs = extra;
            Ok(ProtoGenerateRequest::Vllm(Box::new(req)))
        }
        Err(error) => {
            cleanup_mm_shm_handles(&shm_handles);
            Err(error)
        }
    }
}

/// Unlink the `/dev/shm` segments backing the encoder inputs of intermediate
/// `items` (plus an optional just-built `pending` tensor that hasn't been pushed
/// yet). Used when multimodal assembly aborts partway: the successfully built
/// `TokenSpeedTensor::Shm` segments would otherwise be dropped without their
/// handles ever reaching the send-path cleanup hooks, leaking files until the
/// next process sweep. Only the encoder input uses SHM (model-specific tensors
/// stay inline). MUST run on the error path only — the success path keeps the
/// files alive for the worker and unlinks them after the RPC.
pub(crate) fn cleanup_tokenspeed_items_encoder_shm(
    items: &[TokenSpeedMultimodalItem],
    pending: Option<&TokenSpeedTensor>,
) {
    let mut handles = Vec::new();
    let mut push = |tensor: &TokenSpeedTensor| {
        if let TokenSpeedTensorStorage::Shm(handle) = &tensor.storage {
            handles.push(handle.clone());
        }
    };
    for item in items {
        push(&item.encoder_input);
    }
    if let Some(tensor) = pending {
        push(tensor);
    }
    if !handles.is_empty() {
        cleanup_mm_shm_handles(&handles);
    }
}

fn collect_optional_tokenspeed_tensor_shm_handles(
    tensor: Option<&tokenspeed::TensorData>,
    handles: &mut Vec<common::ShmHandle>,
) {
    let Some(tensor) = tensor else {
        return;
    };
    collect_tokenspeed_tensor_shm_handles(tensor, handles);
}

fn collect_tokenspeed_tensor_shm_handles(
    tensor: &tokenspeed::TensorData,
    handles: &mut Vec<common::ShmHandle>,
) {
    if let Some(tokenspeed::tensor_data::Payload::Shm(handle)) = &tensor.payload {
        handles.push(handle.clone());
    }
}

/// The content identity of a multimodal batch for a language-model-only PD
/// decode side: only the per-image hashes survive. The servicer folds them
/// into the request's `cache_salt`, so two requests whose text and expanded
/// placeholder-token runs match but whose images differ cannot alias in the
/// decode-side prefix cache. A hash-less batch carries no identity worth
/// keeping.
pub(super) fn vllm_mm_hash_identity(mm: &vllm::MultimodalInputs) -> Option<vllm::MultimodalInputs> {
    if mm.mm_hashes.is_empty() {
        return None;
    }
    Some(vllm::MultimodalInputs {
        mm_hashes: mm.mm_hashes.clone(),
        modality: mm.modality,
        ..Default::default()
    })
}

pub fn collect_vllm_multimodal_inputs_shm_handles(
    inputs: &vllm::MultimodalInputs,
) -> Vec<common::ShmHandle> {
    let mut handles = Vec::new();
    collect_optional_vllm_tensor_shm_handles(inputs.pixel_values.as_ref(), &mut handles);
    for tensor in inputs.model_specific_tensors.values() {
        collect_vllm_tensor_shm_handles(tensor, &mut handles);
    }
    handles
}

pub fn collect_vllm_generate_request_shm_handles(
    request: &vllm::GenerateRequest,
) -> Vec<common::ShmHandle> {
    request
        .mm_inputs
        .iter()
        .chain(&request.extra_mm_inputs)
        .flat_map(collect_vllm_multimodal_inputs_shm_handles)
        .collect()
}

fn collect_optional_vllm_tensor_shm_handles(
    tensor: Option<&vllm::TensorData>,
    handles: &mut Vec<common::ShmHandle>,
) {
    if let Some(tensor) = tensor {
        collect_vllm_tensor_shm_handles(tensor, handles);
    }
}

fn collect_vllm_tensor_shm_handles(
    tensor: &vllm::TensorData,
    handles: &mut Vec<common::ShmHandle>,
) {
    if let Some(vllm::tensor_data::Payload::Shm(handle)) = &tensor.payload {
        handles.push(handle.clone());
    }
}

/// Prefix for every `/dev/shm` payload this transport creates
/// (see [`next_tokenspeed_shm_name`]). Cleanup only ever unlinks names
/// carrying this prefix so it cannot remove unrelated `/dev/shm` entries.
const TOKENSPEED_SHM_NAME_PREFIX: &str = "smg-tokenspeed-";
const EPD_SHM_NAME_PREFIX: &str = "smg-epd-";
static EPD_SHM_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII handle for a `/dev/shm` segment carrying preprocessed EPD pixel tensors.
/// Unlinks the segment on drop unless ownership was explicitly transferred via [`Self::into_parts`].
#[derive(Debug)]
pub struct EpdShmGuard {
    name: String,
    path: Option<PathBuf>,
    nbytes: usize,
}

impl EpdShmGuard {
    /// Return the segment basename under `/dev/shm`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the allocated payload size in bytes.
    pub fn nbytes(&self) -> usize {
        self.nbytes
    }

    /// Transfer ownership of the `/dev/shm` file to another guard (disarming local unlink-on-drop).
    pub fn into_parts(mut self) -> (String, PathBuf, usize) {
        let path = self
            .path
            .take()
            .unwrap_or_else(|| tokenspeed_shm_path(&self.name));
        (self.name.clone(), path, self.nbytes)
    }
}

impl Drop for EpdShmGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = remove_file(&path);
        }
    }
}

/// Periodically remove aged orphaned `smg-epd-*` segments left behind by dead producer PIDs.
fn sweep_orphan_epd_shm() {
    static LAST_SWEEP_SECS: AtomicU64 = AtomicU64::new(0);
    sweep_orphans_in_dir(
        Path::new("/dev/shm"),
        EPD_SHM_NAME_PREFIX,
        &LAST_SWEEP_SECS,
        SystemTime::now(),
        "epd",
    );
}

/// Allocate a unique `/dev/shm` segment basename prefixed with `smg-epd-`.
fn next_epd_shm_name() -> String {
    let seq = EPD_SHM_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    format!("{}{}-{}-{}", EPD_SHM_NAME_PREFIX, process::id(), nanos, seq)
}

/// Create a private `/dev/shm/smg-epd-...` segment, write `nbytes` directly into its mapping,
/// and return an RAII [`EpdShmGuard`] that unlinks the segment on error or cancellation.
pub fn write_epd_shm_with(
    nbytes: usize,
    write_fn: impl FnOnce(&mut [u8]) -> std::io::Result<()>,
) -> std::io::Result<EpdShmGuard> {
    sweep_orphan_epd_shm();
    let name = next_epd_shm_name();
    let path = write_new_shm_file(&name, nbytes, write_fn)?;
    Ok(EpdShmGuard {
        name,
        path: Some(path),
        nbytes,
    })
}

fn validate_tokenspeed_shm_name_for_cleanup(name: &str) -> Option<&str> {
    let name = name.strip_prefix('/').unwrap_or(name);
    if name.is_empty() || name.contains('/') || name == "." || name == ".." || name.contains('\0') {
        return None;
    }
    // Only unlink names this transport created; never touch arbitrary
    // top-level /dev/shm entries.
    if !name.starts_with(TOKENSPEED_SHM_NAME_PREFIX) {
        return None;
    }
    Some(name)
}

fn next_tokenspeed_shm_name() -> String {
    let seq = TOKENSPEED_SHM_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    format!(
        "{}{}-{}-{}",
        TOKENSPEED_SHM_NAME_PREFIX,
        process::id(),
        nanos,
        seq
    )
}

pub(super) fn tokenspeed_shm_path(name: &str) -> PathBuf {
    PathBuf::from("/dev/shm").join(name)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn orphan_shm_sweep_rate_limits_and_reclaims_aged_files_after_interval() {
        let dir = tempfile::tempdir().unwrap();
        // Use an impossible PID (u32::MAX) guaranteed absent from /proc.
        let orphan = dir
            .path()
            .join(format!("{EPD_SHM_NAME_PREFIX}{}-0-0", u32::MAX));
        std::fs::write(&orphan, b"stale-payload").unwrap();

        let last_sweep = AtomicU64::new(0);
        let t0 = SystemTime::now();
        // First sweep right after restart runs, but skips the fresh file (< 600s old).
        assert!(sweep_orphans_in_dir(
            dir.path(),
            EPD_SHM_NAME_PREFIX,
            &last_sweep,
            t0,
            "epd",
        ));
        assert!(orphan.exists());

        // Subsequent sweep inside the 600s window is rate-limited (no directory scan).
        let t_mid = t0 + Duration::from_secs(300);
        assert!(!sweep_orphans_in_dir(
            dir.path(),
            EPD_SHM_NAME_PREFIX,
            &last_sweep,
            t_mid,
            "epd",
        ));
        assert!(orphan.exists());

        // Once the 600s window elapses, the sweeper runs again and reclaims the aged orphan.
        let t_later = t0 + ORPHAN_SHM_MIN_AGE + Duration::from_secs(5);
        assert!(sweep_orphans_in_dir(
            dir.path(),
            EPD_SHM_NAME_PREFIX,
            &last_sweep,
            t_later,
            "epd",
        ));
        assert!(!orphan.exists());
    }

    /// Both writers lay the bytes they are handed in a new owner-only file of
    /// their own name, through the one writer body: the file of the handle
    /// stands until it is removed, the file of the guard until the guard drops.
    #[test]
    fn both_writers_lay_their_bytes_in_a_new_owner_only_file() {
        if !mm_shm_dev_writable() {
            return;
        }
        let owner_only = |path: &Path| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(path)
                    .expect("the file")
                    .permissions()
                    .mode();
                assert_eq!(mode & 0o777, 0o600);
            }
            #[cfg(not(unix))]
            let _ = path;
        };
        let bytes = [7u8, 1, 8, 2];

        let handle = write_tokenspeed_shm_with(bytes.len(), |output| {
            output.copy_from_slice(&bytes);
            Ok(())
        })
        .expect("the file of the handle");
        assert!(handle.name.starts_with(TOKENSPEED_SHM_NAME_PREFIX));
        assert_eq!((handle.offset, handle.nbytes), (0, 4));
        let path = tokenspeed_shm_path(&handle.name);
        owner_only(&path);
        assert_eq!(
            std::fs::read(&path).expect("the bytes of the handle"),
            bytes
        );
        remove_file(&path).expect("the file of the handle goes");

        let guard = write_epd_shm_with(bytes.len(), |output| {
            output.copy_from_slice(&bytes);
            Ok(())
        })
        .expect("the file of the guard");
        assert!(guard.name().starts_with(EPD_SHM_NAME_PREFIX));
        assert_eq!(guard.nbytes(), 4);
        let path = tokenspeed_shm_path(guard.name());
        owner_only(&path);
        assert_eq!(std::fs::read(&path).expect("the bytes of the guard"), bytes);
        drop(guard);
        assert!(!path.exists(), "the guard removes its file");

        // A write that fails answers its error from both names.
        let refused = |_: &mut [u8]| Err(std::io::Error::other("refused"));
        assert!(write_tokenspeed_shm_with(4, refused).is_err());
        assert!(write_epd_shm_with(4, refused).is_err());
    }
}
