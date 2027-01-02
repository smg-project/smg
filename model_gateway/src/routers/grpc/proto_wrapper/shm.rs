//! If `build` fails after `into_proto` staged files, the protocol layer must unlink them because
//! send cleanup won't run.
//!
//! Probes and payloads open with `create_new` and mode 0600: `/dev/shm` is world-writable, so a
//! planted symlink is never followed, no file is clobbered and no data shows under a loose umask.

use std::{
    fs::{read_dir, remove_file, OpenOptions},
    future::Future,
    io::Write,
    path::{Path, PathBuf},
    process,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    task::{Context, Poll},
    time::{SystemTime, UNIX_EPOCH},
};

use memmap2::MmapOptions;
use parking_lot::Mutex;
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

/// When false the SHM transport cannot work, so `auto`/`shm` must stay inline.
pub fn mm_shm_dev_writable() -> bool {
    static WRITABLE: OnceLock<bool> = OnceLock::new();
    *WRITABLE.get_or_init(|| {
        let name = format!("smg-tokenspeed-probe-{}", process::id());
        let path = tokenspeed_shm_path(&name);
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

/// A live producer in another PID namespace may share `/dev/shm` but be absent from `/proc`.
/// Give recent segments a grace period even when the producer PID is missing.
const ORPHAN_SHM_MIN_AGE: std::time::Duration = std::time::Duration::from_secs(600);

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
        let Some(pid) = rest.split('-').next().and_then(|p| p.parse::<u32>().ok()) else {
            continue;
        };
        if pid == my_pid || Path::new(&format!("/proc/{pid}")).exists() {
            continue;
        }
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
            // SAFETY: this process exclusively owns the newly created file, reserves its full
            // length before mapping, and does not expose or truncate it until the callback and
            // mapping have both dropped.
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

// TODO: pack a request's tensors into one segment at running offsets (`ShmHandle.offset` is always
// 0 here). Needs consumer offset support and a per-segment refcount to unlink once.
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
    if TRACKED_SEND.get() {
        return;
    }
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

fn generate_request_shm_handles(request: &ProtoGenerateRequest) -> Vec<common::ShmHandle> {
    match request {
        ProtoGenerateRequest::Vllm(request) => collect_vllm_generate_request_shm_handles(request),
        ProtoGenerateRequest::TokenSpeed(request) => {
            collect_tokenspeed_generate_request_shm_handles(request)
        }
        ProtoGenerateRequest::Sglang(_)
        | ProtoGenerateRequest::Trtllm(_)
        | ProtoGenerateRequest::Mlx(_) => Vec::new(),
    }
}
pub(crate) fn cleanup_generate_request_shm(request: &ProtoGenerateRequest) {
    cleanup_mm_shm_handles(&generate_request_shm_handles(request));
}
struct ResetTracked(bool);
impl Drop for ResetTracked {
    fn drop(&mut self) {
        TRACKED_SEND.set(self.0);
    }
}
/// Slot 0 holds unsent/restored handles; slot 1 holds timeout cleanup obligations.
struct ShmInner(Mutex<[Vec<common::ShmHandle>; 2]>);
impl Drop for ShmInner {
    fn drop(&mut self) {
        let _r = ResetTracked(TRACKED_SEND.replace(false));
        for h in self.0.get_mut() {
            cleanup_mm_shm_handles(h);
        }
    }
}
type ShmHold = Arc<Mutex<ShmCleanupGuard>>;
#[derive(Clone, Default)]
pub(crate) struct ShmCleanupGuard(Option<Arc<ShmInner>>);
struct SendShm(Arc<ShmInner>, Vec<common::ShmHandle>, ShmHold);
pub struct ShmSendGuard(Option<Box<SendShm>>);
tokio::task_local! { static ACTIVE_SHM_GUARD: ShmCleanupGuard; }
thread_local! { static TRACKED_SEND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
impl ShmCleanupGuard {
    pub(crate) fn collect<'a>(reqs: impl Iterator<Item = &'a ProtoGenerateRequest>) -> Self {
        let h: Vec<_> = reqs.flat_map(generate_request_shm_handles).collect();
        Self((!h.is_empty()).then(|| Arc::new(ShmInner(Mutex::new([h, Vec::new()])))))
    }
    pub(crate) fn scope<F: Future>(self, fut: F) -> impl Future<Output = F::Output> {
        ACTIVE_SHM_GUARD.scope(self, fut)
    }
    pub(crate) fn track_current(req: &ProtoGenerateRequest) -> ShmSendGuard {
        let tracked = ACTIVE_SHM_GUARD.try_with(|g| g.track_send(req));
        tracked.unwrap_or(ShmSendGuard(None))
    }
    pub(crate) fn track_send(&self, req: &ProtoGenerateRequest) -> ShmSendGuard {
        ShmSendGuard(self.0.as_ref().and_then(|g| {
            let mut sent = generate_request_shm_handles(req);
            if !sent.is_empty() {
                let s = g.0.lock();
                sent.retain(|h| s.iter().flatten().any(|o| o.name == h.name));
            }
            (!sent.is_empty()).then(|| Box::new(SendShm(Arc::clone(g), sent, Arc::default())))
        }))
    }
}
pin_project_lite::pin_project! {
    /// Field order guarantees a cancelled `send` drops before `guard` can unlink `/dev/shm`.
    pub(crate) struct GuardedSend<F> { #[pin] send: F, guard: ShmSendGuard }
}
impl<F: Future<Output = Result<super::ProtoStream, E>>, E> Future for GuardedSend<F> {
    type Output = Result<super::ProtoStream, E>;
    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        let _t = ResetTracked(TRACKED_SEND.replace(this.guard.0.is_some() || TRACKED_SEND.get()));
        let out = std::task::ready!(this.send.poll(cx));
        Poll::Ready(out.map(|mut stream| {
            if let Some(b) = this.guard.0.take() {
                b.0 .0.lock()[0].retain(|h| !b.1.iter().any(|s| s.name == h.name));
                b.2.lock().0 = Some(Arc::clone(&b.0));
                stream.hold(Box::new(Arc::clone(&b.2)));
                return stream.restore_shm_on_first_error(ShmSendGuard(Some(b)));
            }
            stream
        }))
    }
}
impl ShmSendGuard {
    pub(crate) fn guard<F>(self, send: F) -> GuardedSend<F> {
        GuardedSend { send, guard: self }
    }
    pub(crate) fn on_first_item(self, item: &super::FanoutItem) {
        let Some(b) = self.0 else { return };
        let timed_out = matches!(item, Some(Err(s)) if smg_grpc_client::is_request_timeout(s));
        if !timed_out {
            b.2.lock().0 = None;
        }
        if !matches!(item, Some(Ok(_))) {
            let mut s = b.0 .0.lock();
            s[usize::from(timed_out)].retain(|e| !b.1.iter().any(|h| h.name == e.name));
            s[usize::from(timed_out)].extend(b.1);
        }
    }
}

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

/// Call only on assembly failure, before send cleanup can see the handles; on success the files
/// must stay alive until cleanup after the RPC.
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

/// The servicer folds image hashes into `cache_salt` so requests with different images but
/// identical text stay distinct in the prefix cache.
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

/// Cleanup refuses any name without this prefix so it cannot unlink unrelated `/dev/shm` files.
const TOKENSPEED_SHM_NAME_PREFIX: &str = "smg-tokenspeed-";
const EPD_SHM_NAME_PREFIX: &str = "smg-epd-";
static EPD_SHM_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Tries to unlink the EPD pixel segment on drop unless [`Self::into_parts`] transfers it.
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

    /// Hands the `/dev/shm` file's name, path and size to the caller, who must unlink it; the guard
    /// no longer will.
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

fn next_epd_shm_name() -> String {
    let seq = EPD_SHM_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    format!("{}{}-{}-{}", EPD_SHM_NAME_PREFIX, process::id(), nanos, seq)
}

/// Create a `/dev/shm/smg-epd-...` segment of `nbytes`, fill it with `write_fn`, and return an
/// [`EpdShmGuard`] that unlinks the segment when dropped.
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
        assert!(sweep_orphans_in_dir(
            dir.path(),
            EPD_SHM_NAME_PREFIX,
            &last_sweep,
            t0,
            "epd",
        ));
        assert!(orphan.exists());

        let t_mid = t0 + Duration::from_secs(300);
        assert!(!sweep_orphans_in_dir(
            dir.path(),
            EPD_SHM_NAME_PREFIX,
            &last_sweep,
            t_mid,
            "epd",
        ));
        assert!(orphan.exists());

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

        let refused = |_: &mut [u8]| Err(std::io::Error::other("refused"));
        assert!(write_tokenspeed_shm_with(4, refused).is_err());
        assert!(write_epd_shm_with(4, refused).is_err());
    }

    #[test]
    fn shm_cleanup_guard_scope_does_not_double_future_size() {
        let make_inner = || async {
            let buf = [7_u8; 4096];
            std::future::pending::<()>().await;
            buf[0]
        };
        let inner = make_inner();
        let inner_size = size_of_val(&inner);
        assert!(inner_size >= 4096);
        let scoped = ShmCleanupGuard::default().scope(inner);
        let scoped_size = size_of_val(&scoped);
        assert!(
            scoped_size < inner_size + 512,
            "scope must return TaskLocalFuture directly without doubling inner future size (inner={inner_size}, scoped={scoped_size})"
        );
    }

    #[test]
    fn cooled_merges_worker_and_shm_hooks_into_single_wrapper() {
        use smg_worker::identity::basic::{ConnectionMode, RuntimeType, Worker};

        use super::super::{FanoutStream, ProtoStream};
        use crate::routers::grpc::backend_client::BasicWorkerBuilder;

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9001")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let shm_then_worker = ProtoStream::Fanout(FanoutStream::new(Vec::new()))
            .restore_shm_on_first_error(ShmSendGuard(None))
            .cool_on_disconnect(Arc::clone(&worker));
        let ProtoStream::Cooled(inner) = shm_then_worker else {
            panic!("expected Cooled wrapper");
        };
        assert!(
            !matches!(inner.0, ProtoStream::Cooled(_)),
            "attaching worker after SHM guard must reuse the single Cooled wrapper"
        );
        assert!(inner.1.is_some(), "worker cooldown hook must be attached");
        assert!(inner.2.is_some(), "SHM hook must remain attached");

        let worker_then_shm = ProtoStream::Fanout(FanoutStream::new(Vec::new()))
            .cool_on_disconnect(worker)
            .restore_shm_on_first_error(ShmSendGuard(None));
        let ProtoStream::Cooled(inner) = worker_then_shm else {
            panic!("expected Cooled wrapper");
        };
        assert!(
            !matches!(inner.0, ProtoStream::Cooled(_)),
            "attaching SHM guard after worker must reuse the single Cooled wrapper"
        );
        assert!(
            inner.1.is_some(),
            "worker cooldown hook must remain attached"
        );
        assert!(inner.2.is_some(), "SHM hook must be attached");
    }
}
