//! Worker-side media processing (`media_refs`): the worker fetches and processes the media the
//! request names by reference, instead of the Router.

use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub use engine_zmq_adapter::ProcessedMedia as MediaFeatures;
use smg_grpc_client::{
    common_proto as common, stamp_media_code, vllm_proto as vllm, MediaItemHints, WorkerMediaFault,
};
use tokio::sync::{oneshot, watch, OwnedSemaphorePermit, Semaphore};
use tonic::Status;

use super::State;
use crate::metrics::{MediaOutcome, MediaStage};

/// A `Send` boxed future, the shape a processor's calls take.
pub type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send + 'static>>;

/// The reference modalities a processor of pixels takes, as `media_refs` names them.
pub const PIXEL_MODALITIES: &[&str] = &["image", "video"];
/// Every modality a `media_refs` item can name, for a processor that takes all of them.
pub const ALL_MODALITIES: &[&str] = &["image", "video", "audio"];

/// One `media_refs` item: its modality (`image`, `video`, `audio`), the reference to fetch and its
/// per-item hints.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaRefItem {
    pub modality: String,
    pub url: String,
    pub hints: MediaItemHints,
}

/// What a processor gets: the request's unexpanded prompt (one placeholder per item), its text when
/// known, and the references in prompt order.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaRequest {
    pub request_id: String,
    pub prompt_token_ids: Vec<u32>,
    pub prompt_text: Option<String>,
    pub items: Vec<MediaRefItem>,
    pub arrival_time: f64,
    pub want_identity: bool,
}

/// What a processor produced: the prompt with its placeholders expanded, the features the engine
/// takes, and, when `want_identity` asked for it, the media identity a prefill side returns.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProcessedMedia {
    pub prompt_token_ids: Vec<u32>,
    pub features: MediaFeatures,
    pub media_identity: Option<vllm::MediaIdentity>,
}

/// Why a processor refused or failed a request; each variant maps to one gRPC status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaError {
    Invalid(String),
    Unavailable(String),
    ResourceExhausted(String),
    Internal(String),
    /// The status carries the fault as trailers under the gRPC code it would have without them; a
    /// Router that reads them records no worker failure.
    Media {
        fault: WorkerMediaFault,
        /// The code the public API answers: `invalid_multimodal_request`, `media_fetch_failed`
        /// or `media_too_large`.
        code: &'static str,
        message: String,
    },
}

impl MediaError {
    fn into_status(self) -> Status {
        match self {
            Self::Invalid(message) => Status::invalid_argument(message),
            Self::Unavailable(message) => Status::unavailable(message),
            Self::ResourceExhausted(message) => Status::resource_exhausted(message),
            Self::Internal(message) => Status::internal(message),
            Self::Media {
                fault,
                code,
                message,
            } => stamp_media_code(
                fault.stamp(match fault {
                    WorkerMediaFault::Client => Status::invalid_argument(message),
                    WorkerMediaFault::Transient => Status::unavailable(message),
                }),
                code,
            ),
        }
    }
}

/// A worker-side media processor.
pub trait MediaProcessor: Send + Sync + 'static {
    /// The backend's advertised name (`mm_processor`), e.g. `inprocess`.
    fn name(&self) -> &str;
    /// Comma-separated; read after [`probe`](Self::probe), since a sidecar announces its own.
    fn schemes(&self) -> String;
    /// Where the mode came from (`mm_processor_source`): `flag`, `env`, `default`.
    fn source(&self) -> &str;
    /// How many requests it processes at once; as many again may wait.
    fn max_inflight(&self) -> usize;
    /// No default: one would let the next bridge refuse audio without a word.
    fn modalities(&self) -> &'static [&'static str];
    /// Whether it applies a reference's `max_long_side_pixel` and `fps` hints itself
    /// (`mm_item_hints`); if not, a reference with either hint is refused before any work.
    fn applies_item_hints(&self) -> bool;
    /// Whether it applies a reference's `detail` hint itself (`mm_item_detail`); if not, a
    /// reference carrying `detail` is refused before any work.
    fn applies_item_detail(&self) -> bool {
        false
    }
    /// Whether it can take requests now (a sidecar's liveness); the backend is advertised only
    /// while this holds.
    fn probe(&self) -> BoxFuture<bool>;
    fn process(&self, request: MediaRequest) -> BoxFuture<Result<ProcessedMedia, MediaError>>;
}

pub(crate) struct MediaGate {
    pub(super) processor: Arc<dyn MediaProcessor>,
    inflight: Arc<Semaphore>,
    waiting: AtomicUsize,
    limit: usize,
    cancelled: watch::Sender<bool>,
    active: watch::Sender<usize>,
}

struct ActiveMediaTask(watch::Sender<usize>);

impl Drop for ActiveMediaTask {
    fn drop(&mut self) {
        self.0.send_modify(|n| *n -= 1);
    }
}

struct MediaTaskRun(ActiveMediaTask, watch::Receiver<bool>);

#[cfg(any(test, feature = "test-util"))]
pub(super) struct MediaTasksWatch(watch::Receiver<usize>);

#[cfg(any(test, feature = "test-util"))]
impl MediaTasksWatch {
    pub(super) async fn wait_idle(&mut self) {
        let _ = self.0.wait_for(|&active| active == 0).await;
    }

    #[cfg(test)]
    pub(super) fn active(&self) -> usize {
        *self.0.borrow()
    }
}

impl MediaGate {
    pub(super) fn new(processor: Arc<dyn MediaProcessor>) -> Self {
        let limit = processor.max_inflight().max(1);
        Self {
            processor,
            inflight: Arc::new(Semaphore::new(limit)),
            waiting: AtomicUsize::new(0),
            limit,
            cancelled: watch::channel(false).0,
            active: watch::channel(0).0,
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(super) fn cancel(&self) {
        self.cancelled
            .send_if_modified(|c| !std::mem::replace(c, true));
        self.inflight.close();
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(super) fn tasks_watch(&self) -> MediaTasksWatch {
        MediaTasksWatch(self.active.subscribe())
    }

    #[cfg(test)]
    pub(super) fn cancel_watch(&self) -> watch::Receiver<bool> {
        self.cancelled.subscribe()
    }

    fn enter_task(&self) -> MediaTaskRun {
        self.active.send_modify(|n| *n += 1);
        let task = ActiveMediaTask(self.active.clone());
        MediaTaskRun(task, self.cancelled.subscribe())
    }

    fn cancelled_status(&self, metrics: &crate::metrics::ServicerMetrics) -> Status {
        if *self.cancelled.borrow() {
            return Status::unavailable("media processing is shutting down");
        }
        metrics.media_outcome(MediaOutcome::Internal);
        Status::internal("media processing ended without a result")
    }

    /// The waiter count is checked and taken in one step and given back on every exit, a cancelled
    /// wait included: phantom waiters would refuse every request.
    async fn acquire(&self) -> Result<OwnedSemaphorePermit, Status> {
        let admitted = self
            .waiting
            .try_update(Ordering::AcqRel, Ordering::Acquire, |waiting| {
                (waiting < self.limit).then_some(waiting + 1)
            });
        if admitted.is_err() {
            return Err(Status::unavailable(format!(
                "worker is saturated: {} multimodal requests in flight and as many waiting",
                self.limit
            )));
        }
        let _waiting = Waiting(&self.waiting);
        let permit = Arc::clone(&self.inflight).acquire_owned().await;
        permit.map_err(|_| Status::unavailable("media processing is shutting down"))
    }
}

struct Waiting<'a>(&'a AtomicUsize);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(super) const PROCESSOR_OFF: &str =
    "media_refs sent but --mm-processor (SMG_VLLM_MM_PROCESSOR) \
                                        is off on this worker; check the router's --mm-processing \
                                        and this worker's mm_processor label";

fn outcome_of(error: &MediaError) -> MediaOutcome {
    match error {
        MediaError::Invalid(_) => MediaOutcome::Invalid,
        MediaError::Unavailable(_) => MediaOutcome::Unavailable,
        MediaError::ResourceExhausted(_) => MediaOutcome::Refused,
        MediaError::Internal(_) => MediaOutcome::Internal,
        MediaError::Media {
            fault: WorkerMediaFault::Client,
            ..
        } => MediaOutcome::Client,
        MediaError::Media {
            fault: WorkerMediaFault::Transient,
            ..
        } => MediaOutcome::Transient,
    }
}

fn normalize_media_ref_detail(index: usize, modality: &str, raw: &str) -> Result<String, Status> {
    if modality != "image" && modality != "video" {
        return Err(Status::invalid_argument(format!(
            "media_refs[{index}]: detail is supported for image and video references only, not {modality}"
        )));
    }
    if raw.eq_ignore_ascii_case("auto") || raw.eq_ignore_ascii_case("default") {
        Ok("auto".to_string())
    } else if raw.eq_ignore_ascii_case("low") {
        Ok("low".to_string())
    } else if raw.eq_ignore_ascii_case("high") {
        Ok("high".to_string())
    } else {
        Err(Status::invalid_argument(format!(
            "media_refs[{index}]: unsupported detail option {raw:?}; expected auto, default, low, or high"
        )))
    }
}

fn parse_media_refs(
    refs: &vllm::MediaRefs,
    processor: &dyn MediaProcessor,
) -> Result<Vec<MediaRefItem>, Status> {
    let taken = processor.modalities();
    let mut items = Vec::with_capacity(refs.items.len());
    for (index, item) in refs.items.iter().enumerate() {
        let modality = match common::Modality::try_from(item.modality) {
            Ok(common::Modality::Image) => "image",
            Ok(common::Modality::Video) => "video",
            Ok(common::Modality::Audio) => "audio",
            other => {
                let name = other.map_or_else(
                    |_| item.modality.to_string(),
                    |m| m.as_str_name().to_string(),
                );
                return Err(Status::invalid_argument(format!(
                    "media_refs[{index}]: unsupported modality {name}"
                )));
            }
        };
        if !taken.contains(&modality) {
            return Err(Status::invalid_argument(format!(
                "media_refs[{index}]: the {} media processor on this worker takes {} \
                 references, not {modality}; --mm-processor inprocess or redis processes \
                 {modality} with the engine's own processor",
                processor.name(),
                taken.join(" and "),
            )));
        }
        if item.url.is_empty() {
            return Err(Status::invalid_argument(format!(
                "media_refs[{index}]: empty url"
            )));
        }
        if item.has_sizing_hints() && !processor.applies_item_hints() {
            return Err(Status::invalid_argument(format!(
                "media_refs[{index}]: the {} media processor on this worker does not apply \
                 per-item hints (max_long_side_pixel, fps); --mm-processor smg applies them",
                processor.name(),
            )));
        }
        if item.has_item_detail() && !processor.applies_item_detail() {
            return Err(Status::invalid_argument(format!(
                "media_refs[{index}]: the {} media processor on this worker does not apply \
                 per-item detail hints; --mm-processor smg applies them",
                processor.name(),
            )));
        }
        let mut hints = item.item_hints();
        if let Some(detail) = hints.detail.as_deref() {
            hints.detail = Some(normalize_media_ref_detail(index, modality, detail)?);
        }
        items.push(MediaRefItem {
            modality: modality.to_string(),
            url: item.url.clone(),
            hints,
        });
    }
    if items.is_empty() {
        return Err(Status::invalid_argument(
            "media_refs is set but carries no items",
        ));
    }
    Ok(items)
}

pub(super) async fn process_media_refs(
    state: &State,
    req: &mut vllm::GenerateRequest,
) -> Result<Option<(MediaFeatures, Option<vllm::MediaIdentity>)>, Status> {
    let Some(refs) = req.media_refs.take().filter(|refs| !refs.items.is_empty()) else {
        return Ok(None);
    };
    // Counted before the references are checked: a refused request's references count too.
    let metrics = &state.shared.metrics;
    let (mut images, mut videos, mut audios) = (0, 0, 0);
    for item in &refs.items {
        match common::Modality::try_from(item.modality) {
            Ok(common::Modality::Image) => images += 1,
            Ok(common::Modality::Video) => videos += 1,
            Ok(common::Modality::Audio) => audios += 1,
            _ => {}
        }
    }
    metrics.media_items(images, videos, audios);
    let refused = |status: Status| {
        metrics.media_outcome(MediaOutcome::Refused);
        status
    };
    let has_batches = req.mm_inputs.is_some() || !req.extra_mm_inputs.is_empty();
    let tokenized = match req.input.as_ref() {
        Some(vllm::generate_request::Input::Tokenized(tokenized)) if !has_batches => tokenized,
        _ => {
            return Err(refused(Status::invalid_argument(
                "media_refs requires tokenized input and cannot be combined with preprocessed \
                 multimodal inputs",
            )))
        }
    };
    let Some(gate) = state.media.as_ref() else {
        return Err(refused(Status::invalid_argument(PROCESSOR_OFF)));
    };
    let items = parse_media_refs(&refs, gate.processor.as_ref()).map_err(refused)?;
    let request = MediaRequest {
        request_id: req.request_id.clone(),
        prompt_token_ids: tokenized.input_ids.clone(),
        prompt_text: (!tokenized.original_text.is_empty()).then(|| tokenized.original_text.clone()),
        items,
        arrival_time: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0),
        want_identity: req.kv_transfer_params_json.is_some()
            || req.kv_transfer_params.is_some()
            || super::generate::ec_transfer_params_sent(req),
    };
    let waited = Instant::now();
    let permit = gate.acquire().await.map_err(refused)?;
    metrics.media_stage(MediaStage::Wait, waited.elapsed());
    // The processor runs in its own task holding the slot: a caller that gives up mid-fetch does
    // not stop the work, so the cap bounds the work actually in flight.
    let processor = Arc::clone(&gate.processor);
    // The task records stage time and outcome itself before it answers, so a caller that gave up
    // still counts, or the histogram would miss the slow runs.
    let task_metrics = Arc::clone(metrics);
    let MediaTaskRun(active, mut shutdown) = gate.enter_task();
    let (tx, rx) = oneshot::channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "the slot must outlive a caller that gives up; servicer shutdown cancels the task"
    )]
    tokio::spawn(async move {
        let (_active, permit, tx) = (active, permit, tx);
        let started = Instant::now();
        let outcome = tokio::select! {
            biased;
            () = async { let _ = shutdown.wait_for(|&closed| closed).await; } => return,
            outcome = processor.process(request) => outcome,
        };
        let took = started.elapsed();
        drop(permit);
        task_metrics.media_stage(MediaStage::Process, took);
        task_metrics.media_outcome(match &outcome {
            Ok(_) => MediaOutcome::Ok,
            Err(error) => outcome_of(error),
        });
        let _ = tx.send(outcome);
    });
    let processed = rx
        .await
        .map_err(|_| gate.cancelled_status(metrics))?
        .map_err(|error| error.into_status())?;
    if let Some(vllm::generate_request::Input::Tokenized(tokenized)) = req.input.as_mut() {
        tokenized.input_ids = processed.prompt_token_ids;
    }
    Ok(Some((processed.features, processed.media_identity)))
}
