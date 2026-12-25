//! Deterministic submission capture and scripted output replay behind [`MockEngine`], aligned
//! with the `smg-project/bellwether#511` session-trace boundary.
//!
//! Records every ZMQ submission and abort in arrival order along with its DP rank, logical and
//! wire request IDs, `input_ids`, audio placeholder spans, tensor shapes/dtypes, `resumable` flag,
//! and optional final marker.

use std::{
    collections::{HashSet, VecDeque},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use bytes::Bytes;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use super::{EngineInbound, MockEngineInput, MockEngineOutput};
use crate::{
    codec::decode_msgpack,
    protocol::{
        sglang::{
            multimodal::SglangWireModality,
            request::{SglangRequestType, TokenizedGenerateReqInput},
        },
        vllm::{
            multimodal::{MmFeatureSpec, MmKwargValue},
            output::EngineCoreOutputs,
            request::{EngineCoreRequest, MmFeaturesPayload},
        },
    },
    Result,
};

/// One audio multimodal span captured at the engine ZMQ boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedAudioSpan {
    pub offset: u64,
    pub length: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature_shape: Option<Vec<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature_dtype: Option<String>,
}

/// One generation submission captured at the scheduler ZMQ boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedSubmission {
    /// 1-based monotonic order recorded by the owning [`SubmissionCapture`].
    pub submission_ordinal: u64,
    pub engine: String,
    pub dp_rank: u32,
    pub logical_request_id: String,
    pub wire_request_id: String,
    pub input_ids: Vec<u32>,
    pub audio_spans: Vec<CapturedAudioSpan>,
    pub resumable: bool,
    /// Present when the engine dialect carries a final-segment marker: for vLLM 0.35.0 resumable
    /// utterances, `Some(false)` on `resumable = true` segments and `Some(true)` on the terminal
    /// `resumable = false` continuation for the same `wire_request_id` (e.g. `prompt_token_ids=[0]`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_final: Option<bool>,
    pub stream: bool,
}

/// One control message (abort) captured at the scheduler ZMQ boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedControl {
    pub submission_ordinal: u64,
    pub engine: String,
    pub dp_rank: u32,
    pub request_ids: Vec<String>,
}

/// Ordered event recorded by [`SubmissionCapture`]; serializes cleanly to JSONL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CapturedEngineEvent {
    Submit(CapturedSubmission),
    Abort(CapturedControl),
}

/// Thread-safe, ordered capture shared across one or more [`CapturingMockEngine`] ranks.
#[derive(Debug, Default)]
pub struct SubmissionCapture {
    next_ordinal: AtomicU64,
    events: Mutex<Vec<CapturedEngineEvent>>,
}

impl SubmissionCapture {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_ordinal(&self) -> u64 {
        self.next_ordinal.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn push(&self, event: CapturedEngineEvent) {
        self.events.lock().push(event);
    }

    /// Snapshot all recorded events in arrival order.
    #[must_use]
    pub fn snapshot(&self) -> Vec<CapturedEngineEvent> {
        self.events.lock().clone()
    }

    /// Clear all recorded events without resetting the ordinal counter.
    pub fn clear(&self) {
        self.events.lock().clear();
    }

    /// Serialize all captured events as newline-delimited JSON.
    pub fn to_jsonl(&self) -> serde_json::Result<String> {
        let guard = self.events.lock();
        let mut out = String::new();
        for event in guard.iter() {
            out.push_str(&serde_json::to_string(event)?);
            out.push('\n');
        }
        Ok(out)
    }

    /// Record one vLLM `EngineCoreRequest`.
    pub fn record_vllm_add(
        &self,
        dp_rank: u32,
        req: &EngineCoreRequest,
        is_final: Option<bool>,
    ) -> CapturedSubmission {
        let audio_spans = extract_vllm_audio_spans(req);
        let logical_request_id = req
            .external_req_id
            .clone()
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| req.request_id.clone());
        let sub = CapturedSubmission {
            submission_ordinal: self.alloc_ordinal(),
            engine: "vllm".to_string(),
            dp_rank: req.data_parallel_rank.unwrap_or(dp_rank),
            logical_request_id,
            wire_request_id: req.request_id.clone(),
            input_ids: req.prompt_token_ids.clone().unwrap_or_default(),
            audio_spans,
            resumable: req.resumable,
            is_final,
            stream: true,
        };
        self.push(CapturedEngineEvent::Submit(sub.clone()));
        sub
    }

    /// Record one SGLang `TokenizedGenerateReqInput`.
    pub fn record_sglang_add(
        &self,
        dp_rank: u32,
        req: &TokenizedGenerateReqInput,
        logical_request_id: Option<&str>,
    ) -> CapturedSubmission {
        let audio_spans = extract_sglang_audio_spans(req);
        let sub = CapturedSubmission {
            submission_ordinal: self.alloc_ordinal(),
            engine: "sglang".to_string(),
            dp_rank: req.routed_dp_rank.unwrap_or(dp_rank),
            logical_request_id: logical_request_id.unwrap_or(&req.rid).to_string(),
            wire_request_id: req.rid.clone(),
            input_ids: req.input_ids.clone(),
            audio_spans,
            resumable: false,
            is_final: None,
            stream: req.stream,
        };
        self.push(CapturedEngineEvent::Submit(sub.clone()));
        sub
    }

    /// Record an abort control for `engine`.
    pub fn record_abort(
        &self,
        engine: &str,
        dp_rank: u32,
        request_ids: Vec<String>,
    ) -> CapturedControl {
        let ctrl = CapturedControl {
            submission_ordinal: self.alloc_ordinal(),
            engine: engine.to_string(),
            dp_rank,
            request_ids,
        };
        self.push(CapturedEngineEvent::Abort(ctrl.clone()));
        ctrl
    }
}

fn first_tensor_meta(spec: &MmFeatureSpec) -> (Option<Vec<u64>>, Option<String>) {
    let Some(data) = &spec.data else {
        return (None, None);
    };
    for elem in data.values() {
        if let Some(MmKwargValue::Tensor(tensor)) = &elem.data {
            return (
                Some(tensor.shape.iter().map(|&d| d as u64).collect()),
                Some(tensor.dtype.clone().into_owned()),
            );
        }
    }
    (None, None)
}

fn extract_vllm_audio_spans(req: &EngineCoreRequest) -> Vec<CapturedAudioSpan> {
    let Some(MmFeaturesPayload::Typed(features)) = &req.mm_features else {
        return Vec::new();
    };
    features
        .iter()
        .filter(|spec| spec.modality == "audio")
        .map(|spec| {
            let (feature_shape, feature_dtype) = first_tensor_meta(spec);
            CapturedAudioSpan {
                offset: spec.mm_position.offset as u64,
                length: spec.mm_position.length as u64,
                identifier: Some(
                    spec.mm_hash
                        .clone()
                        .unwrap_or_else(|| spec.identifier.clone()),
                ),
                feature_shape,
                feature_dtype,
            }
        })
        .collect()
}

fn extract_sglang_audio_spans(req: &TokenizedGenerateReqInput) -> Vec<CapturedAudioSpan> {
    let Some(mm) = &req.mm_inputs else {
        return Vec::new();
    };
    let mut spans = Vec::new();
    for item in &mm.mm_items {
        if item.modality != SglangWireModality::Audio {
            continue;
        }
        let identifier = item.hash.map(|h| format!("{h:016x}"));
        let (feature_shape, feature_dtype) = match &item.feature {
            Some(tensor) => (Some(tensor.shape.clone()), Some(tensor.dtype.clone())),
            None => (None, None),
        };
        if let Some(offsets) = &item.offsets {
            for &(start, end) in offsets {
                spans.push(CapturedAudioSpan {
                    offset: start,
                    length: end.saturating_sub(start).saturating_add(1),
                    identifier: identifier.clone(),
                    feature_shape: feature_shape.clone(),
                    feature_dtype: feature_dtype.clone(),
                });
            }
        } else {
            spans.push(CapturedAudioSpan {
                offset: 0,
                length: 0,
                identifier,
                feature_shape,
                feature_dtype,
            });
        }
    }
    spans
}

/// Queue of pre-recorded `EngineCoreOutputs` batches replayed after each captured submission.
#[derive(Debug, Default)]
pub struct ScriptedVllmReplay {
    batches: Mutex<VecDeque<Vec<EngineCoreOutputs>>>,
}

impl ScriptedVllmReplay {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_submission_outputs(&self, outputs: Vec<EngineCoreOutputs>) {
        self.batches.lock().push_back(outputs);
    }

    fn pop(&self) -> Option<Vec<EngineCoreOutputs>> {
        self.batches.lock().pop_front()
    }
}

/// Wraps a [`MockEngineInput`]/[`MockEngineOutput`] pair to capture every inbound message and
/// optionally replay scripted vLLM outputs without a GPU.
pub struct CapturingMockEngine {
    pub dp_rank: u32,
    pub input: MockEngineInput,
    pub output: MockEngineOutput,
    pub capture: Arc<SubmissionCapture>,
    pub replay: Arc<ScriptedVllmReplay>,
    active_resumable_ids: HashSet<String>,
}

impl CapturingMockEngine {
    #[must_use]
    pub fn new(
        dp_rank: u32,
        input: MockEngineInput,
        output: MockEngineOutput,
        capture: Arc<SubmissionCapture>,
    ) -> Self {
        Self {
            dp_rank,
            input,
            output,
            capture,
            replay: Arc::new(ScriptedVllmReplay::new()),
            active_resumable_ids: HashSet::new(),
        }
    }

    /// Receive one vLLM ZMQ message, record `Add`/`Abort` in [`Self::capture`], and on `Add`
    /// replay the next queued scripted output sequence if present.
    pub async fn step_vllm(&mut self) -> Result<EngineInbound> {
        let inbound = self.input.recv().await?;
        match &inbound {
            EngineInbound::Add(req) => {
                // vLLM 0.35.0 keeps `resumable = true` on every streaming segment and signals the
                // terminal flush with a `resumable = false` `Add` on the same `request_id`
                // (`prompt_token_ids = [0]`).
                let is_final = if req.resumable {
                    self.active_resumable_ids.insert(req.request_id.clone());
                    Some(false)
                } else if self.active_resumable_ids.remove(&req.request_id) {
                    Some(true)
                } else {
                    None
                };
                self.capture.record_vllm_add(self.dp_rank, req, is_final);
                if let Some(outputs) = self.replay.pop() {
                    for batch in outputs {
                        self.output.send_outputs(&batch).await?;
                    }
                }
            }
            EngineInbound::Abort(ids) => {
                for id in ids {
                    self.active_resumable_ids.remove(id);
                }
                self.capture.record_abort("vllm", self.dp_rank, ids.clone());
            }
            EngineInbound::StartDpWave { .. } | EngineInbound::Utility(_) => {}
        }
        Ok(inbound)
    }

    /// Receive one raw SGLang ZMQ message and record `Add` or `Abort` into [`Self::capture`].
    /// Returns the raw frames so callers can replay raw SGLang output payloads.
    pub async fn step_sglang_raw(&mut self) -> Result<Vec<Bytes>> {
        let frames = self.input.recv_frames().await?;
        if let Some((type_frame, payload)) = frames.first().zip(frames.get(1)) {
            match SglangRequestType::from_frame(type_frame) {
                Some(SglangRequestType::Add) => {
                    if let Ok(req) = decode_msgpack::<TokenizedGenerateReqInput>(payload) {
                        self.capture.record_sglang_add(self.dp_rank, &req, None);
                    }
                }
                Some(SglangRequestType::Abort) => {
                    if let Ok(ids) = decode_msgpack::<Vec<String>>(payload) {
                        self.capture.record_abort("sglang", self.dp_rank, ids);
                    }
                }
                _ => {}
            }
        }
        Ok(frames)
    }
}
